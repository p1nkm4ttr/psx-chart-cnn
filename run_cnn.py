"""
E2 walk-forward driver for the chart-image CNN (NOTEBOOK.md, 2026-11-01).

    python run_cnn.py --folds 2020                 # step 2: one fold, 5 seeds, timed
    python run_cnn.py                              # step 3: every fold 2020-2026
    python run_cnn.py --images img20_novol --tag novol   # E3 ablation

Folds: train.walk_forward_splits on the image index (5-day embargo + label-end
purge). Inside a fold the training rows are split BY DATE: the earliest dates
holding 70% of the rows are the fit set, the later dates the validation set
(a day is never split). Adam 1e-5, batch 128, cross-entropy, early stopping
with patience 2 on validation loss, max 30 epochs, best epoch kept. Seeds 0-4;
the fold's probability is the mean of the seeds' softmax P(up).

Per fold this writes reports/cnn/oos_y{year}{tag}.csv and
reports/cnn/timings_y{year}{tag}.csv and the weights models/cnn/y{year}_s{seed}{tag}.pt,
then rebuilds the merged reports/cnn_oos_5d{tag}.csv and reports/cnn_timings{tag}.csv
from every fold file present. Nothing shuffles time; batch order within the fit
set is the only randomness besides initialisation.
"""

from __future__ import annotations

import argparse
import copy
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import config
import render_images as R
from cnn import EXPECTED_PARAMS, JKXNet, count_parameters
from train import TEST_YEARS, walk_forward_splits

OUT_DIR = config.REPORT_DIR / "cnn"
MODEL_DIR = config.PROJECT_DIR / "models" / "cnn"
SEEDS = (0, 1, 2, 3, 4)
LR, BATCH, MAX_EPOCHS, PATIENCE, FIT_SHARE = 1e-5, 128, 30, 2, 0.70
EVAL_BATCH = 256   # was 2048 for the 2020 fold: peak 4.85 GB on a 6 GB card thrashed the allocator (55 s epochs vs 16 s); loss identical to 1e-6 (NOTEBOOK.md incident log, 2026-11-01)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def date_split(dates: np.ndarray, share: float = FIT_SHARE) -> np.ndarray:
    """Boolean mask of the FIT rows: the earliest dates whose cumulative row
    count first reaches `share` of all rows (that whole day included); the
    rest, all later dates, are validation. A date is never split."""
    d = pd.Series(pd.to_datetime(dates))
    counts = d.value_counts().sort_index()
    cum = counts.cumsum() / counts.sum()
    cut = cum.index[int(np.searchsorted(cum.to_numpy(), share))]
    return (d <= cut).to_numpy()


def should_stop(val_losses: list[float], patience: int = PATIENCE) -> bool:
    """True once the best validation loss is older than `patience` epochs."""
    if len(val_losses) <= patience:
        return False
    best = int(np.argmin(val_losses))
    return len(val_losses) - 1 - best >= patience


@torch.no_grad()
def predict(net: JKXNet, x_u8: torch.Tensor, idx: np.ndarray) -> np.ndarray:
    net.eval()
    out = np.empty(len(idx), dtype=np.float64)
    for s in range(0, len(idx), EVAL_BATCH):
        b = torch.as_tensor(idx[s:s + EVAL_BATCH], device=x_u8.device)
        xb = x_u8[b].unsqueeze(1).float().div_(255.0)
        out[s:s + EVAL_BATCH] = F.softmax(net(xb), dim=1)[:, 1].double().cpu().numpy()
    return out


@torch.no_grad()
def mean_loss(net: JKXNet, x_u8: torch.Tensor, y: torch.Tensor, idx: np.ndarray) -> float:
    net.eval()
    total = 0.0
    for s in range(0, len(idx), EVAL_BATCH):
        b = torch.as_tensor(idx[s:s + EVAL_BATCH], device=x_u8.device)
        xb = x_u8[b].unsqueeze(1).float().div_(255.0)
        total += float(F.cross_entropy(net(xb), y[b], reduction="sum"))
    return total / len(idx)


def train_one(x_u8, y, fit_idx, val_idx, seed: int, device, log=print) -> tuple[JKXNet, dict]:
    set_seed(seed)
    net = JKXNet().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    fit_t = torch.as_tensor(fit_idx, device=device)
    val_losses: list[float] = []
    best_state, best_epoch = None, -1
    t0 = time.perf_counter()
    for epoch in range(MAX_EPOCHS):
        net.train()
        order = fit_t[torch.randperm(len(fit_t), generator=gen).to(device)]
        for s in range(0, len(order), BATCH):
            b = order[s:s + BATCH]
            xb = x_u8[b].unsqueeze(1).float().div_(255.0)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(xb), y[b])
            loss.backward()
            opt.step()
        vl = mean_loss(net, x_u8, y, val_idx)
        val_losses.append(vl)
        if vl <= min(val_losses):
            best_state, best_epoch = copy.deepcopy(net.state_dict()), epoch
        log(f"      seed {seed} epoch {epoch + 1:2d}  val loss {vl:.5f}  ({time.perf_counter() - t0:6.1f}s)")
        if should_stop(val_losses):
            break
    net.load_state_dict(best_state)
    info = {"epochs_run": len(val_losses), "best_epoch": best_epoch + 1,
            "best_val_loss": float(min(val_losses)), "seconds": time.perf_counter() - t0}
    return net, info


def run_fold(year: int, tr_mask: np.ndarray, te_mask: np.ndarray, x_u8, y, index: pd.DataFrame,
             seeds, device, tag: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    tr_idx = np.flatnonzero(tr_mask)
    te_idx = np.flatnonzero(te_mask)
    fit_mask = date_split(index["date"].to_numpy()[tr_idx])
    fit_idx, val_idx = tr_idx[fit_mask], tr_idx[~fit_mask]
    print(f"fold {year}: fit {len(fit_idx):,} rows (to {index['date'].iloc[fit_idx].max().date()}), "
          f"val {len(val_idx):,} (to {index['date'].iloc[val_idx].max().date()}), test {len(te_idx):,}", flush=True)
    probs, rows = {}, []
    for seed in seeds:
        net, info = train_one(x_u8, y, fit_idx, val_idx, seed, device)
        probs[f"prob_s{seed}"] = predict(net, x_u8, te_idx)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(net.state_dict(), MODEL_DIR / f"y{year}_s{seed}{tag}.pt")
        rows.append({"year": year, "seed": seed, "fit_rows": len(fit_idx), "val_rows": len(val_idx),
                     "test_rows": len(te_idx), **info, "device": str(device)})
        print(f"   seed {seed}: {info['epochs_run']} epochs, best {info['best_epoch']} "
              f"(val {info['best_val_loss']:.5f}), {info['seconds']:.0f}s", flush=True)
    oos = pd.DataFrame({"date": index["date"].to_numpy()[te_idx], "symbol": index["symbol"].to_numpy()[te_idx]})
    for k, v in probs.items():
        oos[k] = v
    oos.insert(2, "prob_cnn", oos[list(probs)].mean(axis=1))
    return oos, pd.DataFrame(rows)


def merge(tag: str) -> None:
    oos = sorted(OUT_DIR.glob(f"oos_y*{tag}.csv")); tim = sorted(OUT_DIR.glob(f"timings_y*{tag}.csv"))
    if tag == "":
        oos = [p for p in oos if p.stem.count("_") == 1]; tim = [p for p in tim if p.stem.count("_") == 1]
    pd.concat([pd.read_csv(p, parse_dates=["date"]) for p in oos]).to_csv(config.REPORT_DIR / f"cnn_oos_5d{tag}.csv", index=False)
    pd.concat([pd.read_csv(p) for p in tim]).to_csv(config.REPORT_DIR / f"cnn_timings{tag}.csv", index=False)
    print(f"merged {len(oos)} fold file(s) -> reports/cnn_oos_5d{tag}.csv, reports/cnn_timings{tag}.csv")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--folds", type=int, nargs="*", default=list(TEST_YEARS))
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    ap.add_argument("--images", default="img20", choices=["img20", "img20_novol"])
    ap.add_argument("--tag", default="", help="suffix for output files, e.g. _novol")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    tag = args.tag if not args.tag or args.tag.startswith("_") else "_" + args.tag
    device = torch.device(args.device)

    n_params = count_parameters(JKXNet())
    if n_params != EXPECTED_PARAMS:
        print(f"architecture mismatch: {n_params:,} parameters, expected {EXPECTED_PARAMS:,}"); return 1
    imgs, index = R.load_images(novol=args.images == "img20_novol")
    print(f"E2 run: {args.images}, {len(index):,} images, folds {args.folds}, seeds {args.seeds}, "
          f"device {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}), "
          f"{n_params:,} parameters", flush=True)
    t0 = time.perf_counter()
    x_u8 = torch.from_numpy(np.array(imgs)).to(device)          # 437 MB uint8 on the device (copy: the memmap is read-only)
    y = torch.as_tensor(index["y_dir_5d"].to_numpy().astype(np.int64), device=device)
    print(f"images on {device} in {time.perf_counter() - t0:.1f}s", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for year, tr, te in walk_forward_splits(index["date"], index["end_5d"]):
        if year not in args.folds:
            continue
        oos, tim = run_fold(year, tr.to_numpy(), te.to_numpy(), x_u8, y, index, args.seeds, device, tag)
        oos.to_csv(OUT_DIR / f"oos_y{year}{tag}.csv", index=False)
        tim.to_csv(OUT_DIR / f"timings_y{year}{tag}.csv", index=False)
        print(f"   fold {year} done: {tim['seconds'].sum():.0f}s over {len(tim)} seeds", flush=True)
    merge(tag)
    print(f"total {time.perf_counter() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
