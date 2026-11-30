"""
E2 walk-forward driver for the chart-image CNN (NOTEBOOK.md, 2026-11-01).

    python run_cnn.py --tag purged                       # the record (2026-11-07): every fold 2020-2026
    python run_cnn.py --images img20_novol --tag purged_novol   # the volume ablation on the same split
    python run_cnn.py --tag purged --folds 2020          # one fold, 5 seeds, timed

E2b (NOTEBOOK.md, 2026-11-07): --lr and --patience change one training
setting each and are stamped into every row; --refit-epochs PATH trains
each (fold, seed) on the whole training window for the epoch count that
file's best_epoch column recorded for it, with no validation and no
stopping (stamp: fit_share 1.0, patience 0, split
"refit_full_window_epochs_from_purged").

--tag is required (2026-11-07, second review): every run names its own
output files, so no run can land on another run's fold files or weights.
The untagged files reports/cnn/oos_y*.csv, models/cnn/y*_s*.pt and
reports/cnn_oos_5d.csv are the superseded E2 record and are never written
again. A tag that already has fold files is refused unless --overwrite is
given.

Folds: train.walk_forward_splits on the image index (5-day embargo + label-end
purge). Inside a fold the training rows are split BY DATE: the dates after the
earliest date holding 70% of the rows are the validation set; the fit set is
the rows at or before the 5-session embargo in front of the first validation
day whose label ends before that day (a day is never split; since 2026-11-07,
see date_split). Adam 1e-5, batch 128, cross-entropy, early stopping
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
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import config
import render_images as R
from cnn import ARCHS, JKXNet, count_parameters, make_net
from train import EMBARGO_DAYS, TEST_YEARS, walk_forward_splits

OUT_DIR = config.REPORT_DIR / "cnn"
MODEL_DIR = config.PROJECT_DIR / "models" / "cnn"
SEEDS = (0, 1, 2, 3, 4)
LR, BATCH, MAX_EPOCHS, PATIENCE, FIT_SHARE = 1e-5, 128, 30, 2, 0.70
SPLIT_RULE = "date70_embargo5_purge"   # the internal fit/validation rule; see date_split
STAMP = ["images", "lr", "batch", "patience", "max_epochs", "fit_share", "split"]
EVAL_BATCH = 256   # was 2048 for the 2020 fold: peak 4.85 GB on a 6 GB card thrashed the allocator (55 s epochs vs 16 s); loss identical to 1e-6 (NOTEBOOK.md incident log, 2026-11-01)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def date_split(dates: np.ndarray, label_end: np.ndarray, share: float = FIT_SHARE) -> tuple[np.ndarray, np.ndarray]:
    """(fit_mask, val_mask) for the rows of one training window.

    Validation: every row dated after the cut, the earliest date whose
    cumulative row share first reaches `share` (a day is never split).
    Fit: rows dated at or before the (EMBARGO_DAYS + 1)-th trading day
    before the first validation day AND whose label ends before that day,
    the same embargo and label-end purge `train.walk_forward_splits`
    applies at the outer boundary. Rows in the gap belong to neither set.
    Added 2026-11-07 (review finding 1): until then fit was every row at or
    before the cut, which let 221-260 fit labels per fold run into the
    validation days that chose the early-stopping epoch. The validation
    set itself is unchanged by the fix."""
    d = pd.DatetimeIndex(pd.to_datetime(np.asarray(dates)))
    e = pd.DatetimeIndex(pd.to_datetime(np.asarray(label_end)))
    counts = pd.Series(d).value_counts().sort_index()
    cum = counts.cumsum() / counts.sum()
    cut = cum.index[int(np.searchsorted(cum.to_numpy(), share))]
    days = d.unique().sort_values()
    after = days[days > cut]
    if len(after) == 0:
        raise ValueError("no validation days after the cut")
    v0 = after[0]
    before = days[days < v0]
    if len(before) <= EMBARGO_DAYS + 1:
        raise ValueError("training window too short for the validation embargo")
    cutoff = before[-(EMBARGO_DAYS + 1)]
    fit = np.asarray((d <= cutoff) & (e < v0))
    val = np.asarray(d > cut)
    return fit, val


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


def train_one(x_u8, y, fit_idx, val_idx, seed: int, device, log=print,
              lr: float = LR, patience: int = PATIENCE, epochs: int | None = None,
              arch: str = "simple") -> tuple[JKXNet, dict]:
    """One network. Default: early stopping on the validation loss. With
    `epochs` set (E2b arm D): exactly that many epochs on fit_idx, no
    validation, the final weights kept; best_val_loss is NaN."""
    set_seed(seed)
    net = make_net(arch).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    fit_t = torch.as_tensor(fit_idx, device=device)
    val_losses: list[float] = []
    best_state, best_epoch = None, -1
    t0 = time.perf_counter()
    if epochs is not None:
        if epochs < 1:
            raise ValueError(f"refit needs at least one epoch, got {epochs}")
        for epoch in range(epochs):
            net.train()
            order = fit_t[torch.randperm(len(fit_t), generator=gen).to(device)]
            for s in range(0, len(order), BATCH):
                b = order[s:s + BATCH]
                xb = x_u8[b].unsqueeze(1).float().div_(255.0)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(net(xb), y[b])
                loss.backward()
                opt.step()
            log(f"      seed {seed} epoch {epoch + 1:2d}  (refit, no validation)  ({time.perf_counter() - t0:6.1f}s)")
        info = {"epochs_run": epochs, "best_epoch": epochs, "best_val_loss": float("nan"),
                "seconds": time.perf_counter() - t0}
        return net, info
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
        if should_stop(val_losses, patience):
            break
    net.load_state_dict(best_state)
    info = {"epochs_run": len(val_losses), "best_epoch": best_epoch + 1,
            "best_val_loss": float(min(val_losses)), "seconds": time.perf_counter() - t0}
    return net, info


REFIT_SPLIT = "refit_full_window_epochs_from_purged"


def refit_epochs_from(path, folds, seeds) -> dict[tuple[int, int], int]:
    """{(year, seed): best_epoch} from a timings file; every requested (year, seed) must be present once."""
    t = pd.read_csv(path)
    need = {(int(f), int(s)) for f in folds for s in seeds}
    got = {(int(r.year), int(r.seed)): int(r.best_epoch) for r in t.itertuples(index=False)}
    if len(got) != len(t):
        raise ValueError(f"{path}: duplicate (year, seed) rows")
    missing = sorted(need - set(got))
    if missing:
        raise ValueError(f"{path}: no best_epoch for (year, seed) {missing}")
    return {k: got[k] for k in need}


def run_fold(year: int, tr_mask: np.ndarray, te_mask: np.ndarray, x_u8, y, index: pd.DataFrame,
             seeds, device, tag: str, images: str = "img20", lr: float = LR, patience: int = PATIENCE,
             refit_epochs: dict[tuple[int, int], int] | None = None,
             arch: str = "simple") -> tuple[pd.DataFrame, pd.DataFrame]:
    tr_idx = np.flatnonzero(tr_mask)
    te_idx = np.flatnonzero(te_mask)
    refit = refit_epochs is not None
    if refit:
        fit_idx, val_idx = tr_idx, np.empty(0, dtype=tr_idx.dtype)
        print(f"fold {year}: REFIT on the whole training window, {len(fit_idx):,} rows "
              f"(to {index['date'].iloc[fit_idx].max().date()}), epochs by seed "
              f"{[refit_epochs[(year, s)] for s in seeds]}, test {len(te_idx):,}", flush=True)
    else:
        fit_mask, val_mask = date_split(index["date"].to_numpy()[tr_idx], index["end_5d"].to_numpy()[tr_idx])
        fit_idx, val_idx = tr_idx[fit_mask], tr_idx[val_mask]
        print(f"fold {year}: fit {len(fit_idx):,} rows (to {index['date'].iloc[fit_idx].max().date()}), "
              f"gap {len(tr_idx) - len(fit_idx) - len(val_idx):,}, "
              f"val {len(val_idx):,} ({index['date'].iloc[val_idx].min().date()} to {index['date'].iloc[val_idx].max().date()}), "
              f"test {len(te_idx):,}", flush=True)
    probs, rows = {}, []
    for seed in seeds:
        net, info = train_one(x_u8, y, fit_idx, val_idx, seed, device, lr=lr, patience=patience,
                              epochs=refit_epochs[(year, seed)] if refit else None, arch=arch)
        probs[f"prob_s{seed}"] = predict(net, x_u8, te_idx)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(net.state_dict(), MODEL_DIR / f"y{year}_s{seed}{tag}.pt")
        rows.append({"year": year, "seed": seed, "fit_rows": len(fit_idx), "val_rows": len(val_idx),
                     "test_rows": len(te_idx), **info, "device": str(device),
                     "images": images, "lr": lr, "batch": BATCH, "patience": 0 if refit else patience,
                     "max_epochs": MAX_EPOCHS, "fit_share": 1.0 if refit else FIT_SHARE,
                     "split": REFIT_SPLIT if refit else SPLIT_RULE, "arch": arch})
        print(f"   seed {seed}: {info['epochs_run']} epochs, best {info['best_epoch']} "
              f"(val {info['best_val_loss']:.5f}), {info['seconds']:.0f}s", flush=True)
    oos = pd.DataFrame({"date": index["date"].to_numpy()[te_idx], "symbol": index["symbol"].to_numpy()[te_idx]})
    for k, v in probs.items():
        oos[k] = v
    oos.insert(2, "prob_cnn", oos[list(probs)].mean(axis=1))
    return oos, pd.DataFrame(rows)


def merge(tag: str) -> None:
    """Rebuild the merged CSVs from the fold files named exactly oos_y{year}{tag}.csv
    (a glob matched other tags' files, e.g. '_novol' caught '_purged_novol').
    Refuses to mix folds whose provenance stamp (images, lr, batch, patience,
    max_epochs, fit_share, split) or seed set differs (2026-11-07, review finding 4)."""
    years = [y for y in TEST_YEARS if (OUT_DIR / f"oos_y{y}{tag}.csv").exists()]
    if not years:
        raise FileNotFoundError(f"no fold files for tag '{tag}' in {OUT_DIR}")
    tims = {y: pd.read_csv(OUT_DIR / f"timings_y{y}{tag}.csv") for y in years}
    missing = sorted({c for t in tims.values() for c in STAMP if c not in t.columns})
    if missing:
        raise ValueError(f"fold timings for tag '{tag}' lack the provenance stamp {missing} (written before 2026-11-07); not merged")
    stamps = {y: tuple(t[STAMP].astype(str).drop_duplicates().itertuples(index=False, name=None)) for y, t in tims.items()}
    seeds = {y: tuple(sorted(t["seed"])) for y, t in tims.items()}
    if len(set(stamps.values())) != 1 or any(len(s) != 1 for s in stamps.values()):
        raise ValueError(f"fold files for tag '{tag}' carry different stamps: {stamps}; not merged")
    if len(set(seeds.values())) != 1:
        raise ValueError(f"fold files for tag '{tag}' carry different seed sets: {seeds}; not merged")
    # architecture (E2d, 2026-11-30): files written before the column existed are the simplified network
    archs = {y: tuple(sorted(t["arch"].fillna("simple").unique())) if "arch" in t.columns else ("simple",) for y, t in tims.items()}
    if len(set(archs.values())) != 1 or any(len(a) != 1 for a in archs.values()):
        raise ValueError(f"fold files for tag '{tag}' carry different architectures: {archs}; not merged")
    oos = pd.concat([pd.read_csv(OUT_DIR / f"oos_y{y}{tag}.csv", parse_dates=["date"]) for y in years])
    if oos.duplicated(["date", "symbol"]).any():
        raise ValueError("duplicate (date, symbol) across fold files; not merged")
    oos.to_csv(config.REPORT_DIR / f"cnn_oos_5d{tag}.csv", index=False)
    pd.concat(list(tims.values())).to_csv(config.REPORT_DIR / f"cnn_timings{tag}.csv", index=False)
    print(f"merged {len(years)} fold file(s) {years} -> reports/cnn_oos_5d{tag}.csv, reports/cnn_timings{tag}.csv; "
          f"stamp {stamps[years[0]][0]}, seeds {seeds[years[0]]}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--folds", type=int, nargs="*", default=list(TEST_YEARS))
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    ap.add_argument("--images", default="img20", choices=["img20", "img20_novol"])
    ap.add_argument("--tag", required=True, help="suffix naming this run's output files, e.g. purged (required)")
    ap.add_argument("--overwrite", action="store_true", help="allow writing over fold files that already carry this tag")
    ap.add_argument("--lr", type=float, default=LR, help=f"Adam learning rate (record: {LR})")
    ap.add_argument("--patience", type=int, default=PATIENCE, help=f"early-stopping patience in epochs (record: {PATIENCE})")
    ap.add_argument("--refit-epochs", default=None, metavar="TIMINGS_CSV",
                    help="E2b arm D: train on the whole training window for that file's best_epoch per (year, seed)")
    ap.add_argument("--arch", default="simple", choices=sorted(ARCHS),
                    help="simple = the record's network; paper = batch normalisation and the strided first layer, as the paper is recalled (E2d)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    if not args.tag.strip("_"):
        print("--tag must name the run (an empty tag would write the superseded untagged E2 files)"); return 2
    tag = args.tag if args.tag.startswith("_") else "_" + args.tag
    existing = sorted(f"oos_y{yr}{tag}.csv" for yr in args.folds if (OUT_DIR / f"oos_y{yr}{tag}.csv").exists())
    if existing and not args.overwrite:
        print(f"tag {tag!r} already has fold files {existing} for the folds requested; "
              f"choose another tag, drop those folds, or pass --overwrite"); return 2
    if args.patience < 1:
        print("--patience must be at least 1"); return 2
    refit = refit_epochs_from(args.refit_epochs, args.folds, args.seeds) if args.refit_epochs else None
    device = torch.device(args.device)

    net_cls, expected = ARCHS[args.arch]
    n_params = count_parameters(net_cls())
    if n_params != expected:
        print(f"architecture mismatch: {n_params:,} parameters, expected {expected:,}"); return 1
    imgs, index = R.load_images(novol=args.images == "img20_novol")
    print(f"run {tag}: arch {args.arch}, {args.images}, {len(index):,} images, folds {args.folds}, seeds {args.seeds}, "
          f"lr {args.lr:g}, patience {args.patience}, "
          f"{'refit from ' + args.refit_epochs if refit else 'split ' + SPLIT_RULE}, "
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
        oos, tim = run_fold(year, tr.to_numpy(), te.to_numpy(), x_u8, y, index, args.seeds, device, tag, args.images,
                            lr=args.lr, patience=args.patience, refit_epochs=refit, arch=args.arch)
        oos.to_csv(OUT_DIR / f"oos_y{year}{tag}.csv", index=False)
        tim.to_csv(OUT_DIR / f"timings_y{year}{tag}.csv", index=False)
        print(f"   fold {year} done: {tim['seconds'].sum():.0f}s over {len(tim)} seeds", flush=True)
    merge(tag)
    print(f"total {time.perf_counter() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
