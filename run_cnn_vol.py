"""
E5: the chart-image CNN with a regression head, predicting five-day
volatility (NOTEBOOK.md, 2026-11-30).

    python run_cnn_vol.py --tag vol

The record's network (cnn.JKXNet, one output) on the same images, folds,
purged fit/validation split and seeds as the direction runs. Target:
log(y_vol_5d + 0.001), standardised with the fit rows' mean and standard
deviation of each fold. Mean-squared-error loss, Adam 1e-4, batch 128, early
stopping with patience 2 on validation loss, at most 20 epochs, best epoch
kept; the five seeds' predictions are averaged.

A separate driver on purpose: run_cnn.py, which produced the direction
record, is not touched by this experiment. The split, seeding and stopping
rules are imported from it.

Writes reports/cnn/vol_oos_y{year}{tag}.csv and vol_timings_y{year}{tag}.csv
per fold, the weights models/cnn/vol_y{year}_s{seed}{tag}.pt, and the merged
reports/cnn_oos_vol5d{tag}.csv (date, symbol, pred_cnn, pred_s0..) and
reports/cnn_vol_timings{tag}.csv.
"""

from __future__ import annotations

import argparse
import copy
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import config
import render_images as R
from cnn import VOL_EXPECTED_PARAMS, JKXNet, count_parameters
from run_cnn import BATCH, EVAL_BATCH, MODEL_DIR, OUT_DIR, PATIENCE, SEEDS, SPLIT_RULE, date_split, set_seed, should_stop
from train import TEST_YEARS, walk_forward_splits

LR = 1e-4
MAX_EPOCHS = 20
FLOOR = 0.001            # log(y_vol_5d + FLOOR)


def transform(y_vol: np.ndarray) -> np.ndarray:
    return np.log(np.asarray(y_vol, dtype=np.float64) + FLOOR)


def standardise(z: np.ndarray, fit_idx: np.ndarray) -> tuple[np.ndarray, float, float]:
    """(z - mean) / sd with mean and sd taken over the fit rows only."""
    mu, sd = float(z[fit_idx].mean()), float(z[fit_idx].std())
    return (z - mu) / sd, mu, sd


@torch.no_grad()
def predict(net: JKXNet, x_u8: torch.Tensor, idx: np.ndarray) -> np.ndarray:
    net.eval()
    out = np.empty(len(idx), dtype=np.float64)
    for s in range(0, len(idx), EVAL_BATCH):
        b = torch.as_tensor(idx[s:s + EVAL_BATCH], device=x_u8.device)
        out[s:s + EVAL_BATCH] = net(x_u8[b].unsqueeze(1).float().div_(255.0)).squeeze(1).double().cpu().numpy()
    return out


@torch.no_grad()
def mean_loss(net: JKXNet, x_u8: torch.Tensor, t: torch.Tensor, idx: np.ndarray) -> float:
    net.eval()
    total = 0.0
    for s in range(0, len(idx), EVAL_BATCH):
        b = torch.as_tensor(idx[s:s + EVAL_BATCH], device=x_u8.device)
        total += float(F.mse_loss(net(x_u8[b].unsqueeze(1).float().div_(255.0)).squeeze(1), t[b], reduction="sum"))
    return total / len(idx)


def train_one(x_u8, t, fit_idx, val_idx, seed: int, device, log=print, lr: float = LR,
              patience: int = PATIENCE, max_epochs: int = MAX_EPOCHS) -> tuple[JKXNet, dict]:
    """One regression network; t is the standardised target on the device (float32)."""
    set_seed(seed)
    net = JKXNet(n_out=1).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    fit_t = torch.as_tensor(fit_idx, device=device)
    val_losses: list[float] = []
    best_state, best_epoch = None, -1
    t0 = time.perf_counter()
    for epoch in range(max_epochs):
        net.train()
        order = fit_t[torch.randperm(len(fit_t), generator=gen).to(device)]
        for s in range(0, len(order), BATCH):
            b = order[s:s + BATCH]
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(net(x_u8[b].unsqueeze(1).float().div_(255.0)).squeeze(1), t[b])
            loss.backward()
            opt.step()
        vl = mean_loss(net, x_u8, t, val_idx)
        val_losses.append(vl)
        if vl <= min(val_losses):
            best_state, best_epoch = copy.deepcopy(net.state_dict()), epoch
        log(f"      seed {seed} epoch {epoch + 1:2d}  val mse {vl:.5f}  ({time.perf_counter() - t0:6.1f}s)")
        if should_stop(val_losses, patience):
            break
    net.load_state_dict(best_state)
    return net, {"epochs_run": len(val_losses), "best_epoch": best_epoch + 1, "best_val_loss": float(min(val_losses)),
                 "seconds": time.perf_counter() - t0}


def merge(tag: str) -> None:
    years = [y for y in TEST_YEARS if (OUT_DIR / f"vol_oos_y{y}{tag}.csv").exists()]
    oos = pd.concat([pd.read_csv(OUT_DIR / f"vol_oos_y{y}{tag}.csv", parse_dates=["date"]) for y in years])
    tim = pd.concat([pd.read_csv(OUT_DIR / f"vol_timings_y{y}{tag}.csv") for y in years])
    if oos.duplicated(["date", "symbol"]).any():
        raise ValueError("duplicate (date, symbol) across fold files; not merged")
    stamp = tim[["lr", "batch", "patience", "max_epochs", "split", "floor"]].astype(str).drop_duplicates()
    if len(stamp) != 1 or tim.groupby("year")["seed"].apply(lambda v: tuple(sorted(v))).nunique() != 1:
        raise ValueError("fold files carry different settings or seed sets; not merged")
    oos.to_csv(config.REPORT_DIR / f"cnn_oos_vol5d{tag}.csv", index=False)
    tim.to_csv(config.REPORT_DIR / f"cnn_vol_timings{tag}.csv", index=False)
    print(f"merged {len(years)} fold file(s) {years} -> reports/cnn_oos_vol5d{tag}.csv, reports/cnn_vol_timings{tag}.csv")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tag", required=True, help="suffix naming this run's output files (required)")
    ap.add_argument("--folds", type=int, nargs="*", default=list(TEST_YEARS))
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    if not args.tag.strip("_"):
        print("--tag must name the run"); return 2
    tag = args.tag if args.tag.startswith("_") else "_" + args.tag
    existing = sorted(f"vol_oos_y{y}{tag}.csv" for y in args.folds if (OUT_DIR / f"vol_oos_y{y}{tag}.csv").exists())
    if existing and not args.overwrite:
        print(f"tag {tag!r} already has fold files {existing}; choose another tag, drop those folds, or pass --overwrite"); return 2
    n_params = count_parameters(JKXNet(n_out=1))
    if n_params != VOL_EXPECTED_PARAMS:
        print(f"architecture mismatch: {n_params:,} parameters, expected {VOL_EXPECTED_PARAMS:,}"); return 1
    device = torch.device(args.device)
    imgs, index = R.load_images()
    if index["y_vol_5d"].isna().any():
        print("a labelled row has no y_vol_5d; stopping"); return 1
    print(f"vol run {tag}: {len(index):,} images, folds {args.folds}, seeds {args.seeds}, lr {LR:g}, patience {PATIENCE}, "
          f"max epochs {MAX_EPOCHS}, split {SPLIT_RULE}, device {device}, {n_params:,} parameters", flush=True)
    t0 = time.perf_counter()
    x_u8 = torch.from_numpy(np.array(imgs)).to(device)
    z = transform(index["y_vol_5d"].to_numpy())
    OUT_DIR.mkdir(parents=True, exist_ok=True); MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for year, tr, te in walk_forward_splits(index["date"], index["end_5d"]):
        if year not in args.folds:
            continue
        tr_idx, te_idx = np.flatnonzero(tr.to_numpy()), np.flatnonzero(te.to_numpy())
        fit_mask, val_mask = date_split(index["date"].to_numpy()[tr_idx], index["end_5d"].to_numpy()[tr_idx])
        fit_idx, val_idx = tr_idx[fit_mask], tr_idx[val_mask]
        zs, mu, sd = standardise(z, fit_idx)
        t = torch.as_tensor(zs.astype(np.float32), device=device)
        print(f"fold {year}: fit {len(fit_idx):,}, val {len(val_idx):,}, test {len(te_idx):,}; target mean {mu:.4f} sd {sd:.4f} "
              f"(validation mse of predicting the fit mean: {float((zs[val_idx] ** 2).mean()):.4f})", flush=True)
        preds, rows = {}, []
        for seed in args.seeds:
            net, info = train_one(x_u8, t, fit_idx, val_idx, seed, device)
            preds[f"pred_s{seed}"] = predict(net, x_u8, te_idx)
            torch.save(net.state_dict(), MODEL_DIR / f"vol_y{year}_s{seed}{tag}.pt")
            rows.append({"year": year, "seed": seed, "fit_rows": len(fit_idx), "val_rows": len(val_idx), "test_rows": len(te_idx), **info,
                         "null_val_loss": float((zs[val_idx] ** 2).mean()), "target_mean": mu, "target_sd": sd, "device": str(device),
                         "lr": LR, "batch": BATCH, "patience": PATIENCE, "max_epochs": MAX_EPOCHS, "split": SPLIT_RULE, "floor": FLOOR})
            print(f"   seed {seed}: {info['epochs_run']} epochs, best {info['best_epoch']} (val mse {info['best_val_loss']:.5f}), "
                  f"{info['seconds']:.0f}s", flush=True)
        oos = pd.DataFrame({"date": index["date"].to_numpy()[te_idx], "symbol": index["symbol"].to_numpy()[te_idx]})
        for k, v in preds.items():
            oos[k] = v
        oos.insert(2, "pred_cnn", oos[list(preds)].mean(axis=1))
        oos.to_csv(OUT_DIR / f"vol_oos_y{year}{tag}.csv", index=False)
        pd.DataFrame(rows).to_csv(OUT_DIR / f"vol_timings_y{year}{tag}.csv", index=False)
        print(f"   fold {year} done: {sum(r['seconds'] for r in rows):.0f}s over {len(rows)} seeds", flush=True)
    merge(tag)
    print(f"total {time.perf_counter() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
