"""
Seed sweep: how much of a backtest multiple is the model's own fit noise?

    python seed_sweep.py

Why (2026-09-20): the incumbent's median-phase multiple has read 5.30,
4.00, 3.61, 3.85, 4.14 and 2.68 across six reruns in three weeks, each
time after a small data or code change. LGBM_PARAMS uses bagging
(subsample=0.8, colsample_bytree=0.8) with LightGBM's fixed default seeds,
so a fit is reproducible on identical data but a change to a handful of
training rows re-draws every bag and grows different trees. With a top-3
selection rule, different trees mean different picks, and the multiple
moves by tens of percent. The phase sweep measured one arbitrary choice
(start day); this measures the other (random seed). Same rule as the
phase sweep: report the median over all seeds x phases, never one draw.

Runs the incumbent (5d + hysteresis) at 5 phases for the default seed and
seeds 1..5, on the survivor universe (upper bound) and the point-in-time
universe (the record). Writes reports/seed_sweep.csv.

Holdings log (review 2026-10-12, finding 5): the point-in-time runs each
pass a fresh list to backtest.simulate(holdings_log=...) and the run whose
multiple is the median of the 30 seed x phase runs has its positions
written to reports/seed_sweep_holdings.csv (universe, seed, offset, date,
symbol, weight, pr_multiple). With an even count the reported median is
the mean of the two middle runs; the LOWER middle run is the one logged
(median_run), so the file always describes a run that happened. Only the
median run is kept because that is the number the notebook quotes; the
survivor runs are an upper bound and are not logged.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

import config
import data_loader
import pit_backtest
from backtest import index_multiple, simulate
from clean import load_all_clean
from features import FEATURES
from train import LGBM_PARAMS, label_end_col, walk_forward_splits

SEEDS = [None, 1, 2, 3, 4, 5]
OUT = config.REPORT_DIR / "seed_sweep.csv"
HOLDINGS_OUT = config.REPORT_DIR / "seed_sweep_holdings.csv"
HOLDINGS_COLS = ["universe", "seed", "offset", "date", "symbol", "weight", "pr_multiple"]


def oos_probs(feat: pd.DataFrame, seed, target: str = "y_dir_5d") -> pd.DataFrame:
    params = dict(LGBM_PARAMS)
    if seed is not None:
        params["random_state"] = seed
    parts = []
    for year, tr, te in walk_forward_splits(feat["date"], feat[label_end_col(target)]):
        train_rows = feat.loc[tr].dropna(subset=[target])
        m = LGBMClassifier(**params).fit(train_rows[FEATURES], train_rows[target].astype(int))
        test_rows = feat[te]
        parts.append(pd.DataFrame({"date": test_rows["date"].values, "symbol": test_rows["symbol"].values,
                                   "prob_up": m.predict_proba(test_rows[FEATURES])[:, 1]}))
    return pd.concat(parts, ignore_index=True)


def sweep(label, feat, prices, raw_close, elig, pr_start, pr_index, rows, logs: dict | None = None):
    """logs, when a dict is given, collects {(seed, offset): (pr_multiple,
    holdings rows)} for every run so the median run can be written after
    the sweep; None (the survivor sweep) keeps nothing."""
    for seed in SEEDS:
        probs = oos_probs(feat, seed)
        mults = []
        for off in range(5):
            log: list[dict] | None = [] if logs is not None else None   # fresh per run
            c, _ = simulate(prices, probs, keep_rank=8, rebalance_every=5, rebalance_offset=off,
                            raw_close=raw_close, eligible=elig, holdings_log=log)
            w = c.loc[c.index >= pr_start, "equity"]
            pr = float(w.iloc[-1] / w.iloc[0])
            mults.append(pr)
            if logs is not None:
                logs[("default" if seed is None else seed, off)] = (pr, log)
            rows.append({"universe": label, "seed": "default" if seed is None else seed, "offset": off,
                         "pr_multiple": pr, "pr_index": pr_index})
        print(f"  {label:9s} seed {str(seed):7s}: phases {' / '.join(f'{m:.2f}' for m in mults)}  "
              f"median {np.median(mults):.2f}x", flush=True)


def median_run(logs: dict) -> tuple:
    """(seed, offset) of the run whose multiple is the lower-middle value of
    all runs in `logs` (= the median for an odd count; for an even count the
    reported median averages this run with the next one up). Ties broken by
    key order so the choice is reproducible."""
    order = sorted(logs, key=lambda k: (logs[k][0], str(k)))
    return order[(len(order) - 1) // 2]


def write_median_holdings(logs: dict, label: str = "PIT", path=None) -> tuple[pd.DataFrame, tuple]:
    """reports/seed_sweep_holdings.csv for the median run only (see module
    docstring); returns (frame, (seed, offset)). Atomic write."""
    key = median_run(logs)
    pr, log = logs[key]
    h = pd.DataFrame(log, columns=["date", "symbol", "weight"])
    h.insert(0, "universe", label); h.insert(1, "seed", key[0]); h.insert(2, "offset", key[1])
    h["pr_multiple"] = pr
    h = h[HOLDINGS_COLS]
    if len(h):
        h["date"] = pd.to_datetime(h["date"])
    path = path or HOLDINGS_OUT
    tmp = str(path) + ".tmp"
    h.to_csv(tmp, index=False)
    import os  # noqa: PLC0415
    os.replace(tmp, path)
    return h, key


def main() -> int:
    pr_start = data_loader.load_index("KSE100PR")["date"].min()
    rows = []

    print("Survivor universe (56 names, upper bound)...", flush=True)
    feat = pd.read_parquet(config.DATA_DIR / "features.parquet")
    feat = feat[~feat["ex_date"]].copy()
    prices = load_all_clean()
    raw_close = data_loader.load_all().pivot(index="date", columns="symbol", values="close")
    dates = pd.DatetimeIndex(sorted(prices["date"].unique()))
    pr_index = index_multiple(dates[dates >= pr_start], "KSE100PR")
    sweep("survivor", feat, prices, raw_close, None, pr_start, pr_index, rows)

    print("\nPoint-in-time universe (the record)...", flush=True)
    syms, members = pit_backtest.pit_symbols()
    panel = pit_backtest.clean_panel(syms)
    pfeat = pit_backtest.build_features(panel)
    praw = data_loader.load_all(syms).pivot(index="date", columns="symbol", values="close")
    elig = pit_backtest.eligibility(members, pd.DatetimeIndex(sorted(panel["date"].unique())),
                                    sorted(panel["symbol"].unique()))
    pit_logs: dict = {}
    sweep("PIT", pfeat, panel, praw, elig, pr_start, pr_index, rows, logs=pit_logs)
    h, key = write_median_holdings(pit_logs)
    print(f"  median PIT run (seed {key[0]}, phase {key[1]}, {pit_logs[key][0]:.2f}x): "
          f"{len(h):,} position-sessions -> {HOLDINGS_OUT}")

    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    print(f"\nKSE100PR over the common window: {pr_index:.2f}x")
    for u, g in df.groupby("universe"):
        seed_med = g.groupby("seed")["pr_multiple"].median()
        print(f"{u}: median over {len(g)} seed x phase runs {g['pr_multiple'].median():.2f}x | "
              f"seed medians {seed_med.min():.2f}-{seed_med.max():.2f}x | "
              f"runs beating index {int((g['pr_multiple'] > pr_index).sum())}/{len(g)}")
    print(f"Saved {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
