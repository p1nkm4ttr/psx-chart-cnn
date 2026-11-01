"""
Point-in-time universe backtest (prespecified in NOTEBOOK.md, 2026-09-19):
the incumbent rule and the no-ML momentum baseline, trading only names that
were KSE-100 constituents on the signal date, against KSE100PR.

    python pit_backtest.py

Steps
  1. Clean every symbol in data/pit_membership.csv that has cached history
     (new names get the standard cleaner; unknown large gaps for names not
     in known_actions.csv are QUARANTINED (flagged, not adjusted) like
     everywhere else -- disclosed as a limitation below).
  2. Build features for the PIT panel (same 28 features, same targets).
  3. Walk-forward OOS 5d probabilities on the PIT panel (same folds, same
     params, label-end purge).
  4. Simulate incumbent (5d + hysteresis) and momentum (5d + hysteresis) at
     all 5 phases with an eligibility mask from the membership intervals and
     the standard liquidity gate; compare medians with KSE100PR over the
     common window from 2020-04-01.

Exclusion accounting (review 2026-10-12, finding 5): a constituent can
drop out of this run at three places -- no cached history, the cleaner
refusing it, or fewer than pit_coverage.MIN_FEATURE_ROWS clean rows --
and used to do so silently (one print at most). Each is now recorded in
EXCLUDED and written to reports/pit_exclusions.csv, and the per-window
coverage (including the liquidity gate, which excludes inside the
simulator) is measured by pit_coverage.py -> reports/pit_coverage.csv.
The cleaning step is shared with that audit (clean_with_reasons) so the
two cannot disagree about who was dropped.

Limitation stated up front: corporate actions for the ~85 added names are
NOT verified against announcement letters; moves > 15% in those names are
flagged-not-adjusted, which leaves any un-announced bonus in them as a
fake loss (biases AGAINST any strategy holding them). The 56 original
names keep their verified adjustments. pit_coverage.py counts those
flagged moves per window; the notebook's earlier "~50 events" was an
estimate, not that count.

Holdings log (review 2026-10-12, finding 5, second pass): every variant x
phase run passes a fresh list to backtest.simulate(holdings_log=...) and
the positions held after each session's close are written to
reports/pit_holdings.csv (variant, offset, date, symbol, weight). The
constituent-level counts above are an upper bound; pit_coverage.py joins
this log with the flagged moves to say which HELD names took one and how
much equity was exposed. Observation only: simulate() ignores the list
for everything else, so the record numbers do not move.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

import backtest
import config
import data_loader
import pit_coverage
from backtest import index_multiple, perf, simulate
from clean import load_all_clean
from features import FEATURES, build_symbol_features
from lightgbm import LGBMClassifier
from train import LGBM_PARAMS, label_end_col, walk_forward_splits

MEMBERSHIP = config.DATA_DIR / "pit_membership.csv"
OUT = config.REPORT_DIR / "pit_phases.csv"
EXCLUSIONS_OUT = config.REPORT_DIR / "pit_exclusions.csv"
HOLDINGS_OUT = config.REPORT_DIR / "pit_holdings.csv"
HOLDINGS_COLS = ["variant", "offset", "date", "symbol", "weight"]

# symbol -> (stage, reason) for every constituent this run could not trade,
# filled by pit_symbols / clean_panel / build_features in that order.
# seed_sweep.py calls the same helpers, so it gets the same accounting.
EXCLUDED: dict[str, tuple[str, str]] = {}


def pit_symbols() -> tuple[list[str], pd.DataFrame]:
    m = pd.read_csv(MEMBERSHIP, parse_dates=["start", "end"])
    m = m[m["end"] >= pit_coverage.MEMBERSHIP_SINCE]
    syms, missing = [], []
    for s in sorted(m["symbol"].unique()):
        (syms if data_loader.load_cached(s) is not None else missing).append(s)
    for s in missing:
        EXCLUDED[s] = ("history", "no cached history in data/raw")
    if missing:
        print(f"  {len(missing)} constituents without cached history, excluded: {missing}")
    return syms, m


def clean_panel(syms: list[str]) -> pd.DataFrame:
    raw = data_loader.load_all(syms)
    panel, refused, _ = pit_coverage.clean_with_reasons(raw)
    for s, reason in refused.items():
        EXCLUDED[s] = ("cleaner", reason)
        print(f"  {s}: {reason[:100]}; excluded")
    return panel


def write_exclusions(path=None) -> pd.DataFrame:
    """reports/pit_exclusions.csv: symbol, stage, reason -- the names the run
    could not trade, so a 'point-in-time' result states who was missing."""
    ex = pd.DataFrame([{"symbol": s, "stage": st, "reason": r} for s, (st, r) in EXCLUDED.items()],
                      columns=["symbol", "stage", "reason"]).sort_values("symbol").reset_index(drop=True)
    path = path or EXCLUSIONS_OUT
    tmp = str(path) + ".tmp"
    ex.to_csv(tmp, index=False)
    os.replace(tmp, path)
    return ex


def write_holdings(rows: list[dict], path=None) -> pd.DataFrame:
    """reports/pit_holdings.csv: variant, offset, date, symbol, weight -- one
    row per position held after each session's close, for every variant x
    phase of the record run (offset is the phase; weight = shares x close /
    equity, frozen names included at their last close). Written atomically
    like the other reports. pit_coverage.load_holdings reads exactly these
    columns, so the held-name audit cannot be run against a stale guess of
    what the simulator held."""
    h = pd.DataFrame(rows, columns=HOLDINGS_COLS)
    if len(h):
        h["date"] = pd.to_datetime(h["date"])
    path = path or HOLDINGS_OUT
    tmp = str(path) + ".tmp"
    h.to_csv(tmp, index=False)
    os.replace(tmp, path)
    return h


def build_features(panel: pd.DataFrame) -> pd.DataFrame:
    kse = data_loader.load_index("KSE100")
    # Same calendar as the live builder (features.exchange_calendar):
    # the PIT panel's own dates plus the research calendar, so an accepted
    # operational gap voids labels here exactly as it does live (2026-10-12).
    from features import exchange_calendar  # noqa: PLC0415
    calendar = exchange_calendar(panel, kse)
    frames = []
    for s, df in panel.groupby("symbol"):
        if len(df) < pit_coverage.MIN_FEATURE_ROWS:
            EXCLUDED[s] = ("features", f"{len(df)} clean rows < {pit_coverage.MIN_FEATURE_ROWS}")
            continue
        f = build_symbol_features(df.drop(columns="symbol"), kse, calendar)
        f["symbol"] = s
        frames.append(f)
    feat = pd.concat(frames, ignore_index=True)
    feat["xsec_rank_21d"] = feat.groupby("date")["ret_21d"].rank(pct=True)
    feat["sector"] = feat["symbol"].map(config.SECTORS)  # unmapped sectors -> NaN sector_rel (dropped)
    sector_mean = feat.groupby(["date", "sector"])["ret_21d"].transform("mean")
    feat["sector_rel_21d"] = feat["ret_21d"] - sector_mean
    # names outside config.SECTORS have no sector: use the market as their sector so the row survives
    feat.loc[feat["sector"].isna(), "sector_rel_21d"] = (feat["ret_21d"] - feat.groupby("date")["ret_21d"].transform("mean"))[feat["sector"].isna()]
    feat = feat.dropna(subset=FEATURES).reset_index(drop=True)
    return feat[~feat["ex_date"]].reset_index(drop=True)


def oos_probs(feat: pd.DataFrame, target: str = "y_dir_5d") -> pd.DataFrame:
    parts = []
    for year, tr, te in walk_forward_splits(feat["date"], feat[label_end_col(target)]):
        train_rows = feat.loc[tr].dropna(subset=[target])
        m = LGBMClassifier(**LGBM_PARAMS).fit(train_rows[FEATURES], train_rows[target].astype(int))
        test_rows = feat[te]
        parts.append(pd.DataFrame({"date": test_rows["date"].values, "symbol": test_rows["symbol"].values,
                                   "prob_up": m.predict_proba(test_rows[FEATURES])[:, 1]}))
        print(f"  {year}: trained on {len(train_rows):,} rows, scored {len(parts[-1]):,}")
    return pd.concat(parts, ignore_index=True)


def momentum_probs(feat: pd.DataFrame) -> pd.DataFrame:
    d = feat[["date", "symbol", "ret_21d"]].dropna().copy()
    d = d[d["date"].dt.year >= 2020]
    d["prob_up"] = d.groupby("date")["ret_21d"].rank(pct=True)
    return d[["date", "symbol", "prob_up"]]


def eligibility(members: pd.DataFrame, dates: pd.DatetimeIndex, syms: list[str]) -> pd.DataFrame:
    e = pd.DataFrame(False, index=dates, columns=syms)
    for r in members.itertuples():
        if r.symbol in e.columns:
            e.loc[(e.index >= r.start) & (e.index < r.end), r.symbol] = True
    return e


def main() -> int:
    syms, members = pit_symbols()
    print(f"PIT universe: {len(syms)} symbols with cached history")
    panel = clean_panel(syms)
    print(f"clean panel: {panel['symbol'].nunique()} symbols, {len(panel):,} rows")
    feat = build_features(panel)
    print(f"features: {feat['symbol'].nunique()} symbols, {len(feat):,} rows, {feat['date'].min().date()} .. {feat['date'].max().date()}")
    ex = write_exclusions()
    print(f"excluded constituents: {len(ex)} ({dict(ex['stage'].value_counts())}) -> {EXCLUSIONS_OUT}; "
          "per-window coverage incl. the liquidity gate: python pit_coverage.py")
    prices = panel
    raw_close = data_loader.load_all(syms).pivot(index="date", columns="symbol", values="close")
    elig = eligibility(members, pd.DatetimeIndex(sorted(prices["date"].unique())), sorted(prices["symbol"].unique()))
    print(f"eligible names per day: median {int(elig.sum(axis=1).loc['2020-01-01':].median())}")

    print("\nOOS 5d probabilities on the PIT panel...")
    probs_ml = oos_probs(feat)
    probs_mom = momentum_probs(feat)

    rows = []
    held_rows: list[dict] = []   # every run's holdings, tagged with variant and phase
    pr_start = data_loader.load_index("KSE100PR")["date"].min()
    idx_pr = idx_tr = None
    for name, probs in [("PIT incumbent 5d+hyst", probs_ml), ("PIT momentum 5d+hyst", probs_mom)]:
        for off in range(5):
            log: list[dict] = []   # fresh per run: a shared list would mix the phases
            c, st = simulate(prices, probs, keep_rank=8, rebalance_every=5, rebalance_offset=off,
                             raw_close=raw_close, eligible=elig, holdings_log=log)
            held_rows.extend({"variant": name, "offset": off, **r} for r in log)
            w = c.loc[c.index >= pr_start, "equity"]
            if idx_pr is None:
                idx_pr = index_multiple(w.index, "KSE100PR"); idx_tr = index_multiple(w.index, "KSE100")
            p = perf(c["equity"], name)
            rows.append({"variant": name, "offset": off,
                         "multiple_full": float(c["equity"].iloc[-1] / c["equity"].iloc[0]),  # unrounded: verdicts are computed on these
                         "pr_multiple": float(w.iloc[-1] / w.iloc[0]), "sharpe": p["sharpe_rf0"],
                         "max_dd": p["max_drawdown"], "pr_index": round(idx_pr, 3), "tr_index": round(idx_tr, 3),
                         "window_start": w.index[0].date(), "window_end": w.index[-1].date()})
            print(f"  {name} @ {off}: PR-window {rows[-1]['pr_multiple']:.2f}x  Sharpe {p['sharpe_rf0']:.2f}  DD {p['max_drawdown']}")
    r = pd.DataFrame(rows); r.to_csv(OUT, index=False)
    h = write_holdings(held_rows)
    print(f"holdings log: {len(h):,} position-sessions across {h['variant'].nunique()} variants x 5 phases "
          f"-> {HOLDINGS_OUT}; held-name audit of unverified moves: python pit_coverage.py")
    print(f"\nKSE100PR over {rows[0]['window_start']}..{rows[0]['window_end']}: {idx_pr:.2f}x  (KSE100 TR {idx_tr:.2f}x)")
    for name, g in r.groupby("variant"):
        m = g["pr_multiple"]; spread = m.max() / m.min()
        v = "FRAGILE" if spread >= 3 else ("ROBUST" if m.median() > idx_pr and spread < 2 else "MIXED")
        print(f"{name}: median {m.median():.2f}x, beat {int((m > idx_pr).sum())}/5, spread {spread:.1f}x -> {v}; "
              f"Sharpe median {g['sharpe'].median():.2f}")
    print(f"\nSaved {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
