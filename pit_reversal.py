"""
E6: short-term reversal in the point-in-time backtest (NOTEBOOK.md, 2026-12-03).

    python pit_reversal.py

Steps, each timed: (1) the PIT panel, features, eligibility mask and flagged
moves through pit_backtest's and pit_coverage's own functions; (2) check A,
momentum sent through this script's panel and simulate call must reproduce
reports/pit_phases.csv; (3) check B, the PIT ret_5d must equal the E2c input
in data/features.parquet on every shared stock-day; (4) the reversal signal,
1 minus the within-day percentile rank of ret_5d (fin_benchmarks.reversal_score),
through backtest.simulate with the record's settings (top 3, gate 0.50,
keep_rank 8, rebalance every 5 sessions at offsets 0-4), with costs as
inherited (primary) and with cost=0 (diagnostic); (5) the per-day AUC of the
signal on the PIT panel; (6) the two data-quality audits; (7) tables and figure.

Nothing is fitted or tuned. The inherited numbers are read from
reports/pit_phases.csv, seed_sweep.csv and cnn_pit_phases.csv, whose hashes
are pinned below; a differing file stops the run. Either check failing stops
the run before any reversal simulation.
"""

from __future__ import annotations

import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import backtest
import config
import data_loader
import evaluate
import fin_benchmarks as F
import pit_backtest as PB
import pit_coverage as PC
from backtest import index_multiple, perf, simulate

PHASES_OUT = config.REPORT_DIR / "rev_pit_phases.csv"
SUMMARY_OUT = config.REPORT_DIR / "rev_pit_summary.csv"
AUDIT_OUT = config.REPORT_DIR / "rev_pit_audit.csv"
HOLDINGS_OUT = config.REPORT_DIR / "rev_pit_holdings.csv"
FIG_OUT = config.PROJECT_DIR / "docs" / "figures" / "e6_equity_pit_reversal.png"
VARIANT = "PIT reversal 5d+hyst"
MOMENTUM = "PIT momentum 5d+hyst"
OFFSETS = range(5)
SIM = dict(keep_rank=8, rebalance_every=5)   # the record's settings; top_n, prob_min, costs are simulate's defaults
FORMATION = 5                                # sessions in ret_5d, ending on the signal day
TOL = 1e-9
# Inherited records as they stood on 2026-12-03 (SHA-256, NOTEBOOK.md E6 block).
RECORDS = {
    "pit_phases.csv": "4af5fe1fe85420b4ae218297e7449496b7114b4b35481dfef625ec3d451bda72",
    "seed_sweep.csv": "f14ab2f7886e7ae368fee409f1e27c60d7520cae70c6d25a6fef306c4c39fa7b",
    "cnn_pit_phases.csv": "ee32eb62ec5c5ca30739898cb4129192f1ef48626c040b69b68e2b4ac8b9ad3a",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def check_records() -> None:
    for name, want in RECORDS.items():
        got = sha256_file(config.REPORT_DIR / name)
        if got != want:
            raise ValueError(f"{name}: SHA-256 {got[:16]} differs from the pinned {want[:16]}; the inherited record changed; stopping")


class Timer:
    def __init__(self):
        self.t0 = time.perf_counter(); self.marks = []

    def mark(self, label: str) -> None:
        t = time.perf_counter(); self.marks.append((label, t - self.t0)); self.t0 = t
        print(f"[{label}: {self.marks[-1][1]:.1f}s]", flush=True)


# ---------------------------------------------------------------- 1. panel, features, flagged moves
def inputs():
    syms, members = PB.pit_symbols()
    raw = data_loader.load_all(syms)
    # pit_backtest.clean_panel wraps this call and drops the third value; it is kept here for the audits.
    panel, refused, actions = PC.clean_with_reasons(raw)
    for s, reason in refused.items():
        PB.EXCLUDED[s] = ("cleaner", reason)
    feat = PB.build_features(panel)
    raw_close = raw.pivot(index="date", columns="symbol", values="close")
    dates = pd.DatetimeIndex(sorted(panel["date"].unique()))
    elig = PB.eligibility(members, dates, sorted(panel["symbol"].unique()))
    print(f"PIT panel: {panel['symbol'].nunique()} symbols, {len(panel):,} rows; features {feat['symbol'].nunique()} symbols, "
          f"{len(feat):,} rows, {feat['date'].min().date()}..{feat['date'].max().date()}; excluded {len(PB.EXCLUDED)}; "
          f"flagged moves {int((actions['kind'] == 'unknown').sum())}")
    return panel, feat, raw_close, elig, members, actions


# ---------------------------------------------------------------- the signal
def reversal_probs(feat: pd.DataFrame) -> pd.DataFrame:
    """prob_up = 1 - within-day percentile rank of ret_5d, dates from 2020: the mirror of
    pit_backtest.momentum_probs with E2c's own scoring function."""
    d = feat[["date", "symbol", "ret_5d"]].dropna().copy()
    d = d[d["date"].dt.year >= 2020]
    d["prob_up"] = F.reversal_score(d)
    return d[["date", "symbol", "prob_up"]]


# ---------------------------------------------------------------- simulations
def turnover_per_year(total_traded: float, equity: pd.Series) -> float:
    """Traded value (both sides) over mean equity, per 250 sessions."""
    years = (len(equity) - 1) / 250
    return float(total_traded / (equity.mean() * years))


def run_set(name: str, panel, probs, raw_close, elig, pr_start, cost: float | None = None):
    """Five phases of one signal. Returns (rows, {offset: PR-window curve}, {offset: holdings log})."""
    rows, curves, logs = [], {}, {}
    kw = dict(SIM)
    if cost is not None:
        kw["cost"] = cost
    for off in OFFSETS:
        log: list[dict] = []
        c, st = simulate(panel, probs, rebalance_offset=off, raw_close=raw_close, eligible=elig, holdings_log=log, **kw)
        w = c.loc[c.index >= pr_start, "equity"]
        p = perf(c["equity"], name)
        rows.append({"set": name, "offset": off,
                     "multiple_full": float(c["equity"].iloc[-1] / c["equity"].iloc[0]),
                     "pr_multiple": float(w.iloc[-1] / w.iloc[0]), "sharpe": p["sharpe_rf0"], "max_dd": p["max_drawdown"],
                     "total_traded": float(st["total_traded"]), "total_costs": float(st["total_costs"]),
                     "costs_over_start": float(st["total_costs"] / backtest.START_CAPITAL),
                     "turnover_per_year": turnover_per_year(st["total_traded"], c["equity"]),
                     "max_participation": float(st["max_participation"]),
                     "pr_index": index_multiple(w.index, "KSE100PR"), "tr_index": index_multiple(w.index, "KSE100"),
                     "window_start": w.index[0].date(), "window_end": w.index[-1].date()})
        curves[off] = w / w.iloc[0]
        logs[off] = log
        print(f"  {name} @ {off}: PR-window {rows[-1]['pr_multiple']:.2f}x  Sharpe {p['sharpe_rf0']:.2f}  DD {p['max_drawdown']}  "
              f"turnover {rows[-1]['turnover_per_year']:.1f}x/yr  costs {rows[-1]['costs_over_start']:.2f} of start", flush=True)
    return rows, curves, logs


# ---------------------------------------------------------------- 2-3. the binding checks
def check_momentum(rows: list[dict], record: pd.DataFrame) -> float:
    """Check A: this script's momentum runs must equal the record's, to a relative TOL."""
    rec = record[record["variant"] == MOMENTUM].set_index("offset")
    if len(rec) != len(rows):
        raise ValueError(f"check A: {len(rec)} momentum rows in the record, {len(rows)} here; stopping")
    # np.max, not max(): a NaN multiple must fail the check, not be skipped
    worst = float(np.max([abs(r[col] / float(rec.at[r["offset"], col]) - 1) for r in rows for col in ("pr_multiple", "multiple_full")]))
    if not worst <= TOL:
        raise ValueError(f"check A: momentum differs from reports/pit_phases.csv by a relative {worst:.2e} > {TOL:.0e}; stopping")
    print(f"check A: momentum reproduces reports/pit_phases.csv at all {len(rows)} phases, max relative difference {worst:.1e}")
    return worst


def check_ret5d(feat: pd.DataFrame, e2c: pd.DataFrame) -> tuple[int, float]:
    """Check B: on shared (date, symbol), the PIT ret_5d equals the E2c input."""
    m = feat[["date", "symbol", "ret_5d"]].merge(e2c[["date", "symbol", "ret_5d"]], on=["date", "symbol"], suffixes=("_pit", "_e2c"))
    m = m.dropna(subset=["ret_5d_pit", "ret_5d_e2c"])
    if m.empty:
        raise ValueError("check B: no (date, symbol) shared between the PIT features and data/features.parquet; stopping")
    worst = float((m["ret_5d_pit"] - m["ret_5d_e2c"]).abs().max())
    if not worst <= TOL:
        raise ValueError(f"check B: PIT ret_5d differs from the E2c input by {worst:.2e} > {TOL:.0e} on {len(m):,} shared stock-days; stopping")
    print(f"check B: ret_5d identical on {len(m):,} shared stock-days, max |difference| {worst:.1e}")
    return len(m), worst


# ---------------------------------------------------------------- 5. the ranking on the PIT panel
def pit_auc(feat: pd.DataFrame, probs: pd.DataFrame, elig: pd.DataFrame) -> dict:
    """Per-day AUC of the signal over eligible names with a 5-day label, 2020 on (a description)."""
    df = feat.loc[feat["y_dir_5d"].notna(), ["date", "symbol", "y_dir_5d"]].merge(probs, on=["date", "symbol"])
    e = elig.stack().rename("eligible").reset_index()
    e.columns = ["date", "symbol", "eligible"]
    df = df.merge(e[e["eligible"]], on=["date", "symbol"])
    df["y"] = df["y_dir_5d"].astype(int)
    s = evaluate.daily_series(df, "prob_up")
    iv = evaluate.t_interval(s, 0.5, evaluate.LAG)
    iv.update({"n_rows": len(df), "n_symbols": int(df["symbol"].nunique())})
    return iv


# ---------------------------------------------------------------- 6. audits
def entries(log: list[dict], sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """One row per position opened: the first session of every unbroken run of sessions a name is held.
    entry_date is the trade day (bought at its open); signal_date is the session before."""
    sessions = pd.DatetimeIndex(sorted(set(sessions)))
    h = pd.DataFrame(log, columns=["date", "symbol", "weight"])
    if h.empty:
        return pd.DataFrame(columns=["symbol", "entry_date", "signal_date"])
    h["pos"] = sessions.get_indexer(pd.DatetimeIndex(h["date"]))
    h = h.sort_values(["symbol", "pos"])
    first = h.groupby("symbol")["pos"].diff().ne(1)
    ent = h.loc[first, ["symbol", "date", "pos"]].rename(columns={"date": "entry_date"})
    ent["signal_date"] = [sessions[p - 1] if p > 0 else pd.NaT for p in ent["pos"]]
    return ent[["symbol", "entry_date", "signal_date"]].reset_index(drop=True)


def entries_after_flag(ent: pd.DataFrame, actions: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Entries whose name had an unverified move (kind 'unknown') with ex-date in the FORMATION
    sessions ending on the signal day: the buys a bad low print would trigger."""
    sessions = pd.DatetimeIndex(sorted(set(sessions)))
    unver = actions[actions["kind"] == "unknown"]
    rows = []
    for r in ent.itertuples():
        if pd.isna(r.signal_date):
            continue
        p = sessions.get_loc(r.signal_date)
        lo = sessions[max(p - FORMATION + 1, 0)]
        ev = unver[(unver["symbol"] == r.symbol) & (unver["ex_date"] >= lo) & (unver["ex_date"] <= r.signal_date)]
        for e in ev.itertuples():
            rows.append({"symbol": r.symbol, "entry_date": pd.Timestamp(r.entry_date).date(), "signal_date": r.signal_date.date(),
                         "ex_date": e.ex_date.date(), "raw_return": float(e.raw_return),
                         "verified_universe": r.symbol in config.UNIVERSE})
    return pd.DataFrame(rows, columns=["symbol", "entry_date", "signal_date", "ex_date", "raw_return", "verified_universe"])


def audit(logs: dict, members: pd.DataFrame, actions: pd.DataFrame, sessions: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(one row per primary run, the holdings log as written)."""
    h = pd.concat([pd.DataFrame(logs[off], columns=["date", "symbol", "weight"]).assign(variant=VARIANT, offset=off) for off in OFFSETS],
                  ignore_index=True)[["variant", "offset", "date", "symbol", "weight"]]
    h["date"] = pd.to_datetime(h["date"])
    held = PC.held_unverified(h, PC.member_time(members, actions), sessions)
    summ = PC.held_summary(held, h).set_index("offset")
    since = pd.Timestamp(PC.COMMON_START)
    out = []
    for off in OFFSETS:
        ent = entries(logs[off], sessions)
        ent = ent[ent["entry_date"] >= since]
        fl = entries_after_flag(ent, actions, sessions)
        hv = held[(held["offset"] == off) & (pd.to_datetime(held["ex_date"]) >= since)] if len(held) else held
        out.append({"variant": VARIANT, "offset": off, "n_entries": len(ent), "n_names_entered": int(ent["symbol"].nunique()),
                    "n_entries_after_flag": int(fl[["symbol", "entry_date"]].drop_duplicates().shape[0]),
                    "share_entries_after_flag": float(fl[["symbol", "entry_date"]].drop_duplicates().shape[0] / len(ent)) if len(ent) else np.nan,
                    "entries_after_flag": "; ".join(f"{r.symbol} in {r.entry_date} after {r.ex_date} {r.raw_return:+.1%}" for r in fl.itertuples()),
                    "n_held_events": int(summ.at[off, "n_events"]), "held_sum_hit": float(summ.at[off, "sum_hit"]),
                    "held_sum_abs_hit": float(summ.at[off, "sum_abs_hit"]),
                    "held_events": "; ".join(f"{r.symbol} {r.ex_date} {r.raw_return:+.1%} w {r.weight:.2f}" for r in hv.itertuples())})
    return pd.DataFrame(out), h


# ---------------------------------------------------------------- 7. tables and figure
def dd_float(s) -> float:
    return float(str(s).rstrip("%")) / 100.0


def label(median: float, spread: float, idx: float) -> str:
    """The inherited rule (pit_backtest.main)."""
    return "FRAGILE" if spread >= 3 else ("ROBUST" if median > idx and spread < 2 else "MIXED")


def agg(approach: str, runs: str, m: pd.Series, idx: float, sharpe=None, dd=None, turnover=None) -> dict:
    spread = float(m.max() / m.min())
    return {"approach": approach, "runs": runs, "n_runs": len(m), "median_multiple": float(m.median()),
            "beat_index": int((m > idx).sum()), "min_multiple": float(m.min()), "max_multiple": float(m.max()),
            "spread": spread, "label": label(float(m.median()), spread, idx),
            "sharpe_median": float(sharpe.median()) if sharpe is not None else np.nan,
            "max_dd_median": float(dd.map(dd_float).median()) if dd is not None else np.nan,
            "turnover_per_year_median": float(turnover.median()) if turnover is not None else np.nan, "pr_index": idx}


def summarise(ph: pd.DataFrame, pr_index: float) -> pd.DataFrame:
    out = []
    for name, runs in [("reversal", "5 phases, costs as inherited (primary)"), ("reversal zero cost", "5 phases, cost=0 (diagnostic)"),
                       ("momentum check", "5 phases, this script (check A)")]:
        g = ph[ph["set"] == name]
        out.append(agg(name, runs, g["pr_multiple"], pr_index, g["sharpe"], g["max_dd"], g["turnover_per_year"]))
    cp = pd.read_csv(config.REPORT_DIR / "cnn_pit_phases.csv")
    g = cp[(cp["form"] == "rank") & (cp["seed"].astype(str) != "ens")]
    out.append(agg("CNN rank (E4)", "seeds 0-4 x 5 phases", g["pr_multiple"], pr_index, g["sharpe"], g["max_dd"]))
    pp = pd.read_csv(config.REPORT_DIR / "pit_phases.csv")
    for name, g in pp.groupby("variant"):
        out.append(agg(name, "default seed x 5 phases", g["pr_multiple"], pr_index, g["sharpe"], g["max_dd"]))
    ss = pd.read_csv(config.REPORT_DIR / "seed_sweep.csv"); g = ss[ss["universe"] == "PIT"]
    out.append(agg("PIT incumbent 5d+hyst", "6 seeds x 5 phases", g["pr_multiple"], pr_index))
    return pd.DataFrame(out)


def figure(curves: dict, curves0: dict, pr_index: float) -> None:
    import matplotlib  # noqa: PLC0415
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415
    FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for i, (off, w) in enumerate(curves0.items()):
        ax.plot(w.index, w.to_numpy(), lw=0.8, alpha=0.6, color="tab:orange", ls="--", label="reversal, zero cost (5 phases)" if i == 0 else None)
    for i, (off, w) in enumerate(curves.items()):
        ax.plot(w.index, w.to_numpy(), lw=1.1, alpha=0.9, color="tab:purple", label="reversal, with costs (5 phases)" if i == 0 else None)
    any_w = next(iter(curves.values()))
    k = data_loader.load_index("KSE100PR").set_index("date")["close"].reindex(any_w.index).ffill(); k = k / k.iloc[0]
    ax.plot(k.index, k.to_numpy(), lw=1.5, color="black", label=f"KSE100PR: {pr_index:.2f}x")
    ax.set_yscale("log"); ax.set_ylabel("equity multiple (log)"); ax.legend(frameon=False, fontsize=8)
    ax.set_title("E6: short-term reversal, top 3 weekly losers, point-in-time universe", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG_OUT, dpi=160); plt.close(fig)


def write_csv(df: pd.DataFrame, path: Path) -> None:
    tmp = str(path) + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def main(argv=None) -> int:
    T = Timer()
    check_records()
    print("E6: short-term reversal in the point-in-time backtest", flush=True)
    panel, feat, raw_close, elig, members, actions = inputs(); T.mark("panel+features")
    sessions = pd.DatetimeIndex(sorted(panel["date"].unique()))
    pr_start = data_loader.load_index("KSE100PR")["date"].min()

    rows_mom, _, _ = run_set("momentum check", panel, PB.momentum_probs(feat), raw_close, elig, pr_start)
    check_momentum(rows_mom, pd.read_csv(config.REPORT_DIR / "pit_phases.csv")); T.mark("check A (5 simulations)")
    n_shared, _ = check_ret5d(feat, pd.read_parquet(config.DATA_DIR / "features.parquet", columns=["date", "symbol", "ret_5d"]))
    T.mark("check B")

    probs = reversal_probs(feat)
    print(f"reversal signal: {len(probs):,} stock-days, {probs['date'].min().date()}..{probs['date'].max().date()}, "
          f"{probs['symbol'].nunique()} symbols")
    rows, curves, logs = run_set("reversal", panel, probs, raw_close, elig, pr_start); T.mark("primary (5 simulations)")
    rows0, curves0, _ = run_set("reversal zero cost", panel, probs, raw_close, elig, pr_start, cost=0.0); T.mark("zero cost (5 simulations)")
    auc = pit_auc(feat, probs, elig); T.mark("PIT-panel AUC")
    aud, holdings = audit(logs, members, actions, sessions); T.mark("audits")

    ph = pd.DataFrame(rows + rows0 + rows_mom)
    pr_index = float(ph["pr_index"].iloc[0])
    write_csv(ph, PHASES_OUT)
    summ = summarise(ph, pr_index); write_csv(summ, SUMMARY_OUT)
    write_csv(aud, AUDIT_OUT); write_csv(holdings, HOLDINGS_OUT)
    figure(curves, curves0, pr_index); T.mark("tables+figure")

    pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 120)
    print(f"\nKSE100PR over {ph['window_start'].iloc[0]}..{ph['window_end'].iloc[0]}: {pr_index:.2f}x (KSE100 TR {ph['tr_index'].iloc[0]:.2f}x)")
    print(summ[["approach", "runs", "n_runs", "median_multiple", "beat_index", "min_multiple", "max_multiple", "spread", "label",
                "sharpe_median", "max_dd_median", "turnover_per_year_median"]].round(3).to_string(index=False))
    print(f"\nPIT-panel per-day AUC of the signal (eligible names, 2020 on): {auc['mean']:.4f} [{auc['lo']:.4f}, {auc['hi']:.4f}], "
          f"p {auc['p']:.3g}, {auc['n']:,} days, {auc['n_rows']:,} stock-days, {auc['n_symbols']} symbols")
    print("\naudit, primary runs (events and entries from 2020-04-01):")
    print(aud[["offset", "n_entries", "n_names_entered", "n_entries_after_flag", "share_entries_after_flag", "n_held_events",
               "held_sum_hit", "held_sum_abs_hit"]].round(4).to_string(index=False))
    for r in aud.itertuples():
        if r.entries_after_flag:
            print(f"  phase {r.offset} entries after a flagged move: {r.entries_after_flag}")
        if r.held_events:
            print(f"  phase {r.offset} held through a flagged move: {r.held_events}")
    print(f"\nchecks: A momentum reproduced; B ret_5d identical on {n_shared:,} shared stock-days")
    print("timings: " + ", ".join(f"{l} {t:.0f}s" for l, t in T.marks) + f"; total {sum(t for _, t in T.marks):.0f}s")
    print(f"written: {PHASES_OUT.name}, {SUMMARY_OUT.name}, {AUDIT_OUT.name}, {HOLDINGS_OUT.name}, {FIG_OUT.relative_to(config.PROJECT_DIR)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
