"""
Total-return comparison over the window where the strategy's OWN dividends
are measurable (PSX payouts history starts 2025-01), prespecified in
NOTEBOOK.md "Benchmark correction", item 2.

    python tr_window.py

Builds a dividends panel (Rs per share on the ex-date) from
dividends.ex_dates(), credits it inside simulate(), and compares, over the
common window, the incumbent's five phases:
    price-only strategy      vs KSE100PR (price-only index)
    strategy with dividends  vs KSE100   (total-return index)

Assumptions, stated here and in the notebook:
  * Payout percentages are of FACE VALUE. Face value is Rs 10 unless listed
    in dividends.FACE_VALUE (KEL Rs 3.5; names that sub-divided use the new
    face value from the ex-date of the split). This table is an assumption
    where not verified against a company filing.
  * Ex-date = settlement_days(bc_start) sessions before the book-closure
    start on the observed calendar: two sessions (T+2) until NCCPL's T+1
    transition on 2026-02-09, one session after it (see dividends.py).
    The T+2 convention matched the observed price drops for HUBC, LOTCHEM
    and the bonus events in known_actions.csv, all pre-transition.
  * A payout whose book closure lies beyond the known calendar is
    'unresolved': listed in the output and in reports/dividends_unresolved.csv,
    never credited. (Before 2026-10-12 such rows were all credited on the
    second-last session -- review finding 1.)
  * Dividends are credited as cash on the ex-date and reinvested at the
    next rebalance, the same way the index reinvests.
  * The simulator holds shares in BACK-ADJUSTED units (clean prices), so
    the per-share cash is scaled by the same factor as the price on the
    ex-date -- see dividends_panel() for the derivation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import backtest
import config
import data_loader
import dividends
from backtest import index_multiple, oos_probabilities, simulate
from clean import load_all_clean
from dividends import FACE_VALUE, PAYOUTS, face_value  # noqa: F401 -- kept for callers of the old names

UNRESOLVED_PATH = config.REPORT_DIR / "dividends_unresolved.csv"


def dividends_panel(calendar: pd.DatetimeIndex, clean_close: pd.DataFrame | None = None,
                    raw_close: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(panel, table, unresolved): panel is date x symbol cash per ADJUSTED
    share for simulate(); table is every payout with status, ex-date, raw
    cash, the adjustment factor and the adjusted cash; unresolved is the
    subset that could not be dated.

    Adjustment basis. clean.py back-adjusts: every price BEFORE a bonus or
    split ex-date is divided by its factor F, so on a date d earlier than
    the action clean[d] = raw[d] / F (F is the product of all later
    actions). simulate() buys with rupees at clean prices, so the shares it
    records are adjusted units:
        adj_shares = rupees / clean[d] = rupees / (raw[d] / F) = F * raw_shares.
    A company pays `cash` raw rupees per RAW share, so the entitlement is
        raw_shares * cash = adj_shares * cash / F = adj_shares * cash * (clean[d] / raw[d]).
    Hence the panel carries cash * clean[d]/raw[d] on the ex-date d: with a
    1:1 bonus (F = 2) later in the history, 2N adjusted shares x cash/2
    pays exactly the N x cash the holder was owed, not 2x it (the review's
    isolated example paid Rs 200 on a Rs 100 entitlement). After the last
    action the ratio is 1 and nothing changes. The ratio is piecewise
    constant, so a missing price row on the ex-date is filled from the
    neighbouring sessions. Without the two close panels (tests) the factor
    is 1 everywhere."""
    table = dividends.ex_dates(calendar)
    unresolved = table[table["status"] != "resolved"].copy()
    res = table[table["status"] == "resolved"].copy()
    if clean_close is not None and raw_close is not None:
        ratio = clean_close / raw_close.reindex(index=clean_close.index, columns=clean_close.columns)
        ratio = ratio.reindex(calendar).ffill().bfill()
        res["adj_factor"] = [
            float(ratio.at[d, s]) if s in ratio.columns and pd.notna(ratio.at[d, s]) else np.nan
            for d, s in zip(res["ex_date"], res["symbol"])
        ]
    else:
        res["adj_factor"] = 1.0
    res["cash_adj"] = res["cash"] * res["adj_factor"]
    # A NaN factor means the symbol has no price panel at all (never held
    # by the simulator); it stays in the table, contributes nothing.
    panel = (res.dropna(subset=["cash_adj"])
             .pivot_table(index="ex_date", columns="symbol", values="cash_adj", aggfunc="sum")
             .reindex(calendar).fillna(0.0))
    table = pd.concat([res, unresolved], ignore_index=True)
    return panel, table, unresolved


def main() -> int:
    feat = pd.read_parquet(config.DATA_DIR / "features.parquet")
    feat = feat[~feat["ex_date"]].reset_index(drop=True)
    prices = load_all_clean()
    raw_close = data_loader.load_all().pivot(index="date", columns="symbol", values="close")
    clean_close = prices.pivot(index="date", columns="symbol", values="close")
    calendar = pd.DatetimeIndex(sorted(prices["date"].unique()))
    divs, table, unresolved = dividends_panel(calendar, clean_close, raw_close)
    resolved = table[table["status"] == "resolved"]
    first_ex = resolved["ex_date"].min()
    print(f"dividends: {len(resolved)} ex-dates resolved, {resolved['symbol'].nunique()} symbols, "
          f"first ex-date {first_ex.date()}; {len(unresolved)} unresolved (not credited)")
    if len(unresolved):
        print("unresolved (book closure outside the known calendar):")
        print(unresolved[["symbol", "pct", "cash", "book_closure", "announced"]].to_string(index=False))
    unresolved.to_csv(UNRESOLVED_PATH, index=False)
    table.sort_values(["status", "ex_date"]).to_csv(config.REPORT_DIR / "dividends_2025on.csv", index=False)

    print("OOS 5d probabilities (walk-forward)...")
    probs = oos_probabilities(feat, target="y_dir_5d")
    rows = []
    for off in range(5):
        c_pr, _ = simulate(prices, probs, keep_rank=8, rebalance_every=5, rebalance_offset=off, raw_close=raw_close)
        c_tr, st = simulate(prices, probs, keep_rank=8, rebalance_every=5, rebalance_offset=off, raw_close=raw_close,
                            dividends=divs)
        w = c_pr.index[c_pr.index >= first_ex]
        pr_mult = c_pr.loc[w[-1], "equity"] / c_pr.loc[w[0], "equity"]
        tr_mult = c_tr.loc[w[-1], "equity"] / c_tr.loc[w[0], "equity"]
        rows.append({"offset": off, "pr_multiple": pr_mult, "tr_multiple": tr_mult,
                     "dividends_rs": st["total_dividends"]})
    r = pd.DataFrame(rows)
    idx_pr = index_multiple(w, "KSE100PR")
    idx_tr = index_multiple(w, "KSE100")
    yrs = (w[-1] - w[0]).days / 365.25
    print(f"\nwindow {w[0].date()} -> {w[-1].date()} ({yrs:.2f} yrs), incumbent 5d+hysteresis, 5 phases")
    print(r.round(3).to_string(index=False))
    print(f"\nmedian price-only strategy {r['pr_multiple'].median():.3f}x vs KSE100PR {idx_pr:.3f}x")
    print(f"median strategy WITH dividends {r['tr_multiple'].median():.3f}x vs KSE100 (TR) {idx_tr:.3f}x")
    yld_s = (r["tr_multiple"].median() / r["pr_multiple"].median()) ** (1 / yrs) - 1
    yld_i = (idx_tr / idx_pr) ** (1 / yrs) - 1
    print(f"implied dividend yield: strategy {yld_s:.2%}/yr vs index {yld_i:.2%}/yr")
    r.to_csv(config.REPORT_DIR / "tr_window_2025on.csv", index=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
