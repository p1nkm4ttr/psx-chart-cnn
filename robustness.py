"""
Phase-robustness test for every variant with a rebalance cadence.

Run:
    python robustness.py

Why this exists: a strategy that rebalances every N days has N equally
arbitrary choices of WHICH day to trade on. Nothing in the idea prefers
one over another -- but the backtest reports whichever one you happened
to code first (offset 0). On the 21-day variant that single choice was
worth 11.23x against a median of 3.75x, i.e. the headline result was a
lucky draw and nothing else.

So every cadenced variant gets run at every phase, and is judged on the
MEDIAN, with the spread reported. Daily variants have only one phase and
are excluded (nothing to vary).

Verdict policy (revised 2026-09-19/20): this sweep trades the SURVIVOR
universe (names selected in 2026 for being large and liquid), so its
multiples are UPPER BOUNDS and it prints no ROBUST/MIXED/FRAGILE verdict
-- only the median, the spread class (tight < 2x, mixed, FRAGILE >= 3x)
and whether the median sits above the like-for-like index. Verdicts are
carried by the point-in-time run (pit_backtest.py / reports/pit_phases.csv),
the backtest of record. Medians are computed on unrounded multiples.

Writes reports/robustness_phases.csv.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

import config
import data_loader
from backtest import index_multiple, oos_probabilities, perf, simulate
from clean import load_all_clean
from train import TEST_YEARS

# "MOM" targets are the no-ML baseline: cross-sectional percentile of
# trailing 21d return stands in for a probability. If the model variants
# can't beat this free rule at the median phase, the ML layer is
# decoration on plain momentum.
VARIANTS = [
    ("5d rebalance", "y_dir_5d", dict(rebalance_every=5), 5),
    ("5d + hysteresis (incumbent)", "y_dir_5d", dict(rebalance_every=5, keep_rank=8), 5),
    ("21d monthly", "y_dir_21d", dict(rebalance_every=21), 21),
    ("21d + hysteresis", "y_dir_21d", dict(rebalance_every=21, keep_rank=8), 21),
    ("5d MOMENTUM no-ML + hyst", "MOM", dict(rebalance_every=5, keep_rank=8), 5),
    ("21d MOMENTUM no-ML + hyst", "MOM", dict(rebalance_every=21, keep_rank=8), 21),
]


def momentum_probs(feat: pd.DataFrame) -> pd.DataFrame:
    """Pseudo-probabilities from trailing 21d return rank. No model, no
    training -- the baseline any ML strategy must beat to justify itself."""
    d = feat[["date", "symbol", "ret_21d"]].dropna().copy()
    # Same evaluation window as the ML variants (test years only). Before
    # 2026-09-19 momentum was simulated from 2017 and judged against the
    # 2020-onward index multiple -- an invalid comparison.
    d = d[d["date"].dt.year >= TEST_YEARS[0]]
    d["prob_up"] = d.groupby("date")["ret_21d"].rank(pct=True)
    return d[["date", "symbol", "prob_up"]]


def deflated_sharpe(trials: pd.DataFrame, best_ret: pd.Series) -> dict:
    """Bailey & Lopez de Prado's DSR: given how many trials we ran, how far
    does the best Sharpe sit above the maximum a ZERO-SKILL family of that
    size would produce? Diagnostic only (see dsr_report for the caveats).

    trials: one row per (variant, offset) with an annualised 'sharpe' col.
    best_ret: daily returns of the best-Sharpe trial.
    """
    gamma = 0.5772156649
    sr_d = trials["sharpe"].to_numpy() / np.sqrt(250)  # daily units
    # The trial FAMILY is everything this project ever backtested on these
    # test years, not just the phases in this sweep: the sizing control and
    # two sizing variants, the flows-augmented 5-phase sweep, look #14, the
    # 1d naive/hysteresis rows and the three zero-cost runs. Phases within a
    # variant are correlated, so this count is generous to the strategy in
    # one direction (more trials -> higher null max) and the correlation is
    # ignored in the other; treat DSR as a diagnostic, not a probability.
    # Review 2026-10-12: this count is a LOWER BOUND on the family -- it
    # omits the point-in-time backtest, the seed sweep (30 runs), the
    # momentum baseline's runs outside this sweep and the later branches of
    # looks #12-#15 (only the first flows sweep and look #14 are counted). The
    # number is deliberately left as it was (method unchanged); the
    # printout says so instead of pretending the family is complete.
    EXTRA_TRIALS = 3 + 5 + 1 + 2 + 3
    n = len(sr_d) + EXTRA_TRIALS
    sd_sr = sr_d.std(ddof=1)
    # Expected maximum Sharpe under the null of no skill, given n trials:
    sr0 = sd_sr * ((1 - gamma) * norm.ppf(1 - 1 / n)
                   + gamma * norm.ppf(1 - 1 / (n * np.e)))
    best_sr = sr_d.max()
    r = best_ret.dropna().to_numpy()
    t = len(r)
    g3 = skew(r)
    g4 = kurtosis(r, fisher=False)
    denom = np.sqrt(1 - g3 * best_sr + (g4 - 1) / 4 * best_sr ** 2)
    dsr = norm.cdf((best_sr - sr0) * np.sqrt(t - 1) / denom)
    return {"n_trials": n, "best_sharpe_ann": round(best_sr * np.sqrt(250), 2),
            "null_max_sharpe_ann": round(sr0 * np.sqrt(250), 2),
            "dsr": round(float(dsr), 3)}


def dsr_report(ds: dict, best_name: str) -> list[str]:
    """Lines describing the deflated Sharpe. Kept separate from main() so
    the wording can be tested without running the sweep.

    Wording revised 2026-10-12 after review: the earlier printout called
    DSR "the probability the best Sharpe reflects skill rather than
    selection", which the notebook had already disowned (diagnostic only).
    DSR tests the best Sharpe against a ZERO-skill null; every trial here is
    long-only in a market whose own Sharpe was above 1, so clearing the bar
    mostly says the bull market was real. It does NOT test alpha over the
    index, and the trial count is a lower bound.
    """
    lines = [
        f"  best trial: {best_name}  (Sharpe {ds['best_sharpe_ann']})",
        f"  trials counted: {ds['n_trials']} (phases in this sweep + fixed extras)"
        f"   expected max Sharpe under a zero-skill null of that size: "
        f"{ds['null_max_sharpe_ann']}",
        f"  DSR = {ds['dsr']:.3f}  -- DIAGNOSTIC against a zero-skill null, not a "
        f"probability of skill",
        "  It does NOT test alpha over the index: a long-only trial in a market with "
        "Sharpe > 1 clears a zero-skill null without beating buy-and-hold.",
        "  The trial count is a LOWER BOUND: it omits the point-in-time backtest, the "
        "seed sweep's 30 runs, the momentum baseline's runs outside this sweep, and "
        "the later branches of looks #12-#15 (flows rerun, #14b, #13, #15) -- only "
        "the first flows sweep and look #14 are in the fixed extras. A fuller count "
        "raises the null maximum and lowers DSR.",
    ]
    if ds["dsr"] < 0.95:
        lines += [
            "  >>> Below the prespecified 0.95 bar: the best number in this",
            "  >>> family is statistically indistinguishable from having run",
            "  >>> this many backtests and reported the winner.",
        ]
    else:
        lines += [
            "  >>> Clears the 0.95 bar against the zero-skill null (with the",
            "  >>> undercount above). Not evidence of an edge over the index;",
            "  >>> the median-phase verdict carries that question.",
        ]
    return lines


def verdict(mult: pd.Series, index_mult: float) -> str:
    """Survivor-universe label, deliberately NOT a verdict (see module doc)."""
    spread = mult.max() / mult.min() if mult.min() > 0 else np.inf
    cls = "FRAGILE" if spread >= 3 else ("tight" if spread < 2 else "mixed")
    side = "above" if mult.median() > index_mult else "below"
    return f"UPPER BOUND (survivor universe): median {side} index, spread {cls}"


def main() -> int:
    feat = pd.read_parquet(config.DATA_DIR / "features.parquet")
    feat = feat[~feat["ex_date"]].copy()
    prices = load_all_clean()
    raw_close = data_loader.load_all().pivot(index="date", columns="symbol", values="close")

    probs_cache = {}
    rows, summary = [], []
    best = {"sharpe": -np.inf, "ret": None, "name": None}
    index_mult = None  # KSE100 (TOTAL RETURN) over the full window -- mis-specified vs a price-only strategy, kept for continuity
    # Like-for-like benchmark: KSE100PR (price only) exists from 2020-04-01.
    # Every curve is also windowed to that common period and judged there.
    pr_start = data_loader.load_index("KSE100PR")["date"].min()
    pr_index = None      # KSE100PR over the PR window
    tr_index_prw = None  # KSE100 (TR) over the same PR window, for the TR bound

    for name, target, kwargs, n_phases in VARIANTS:
        if target not in probs_cache:
            if target == "MOM":
                print("Building momentum pseudo-probabilities (no ML)...")
                probs_cache[target] = momentum_probs(feat)
            else:
                print(f"Generating out-of-sample probabilities for {target}...")
                probs_cache[target] = oos_probabilities(feat, target=target)
        probs = probs_cache[target]

        print(f"\n{'=' * 70}\n{name} -- {n_phases} phases\n{'=' * 70}")
        mults, pr_mults = [], []
        for off in range(n_phases):
            curve, _ = simulate(prices, probs, rebalance_offset=off, raw_close=raw_close, **kwargs)
            if index_mult is None:
                index_mult = index_multiple(curve.index)
                print(f"KSE-100 buy & hold over this window "
                      f"({curve.index[0].date()} to {curve.index[-1].date()}): {index_mult:.2f}x")
            # Price vs price, common window from the first KSE100PR date.
            w = curve.loc[curve.index >= pr_start, "equity"]
            pr_mult = float(w.iloc[-1] / w.iloc[0])
            if pr_index is None:
                pr_index = index_multiple(w.index, "KSE100PR")
                tr_index_prw = index_multiple(w.index, "KSE100")
                print(f"Like-for-like window {w.index[0].date()} to {w.index[-1].date()}: "
                      f"KSE100PR (price) {pr_index:.2f}x | KSE100 (total return) {tr_index_prw:.2f}x")
            # TR bound: ASSUMES the strategy earned the index's own dividend
            # yield (strategy dividends are not measurable before 2025).
            tr_bound = pr_mult * (tr_index_prw / pr_index)
            p = perf(curve["equity"], name)
            if p["sharpe_rf0"] > best["sharpe"]:
                best = {"sharpe": p["sharpe_rf0"],
                        "ret": curve["equity"].pct_change(),
                        "name": f"{name} @ offset {off}"}
            full_mult = float(curve["equity"].iloc[-1] / curve["equity"].iloc[0])  # unrounded
            mults.append(full_mult)
            pr_mults.append(pr_mult)
            rows.append({"variant": name, "offset": off,
                         "multiple": full_mult, "cagr": p["cagr"],
                         "sharpe": p["sharpe_rf0"], "max_dd": p["max_drawdown"],
                         "index_multiple": round(index_mult, 2),
                         "window_start": curve.index[0].date(), "window_end": curve.index[-1].date(),
                         "pr_window_start": w.index[0].date(),
                         "pr_multiple": pr_mult, "pr_index_multiple": pr_index,
                         "tr_bound_multiple": tr_bound, "tr_index_pr_window": tr_index_prw})
            print(f"  offset {off:2d}: {p['final_multiple']:6.2f}x  "
                  f"CAGR {p['cagr']:>6s}  Sharpe {p['sharpe_rf0']:5.2f}  "
                  f"DD {p['max_drawdown']:>7s}")

        m = pd.Series(mults)
        v = verdict(m, index_mult)
        beat = int((m > index_mult).sum())
        pm = pd.Series(pr_mults)
        v_pr = verdict(pm, pr_index)
        beat_pr = int((pm > pr_index).sum())
        tb = pm * (tr_index_prw / pr_index)
        v_tr = verdict(tb, tr_index_prw)
        print(f"  PRICE vs PRICE ({w.index[0].date()}..): median {pm.median():.2f}x vs KSE100PR {pr_index:.2f}x, "
              f"beat {beat_pr}/{n_phases}, spread {pm.max() / pm.min():.1f}x --> {v_pr}")
        print(f"  TR BOUND (assumes index yield): median {tb.median():.2f}x vs KSE100 {tr_index_prw:.2f}x --> {v_tr}")
        print(f"\n  min {m.min():.2f}x | median {m.median():.2f}x | max {m.max():.2f}x"
              f" | spread {m.max() / m.min():.1f}x")
        print(f"  phases beating KSE-100 ({index_mult:.2f}x): {beat}/{n_phases}"
              f"   -->  {v}")
        summary.append({"variant": name, "phases": n_phases,
                        "min": round(m.min(), 2), "median": round(m.median(), 2),
                        "max": round(m.max(), 2),
                        "spread": round(m.max() / m.min(), 1),
                        "beat_TR_index": f"{beat}/{n_phases}", "verdict_vs_TR": v,
                        "median_PR": round(pm.median(), 2), "beat_PR": f"{beat_pr}/{n_phases}",
                        "verdict_PR": v_pr, "TRbound_median": round(tb.median(), 2), "verdict_TRbound": v_tr})

    df = pd.DataFrame(rows)
    df.to_csv(config.REPORT_DIR / "robustness_phases.csv", index=False)

    print(f"\n{'=' * 70}\nSUMMARY -- judged on the MEDIAN phase, not the lucky one\n{'=' * 70}")
    print(pd.DataFrame(summary).to_string(index=False))
    print(f"\nKSE100 total-return, full window: {index_mult:.2f}x  (mis-specified vs price-only strategies; continuity only)")
    print(f"KSE100PR price-only, from {pr_start.date()}: {pr_index:.2f}x  <-- the like-for-like benchmark for price-only curves")
    print(f"KSE100 total-return over the same PR window: {tr_index_prw:.2f}x  (TR bound assumes the strategy earned the index's yield)")

    # ---- deflated Sharpe: diagnostic vs a zero-skill null (see dsr_report) --
    ds = deflated_sharpe(df, best["ret"])
    print(f"\n{'=' * 70}\nDEFLATED SHARPE (Bailey & Lopez de Prado)\n{'=' * 70}")
    for line in dsr_report(ds, best["name"]):
        print(line)

    print(f"\nSaved: {config.REPORT_DIR / 'robustness_phases.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
