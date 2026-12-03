"""
E7: an equal-weight rank average of the CNN, LightGBM and reversal on the
five-day direction target (NOTEBOOK.md, 2026-12-03).

    python combine.py

Each input score is turned into its within-day percentile rank and the
ranks are averaged with equal weights; nothing is fitted. Three
combinations are scored on the record's test stock-days:

  combo3    CNN (the record) + LightGBM + reversal
  combo2    LightGBM + reversal
  combo3p   second network + LightGBM + reversal (description only)

Before any combination is scored, the per-day AUCs of the inputs recomputed
here must equal the recorded tables (eval_direction_fin.csv,
eval_direction_paper.csv); a mismatch stops the script. The input files'
hashes are pinned below.

Outputs: reports/combo_oos_5d.csv (date, symbol, the three combined scores),
reports/eval_direction_combo.csv (per-day AUC with interval, overall and by
year), reports/eval_paired_combo.csv (paired differences), and
docs/figures/e7_combo.png.
"""

from __future__ import annotations

import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import config
import evaluate
import fin_benchmarks as F

SCORES_OUT = config.REPORT_DIR / "combo_oos_5d.csv"
DIRECTION_OUT = config.REPORT_DIR / "eval_direction_combo.csv"
PAIRED_OUT = config.REPORT_DIR / "eval_paired_combo.csv"
FIG_OUT = config.PROJECT_DIR / "docs" / "figures" / "e7_combo.png"
PAPER = config.REPORT_DIR / "cnn_oos_5d_paper.csv"
COMBOS = {"combo3": ["cnn", "lgbm", "reversal"], "combo2": ["lgbm", "reversal"], "combo3p": ["cnn_paper", "lgbm", "reversal"]}
INPUTS = ["cnn", "cnn_paper", "lgbm", "reversal"]
# (a, b, carries a claim): a minus b, paired by day
COMPARISONS = [("combo3", "lgbm", True), ("combo2", "lgbm", True), ("combo3", "combo2", True), ("combo3p", "combo2", False)]
ALPHA = 0.05 / 3          # three comparisons carry a claim
TOL = 1e-12
# Input files as they stood on 2026-12-03 (SHA-256, NOTEBOOK.md E7 block); lgbm_oos_5d.csv is pinned in evaluate.py.
PINS = {
    "cnn_oos_5d_purged.csv": "88ec1ffe6aa091aca3286d6cfe4a9e42430620dc94379392ea22363647a43789",
    "cnn_oos_5d_paper.csv": "54bf10b81c987722387586facc6b8128ead526f84bcab6559b1ecbc5142d3d9b",
    "fin_oos_5d_reversal.csv": "779ebf7d40650625ab46c8dc5d676a47d1a84dd47ac5ff1c59ec60d83e5dd7a6",
}
# recorded table -> {approach name there: column here}
RECORDED = {"eval_direction_fin.csv": {"cnn": "cnn", "lgbm": "lgbm", "reversal": "reversal"},
            "eval_direction_paper.csv": {"cnn": "cnn_paper"}}


def check_pins() -> None:
    for name, want in PINS.items():
        got = hashlib.sha256((config.REPORT_DIR / name).read_bytes()).hexdigest()
        if got != want:
            raise ValueError(f"{name}: SHA-256 {got[:16]} differs from the pinned {want[:16]}; the input changed; stopping")


def rank_average(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    """Equal-weight mean of the within-day percentile ranks of `cols`."""
    g = df.groupby("date")
    return sum(g[c].rank(pct=True) for c in cols) / len(cols)


def load() -> pd.DataFrame:
    """The record's test stock-days with y, the three inputs and the second network's score."""
    df = F.joined_scores()
    paper = evaluate.check_unique(pd.read_csv(PAPER, parse_dates=["date"]), PAPER.name)[["date", "symbol", "prob_cnn"]]
    out = df.merge(paper.rename(columns={"prob_cnn": "cnn_paper"}), on=["date", "symbol"], how="inner")
    if len(out) != len(df):
        raise ValueError(f"coverage: the second network's file covers {len(out):,} of {len(df):,} stock-days; stopping")
    return out.sort_values(["date", "symbol"]).reset_index(drop=True)


def direction_rows(df: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """Per-day AUC with its interval against 0.5, overall and by year, in the evaluator's row format."""
    years = sorted(df["date"].dt.year.unique())
    rows, series = [], {}
    for col in cols:
        s = series[col] = evaluate.daily_series(df, col)
        for scope, sub, frame in [("overall", s, df)] + [(str(y), s[s.index.year == y], df[df["date"].dt.year == y]) for y in years]:
            iv = evaluate.t_interval(sub, 0.5, evaluate.LAG)
            pooled = roc_auc_score(frame["y"], frame[col]) if frame["y"].nunique() == 2 else np.nan
            rows.append({"approach": col, "scope": scope, "n_days": iv["n"], "n_rows": len(frame), "per_day_auc": iv["mean"],
                         "lo": iv["lo"], "hi": iv["hi"], "p_vs_0.5": iv["p"],
                         "clears_0.5": bool(iv["lo"] > 0.5 or iv["hi"] < 0.5), "pooled_auc": pooled})
    return pd.DataFrame(rows), series


def check_inputs(res: pd.DataFrame, recorded: dict[str, pd.DataFrame]) -> float:
    """The inputs' per-day AUCs here must equal the recorded tables, every scope, to TOL."""
    diffs = []
    for table, names in RECORDED.items():
        rec = recorded[table]
        for theirs, mine in names.items():
            a = rec[rec["approach"] == theirs].set_index("scope")
            b = res[res["approach"] == mine].set_index("scope")
            if len(a) == 0 or set(a.index) != set(b.index):
                raise ValueError(f"input check: scopes of {mine} here do not match {theirs} in {table}; stopping")
            for col in ("per_day_auc", "n_days", "n_rows"):
                diffs.extend((b[col].reindex(a.index).astype(float) - a[col].astype(float)).abs().tolist())
    worst = float(np.max(diffs))          # np.max so a NaN fails
    if not worst <= TOL:
        raise ValueError(f"input check: recomputed per-day AUCs differ from the recorded tables by {worst:.2e} > {TOL:.0e}; stopping")
    print(f"input check: the four inputs reproduce the recorded tables at every scope, max |difference| {worst:.1e}")
    return worst


def paired_rows(series: dict[str, pd.Series], years: list[int]) -> pd.DataFrame:
    rows = []
    for a, b, claim in COMPARISONS:
        d = (series[a] - series[b]).dropna()
        for scope, sub in [("overall", d)] + [(str(y), d[d.index.year == y]) for y in years]:
            iv = evaluate.t_interval(sub, 0.0, evaluate.LAG)
            rows.append({"comparison": f"{a} - {b}", "scope": scope, "n_days": iv["n"], "mean_diff": iv["mean"], "lo": iv["lo"],
                         "hi": iv["hi"], "p_vs_0": iv["p"], "clears_0": bool(iv["lo"] > 0 or iv["hi"] < 0),
                         "carries_claim": claim, "below_alpha": bool(claim and iv["p"] < ALPHA),
                         "share_days_first_higher": float((sub > 0).mean()) if len(sub) else np.nan})
    return pd.DataFrame(rows)


def verdict(row) -> str:
    """The prespecified sentence for one claim-carrying comparison (overall row)."""
    if not row["below_alpha"]:
        return "not distinguishable"
    return "better" if row["mean_diff"] > 0 else "worse"


def figure(res: pd.DataFrame) -> None:
    import matplotlib  # noqa: PLC0415
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415
    FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    order = [("cnn", "CNN (the record)", "tab:blue"), ("cnn_paper", "second network", "tab:cyan"), ("reversal", "reversal", "tab:purple"),
             ("lgbm", "LightGBM", "tab:green"), ("combo3", "CNN + LightGBM + reversal", "tab:red"),
             ("combo3p", "second network + LightGBM + reversal", "tab:pink"), ("combo2", "LightGBM + reversal", "tab:orange")]
    o = res[res["scope"] == "overall"].set_index("approach")
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for i, (k, lab, col) in enumerate(order):
        r = o.loc[k]
        ax.errorbar(r["per_day_auc"], i, xerr=[[r["per_day_auc"] - r["lo"]], [r["hi"] - r["per_day_auc"]]], fmt="o", color=col, capsize=3)
        ax.text(r["hi"] + 0.0008, i, f"{r['per_day_auc']:.3f}", va="center", fontsize=8)
    ax.axvline(0.5, color="k", lw=0.8)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([lab for _, lab, _ in order], fontsize=8)
    ax.set_xlabel("per-day ranking AUC, 1,650 test days (95% NW lag-4)")
    ax.set_title("E7: equal-weight rank averages against their inputs", fontsize=10)
    fig.tight_layout(); fig.savefig(FIG_OUT, dpi=160); plt.close(fig)


def write_csv(df: pd.DataFrame, path: Path) -> None:
    tmp = str(path) + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def main(argv=None) -> int:
    t0 = time.perf_counter()
    check_pins()
    df = load()
    print(f"E7: {len(df):,} test stock-days, {df['date'].nunique():,} days, {df['symbol'].nunique()} symbols")
    res_in, series = direction_rows(df, INPUTS)
    check_inputs(res_in, {t: pd.read_csv(config.REPORT_DIR / t) for t in RECORDED})

    for name, cols in COMBOS.items():
        df[name] = rank_average(df, cols)
    res_c, series_c = direction_rows(df, list(COMBOS))
    series.update(series_c)
    res = pd.concat([res_in, res_c], ignore_index=True)
    years = sorted(df["date"].dt.year.unique())
    pr = paired_rows(series, years)
    write_csv(df[["date", "symbol", *COMBOS]], SCORES_OUT)
    write_csv(res, DIRECTION_OUT); write_csv(pr, PAIRED_OUT)
    figure(res)

    pd.set_option("display.width", 200); pd.set_option("display.float_format", lambda v: f"{v:.4f}")
    print("\nper-day AUC with NW lag-4 95% interval (null 0.5), overall:")
    print(res[res.scope == "overall"][["approach", "n_days", "per_day_auc", "lo", "hi", "p_vs_0.5", "clears_0.5", "pooled_auc"]].to_string(index=False))
    print("\nper-day AUC by year:")
    print(res[res.scope != "overall"].pivot(index="approach", columns="scope", values="per_day_auc").loc[INPUTS + list(COMBOS)].round(3).to_string())
    print(f"\npaired daily differences (null 0), overall; a claim needs p < {ALPHA:.4f}:")
    po = pr[pr.scope == "overall"]
    print(po[["comparison", "n_days", "mean_diff", "lo", "hi", "p_vs_0", "clears_0", "carries_claim", "below_alpha", "share_days_first_higher"]].to_string(index=False))
    print("\nyears in which the paired interval clears 0:")
    for comp, g in pr[pr.scope != "overall"].groupby("comparison", sort=False):
        c = g[g["clears_0"]]
        print(f"  {comp}: " + (", ".join(f"{r.scope} ({r.mean_diff:+.4f})" for r in c.itertuples()) or "none"))
    print("\nverdicts by the prespecified rule:")
    for r in po[po["carries_claim"]].to_dict("records"):
        print(f"  {r['comparison']}: {verdict(r)} ({r['mean_diff']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}], p {r['p_vs_0']:.3g})")
    top = res[res["approach"].isin(COMBOS)]
    flag = top[((top.scope == "overall") & (top.per_day_auc > 0.60)) | ((top.scope != "overall") & (top.per_day_auc > 0.65))]
    print(f"\nbug flag (per-day AUC above 0.60 overall or 0.65 in a year): {'NONE' if flag.empty else flag.to_string(index=False)}")
    print(f"written: {SCORES_OUT.name}, {DIRECTION_OUT.name}, {PAIRED_OUT.name}, {FIG_OUT.relative_to(config.PROJECT_DIR)}; "
          f"total {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
