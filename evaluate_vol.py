"""
E5 evaluation: who ranks stocks by next-week volatility (NOTEBOOK.md, 2026-11-30).

    python evaluate_vol.py --tag _vol

Four forecasts of y_vol_5d on identical test stock-days: the chart-image CNN
(reports/cnn_oos_vol5d{tag}.csv), HAR-RV (reports/har_oos_vol5d.csv), the
inherited LightGBM regressor (backtest.oos_vol_panel, cached to
reports/lgbm_oos_vol5d.csv) and trailing 21-day volatility (the feature
vol_21d; no model).

Statistic: for each test day, the Spearman rank correlation across that day's
stocks between the forecast and the realised y_vol_5d. Reported: the mean of
that daily series with a Newey-West (Bartlett, lag 4) 95% interval against 0,
overall and by year; and paired daily differences with their own intervals.
The interval code is evaluate.t_interval.

Writes reports/eval_vol{tag}.csv, reports/eval_vol_paired{tag}.csv and
docs/figures/e5_vol_by_year{tag}.png.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

import config
import evaluate
from evaluate import LAG, t_interval

LGBM_VOL_CACHE = config.REPORT_DIR / "lgbm_oos_vol5d.csv"
HAR_FILE = config.REPORT_DIR / "har_oos_vol5d.csv"
APPROACHES = ["cnn", "har", "lgbm", "trailing"]
PAIRS = [("cnn", "har"), ("cnn", "lgbm"), ("cnn", "trailing"), ("har", "trailing"), ("lgbm", "har")]
LABELS = {"cnn": "chart-image CNN", "har": "HAR-RV", "lgbm": "LightGBM, 28 features", "trailing": "trailing 21-day volatility"}


def lgbm_vol(feat: pd.DataFrame) -> pd.DataFrame:
    if LGBM_VOL_CACHE.exists():
        return pd.read_csv(LGBM_VOL_CACHE, parse_dates=["date"])
    from backtest import oos_vol_panel  # noqa: PLC0415
    print("fitting the LightGBM volatility baseline walk-forward (cached afterwards)...")
    p = oos_vol_panel(feat).rename(columns={"pred_vol": "lgbm"})
    p.to_csv(LGBM_VOL_CACHE, index=False)
    return p


def day_spearman(y: pd.Series, p: pd.Series) -> float:
    """Spearman rank correlation within one day; NaN when either side does not vary."""
    ry, rp = y.rank(), p.rank()
    if ry.std() == 0 or rp.std() == 0:
        return np.nan
    return float(np.corrcoef(ry, rp)[0, 1])


def daily_series(df: pd.DataFrame, col: str) -> pd.Series:
    return df.groupby("date").apply(lambda g: day_spearman(g["y"], g[col]), include_groups=False).dropna()


def joined(cnn_path) -> pd.DataFrame:
    feat = evaluate.labelled_features()
    cnn = evaluate.check_unique(pd.read_csv(cnn_path, parse_dates=["date"]), str(cnn_path))[["date", "symbol", "pred_cnn"]].rename(columns={"pred_cnn": "cnn"})
    har = evaluate.check_unique(pd.read_csv(HAR_FILE, parse_dates=["date"]), "HAR file").rename(columns={"score": "har"})
    lg = evaluate.check_unique(lgbm_vol(feat), "LightGBM volatility cache")
    df = (feat[["date", "symbol", "y_vol_5d", "vol_21d"]].rename(columns={"y_vol_5d": "y", "vol_21d": "trailing"})
          .merge(cnn, on=["date", "symbol"]).merge(har, on=["date", "symbol"]).merge(lg, on=["date", "symbol"]))
    if len(df) != len(cnn) or df[["y", *APPROACHES]].isna().any().any():
        raise ValueError(f"coverage: {len(df):,} complete rows against {len(cnn):,} in the CNN file; refusing to evaluate")
    return df.sort_values(["date", "symbol"]).reset_index(drop=True)


def summarise(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    years = sorted(df["date"].dt.year.unique())
    series = {a: daily_series(df, a) for a in APPROACHES}
    rows, paired = [], []
    for a in APPROACHES:
        s = series[a]
        for scope, sub in [("overall", s)] + [(str(y), s[s.index.year == y]) for y in years]:
            iv = t_interval(sub, 0.0, LAG)
            rows.append({"approach": a, "scope": scope, "n_days": iv["n"], "per_day_spearman": iv["mean"], "lo": iv["lo"], "hi": iv["hi"],
                         "p_vs_0": iv["p"], "clears_0": bool(iv["lo"] > 0 or iv["hi"] < 0)})
    for a, b in PAIRS:
        d = (series[a] - series[b]).dropna()
        for scope, sub in [("overall", d)] + [(str(y), d[d.index.year == y]) for y in years]:
            iv = t_interval(sub, 0.0, LAG)
            paired.append({"comparison": f"{a} - {b}", "scope": scope, "n_days": iv["n"], "mean_diff": iv["mean"], "lo": iv["lo"], "hi": iv["hi"],
                           "p_vs_0": iv["p"], "clears_0": bool(iv["lo"] > 0 or iv["hi"] < 0),
                           "share_days_first_higher": float((sub > 0).mean()) if len(sub) else np.nan})
    return pd.DataFrame(rows), pd.DataFrame(paired)


def figure(res: pd.DataFrame, path) -> None:
    import matplotlib  # noqa: PLC0415
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415
    yrs = [s for s in res["scope"].unique() if s != "overall"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    w = 0.8 / len(APPROACHES)
    for j, a in enumerate(APPROACHES):
        r = res[(res["approach"] == a) & (res["scope"] != "overall")].set_index("scope").loc[yrs]
        x = np.arange(len(yrs)) + (j - (len(APPROACHES) - 1) / 2) * w
        ax.bar(x, r["per_day_spearman"], w, label=LABELS[a], alpha=0.85)
        ax.errorbar(x, r["per_day_spearman"], yerr=[r["per_day_spearman"] - r["lo"], r["hi"] - r["per_day_spearman"]], fmt="none", ecolor="k", lw=0.8, capsize=2)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(np.arange(len(yrs))); ax.set_xticklabels(yrs)
    ax.set_ylabel("per-day rank correlation (95% NW lag-4)"); ax.legend(frameon=False, fontsize=8)
    ax.set_title("Five-day volatility, test years, identical stock-days", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tag", default="_vol", help="tag of the CNN volatility run to evaluate")
    args = ap.parse_args(argv)
    df = joined(config.REPORT_DIR / f"cnn_oos_vol5d{args.tag}.csv")
    res, pr = summarise(df)
    res.to_csv(config.REPORT_DIR / f"eval_vol{args.tag}.csv", index=False)
    pr.to_csv(config.REPORT_DIR / f"eval_vol_paired{args.tag}.csv", index=False)
    fig_dir = config.PROJECT_DIR / "docs" / "figures"; fig_dir.mkdir(parents=True, exist_ok=True)
    figure(res, fig_dir / f"e5_vol_by_year{args.tag}.png")
    pd.set_option("display.width", 200); pd.set_option("display.float_format", lambda v: f"{v:.4f}")
    print(f"rows with all four forecasts: {len(df):,}; test days {df['date'].nunique():,}")
    print("\nper-day Spearman rank correlation with realised 5-day volatility (NW lag-4 95% interval, null 0):")
    print(res.to_string(index=False))
    print("\npaired daily differences (null 0):")
    print(pr[pr.scope == "overall"].to_string(index=False))
    print(f"\nwritten: eval_vol{args.tag}.csv, eval_vol_paired{args.tag}.csv, docs/figures/e5_vol_by_year{args.tag}.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
