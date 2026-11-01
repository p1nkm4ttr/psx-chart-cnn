"""
E2 evaluation: per-day ranking AUC of the CNN, LightGBM and momentum on
identical stock-days, with Newey-West intervals (NOTEBOOK.md, 2026-11-01).

    python evaluate.py                       # reports/cnn_oos_5d.csv vs the baselines
    python evaluate.py --cnn reports/cnn_oos_5d_novol.csv --tag _novol   # E3 ablation
    python evaluate.py --folds 2020          # restrict to the folds present (step 2)

Statistics, as prespecified: for each approach the per-day AUC
(train.day_auc) on every test day; the mean of that series with a
Newey-West (Bartlett, lag 4) 95% t-interval against 0.5, overall and per
year; the paired daily differences CNN - LightGBM and CNN - momentum with
lag-4 intervals against 0; the share of days the CNN beats LightGBM; the
pooled per-year AUC as a secondary column.

LightGBM probabilities come from backtest.oos_probabilities (same folds,
train.LGBM_PARAMS, default seed); momentum from robustness.momentum_probs
(per-day percentile rank of ret_21d). Both are cached in reports/ so the
baseline is fitted once.

_hac_se and t_interval are COPIED VERBATIM from the source research
project's predict_daily.py (psx_ml, 2026-10-12 version), which is not part
of this repository; they are the same functions its live scorecard used.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.metrics import roc_auc_score

import config
from train import day_auc

LAG = 4
LGBM_CACHE = config.REPORT_DIR / "lgbm_oos_5d.csv"
MOM_CACHE = config.REPORT_DIR / "momentum_oos_5d.csv"


# ---- copied verbatim from psx_ml/predict_daily.py (2026-10-12) --------------------------
def _hac_se(x: np.ndarray, lag: int) -> float:
    """Newey-West (Bartlett) standard error of the mean.

    Consecutive 5-day windows share four of their five days, so the
    per-day statistics are strongly autocorrelated (lag-1 ~ +0.6-0.8 on
    the live series). A plain t-interval treats them as independent and
    comes out far too narrow -- narrow enough to "clear zero" on a series
    whose long-run variance says it does not. The Bartlett-weighted
    autocovariances put that shared variance back in.
    """
    x = np.asarray(x, float)
    n = len(x)
    e = x - x.mean()
    v = float((e ** 2).sum()) / n
    for k in range(1, min(lag, n - 1) + 1):
        w = 1.0 - k / (lag + 1)
        v += 2.0 * w * float((e[k:] * e[:-k]).sum()) / n
    return float(np.sqrt(max(v, 0.0) / n))


def t_interval(series: pd.Series, null: float, lag: int = 0) -> dict:
    """Mean, HAC standard error, 95% t-interval and two-sided p-value of a
    per-day series against `null`."""
    n = len(series)
    if n < 2:
        return {"n": n, "mean": float(series.mean()) if n else np.nan, "se": np.nan,
                "lo": np.nan, "hi": np.nan, "p": np.nan}
    x = series.to_numpy(dtype=float)
    mean = float(x.mean())
    se = _hac_se(x, lag) if lag > 0 else float(x.std(ddof=1) / np.sqrt(n))
    crit = t.ppf(0.975, n - 1)
    lo, hi = mean - crit * se, mean + crit * se
    if se > 0:
        pval = float(2.0 * t.sf(abs(mean - null) / se, n - 1))
    else:
        pval = 0.0 if abs(mean - null) > 1e-12 else 1.0
    return {"n": n, "mean": mean, "se": float(se), "lo": float(lo), "hi": float(hi), "p": pval}
# ---- end of copied block ----------------------------------------------------------------


def labelled_features() -> pd.DataFrame:
    f = pd.read_parquet(config.DATA_DIR / "features.parquet")
    return f[f["y_dir_5d"].notna()].reset_index(drop=True)


def lgbm_probs(feat: pd.DataFrame, refresh: bool = False) -> pd.DataFrame:
    if LGBM_CACHE.exists() and not refresh:
        return pd.read_csv(LGBM_CACHE, parse_dates=["date"])
    from backtest import oos_probabilities  # noqa: PLC0415
    print("fitting LightGBM baseline walk-forward (cached afterwards)...")
    p = oos_probabilities(feat, "y_dir_5d").rename(columns={"prob_up": "prob_lgbm"})
    p.to_csv(LGBM_CACHE, index=False)
    return p


def momentum_probs(feat: pd.DataFrame, refresh: bool = False) -> pd.DataFrame:
    if MOM_CACHE.exists() and not refresh:
        return pd.read_csv(MOM_CACHE, parse_dates=["date"])
    from robustness import momentum_probs as _mom  # noqa: PLC0415
    p = _mom(feat).rename(columns={"prob_up": "prob_mom"})[["date", "symbol", "prob_mom"]]
    p.to_csv(MOM_CACHE, index=False)
    return p


def daily_series(df: pd.DataFrame, col: str) -> pd.Series:
    """Per-day AUC of column `col` against y, indexed by date (NaN days dropped)."""
    s = df.groupby("date").apply(lambda g: day_auc(g["y"], g[col]), include_groups=False)
    return s.dropna()


def summarise(df: pd.DataFrame, approaches: dict[str, str], tag: str, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    years = sorted(df["date"].dt.year.unique())
    rows, paired = [], []
    series = {name: daily_series(df, col) for name, col in approaches.items()}
    for name, col in approaches.items():
        s = series[name]
        for scope, sub, frame in [("overall", s, df)] + [(str(yr), s[s.index.year == yr], df[df["date"].dt.year == yr]) for yr in years]:
            iv = t_interval(sub, 0.5, LAG)
            pooled = roc_auc_score(frame["y"], frame[col]) if frame["y"].nunique() == 2 else np.nan
            rows.append({"approach": name, "scope": scope, "n_days": iv["n"], "n_rows": len(frame),
                         "per_day_auc": iv["mean"], "lo": iv["lo"], "hi": iv["hi"], "p_vs_0.5": iv["p"],
                         "clears_0.5": bool(iv["lo"] > 0.5 or iv["hi"] < 0.5), "pooled_auc": pooled})
    for other in [k for k in approaches if k != "cnn"]:
        d = (series["cnn"] - series[other]).dropna()
        for scope, sub in [("overall", d)] + [(str(yr), d[d.index.year == yr]) for yr in years]:
            iv = t_interval(sub, 0.0, LAG)
            paired.append({"comparison": f"cnn - {other}", "scope": scope, "n_days": iv["n"],
                           "mean_diff": iv["mean"], "lo": iv["lo"], "hi": iv["hi"], "p_vs_0": iv["p"],
                           "clears_0": bool(iv["lo"] > 0 or iv["hi"] < 0),
                           "share_days_cnn_higher": float((sub > 0).mean()) if len(sub) else np.nan})
    res, pr = pd.DataFrame(rows), pd.DataFrame(paired)
    res.to_csv(out_dir / f"eval_direction{tag}.csv", index=False)
    pr.to_csv(out_dir / f"eval_paired{tag}.csv", index=False)
    return res, pr


def figure(res: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    yrs = [s for s in res["scope"].unique() if s != "overall"]
    names = list(res["approach"].unique())
    fig, ax = plt.subplots(figsize=(8, 3.6))
    w = 0.8 / len(names)
    for j, name in enumerate(names):
        r = res[(res["approach"] == name) & (res["scope"] != "overall")].set_index("scope").loc[yrs]
        x = np.arange(len(yrs)) + (j - (len(names) - 1) / 2) * w
        ax.bar(x, r["per_day_auc"] - 0.5, w, bottom=0.5, label=name, alpha=0.85)
        ax.errorbar(x, r["per_day_auc"], yerr=[r["per_day_auc"] - r["lo"], r["hi"] - r["per_day_auc"]], fmt="none", ecolor="k", lw=0.8, capsize=2)
    ax.axhline(0.5, color="k", lw=0.8)
    ax.set_xticks(np.arange(len(yrs))); ax.set_xticklabels(yrs)
    ax.set_ylabel("per-day ranking AUC (95% NW lag-4)"); ax.legend(frameon=False, fontsize=8)
    ax.set_title("5-day direction, test years, identical stock-days", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cnn", default=str(config.REPORT_DIR / "cnn_oos_5d.csv"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--folds", type=int, nargs="*", default=None, help="restrict to these test years")
    ap.add_argument("--refresh-baselines", action="store_true")
    args = ap.parse_args(argv)

    feat = labelled_features()
    cnn = pd.read_csv(args.cnn, parse_dates=["date"])
    lg = lgbm_probs(feat, args.refresh_baselines)
    mo = momentum_probs(feat, args.refresh_baselines)
    df = (feat[["date", "symbol", "y_dir_5d"]].rename(columns={"y_dir_5d": "y"})
          .merge(cnn[["date", "symbol", "prob_cnn"]], on=["date", "symbol"], how="inner")
          .merge(lg, on=["date", "symbol"], how="inner").merge(mo, on=["date", "symbol"], how="inner"))
    df["y"] = df["y"].astype(int)
    if args.folds:
        df = df[df["date"].dt.year.isin(args.folds)]
    df = df.sort_values(["date", "symbol"]).reset_index(drop=True)
    print(f"rows with all three scores: {len(df):,} (cnn file {len(cnn):,}, lgbm {len(lg):,}, momentum {len(mo):,}); "
          f"test days {df['date'].nunique():,}; years {sorted(df['date'].dt.year.unique())}")

    approaches = {"cnn": "prob_cnn", "lgbm": "prob_lgbm", "momentum": "prob_mom"}
    res, pr = summarise(df, approaches, args.tag, config.REPORT_DIR)
    pd.set_option("display.width", 160); pd.set_option("display.float_format", lambda v: f"{v:.4f}")
    print("\nper-day AUC with NW lag-4 95% interval (null 0.5):")
    print(res[["approach", "scope", "n_days", "per_day_auc", "lo", "hi", "clears_0.5", "pooled_auc"]].to_string(index=False))
    print("\npaired daily differences (null 0):")
    print(pr[["comparison", "scope", "n_days", "mean_diff", "lo", "hi", "clears_0", "share_days_cnn_higher"]].to_string(index=False))
    fig_dir = config.PROJECT_DIR / "docs" / "figures"; fig_dir.mkdir(parents=True, exist_ok=True)
    figure(res, fig_dir / f"e2_auc_by_year{args.tag}.png")
    print(f"\nwritten: reports/eval_direction{args.tag}.csv, reports/eval_paired{args.tag}.csv, docs/figures/e2_auc_by_year{args.tag}.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
