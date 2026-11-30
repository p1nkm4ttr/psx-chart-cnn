"""
E2c: three classical financial forecasts as further baselines on the
five-day direction target (NOTEBOOK.md, 2026-11-30).

    python fin_benchmarks.py

For every test stock-day of the record this writes one score per model
(higher = expected to do better over the next five sessions):

  histmean  the random walk with drift: the mean of the stock's own past
            five-day returns in the fold's training set
  ar1       first-order autoregression per stock: OLS of y_ret_5d on ret_5d
            over the stock's training rows, score = a + b * ret_5d(t)
  reversal  short-term reversal (Lehmann 1990, Jegadeesh 1990): 1 minus the
            within-day percentile rank of ret_5d; no fitting

Folds are train.walk_forward_splits on the labelled rows (5-session embargo
and label-end purge), the call the LightGBM baseline uses, so no coefficient
sees its test year. A stock with fewer than MIN_ROWS training rows in a fold
takes the coefficients pooled over all stocks. Nothing is tuned.

Outputs: reports/fin_oos_5d_{histmean,ar1,reversal}.csv (date, symbol,
score), reports/fin_ar1_coefs.csv, then the standing evaluator's tables
(reports/eval_direction_fin.csv, eval_paired_fin.csv) and two additions:
reports/eval_paired_fin_lgbm.csv (LightGBM minus each of the three) and
reports/fin_rank_corr.csv (mean within-day Spearman correlation between
every pair of the six scores).
"""

from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd

import config
import evaluate
from train import walk_forward_splits

MIN_ROWS = 100
MODELS = ("histmean", "ar1", "reversal")
RECORD = config.REPORT_DIR / "cnn_oos_5d_purged.csv"
OUT = {m: config.REPORT_DIR / f"fin_oos_5d_{m}.csv" for m in MODELS}
COEFS_OUT = config.REPORT_DIR / "fin_ar1_coefs.csv"
PAIRED_LGBM_OUT = config.REPORT_DIR / "eval_paired_fin_lgbm.csv"
CORR_OUT = config.REPORT_DIR / "fin_rank_corr.csv"


def ols(x, y) -> tuple[float, float]:
    """(a, b) of y = a + b x by least squares; b = 0 when x does not vary."""
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    if len(x) == 0:
        return 0.0, 0.0
    vx = float(((x - x.mean()) ** 2).mean())
    if vx == 0.0:
        return float(y.mean()), 0.0
    b = float(((x - x.mean()) * (y - y.mean())).mean() / vx)
    return float(y.mean() - b * x.mean()), b


def reversal_score(feat: pd.DataFrame) -> pd.Series:
    """1 - within-day percentile rank of ret_5d (the day's worst five-day performer scores highest)."""
    return 1.0 - feat.groupby("date")["ret_5d"].rank(pct=True)


def scores(feat: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(test rows with the three scores, coefficient table). feat: labelled rows with
    date, symbol, ret_5d, y_ret_5d, end_5d."""
    feat = feat.reset_index(drop=True)
    rev = reversal_score(feat)
    parts, coefs = [], []
    for year, tr, te in walk_forward_splits(feat["date"], feat["end_5d"]):
        train = feat.loc[tr & feat["y_ret_5d"].notna() & feat["ret_5d"].notna(), ["symbol", "ret_5d", "y_ret_5d"]]
        pooled_mean = float(train["y_ret_5d"].mean())
        pooled_a, pooled_b = ols(train["ret_5d"], train["y_ret_5d"])
        by_sym = {s: g for s, g in train.groupby("symbol")}
        test = feat.loc[te, ["date", "symbol", "ret_5d"]].copy()
        test["reversal"] = rev[te].to_numpy()
        hm, a_, b_ = {}, {}, {}
        for s in test["symbol"].unique():
            g = by_sym.get(s)
            n = 0 if g is None else len(g)
            if n >= MIN_ROWS:
                a, b = ols(g["ret_5d"], g["y_ret_5d"]); m = float(g["y_ret_5d"].mean()); pooled = False
            else:
                a, b, m, pooled = pooled_a, pooled_b, pooled_mean, True
            hm[s], a_[s], b_[s] = m, a, b
            coefs.append({"year": year, "symbol": s, "n_train": n, "pooled": pooled, "mean": m, "a": a, "b": b})
        test["histmean"] = test["symbol"].map(hm)
        test["ar1"] = test["symbol"].map(a_) + test["symbol"].map(b_) * test["ret_5d"]
        parts.append(test)
    out = pd.concat(parts, ignore_index=True).sort_values(["date", "symbol"]).reset_index(drop=True)
    return out[["date", "symbol", *MODELS]], pd.DataFrame(coefs)


def write_scores(sc: pd.DataFrame) -> None:
    rec = pd.read_csv(RECORD, parse_dates=["date"])[["date", "symbol"]]
    if sc.duplicated(["date", "symbol"]).any():
        raise ValueError("duplicate (date, symbol) rows in the benchmark scores")
    m = rec.merge(sc, on=["date", "symbol"], how="left")
    if m[list(MODELS)].isna().any().any() or len(m) != len(rec):
        raise ValueError("the benchmark scores do not cover every stock-day of the record")
    for name in MODELS:
        m[["date", "symbol", name]].rename(columns={name: "score"}).to_csv(OUT[name], index=False)


SCORES = ("cnn", "lgbm", "momentum", *MODELS)


def joined_scores(feat: pd.DataFrame | None = None) -> pd.DataFrame:
    """Every test stock-day of the record with its label y and the six scores, sorted by date and symbol."""
    feat = evaluate.labelled_features() if feat is None else feat
    df = feat[["date", "symbol", "y_dir_5d"]].rename(columns={"y_dir_5d": "y"})
    df = df.merge(pd.read_csv(RECORD, parse_dates=["date"])[["date", "symbol", "prob_cnn"]].rename(columns={"prob_cnn": "cnn"}), on=["date", "symbol"])
    df = df.merge(evaluate.lgbm_probs(feat).rename(columns={"prob_lgbm": "lgbm"}), on=["date", "symbol"])
    df = df.merge(evaluate.momentum_probs(feat).rename(columns={"prob_mom": "momentum"}), on=["date", "symbol"])
    for name in MODELS:
        df = df.merge(pd.read_csv(OUT[name], parse_dates=["date"]).rename(columns={"score": name}), on=["date", "symbol"])
    df["y"] = df["y"].astype(int)
    return df.sort_values(["date", "symbol"]).reset_index(drop=True)


def extras(argv_extra: list[str]) -> None:
    """LightGBM minus each benchmark (paired) and the rank-correlation table, on the evaluator's own rows."""
    df = joined_scores()
    series = {c: evaluate.daily_series(df, c) for c in ("lgbm", *MODELS)}
    years = sorted(df["date"].dt.year.unique())
    rows = []
    for name in MODELS:
        d = (series["lgbm"] - series[name]).dropna()
        for scope, sub in [("overall", d)] + [(str(y), d[d.index.year == y]) for y in years]:
            iv = evaluate.t_interval(sub, 0.0, evaluate.LAG)
            rows.append({"comparison": f"lgbm - {name}", "scope": scope, "n_days": iv["n"], "mean_diff": iv["mean"],
                         "lo": iv["lo"], "hi": iv["hi"], "p_vs_0": iv["p"], "clears_0": bool(iv["lo"] > 0 or iv["hi"] < 0),
                         "share_days_lgbm_higher": float((sub > 0).mean()) if len(sub) else np.nan})
    pd.DataFrame(rows).to_csv(PAIRED_LGBM_OUT, index=False)
    cols = ["cnn", "lgbm", "momentum", *MODELS]
    acc, n = np.zeros((len(cols), len(cols))), 0
    for _, g in df.groupby("date"):
        r = g[cols].rank()
        if (r.std() > 0).all():
            acc += r.corr().to_numpy(); n += 1
    corr = pd.DataFrame(acc / n, index=cols, columns=cols)
    corr.insert(0, "score", cols)
    corr["n_days"] = n
    corr.to_csv(CORR_OUT, index=False)


def main(argv=None) -> int:
    t0 = time.perf_counter()
    feat = evaluate.labelled_features()
    sc, coefs = scores(feat)
    write_scores(sc)
    coefs.to_csv(COEFS_OUT, index=False)
    own = coefs[~coefs["pooled"]]
    print(f"E2c: {len(sc):,} test stock-days scored by {len(MODELS)} models in {time.perf_counter() - t0:.1f}s")
    print(f"AR(1) slopes b over {len(own)} stock-folds on their own history: median {own['b'].median():+.4f}, "
          f"range {own['b'].min():+.4f} to {own['b'].max():+.4f}, negative on {(own['b'] < 0).mean():.1%}; "
          f"{int(coefs['pooled'].sum())} stock-folds on pooled coefficients (fewer than {MIN_ROWS} training rows)")
    pooled = coefs[coefs["pooled"]].groupby("year")[["a", "b", "mean"]].first()
    if len(pooled):
        print("pooled coefficients by fold (used for recent listings):")
        print(pooled.round(5).to_string())
    extra = [f"{m}={OUT[m]}" for m in MODELS]
    rc = evaluate.main(["--tag", "_fin", "--extra", *extra])
    if rc:
        return rc
    extras(extra)
    pd.set_option("display.width", 200)
    print("\nLightGBM minus each benchmark, paired by day (overall):")
    p = pd.read_csv(PAIRED_LGBM_OUT)
    print(p[p.scope == "overall"].round(4).to_string(index=False))
    print("\nmean within-day Spearman correlation between scores:")
    print(pd.read_csv(CORR_OUT).round(3).to_string(index=False))
    print(f"\nwritten: {', '.join(p.name for p in OUT.values())}, {COEFS_OUT.name}, eval_direction_fin.csv, eval_paired_fin.csv, "
          f"{PAIRED_LGBM_OUT.name}, {CORR_OUT.name}; total {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
