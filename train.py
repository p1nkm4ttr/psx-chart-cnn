"""
Walk-forward model training for the PSX ML project.

Run:
    python train.py

Two prediction tasks, three models each, evaluated the only honest way
for time series: walk-forward. Train on everything up to year Y (minus an
embargo gap), test on year Y, roll forward. The model never sees a single
day of its test period, and the embargo stops information bleeding across
the boundary through multi-day features.

Tasks:
  direction   -- will tomorrow's close be higher? (classification)
                 Baseline to beat: logistic regression. Naive floor:
                 always predict "up".
  volatility  -- how volatile will the next 5 days be? (regression)
                 Naive floor: persistence (predict current 21d vol).
                 Usually the most learnable thing in daily data.

Reading the results honestly:
  - 52-55% direction accuracy is a GOOD result. Above ~60% means a bug --
    find it before celebrating. AUC is the fairer metric (accuracy
    rewards always guessing the majority class).
  - The model must beat the naive floor AND the linear baseline
    out-of-sample, consistently across folds, to be worth anything.
  - One great year proves nothing; look at the spread across folds.

Outputs: reports/walkforward_direction.csv, reports/walkforward_volatility.csv,
and models/ with the final fitted models for predict_daily.py.
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
from features import FEATURES

MODEL_DIR = config.PROJECT_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

# Trading days held out between train end and test start, so a 21-day
# feature computed early in the test year shares no raw prices with the
# training set's last targets.
EMBARGO_DAYS = 5

TEST_YEARS = [2020, 2021, 2022, 2023, 2024, 2025, 2026]

# Deliberately conservative settings: with ~20k training rows, letting
# the trees grow deep just memorises noise. Fixed across folds -- tuning
# per fold on test results would itself be a form of leakage.
LGBM_PARAMS = dict(
    n_estimators=400,
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=50,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    verbose=-1,
)


def walk_forward_splits(dates: pd.Series, label_end: pd.Series | None = None):
    """Yield (test_year, train_mask, test_mask) with an embargo gap.

    label_end (same index as dates): the date each row's label closes on.
    When given, a training row is also dropped if its label ends on or
    after the test period's first day -- the market-day embargo alone lets
    a symbol with missing sessions carry a label across the boundary
    (found by review 2026-09-19: 7 five-day and ~6,000 21-day cases).
    """
    trading_days = np.array(sorted(dates.unique()))
    for year in TEST_YEARS:
        test_days = trading_days[pd.DatetimeIndex(trading_days).year == year]
        if len(test_days) == 0:
            continue
        # Embargo: drop the last N trading days before the test period.
        before = trading_days[trading_days < test_days[0]]
        if len(before) <= EMBARGO_DAYS + 250:  # need a real training set
            continue
        train_cutoff = before[-(EMBARGO_DAYS + 1)]
        train_mask = dates <= train_cutoff
        if label_end is not None:
            train_mask = train_mask & (label_end < test_days[0])
        yield year, train_mask, dates.isin(test_days)


def label_end_col(target: str) -> str:
    """Label-end column for the walk-forward purge. Delegates to the
    registry in features.py (2026-10-12): the old suffix rule mapped the
    open-based targets y_ret_5d_open / y_ret_1d_open / y_dir_5d_open to a
    non-existent 'end_open'; the registry knows every target's true end."""
    from features import label_end_col as _registry  # noqa: PLC0415
    return _registry(target)


def day_auc(y, p) -> float:
    """Rank AUC within one day's cross-section; NaN if only one class."""
    y = np.asarray(y, bool); r = pd.Series(np.asarray(p, float)).rank().to_numpy()
    n_pos = int(y.sum()); n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    return float((r[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def per_day_mean_auc(dates, y, p) -> float:
    """Mean of per-day cross-sectional AUCs: the estimand the live scorecard
    measures (Fama-MacBeth style, one number per day). The pooled per-year
    AUC also rewards ranking one DAY above another, which the live test
    never does; reporting both keeps the two comparable."""
    d = pd.DataFrame({"d": np.asarray(dates), "y": np.asarray(y), "p": np.asarray(p)})
    return float(d.groupby("d").apply(lambda g: day_auc(g["y"], g["p"]), include_groups=False).mean())


def run_direction(df: pd.DataFrame, target: str = "y_dir_1d") -> pd.DataFrame:
    """Direction at some horizon: naive floor, logistic baseline, LightGBM.
    gbm_auc is pooled over the test year; gbm_auc_day is the per-day mean."""
    data = df.dropna(subset=[target])
    X, y = data[FEATURES], data[target].astype(int)

    rows = []
    for year, tr, te in walk_forward_splits(data["date"], data[label_end_col(target)]):
        Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]

        logit = make_pipeline(
            StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)
        ).fit(Xtr, ytr)
        gbm = LGBMClassifier(**LGBM_PARAMS).fit(Xtr, ytr)

        # Naive floor: always predict the training majority class.
        naive_up = int(ytr.mean() >= 0.5)
        rows.append(
            {
                "year": year,
                "test_rows": len(yte),
                "up_share": round(yte.mean(), 3),
                "naive_acc": round((yte == naive_up).mean(), 4),
                "logit_acc": round((logit.predict(Xte) == yte).mean(), 4),
                "logit_auc": round(roc_auc_score(yte, logit.predict_proba(Xte)[:, 1]), 4),
                "gbm_acc": round((gbm.predict(Xte) == yte).mean(), 4),
                "gbm_auc": round(roc_auc_score(yte, gbm.predict_proba(Xte)[:, 1]), 4),
                "gbm_auc_day": round(per_day_mean_auc(data.loc[te, "date"], yte, gbm.predict_proba(Xte)[:, 1]), 4),
            }
        )
    return pd.DataFrame(rows)


def run_volatility(df: pd.DataFrame) -> pd.DataFrame:
    """Next-5-day realised vol: persistence floor, ridge, LightGBM."""
    data = df.dropna(subset=["y_vol_5d"])
    X, y = data[FEATURES], data["y_vol_5d"]

    def r2(pred, actual):
        ss_res = ((actual - pred) ** 2).sum()
        ss_tot = ((actual - actual.mean()) ** 2).sum()
        return 1 - ss_res / ss_tot

    rows = []
    for year, tr, te in walk_forward_splits(data["date"], data["end_5d"]):
        Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]

        ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(Xtr, ytr)
        gbm = LGBMRegressor(**LGBM_PARAMS).fit(Xtr, ytr)

        # Persistence: tomorrow's vol is today's vol. Surprisingly strong;
        # this is the floor a vol model must clear.
        persist = Xte["vol_21d"]
        rows.append(
            {
                "year": year,
                "test_rows": len(yte),
                "persist_r2": round(r2(persist, yte), 4),
                "persist_spearman": round(spearmanr(persist, yte).statistic, 4),
                "ridge_r2": round(r2(ridge.predict(Xte), yte), 4),
                "ridge_spearman": round(spearmanr(ridge.predict(Xte), yte).statistic, 4),
                "gbm_r2": round(r2(gbm.predict(Xte), yte), 4),
                "gbm_spearman": round(spearmanr(gbm.predict(Xte), yte).statistic, 4),
            }
        )
    return pd.DataFrame(rows)


def fit_final_models(df: pd.DataFrame) -> None:
    """Fit on all labelled data for predict_daily.py to use tomorrow."""
    d = df.dropna(subset=["y_dir_1d"])
    dir_model = LGBMClassifier(**LGBM_PARAMS).fit(d[FEATURES], d["y_dir_1d"].astype(int))
    d5 = df.dropna(subset=["y_dir_5d"])
    dir5_model = LGBMClassifier(**LGBM_PARAMS).fit(d5[FEATURES], d5["y_dir_5d"].astype(int))
    v = df.dropna(subset=["y_vol_5d"])
    vol_model = LGBMRegressor(**LGBM_PARAMS).fit(v[FEATURES], v["y_vol_5d"])
    joblib.dump(dir_model, MODEL_DIR / "direction_lgbm.joblib")
    joblib.dump(dir5_model, MODEL_DIR / "direction_5d_lgbm.joblib")
    joblib.dump(vol_model, MODEL_DIR / "volatility_lgbm.joblib")
    print(f"Final models saved to {MODEL_DIR} (trained through {d['date'].max().date()})")


def main() -> int:
    feat = pd.read_parquet(config.DATA_DIR / "features.parquet")
    # Ex-date rows carry an approximated return; 9 rows of noise we can
    # simply do without.
    feat = feat[~feat["ex_date"]].copy()
    print(f"Loaded {len(feat):,} rows, {feat['date'].min().date()} to {feat['date'].max().date()}")
    print(f"Walk-forward: test years {TEST_YEARS[0]}-{TEST_YEARS[-1]}, embargo {EMBARGO_DAYS} trading days\n")

    print("=" * 68)
    print("TASK 1: next-day direction (accuracy / AUC)")
    print("=" * 68)
    dir_res = run_direction(feat)
    print(dir_res.to_string(index=False))
    means = dir_res[["naive_acc", "logit_acc", "logit_auc", "gbm_acc", "gbm_auc", "gbm_auc_day"]].mean()
    print(f"\nMeans: naive {means['naive_acc']:.4f} | logit {means['logit_acc']:.4f} "
          f"(AUC {means['logit_auc']:.4f}) | gbm {means['gbm_acc']:.4f} (AUC {means['gbm_auc']:.4f} pooled, {means['gbm_auc_day']:.4f} per-day mean)")
    dir_res.to_csv(config.REPORT_DIR / "walkforward_direction.csv", index=False)

    if max(means["logit_acc"], means["gbm_acc"]) > 0.60:
        print("\n*** WARNING: accuracy above 60%. That is almost certainly a bug")
        print("*** (lookahead leakage), not skill. Do not proceed to backtest;")
        print("*** find it first.")

    print()
    print("=" * 68)
    print("TASK 1b: 5-day direction (accuracy / AUC)")
    print("  Note: 5-day windows overlap, so test rows are not independent;")
    print("  treat these numbers as slightly optimistic on their error bars.")
    print("=" * 68)
    dir5_res = run_direction(feat, target="y_dir_5d")
    print(dir5_res.to_string(index=False))
    means5 = dir5_res[["naive_acc", "logit_acc", "logit_auc", "gbm_acc", "gbm_auc", "gbm_auc_day"]].mean()
    print(f"\nMeans: naive {means5['naive_acc']:.4f} | logit {means5['logit_acc']:.4f} "
          f"(AUC {means5['logit_auc']:.4f}) | gbm {means5['gbm_acc']:.4f} (AUC {means5['gbm_auc']:.4f} pooled, {means5['gbm_auc_day']:.4f} per-day mean)")
    dir5_res.to_csv(config.REPORT_DIR / "walkforward_direction_5d.csv", index=False)

    print()
    print("=" * 68)
    print("TASK 1c: 21-day direction (accuracy / AUC)")
    print("  Overlap is ~21-fold here, so the effective sample is small and")
    print("  these error bars are wider than the row count suggests.")
    print("=" * 68)
    dir21_res = run_direction(feat, target="y_dir_21d")
    print(dir21_res.to_string(index=False))
    means21 = dir21_res[["naive_acc", "logit_acc", "logit_auc", "gbm_acc", "gbm_auc", "gbm_auc_day"]].mean()
    print(f"\nMeans: naive {means21['naive_acc']:.4f} | logit {means21['logit_acc']:.4f} "
          f"(AUC {means21['logit_auc']:.4f}) | gbm {means21['gbm_acc']:.4f} (AUC {means21['gbm_auc']:.4f} pooled, {means21['gbm_auc_day']:.4f} per-day mean)")
    dir21_res.to_csv(config.REPORT_DIR / "walkforward_direction_21d.csv", index=False)

    print()
    print("=" * 68)
    print("TASK 2: next-5-day volatility (R2 / Spearman rank corr)")
    print("=" * 68)
    vol_res = run_volatility(feat)
    print(vol_res.to_string(index=False))
    vmeans = vol_res[["persist_r2", "persist_spearman", "ridge_r2", "ridge_spearman", "gbm_r2", "gbm_spearman"]].mean()
    print(f"\nMeans: persistence R2 {vmeans['persist_r2']:.4f} (rank {vmeans['persist_spearman']:.4f}) | "
          f"ridge R2 {vmeans['ridge_r2']:.4f} (rank {vmeans['ridge_spearman']:.4f}) | "
          f"gbm R2 {vmeans['gbm_r2']:.4f} (rank {vmeans['gbm_spearman']:.4f})")
    vol_res.to_csv(config.REPORT_DIR / "walkforward_volatility.csv", index=False)

    print()
    fit_final_models(feat)
    print("\nNext step: backtest.py -- and remember, a model that beats its")
    print("baselines here can still lose money after costs. That test is next.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
