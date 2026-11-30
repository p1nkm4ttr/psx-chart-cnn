"""
D2: "same price as yesterday" against trained price forecasts (NOTEBOOK.md, 2026-12-01).

    python persistence_demo.py

Three forecasts of tomorrow's closing price for every test stock-day:

  persistence   today's close; no model
  ar5           per stock, least squares of P(t+1) on the last five closes
  lgbm_price    the inherited LightGBM settings as a regressor of next-day
                return on the 28 features, turned into a price

scored two ways: on price-level error (MAPE, R-squared, RMSE relative to
persistence), which is how much of the earlier PSX literature reports
results, and on direction (accuracy and per-day ranking AUC). The point is
what the first family of metrics cannot see. No published model is
reproduced here.

Writes reports/persistence_demo.csv and docs/figures/persistence_demo.png.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import config
from clean import load_all_clean
from evaluate import LAG, t_interval
from features import FEATURES
from train import LGBM_PARAMS, day_auc, walk_forward_splits

LAGS = 5
MIN_ROWS = 100
FORECASTS = ["persistence", "ar5", "lgbm_price"]
LABELS = {"persistence": "Same price as yesterday (no model)", "ar5": "AR(5) on prices, per stock", "lgbm_price": "LightGBM on 28 features, as a price"}
OUT = config.REPORT_DIR / "persistence_demo.csv"
FIG = config.PROJECT_DIR / "docs" / "figures" / "persistence_demo.png"
EXAMPLE, EXAMPLE_DAYS = "OGDC", 60


def lagged_closes(panel: pd.DataFrame) -> pd.DataFrame:
    """(date, symbol, c0..c4): the close of day t and of the four sessions before it."""
    out = []
    for s, g in panel.groupby("symbol", sort=False):
        g = g.sort_values("date")
        d = pd.DataFrame({"date": g["date"].to_numpy(), "symbol": s})
        for k in range(LAGS):
            d[f"c{k}"] = g["close"].shift(k).to_numpy()
        out.append(d)
    return pd.concat(out, ignore_index=True)


def ols(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    A = np.column_stack([np.ones(len(X)), np.asarray(X, dtype=float)])
    return np.linalg.lstsq(A, np.asarray(y, dtype=float), rcond=None)[0]


def forecasts(rows: pd.DataFrame, fit_lgbm: bool = True) -> pd.DataFrame:
    """rows: date, symbol, close, y_ret_1d, end_1d, c0..c4 and (if fit_lgbm) the 28 features.
    Returns the test rows with `actual` and one column per forecast."""
    rows = rows.reset_index(drop=True)
    cols = [f"c{k}" for k in range(LAGS)]
    parts = []
    for year, tr, te in walk_forward_splits(rows["date"], rows["end_1d"]):
        train = rows.loc[tr].dropna(subset=["y_ret_1d", *cols])
        test = rows.loc[te].copy()
        test["actual"] = test["close"] * (1 + test["y_ret_1d"])
        test["persistence"] = test["close"]
        test["ar5"] = test["close"]
        for s, g in train.groupby("symbol"):
            if len(g) < MIN_ROWS:
                continue
            b = ols(g[cols].to_numpy(), (g["close"] * (1 + g["y_ret_1d"])).to_numpy())
            m = test["symbol"] == s
            test.loc[m, "ar5"] = b[0] + test.loc[m, cols].to_numpy() @ b[1:]
        if fit_lgbm:
            from lightgbm import LGBMRegressor  # noqa: PLC0415
            model = LGBMRegressor(**LGBM_PARAMS).fit(train[FEATURES], train["y_ret_1d"])
            test["lgbm_price"] = test["close"] * (1 + model.predict(test[FEATURES]))
        parts.append(test)
    keep = ["date", "symbol", "close", "y_ret_1d", "actual", *[f for f in FORECASTS if f in parts[0].columns]]
    return pd.concat(parts, ignore_index=True)[keep].sort_values(["date", "symbol"]).reset_index(drop=True)


def price_metrics(df: pd.DataFrame, col: str) -> dict:
    """MAPE over all rows; R-squared and RMSE per stock (R-squared about the stock's own mean test price)."""
    err = df[col] - df["actual"]
    out = {"mape": float((err.abs() / df["actual"]).mean()), "rmse_pooled": float(np.sqrt((err ** 2).mean()))}
    r2, rmse = {}, {}
    for s, g in df.groupby("symbol"):
        e = g[col] - g["actual"]
        sst = float(((g["actual"] - g["actual"].mean()) ** 2).sum())
        r2[s] = 1 - float((e ** 2).sum()) / sst if sst > 0 else np.nan
        rmse[s] = float(np.sqrt((e ** 2).mean()))
    out["r2_median"] = float(np.nanmedian(list(r2.values())))
    out["_rmse_by_stock"] = pd.Series(rmse)
    return out


def direction_metrics(df: pd.DataFrame, col: str) -> dict:
    """Accuracy on the days the forecast makes a call, and per-day ranking AUC of the forecast change."""
    change = df[col] / df["close"] - 1
    actual_up = df["y_ret_1d"] > 0
    called = change != 0
    moved = df["y_ret_1d"] != 0
    use = called & moved
    out = {"share_called": float(called.mean()),
           "direction_accuracy": float(((change[use] > 0) == actual_up[use]).mean()) if use.any() else np.nan}
    if not called.any():
        return {**out, "per_day_auc": np.nan, "auc_lo": np.nan, "auc_hi": np.nan, "n_days": 0}
    d = pd.DataFrame({"date": df["date"], "y": actual_up.astype(int), "p": change})
    s = d.groupby("date").apply(lambda g: day_auc(g["y"], g["p"]), include_groups=False).dropna()
    iv = t_interval(s, 0.5, LAG)
    return {**out, "per_day_auc": iv["mean"], "auc_lo": iv["lo"], "auc_hi": iv["hi"], "n_days": iv["n"]}


def table(df: pd.DataFrame) -> pd.DataFrame:
    pm = {f: price_metrics(df, f) for f in FORECASTS}
    rows = []
    for f in FORECASTS:
        ratio = (pm[f]["_rmse_by_stock"] / pm["persistence"]["_rmse_by_stock"]).median()
        rows.append({"forecast": f, "label": LABELS[f], "n_rows": len(df), "mape": pm[f]["mape"], "r2_median": pm[f]["r2_median"],
                     "rmse_vs_persistence_median": float(ratio), "rmse_pooled_pkr": pm[f]["rmse_pooled"], **direction_metrics(df, f)})
    return pd.DataFrame(rows)


def figure(df: pd.DataFrame) -> None:
    import matplotlib  # noqa: PLC0415
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415
    g = df[df["symbol"] == EXAMPLE].sort_values("date").tail(EXAMPLE_DAYS)
    x = np.arange(len(g))
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(x, g["actual"], color="black", lw=2, label="actual next-day close")
    ax.plot(x, g["persistence"], color="tab:red", lw=1.2, ls="--", label="same price as yesterday (no model)")
    ax.plot(x, g["ar5"], color="tab:blue", lw=1, label="AR(5) on prices")
    ax.plot(x, g["lgbm_price"], color="tab:green", lw=1, label="LightGBM, as a price")
    ax.set_xticks([0, len(g) - 1]); ax.set_xticklabels([g["date"].iloc[0].strftime("%d %b %Y"), g["date"].iloc[-1].strftime("%d %b %Y")])
    ax.set_ylabel("price (PKR)"); ax.legend(frameon=False, fontsize=8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title(f"{EXAMPLE}, last {len(g)} test sessions: every forecast is yesterday's price, give or take", fontsize=10)
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(FIG, dpi=160); plt.close(fig)


def load_rows() -> pd.DataFrame:
    f = pd.read_parquet(config.DATA_DIR / "features.parquet", columns=["date", "symbol", "close", "y_ret_1d", "end_1d", *FEATURES])
    f = f[f["y_ret_1d"].notna()].reset_index(drop=True)
    return f.merge(lagged_closes(load_all_clean()), on=["date", "symbol"], how="left")


def main(argv=None) -> int:
    rows = load_rows()
    if not np.allclose(rows["close"], rows["c0"]):
        print("the feature file's close differs from the clean panel's; stopping"); return 1
    df = forecasts(rows)
    res = table(df)
    res.to_csv(OUT, index=False)
    figure(df)
    pd.set_option("display.width", 220)
    print(f"{len(df):,} test stock-days, {df['date'].nunique():,} days, {df['symbol'].nunique()} stocks; "
          f"mean absolute daily move {df['y_ret_1d'].abs().mean():.3%}")
    show = res[["label", "mape", "r2_median", "rmse_vs_persistence_median", "share_called", "direction_accuracy", "per_day_auc", "auc_lo", "auc_hi"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nwritten: {OUT.name}, {FIG.relative_to(config.PROJECT_DIR)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
