"""
E5: HAR-RV (Corsi 2009), written from scratch, as the financial benchmark for
five-day volatility (NOTEBOOK.md, 2026-11-30).

    python har_rv.py

For stock s on day t, with r the daily close-to-close return of the cleaned
prices, three components known at the close of t:

    daily    |r(t)|
    weekly   sqrt( mean of r^2 over the last 5 sessions )
    monthly  sqrt( mean of r^2 over the last 22 sessions )

One ordinary-least-squares regression per walk-forward fold, pooled over all
stocks' training rows:

    y_vol_5d = b0 + b_d * daily + b_w * weekly + b_m * monthly

and the forecast for a test row is the fitted value. Squared daily returns
stand in for realised variance, the usual form of the model on daily data.
Folds are train.walk_forward_splits on the labelled rows (5-session embargo
and label-end purge), so no coefficient sees its test year.

Outputs: reports/har_oos_vol5d.csv (date, symbol, score) and
reports/har_coefs.csv (one row per fold).
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

import config
from clean import load_all_clean
from train import walk_forward_splits

COMPONENTS = ["har_d", "har_w", "har_m"]
WEEK, MONTH = 5, 22
OUT = config.REPORT_DIR / "har_oos_vol5d.csv"
COEFS_OUT = config.REPORT_DIR / "har_coefs.csv"


def components(panel: pd.DataFrame) -> pd.DataFrame:
    """(date, symbol, har_d, har_w, har_m) for every row of a clean price panel; each uses returns up to that row only."""
    out = []
    for s, g in panel.groupby("symbol", sort=False):
        g = g.sort_values("date")
        r = g["close"].pct_change()
        sq = r ** 2
        out.append(pd.DataFrame({"date": g["date"].to_numpy(), "symbol": s, "har_d": r.abs().to_numpy(),
                                 "har_w": np.sqrt(sq.rolling(WEEK).mean()).to_numpy(),
                                 "har_m": np.sqrt(sq.rolling(MONTH).mean()).to_numpy()}))
    return pd.concat(out, ignore_index=True)


def fit(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """OLS coefficients [b0, b_d, b_w, b_m]."""
    A = np.column_stack([np.ones(len(X)), np.asarray(X, dtype=float)])
    return np.linalg.lstsq(A, np.asarray(y, dtype=float), rcond=None)[0]


def predict(coef: np.ndarray, X: np.ndarray) -> np.ndarray:
    return coef[0] + np.asarray(X, dtype=float) @ coef[1:]


def scores(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """rows: labelled stock-days with date, symbol, end_5d, y_vol_5d and the three components.
    Returns (test rows with a `score`, one coefficient row per fold)."""
    rows = rows.reset_index(drop=True)
    parts, coefs = [], []
    for year, tr, te in walk_forward_splits(rows["date"], rows["end_5d"]):
        train = rows.loc[tr].dropna(subset=["y_vol_5d", *COMPONENTS])
        b = fit(train[COMPONENTS].to_numpy(), train["y_vol_5d"].to_numpy())
        test = rows.loc[te, ["date", "symbol", *COMPONENTS]].copy()
        test["score"] = predict(b, test[COMPONENTS].to_numpy())
        parts.append(test[["date", "symbol", "score"]])
        coefs.append({"year": year, "n_train": len(train), "b0": b[0], "b_d": b[1], "b_w": b[2], "b_m": b[3]})
    return pd.concat(parts, ignore_index=True).sort_values(["date", "symbol"]).reset_index(drop=True), pd.DataFrame(coefs)


def labelled_rows() -> pd.DataFrame:
    f = pd.read_parquet(config.DATA_DIR / "features.parquet", columns=["date", "symbol", "end_5d", "y_dir_5d", "y_vol_5d"])
    f = f[f["y_dir_5d"].notna()].reset_index(drop=True)
    return f.merge(components(load_all_clean()), on=["date", "symbol"], how="left")


def main(argv=None) -> int:
    rows = labelled_rows()
    missing = int(rows[COMPONENTS].isna().any(axis=1).sum())
    if missing:
        print(f"{missing} labelled rows lack a HAR component; stopping"); return 1
    sc, coefs = scores(rows)
    if sc.duplicated(["date", "symbol"]).any() or sc["score"].isna().any():
        print("duplicate or missing HAR forecasts; stopping"); return 1
    sc.to_csv(OUT, index=False); coefs.to_csv(COEFS_OUT, index=False)
    print(f"HAR-RV: {len(sc):,} test stock-days forecast; coefficients by fold:")
    print(coefs.round(4).to_string(index=False))
    print(f"written: {OUT.name}, {COEFS_OUT.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
