"""Checks for persistence_demo.py (D2). Synthetic data; writes nothing."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

os.chdir(Path(__file__).resolve().parent)
import persistence_demo as P  # noqa: E402

results = []


def check(ok, msg):
    results.append(bool(ok)); print(("PASS " if ok else "FAIL ") + msg)


rng = np.random.default_rng(0)
days = pd.bdate_range("2017-01-02", "2021-12-31")

# ---- lagged closes ------------------------------------------------------------------------
panel = pd.DataFrame({"date": days, "symbol": "AAA", "close": np.arange(len(days), dtype=float) + 100})
lc = P.lagged_closes(panel)
check((lc["c0"] == panel["close"]).all() and lc.loc[10, "c4"] == panel.loc[6, "close"], "c0 is today's close, c4 the close four sessions earlier")
check(lc[["c1", "c2", "c3", "c4"]].iloc[:4].isna().to_numpy().any() and lc.iloc[4:].notna().all().all(), "lags never reach forward; the first rows lack history")

# ---- forecasts on a panel with a known AR law -----------------------------------------------
frames = []
for s, phi in (("AAA", 0.9), ("BBB", 0.5)):
    c = np.empty(len(days)); c[0] = 100.0
    for i in range(1, len(days)):
        c[i] = 100 + phi * (c[i - 1] - 100) + rng.normal(0, 1)
    pn = pd.DataFrame({"date": days, "symbol": s, "close": c})
    f = pn.merge(P.lagged_closes(pn), on=["date", "symbol"])
    f["y_ret_1d"] = f["close"].shift(-1) / f["close"] - 1
    f["end_1d"] = f["date"].shift(-1)
    frames.append(f)
rows = pd.concat(frames, ignore_index=True)
rows = rows[rows["y_ret_1d"].notna()].reset_index(drop=True)
df = P.forecasts(rows, fit_lgbm=False)
check(sorted(df["date"].dt.year.unique()) == [2020, 2021] and not df.duplicated(["date", "symbol"]).any(), "only test years are forecast, once per stock-day")
check(np.allclose(df["persistence"], df["close"]), "persistence is exactly today's close")
check(np.allclose(df["actual"], df["close"] * (1 + df["y_ret_1d"])), "the actual next price is rebuilt from the label")
a = df[df.symbol == "BBB"]
e_ar, e_p = (a["ar5"] - a["actual"]).abs().mean(), (a["persistence"] - a["actual"]).abs().mean()
check(e_ar < e_p, f"where prices really mean-revert, AR(5) beats persistence ({e_ar:.3f} < {e_p:.3f}): the model can learn when there is something to learn")
r2 = rows.copy(); late = r2["date"] >= "2021-01-01"; r2.loc[late, "y_ret_1d"] = r2.loc[late, "y_ret_1d"] + 0.5
d2 = P.forecasts(r2, fit_lgbm=False)
m = df.merge(d2, on=["date", "symbol"], suffixes=("", "_2"))
check(np.allclose(m["ar5"], m["ar5_2"]), "altering 2021's outcomes changes no 2020 or 2021 forecast")

# ---- metrics ------------------------------------------------------------------------------
toy = pd.DataFrame({"date": pd.Timestamp("2020-01-02"), "symbol": list("AB") * 2, "close": [100.0, 50.0, 100.0, 50.0],
                    "y_ret_1d": [0.02, -0.02, 0.01, 0.04]})
toy["date"] = [pd.Timestamp("2020-01-02")] * 2 + [pd.Timestamp("2020-01-03")] * 2
toy["actual"] = toy["close"] * (1 + toy["y_ret_1d"])
toy["persistence"] = toy["close"]; toy["perfect"] = toy["actual"]; toy["wrong"] = toy["close"] * (1 - toy["y_ret_1d"])
pm = P.price_metrics(toy, "persistence")
check(abs(pm["mape"] - np.mean([0.02 / 1.02, 0.02 / 0.98, 0.01 / 1.01, 0.04 / 1.04])) < 1e-12, "MAPE = mean |forecast - actual| / actual")
check(P.price_metrics(toy, "perfect")["mape"] == 0 and P.price_metrics(toy, "perfect")["r2_median"] == 1, "a perfect forecast: MAPE 0, R-squared 1")
dp = P.direction_metrics(toy, "persistence")
check(dp["share_called"] == 0 and np.isnan(dp["direction_accuracy"]) and np.isnan(dp["per_day_auc"]), "persistence makes no direction call and has no AUC")
check(P.direction_metrics(toy, "perfect")["direction_accuracy"] == 1.0 and P.direction_metrics(toy, "wrong")["direction_accuracy"] == 0.0,
      "direction accuracy is 1 for a forecast that is always on the right side, 0 for one always on the wrong side")
check(abs(P.price_metrics(toy, "wrong")["mape"] - 2 * pm["mape"]) < 0.002, "a forecast that is always wrong about direction has only twice persistence's tiny error")

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
