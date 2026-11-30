"""Checks for fin_benchmarks.py (E2c). Synthetic data only; writes nothing. PASS/FAIL per line, exit 0/1."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

os.chdir(Path(__file__).resolve().parent)
import fin_benchmarks as F  # noqa: E402

results = []


def check(ok, msg):
    results.append(bool(ok)); print(("PASS " if ok else "FAIL ") + msg)


# ---- ols ------------------------------------------------------------------------------
rng = np.random.default_rng(0)
x = rng.normal(0, 0.05, 500)
a, b = F.ols(x, 0.01 - 0.2 * x)
check(abs(a - 0.01) < 1e-12 and abs(b + 0.2) < 1e-12, f"ols recovers a = 0.01, b = -0.2 exactly ({a:.6f}, {b:.6f})")
a, b = F.ols(np.full(50, 0.03), rng.normal(0.002, 0.01, 50))
check(b == 0.0 and np.isfinite(a), "constant regressor: slope 0, intercept = mean of y")
check(F.ols([], []) == (0.0, 0.0), "empty input does not crash")

# ---- a synthetic panel with known coefficients ------------------------------------------
days = pd.bdate_range("2017-01-02", "2021-12-31")
TRUE = {"AAA": (0.004, -0.30), "BBB": (-0.002, 0.10), "LATE": (0.010, 0.50)}
frames = []
for s, (a_s, b_s) in TRUE.items():
    d = days if s != "LATE" else days[days >= "2019-11-01"]       # LATE: about 40 rows before 2020
    r = rng.normal(0, 0.04, len(d))
    frames.append(pd.DataFrame({"date": d, "symbol": s, "ret_5d": r, "y_ret_5d": a_s + b_s * r}))
feat = pd.concat(frames, ignore_index=True)
feat["end_5d"] = feat.groupby("symbol")["date"].shift(-5)
feat = feat[feat["end_5d"].notna()].reset_index(drop=True)
feat["y_dir_5d"] = (feat["y_ret_5d"] > 0).astype(float)

sc, coefs = F.scores(feat)
check(set(sc.columns) == {"date", "symbol", "histmean", "ar1", "reversal"} and not sc.duplicated(["date", "symbol"]).any(),
      "scores: one row per test stock-day with the three models")
check(sorted(sc["date"].dt.year.unique()) == [2020, 2021], "only test-year rows are scored")
c20 = coefs[coefs.year == 2020].set_index("symbol")
check(all(abs(c20.loc[s, "a"] - TRUE[s][0]) < 1e-10 and abs(c20.loc[s, "b"] - TRUE[s][1]) < 1e-10 for s in ("AAA", "BBB")),
      "per-stock AR(1) recovers each stock's own a and b")
check(bool(c20.loc["LATE", "pooled"]) and c20.loc["LATE", "n_train"] < F.MIN_ROWS and not c20.loc["AAA", "pooled"],
      f"a stock with fewer than {F.MIN_ROWS} training rows takes the pooled coefficients ({int(c20.loc['LATE', 'n_train'])} rows)")
c21 = coefs[coefs.year == 2021].set_index("symbol")
check(not bool(c21.loc["LATE", "pooled"]) and abs(c21.loc["LATE", "b"] - 0.5) < 1e-10, "the same stock gets its own coefficients once it has enough history")
m = sc.merge(feat[["date", "symbol", "ret_5d"]], on=["date", "symbol"])
aa = m[(m.symbol == "AAA") & (m.date.dt.year == 2020)]
check(np.allclose(aa["ar1"], 0.004 - 0.30 * aa["ret_5d"]), "ar1 score = a + b * ret_5d(t)")
check(np.allclose(aa["histmean"], c20.loc["AAA", "mean"]) and aa["histmean"].nunique() == 1, "histmean is one number per stock per fold")

# ---- no lookahead ---------------------------------------------------------------------
f2 = feat.copy()
late = f2["date"] >= "2021-01-01"
f2.loc[late, "y_ret_5d"] = f2.loc[late, "y_ret_5d"] + 5.0
f2.loc[late, "ret_5d"] = f2.loc[late, "ret_5d"] * -3.0
_, coefs2 = F.scores(f2)
k = ["year", "symbol"]
cmp = coefs.merge(coefs2, on=k, suffixes=("", "_2"))
check(np.allclose(cmp["a"], cmp["a_2"]) and np.allclose(cmp["b"], cmp["b_2"]) and np.allclose(cmp["mean"], cmp["mean_2"]),
      "changing everything dated in 2021 leaves the 2020 and 2021 folds' coefficients unchanged")
f3 = feat.copy()
f3.loc[f3["date"] >= "2019-12-25", "y_ret_5d"] += 5.0          # inside the 5-session embargo before 2020
_, coefs3 = F.scores(f3)
c3 = coefs3[coefs3.year == 2020].set_index("symbol")
check(abs(c3.loc["AAA", "a"] - c20.loc["AAA", "a"]) < 1e-12, "rows inside the embargo before a test year do not enter that fold's fit")

# ---- reversal -------------------------------------------------------------------------
day = pd.DataFrame({"date": pd.Timestamp("2020-06-01"), "symbol": list("ABCD"), "ret_5d": [0.10, -0.05, 0.02, -0.20]})
r = F.reversal_score(day)
check(np.allclose(r.to_numpy(), [0.0, 0.5, 0.25, 0.75]), f"reversal = 1 - percentile rank of ret_5d ({r.round(2).tolist()})")
check(r.idxmax() == 3 and r.idxmin() == 0, "the week's worst performer scores highest, the best lowest")
check(((sc["reversal"] >= 0) & (sc["reversal"] < 1)).all(), "reversal scores lie in [0, 1)")

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
