"""Checks for the volatility extension (E5): har_rv.py, run_cnn_vol.py, evaluate_vol.py. Synthetic data; writes nothing."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

os.chdir(Path(__file__).resolve().parent)
import cnn  # noqa: E402
import evaluate_vol as EV  # noqa: E402
import har_rv as H  # noqa: E402
import run_cnn_vol as RV  # noqa: E402

results = []


def check(ok, msg):
    results.append(bool(ok)); print(("PASS " if ok else "FAIL ") + msg)


# ---- HAR components against a hand-computed series ----------------------------------------
rng = np.random.default_rng(0)
days = pd.bdate_range("2017-01-02", "2021-12-31")
close = 100 * np.cumprod(1 + rng.normal(0, 0.02, len(days)))
panel = pd.DataFrame({"date": days, "symbol": "AAA", "close": close})
c = H.components(panel).set_index("date")
r = pd.Series(close).pct_change().to_numpy()
k = 300
check(abs(c["har_d"].iloc[k] - abs(r[k])) < 1e-12, "daily component = |r(t)|")
check(abs(c["har_w"].iloc[k] - np.sqrt((r[k - 4:k + 1] ** 2).mean())) < 1e-12, "weekly component = sqrt(mean r^2 over the last 5 sessions)")
check(abs(c["har_m"].iloc[k] - np.sqrt((r[k - 21:k + 1] ** 2).mean())) < 1e-12, "monthly component = sqrt(mean r^2 over the last 22 sessions)")
cut = H.components(panel.iloc[:k + 1]).set_index("date")
check(np.allclose(cut.iloc[k][H.COMPONENTS].astype(float), c.iloc[k][H.COMPONENTS].astype(float)), "components at day t are unchanged when the history is cut at t")
check(c["har_m"].iloc[:22].isna().all() and c["har_m"].iloc[22:].notna().all(), "the monthly component needs 22 returns and has no gaps after that")

# ---- OLS and the walk-forward fit ---------------------------------------------------------
X = rng.random((500, 3)) * 0.05
b = H.fit(X, 0.002 + X @ np.array([0.1, 0.3, 0.5]))
check(np.allclose(b, [0.002, 0.1, 0.3, 0.5]), f"OLS recovers the coefficients ({np.round(b, 4).tolist()})")
frames = []
for s in ("AAA", "BBB"):
    cl = 50 * np.cumprod(1 + rng.normal(0, 0.02, len(days)))
    cc = H.components(pd.DataFrame({"date": days, "symbol": s, "close": cl}))
    frames.append(cc)
rows = pd.concat(frames, ignore_index=True).dropna().reset_index(drop=True)
rows["y_vol_5d"] = 0.001 + 0.2 * rows["har_d"] + 0.3 * rows["har_w"] + 0.4 * rows["har_m"]
rows["end_5d"] = rows.groupby("symbol")["date"].shift(-5)
rows = rows[rows["end_5d"].notna()].reset_index(drop=True)
sc, coefs = H.scores(rows)
check(sorted(sc["date"].dt.year.unique()) == [2020, 2021] and not sc.duplicated(["date", "symbol"]).any(), "HAR forecasts cover the test years once per stock-day")
check(np.allclose(coefs[["b0", "b_d", "b_w", "b_m"]].to_numpy(), [[0.001, 0.2, 0.3, 0.4]] * 2), "each fold's pooled regression recovers the true coefficients")
m = sc.merge(rows, on=["date", "symbol"])
check(np.allclose(m["score"], m["y_vol_5d"]), "the forecast is the fitted value")
r2 = rows.copy(); late = r2["date"] >= "2021-01-01"; r2.loc[late, "y_vol_5d"] += 1.0
_, coefs2 = H.scores(r2)
check(np.allclose(coefs[["b0", "b_d", "b_w", "b_m"]].to_numpy(), coefs2[["b0", "b_d", "b_w", "b_m"]].to_numpy()), "altering rows dated in 2021 changes neither the 2020 nor the 2021 fold's coefficients")

# ---- the regression network and its training ------------------------------------------------
net = cnn.JKXNet(n_out=1)
check(cnn.count_parameters(net) == cnn.VOL_EXPECTED_PARAMS == 738_689, f"regression network: {cnn.count_parameters(net):,} parameters == 738,689")
check(tuple(net(torch.rand(3, 1, 64, 60)).shape) == (3, 1), "one output per image")
check(cnn.count_parameters(cnn.JKXNet()) == cnn.EXPECTED_PARAMS, "the direction network is unchanged (861,570)")
y = np.array([0.01, 0.02, 0.04, 0.08, 0.5, 0.9])
z = RV.transform(y)
check(np.allclose(z, np.log(y + 0.001)) and np.all(np.diff(z) > 0), "target = log(y_vol_5d + 0.001), order preserved")
zs, mu, sd = RV.standardise(z, np.array([0, 1, 2, 3]))
check(abs(zs[:4].mean()) < 1e-12 and abs(zs[:4].std() - 1) < 1e-12 and abs(mu - z[:4].mean()) < 1e-12, "standardisation uses the fit rows' mean and sd only")
zs2, mu2, _ = RV.standardise(np.append(z[:4], [9.0, -9.0]), np.array([0, 1, 2, 3]))
check(mu2 == mu and np.allclose(zs2[:4], zs[:4]), "values outside the fit rows do not move the standardisation")
x8 = torch.randint(0, 2, (24, 64, 60), dtype=torch.uint8) * 255
tt = torch.randn(24)
fit_i, val_i = np.arange(16), np.arange(16, 24)
n1, i1 = RV.train_one(x8, tt, fit_i, val_i, 0, torch.device("cpu"), log=lambda s: None, max_epochs=3)
n2, i2 = RV.train_one(x8, tt, fit_i, val_i, 0, torch.device("cpu"), log=lambda s: None, max_epochs=3)
check(all(torch.equal(a, b) for a, b in zip(n1.state_dict().values(), n2.state_dict().values())) and i1["best_val_loss"] == i2["best_val_loss"],
      "training is deterministic per seed")
check(1 <= i1["best_epoch"] <= i1["epochs_run"] <= 3 and np.isfinite(i1["best_val_loss"]), "early stopping bookkeeping is sane")
p = RV.predict(n1, x8, np.arange(24))
check(p.shape == (24,) and np.isfinite(p).all() and abs(RV.mean_loss(n1, x8, tt, val_i) - float(((torch.as_tensor(p[16:], dtype=torch.float32) - tt[16:]) ** 2).mean())) < 1e-5,
      "predict and mean_loss agree on the validation rows")

# ---- the daily statistic ------------------------------------------------------------------
check(abs(EV.day_spearman(pd.Series([1, 2, 3, 4]), pd.Series([10, 20, 30, 40])) - 1) < 1e-12, "same order: rank correlation +1")
check(abs(EV.day_spearman(pd.Series([1, 2, 3, 4]), pd.Series([4, 3, 2, 1])) + 1) < 1e-12, "reverse order: -1")
check(abs(EV.day_spearman(pd.Series([1, 2, 3, 4]), pd.Series([1, 4, 9, 100])) - 1) < 1e-12, "only the order counts, not the size")
check(np.isnan(EV.day_spearman(pd.Series([1, 2, 3]), pd.Series([5, 5, 5]))), "a constant forecast gives no value for the day")

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
