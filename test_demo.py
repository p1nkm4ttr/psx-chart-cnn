"""Checks for demo.py (D1): the rules that choose the day and the example stocks. Synthetic data; writes nothing."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

os.chdir(Path(__file__).resolve().parent)
import demo as D  # noqa: E402
import render_images as R  # noqa: E402

results = []


def check(ok, msg):
    results.append(bool(ok)); print(("PASS " if ok else "FAIL ") + msg)


# ---- the day rule ---------------------------------------------------------------------
days = pd.date_range("2024-01-01", periods=5)
base = {m: [0.40, 0.50, 0.60, 0.50, 0.50] for m in D.MODELS}
table = pd.DataFrame(base, index=days)
table.loc[days[1], "cnn"] = 0.58          # day 1 is off its average on one model; days 3 and 4 are exactly average
day, dist = D.typical_day(table)
check(day == days[3], f"the day closest to every model's average is chosen, earliest on ties ({day.date()})")
check(dist[days[0]] > dist[days[1]] > dist[days[3]] and dist[days[3]] == dist[days[4]], "distance grows with departure from the averages")

# ---- day_table: thin days and one-class days are left out -------------------------------
rng = np.random.default_rng(0)
frames = []
for d, n, both in [(days[0], 55, True), (days[1], 30, True), (days[2], 55, False)]:
    f = pd.DataFrame({"date": d, "symbol": [f"S{i}" for i in range(n)], "y": (rng.random(n) > 0.5).astype(int) if both else 1})
    for m in D.MODELS:
        f[m] = rng.random(n)
    frames.append(f)
t = D.day_table(pd.concat(frames, ignore_index=True))
check(list(t.index) == [days[0]], "days with fewer than 50 stocks or a single class are not candidates")

# ---- ranks and example stocks -----------------------------------------------------------
dayf = pd.DataFrame({"symbol": list("ABCDE"), "y_ret_5d": [0.05, -0.08, 0.01, 0.02, -0.01]})
scores = {"cnn": [5, 4, 3, 2, 1], "lgbm": [1, 2, 3, 4, 5], "momentum": [9, 1, 2, 3, 4],
          "histmean": [1, 9, 2, 3, 4], "ar1": [1, 9, 2, 3, 4], "reversal": [1, 2, 9, 3, 4]}
for m, v in scores.items():
    dayf[m] = v
rk = D.ranks(dayf)
check(rk.loc[0, "cnn"] == 1 and rk.loc[4, "cnn"] == 5 and rk.loc[4, "lgbm"] == 1, "rank 1 is the highest score")
ex = dict(D.example_stocks(dayf, rk))
check(list(ex) == ["A", "E", "B", "C"], f"example stocks: each model's top pick, then the widest CNN-LightGBM gap, riser and faller, merged ({list(ex)})")
check("Chart-image CNN's top pick" in ex["A"] and "largest riser" in ex["A"] and "disagree most" in ex["A"], "a stock chosen for several reasons lists them all")
check("largest faller" in ex["B"] and "Historical mean" in ex["B"] and "AR(1)" in ex["B"], "two models sharing a top pick give one card")

# ---- occlusion geometry -----------------------------------------------------------------
img = np.full((R.H, R.W), 255, dtype=np.uint8)
out = {}
for name, (rs, cs) in D.OCCLUSIONS.items():
    v = img.copy(); v[rs, cs] = 0; out[name] = v
check((out["no volume"][R.VOL_TOP:] == 0).all() and (out["no volume"][:R.VOL_TOP] == 255).all(), "no volume blanks rows 52-63 and nothing else")
check((out["older 10 days blanked"][:, :30] == 0).all() and (out["older 10 days blanked"][:, 30:] == 255).all(), "older ten days = columns 0-29")
check((out["recent 10 days blanked"][:, 30:] == 0).all() and (out["recent 10 days blanked"][:, :30] == 255).all(), "recent ten days = columns 30-59")
check(sum(len(v) for v in D.FAMILIES.values()) == 28 and len(set(sum(D.FAMILIES.values(), []))) == 28, "the six feature families cover the 28 features once each")

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
