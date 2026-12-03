"""Checks for combine.py (E7). Synthetic data only; writes nothing. PASS/FAIL per line, exit 0/1."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

os.chdir(Path(__file__).resolve().parent)
import combine as C  # noqa: E402

results = []


def check(ok, msg):
    results.append(bool(ok)); print(("PASS " if ok else "FAIL ") + msg)


def raises(fn) -> bool:
    try:
        fn()
    except ValueError:
        return True
    return False


# ---- rank_average -------------------------------------------------------------------------
df = pd.DataFrame({
    "date": pd.to_datetime(["2020-01-02"] * 4 + ["2020-01-03"] * 4),
    "symbol": list("ABCD") * 2,
    "a": [0.1, 0.2, 0.3, 0.4, 0.9, 0.8, 0.7, 0.6],
    "b": [40.0, 30.0, 20.0, 10.0, 1.0, 2.0, 3.0, 4.0],
})
ra = C.rank_average(df, ["a"])
check(np.allclose(ra.to_numpy(), [0.25, 0.5, 0.75, 1.0, 1.0, 0.75, 0.5, 0.25]), "one input: the within-day percentile rank, each day ranked on its own")
rab = C.rank_average(df, ["a", "b"])
check(np.allclose(rab[:4], 0.625) and np.allclose(rab[4:], 0.625), "two exactly opposite rankings average to a constant: no ranking left")
check(np.allclose(C.rank_average(df, ["a", "a"]), ra), "averaging a score with itself returns its own ranking")
mono = df.assign(a=np.exp(5 * df["a"]), b=df["b"] ** 3)
check(np.allclose(C.rank_average(mono, ["a", "b"]), rab), "unchanged under any increasing transform of an input: only ranks matter, not spread")
scaled = df.assign(b=df["b"] * 1e6)
check(np.allclose(C.rank_average(scaled, ["a", "b"]), rab), "an input with a huge spread does not dominate")
later = df.copy(); later.loc[later["date"] == "2020-01-03", "a"] = [5, 1, 7, 3]
check(np.allclose(C.rank_average(later, ["a", "b"])[:4], rab[:4]), "one day's combined score does not change when another day's inputs do")
three = df.assign(c=[1, 2, 3, 4, 1, 2, 3, 4])
r3 = C.rank_average(three, ["a", "b", "c"])
check(np.allclose(r3[:4], (np.array([1, 2, 3, 4]) / 4 + np.array([4, 3, 2, 1]) / 4 + np.array([1, 2, 3, 4]) / 4) / 3), "three inputs: equal weights of one third")
shuffled = three.sample(frac=1.0, random_state=1)
check(np.allclose(C.rank_average(shuffled, ["a", "b", "c"]).sort_index(), r3), "row order does not matter")
check(C.COMBOS == {"combo3": ["cnn", "lgbm", "reversal"], "combo2": ["lgbm", "reversal"], "combo3p": ["cnn_paper", "lgbm", "reversal"]},
      "the three prespecified combinations and no other")
check(abs(C.ALPHA - 0.05 / 3) < 1e-15 and sum(c for _, _, c in C.COMPARISONS) == 3, "three comparisons carry a claim; the bar is 0.05 / 3")

# ---- scoring on a synthetic panel -----------------------------------------------------------
rng = np.random.default_rng(0)
days = pd.bdate_range("2020-01-01", "2021-12-31")
n = 40
frames = []
for d in days:
    signal = rng.normal(size=n)
    y = (signal + rng.normal(size=n) > 0).astype(int)
    frames.append(pd.DataFrame({"date": d, "symbol": [f"S{i}" for i in range(n)], "y": y,
                                "good1": signal + rng.normal(scale=3, size=n), "good2": signal + rng.normal(scale=3, size=n),
                                "noise": rng.normal(size=n)}))
P = pd.concat(frames, ignore_index=True)
P["avg2"] = C.rank_average(P, ["good1", "good2"])
P["avg3"] = C.rank_average(P, ["good1", "good2", "noise"])
res, series = C.direction_rows(P, ["good1", "good2", "noise", "avg2", "avg3"])
o = res[res.scope == "overall"].set_index("approach")["per_day_auc"]
check(o["avg2"] > max(o["good1"], o["good2"]), f"two independent skilful scores average to a better one ({o['good1']:.3f}, {o['good2']:.3f} -> {o['avg2']:.3f})")
check(o["avg3"] < o["avg2"], f"adding a pure-noise score dilutes the average ({o['avg2']:.3f} -> {o['avg3']:.3f})")
check(abs(o["noise"] - 0.5) < 0.01, f"a pure-noise score sits at 0.5 ({o['noise']:.3f})")
check(set(res["scope"]) == {"overall", "2020", "2021"} and len(res) == 15, "direction table: overall and one row per year for every column")
check(list(res.columns) == ["approach", "scope", "n_days", "n_rows", "per_day_auc", "lo", "hi", "p_vs_0.5", "clears_0.5", "pooled_auc"],
      "direction table has the evaluator's columns")
import evaluate  # noqa: E402
want = evaluate.t_interval(evaluate.daily_series(P, "good1"), 0.5, evaluate.LAG)
got = res[(res.approach == "good1") & (res.scope == "overall")].iloc[0]
check(got["per_day_auc"] == want["mean"] and got["lo"] == want["lo"] and got["hi"] == want["hi"], "the interval is the standing evaluator's, to the last digit")

# ---- the input check ------------------------------------------------------------------------
old = C.RECORDED
C.RECORDED = {"t1.csv": {"g1": "good1", "g2": "good2"}, "t2.csv": {"nz": "noise"}}
rec1 = res[res.approach.isin(["good1", "good2"])].replace({"approach": {"good1": "g1", "good2": "g2"}})
rec2 = res[res.approach == "noise"].replace({"approach": {"noise": "nz"}})
check(C.check_inputs(res, {"t1.csv": rec1, "t2.csv": rec2}) == 0.0, "input check passes when the recomputed AUCs equal the recorded tables")
bad = rec1.copy(); bad.iloc[1, bad.columns.get_loc("per_day_auc")] += 1e-9
check(raises(lambda: C.check_inputs(res, {"t1.csv": bad, "t2.csv": rec2})), "input check stops on a difference of 1e-9 in one year of one input")
check(raises(lambda: C.check_inputs(res, {"t1.csv": rec1[rec1.scope != "2021"], "t2.csv": rec2})), "input check stops when a scope is missing")
check(raises(lambda: C.check_inputs(res, {"t1.csv": rec1, "t2.csv": rec2.assign(n_rows=rec2["n_rows"] + 1)})), "input check stops when the row counts differ")
nanrec = rec1.copy(); nanrec.iloc[0, nanrec.columns.get_loc("per_day_auc")] = np.nan
check(raises(lambda: C.check_inputs(res, {"t1.csv": nanrec, "t2.csv": rec2})), "input check stops on a NaN")
C.RECORDED = old

# ---- paired differences and the verdict rule -------------------------------------------------
oldc = C.COMPARISONS
C.COMPARISONS = [("avg2", "good1", True), ("avg3", "avg2", True), ("avg2", "avg2", True), ("noise", "avg2", False)]
pr = C.paired_rows(series, [2020, 2021])
po = pr[pr.scope == "overall"].set_index("comparison")
check(abs(po.at["avg2 - good1", "mean_diff"] - (o["avg2"] - o["good1"])) < 1e-12, "paired mean equals the difference of the two per-day means")
check(po.at["avg2 - good1", "below_alpha"] and C.verdict(po.loc["avg2 - good1"]) == "better", "a clear positive difference reads 'better'")
check(po.at["avg3 - avg2", "below_alpha"] and C.verdict(po.loc["avg3 - avg2"]) == "worse", "a clear negative difference reads 'worse'")
check(po.at["avg2 - avg2", "mean_diff"] == 0 and C.verdict(po.loc["avg2 - avg2"]) == "not distinguishable", "no difference reads 'not distinguishable'")
check(not po.at["noise - avg2", "below_alpha"] and po.at["noise - avg2", "p_vs_0"] < 1e-6, "a description-only comparison never carries a claim, whatever its p-value")
row = {"below_alpha": False, "mean_diff": 0.004}
check(C.verdict(row) == "not distinguishable", "p between 0.0167 and 0.05 is 'not distinguishable' by the prespecified bar")
C.COMPARISONS = oldc

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
