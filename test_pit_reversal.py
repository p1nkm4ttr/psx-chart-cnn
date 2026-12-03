"""Checks for pit_reversal.py (E6). Synthetic data only; writes nothing. PASS/FAIL per line, exit 0/1."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

os.chdir(Path(__file__).resolve().parent)
import pit_backtest as PB  # noqa: E402
import pit_reversal as P  # noqa: E402

results = []


def check(ok, msg):
    results.append(bool(ok)); print(("PASS " if ok else "FAIL ") + msg)


def raises(fn) -> bool:
    try:
        fn()
    except ValueError:
        return True
    return False


# ---- the signal -------------------------------------------------------------------------
feat = pd.DataFrame({
    "date": pd.to_datetime(["2019-12-31"] * 4 + ["2020-01-02"] * 4 + ["2020-01-03"] * 5),
    "symbol": list("ABCD") + list("ABCD") + list("ABCDE"),
    "ret_5d": [0.1, 0.2, 0.3, 0.4, -0.20, 0.05, 0.10, 0.30, 0.02, 0.02, -0.07, np.nan, 0.09],
    "ret_21d": [0.1, 0.2, 0.3, 0.4, -0.20, 0.05, 0.10, 0.30, 0.02, 0.02, -0.07, 0.50, 0.09],
})
pr = P.reversal_probs(feat)
check(pr["date"].min() == pd.Timestamp("2020-01-02"), "rows before 2020 are not scored")
check(len(pr) == 8 and not ((pr["date"] == "2020-01-03") & (pr["symbol"] == "D")).any(), "a row with no ret_5d is dropped, not ranked")
d1 = pr[pr["date"] == "2020-01-02"].set_index("symbol")["prob_up"]
check(d1.idxmax() == "A" and d1.idxmin() == "D", "the day's largest five-day loser scores highest, its largest gainer lowest")
check(np.allclose(d1.reindex(list("ABCD")).to_numpy(), [0.75, 0.5, 0.25, 0.0]), "score = 1 - percentile rank (4 names: 0.75, 0.50, 0.25, 0.00)")
check(int((d1 > 0.5).sum()) == 1 and int((d1 >= 0.5).sum()) == 2, "the 0.50 gate is strict: of 4 names only the largest loser clears it")
d2 = pr[pr["date"] == "2020-01-03"].set_index("symbol")["prob_up"]
check(d2["A"] == d2["B"], "tied five-day returns get the same score")
mom = PB.momentum_probs(feat.assign(ret_21d=feat["ret_5d"]))
m = pr.merge(mom, on=["date", "symbol"], suffixes=("_rev", "_mom"))
check(len(m) == len(pr) and np.allclose(m["prob_up_rev"] + m["prob_up_mom"], 1.0),
      "on the same column the reversal score is exactly 1 - pit_backtest.momentum_probs")
check(list(pr.columns) == ["date", "symbol", "prob_up"], "output has the columns simulate reads")
before = P.reversal_probs(feat)
later = feat.copy(); later.loc[later["date"] == "2020-01-03", "ret_5d"] = [9, 8, 7, 6, 5]
after = P.reversal_probs(later)
check(before[before["date"] == "2020-01-02"].equals(after[after["date"] == "2020-01-02"]), "a day's scores do not change when a later day's returns do")

# ---- turnover, label, aggregation -------------------------------------------------------
eq = pd.Series(np.full(501, 2_000_000.0))
check(abs(P.turnover_per_year(8_000_000.0, eq) - 2.0) < 1e-12, "turnover: 8m traded on 2m mean equity over 2 years = 2.0x a year")
check(P.label(1.5, 3.0, 3.79) == "FRAGILE" and P.label(1.5, 2.5, 3.79) == "MIXED" and P.label(4.0, 1.5, 3.79) == "ROBUST"
      and P.label(4.0, 2.5, 3.79) == "MIXED", "label rule: spread >= 3 FRAGILE; above the index with spread < 2 ROBUST; else MIXED")
a = P.agg("x", "5", pd.Series([1.0, 2.0, 4.0, 0.5, 3.0]), 2.5, pd.Series([0.1, 0.2, 0.3, 0.0, 0.4]), pd.Series(["-50.0%", "-60.0%", "-40.0%", "-70.0%", "-55.0%"]))
check(a["median_multiple"] == 2.0 and a["beat_index"] == 2 and a["spread"] == 8.0 and a["label"] == "FRAGILE"
      and abs(a["max_dd_median"] + 0.55) < 1e-12 and np.isnan(a["turnover_per_year_median"]),
      "summary row: median, beat count, spread, label, drawdown median; turnover NaN when not given")

# ---- check A ----------------------------------------------------------------------------
record = pd.DataFrame({"variant": [P.MOMENTUM] * 5 + ["PIT incumbent 5d+hyst"] * 5, "offset": list(range(5)) * 2,
                       "pr_multiple": [0.9, 2.0, 3.2, 2.3, 1.07] + [1.0] * 5, "multiple_full": [0.7, 1.6, 2.1, 1.6, 0.9] + [1.0] * 5})
mine = [{"offset": o, "pr_multiple": p, "multiple_full": f} for o, p, f in zip(range(5), [0.9, 2.0, 3.2, 2.3, 1.07], [0.7, 1.6, 2.1, 1.6, 0.9])]
check(P.check_momentum(mine, record) == 0.0, "check A passes when the five momentum phases equal the record")
off = [dict(r) for r in mine]; off[3]["pr_multiple"] *= 1 + 1e-6
check(raises(lambda: P.check_momentum(off, record)), "check A stops on a relative difference of 1e-6 in one phase")
check(raises(lambda: P.check_momentum(mine[:4], record)), "check A stops when a phase is missing")
nan = [dict(r) for r in mine]; nan[0]["multiple_full"] = float("nan")
check(raises(lambda: P.check_momentum(nan, record)), "check A stops on a NaN multiple")

# ---- check B ----------------------------------------------------------------------------
e2c = feat[feat["symbol"].isin(list("ABC"))][["date", "symbol", "ret_5d"]]
n, worst = P.check_ret5d(feat, e2c)
check(n == 9 and worst == 0.0, "check B passes on identical shared rows and counts them (9)")
bad = e2c.copy(); bad.iloc[2, bad.columns.get_loc("ret_5d")] += 1e-6
check(raises(lambda: P.check_ret5d(feat, bad)), "check B stops when one shared ret_5d differs by 1e-6")
check(raises(lambda: P.check_ret5d(feat, e2c.assign(symbol="ZZZ"))), "check B stops when no stock-day is shared")

# ---- entries and the flagged-move audit ---------------------------------------------------
S = pd.bdate_range("2021-03-01", periods=12)
log = ([{"date": S[i], "symbol": "AAA", "weight": 0.3} for i in (2, 3, 4)] + [{"date": S[i], "symbol": "AAA", "weight": 0.3} for i in (8, 9)]
       + [{"date": S[6], "symbol": "BBB", "weight": 0.3}] + [{"date": S[i], "symbol": "CCC", "weight": 0.3} for i in (9, 10, 11)])
ent = P.entries(log, S)
got = sorted((r.symbol, r.entry_date, r.signal_date) for r in ent.itertuples())
check(got == [("AAA", S[2], S[1]), ("AAA", S[8], S[7]), ("BBB", S[6], S[5]), ("CCC", S[9], S[8])],
      "entries: one per unbroken holding spell, with the trade day and the signal day before it")
check(len(P.entries([], S)) == 0, "entries: an empty log gives no entries")
acts = pd.DataFrame([
    ("AAA", S[1], "unknown", -0.22),    # on the signal day of AAA's first entry: flagged
    ("AAA", S[2], "unknown", -0.18),    # on the entry day itself: after the signal, not flagged for that entry
    ("BBB", S[1], "unknown", -0.30),    # signal day S[5], window S[1]..S[5]: flagged (the earliest day that counts)
    ("CCC", S[3], "unknown", -0.40),    # signal day S[8], window S[4]..S[8]: one session too early
    ("CCC", S[8], "bonus", -0.25),      # a known action, adjusted by the cleaner: never flagged
    ("DDD", S[5], "unknown", -0.50),    # never entered
], columns=["symbol", "ex_date", "kind", "raw_return"])
fl = P.entries_after_flag(ent, acts, S)
got = sorted((r.symbol, pd.Timestamp(r.entry_date), pd.Timestamp(r.ex_date)) for r in fl.itertuples())
check(got == [("AAA", S[2], S[1]), ("BBB", S[6], S[1])], "flag: an unverified move in the five sessions ending on the signal day, and only that")
check(not fl["verified_universe"].any(), "flag: names outside the letter-verified 56 are marked as such")
members = pd.DataFrame({"symbol": ["AAA", "BBB", "CCC"], "start": [pd.Timestamp("2020-01-01")] * 3, "end": [pd.Timestamp("2099-12-31")] * 3})
full = acts.assign(prev_close=100.0, open_after=80.0, factor=1.25, source="scan")
aud, h = P.audit({o: log for o in P.OFFSETS}, members, full, S)
check(len(aud) == 5 and (aud["n_entries"] == 4).all() and (aud["n_entries_after_flag"] == 2).all() and np.allclose(aud["share_entries_after_flag"], 0.5),
      "audit: one row per phase with entries and flagged entries counted (4 and 2)")
# held events: AAA held at S[2] close takes nothing dated S[2]; no log row sits at the close before any flagged ex-date except CCC S[3]? (CCC not held then)
check((aud["n_held_events"] == 0).all() and len(h) == 5 * len(log) and list(h.columns) == ["variant", "offset", "date", "symbol", "weight"],
      "audit: no held name sat through a flagged move here; holdings log has the columns pit_coverage reads")
held_case = log + [{"date": S[7], "symbol": "DDD", "weight": 0.25}]
acts2 = pd.concat([full, pd.DataFrame([("DDD", S[8], "unknown", -0.20, 100.0, 80.0, 1.25, "scan")],
                                      columns=["symbol", "ex_date", "kind", "raw_return", "prev_close", "open_after", "factor", "source"])], ignore_index=True)
members2 = pd.concat([members, pd.DataFrame({"symbol": ["DDD"], "start": [pd.Timestamp("2020-01-01")], "end": [pd.Timestamp("2099-12-31")]})])
aud2, _ = P.audit({o: held_case for o in P.OFFSETS}, members2, acts2, S)
check((aud2["n_held_events"] == 1).all() and np.allclose(aud2["held_sum_hit"], 0.25 * -0.20),
      "audit: a name held at the close before a flagged move is counted with weight x return (-5.0%)")

print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
