"""features.py rules on a synthetic 3-symbol panel (review 2026-10-12, findings 2 and 11).

Sections 1-6 touch no files: load_all_clean, data_loader.load_index, config.SECTORS and
load_daily_file.research_calendar are replaced in-process by synthetic versions, so
build_all() and the two leakage tests run entirely on the fabricated panel. Section 7
restores the REAL research_calendar and runs the end-to-end path on throwaway copies
(the synthetic series written as a raw cache in a tempdir, pending.csv / sessions.csv in a
tempdir daily_files dir). Nothing under data/ is read or written.

Checks:
  1. a Tuesday missing from EVERY series but present in the research calendar is flagged
     as a session gap and every label / lookback spanning it is voided (the old
     union-of-observed-dates calendar misses it -- reproduced as the control);
  2. open-based targets equal hand-computed close[t+1]/open[t+1]-1 and close[t+5]/open[t+1]-1;
  3. a bonus ex-date inside the window voids the open-based targets exactly like y_ret_5d;
  4. index rows with NaN opens give NaN open-based targets;
  5. every target has a registered label-end column and label_end_col maps the open twins
     to the same end as their close-based twins;
  6. the project's own mechanical tests (target alignment, truncation invariance incl. the
     target-horizon check) pass on the synthetic panel, and an explicit truncation check on
     the new columns;
  7. the REAL data_loader.research_calendar (not the in-process stand-in), reading throwaway
     copies of the snapshot's calendar files: an open pending day is not a session, an
     accepted one is, build_all() then voids the same rows as section 1 and both mechanical
     tests pass, pit_backtest.build_features voids the same rows, and a sessions.csv row
     written with NO file (n_symbols 0, 'unverified') is not a session while a 'daily files'
     row is and a 'calendar' row is not.

psx_cv (2026-10-20): section 7 was rewritten for the offline loader. The source project's
load_daily_file (pending queue, accept_gap, record_session) is not part of this project; the
same rules are exercised by writing the frozen files' formats directly.
"""
import os, shutil, sys, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = str(Path(__file__).resolve().parent); sys.path.insert(0, ROOT); os.chdir(ROOT)
import config
import features as F
import data_loader as DL
REAL_RESEARCH_CALENDAR = DL.research_calendar     # restored in section 7, after the in-process sections

fails = 0
def check(ok, msg):
    global fails
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok: fails += 1

# ---- synthetic panel ------------------------------------------------------------------
SYMS = ["AAA", "BBB", "CCC"]
cal = pd.bdate_range("2025-01-06", periods=460)          # weekdays only, no holidays
MISSING = pd.Timestamp("2026-03-03")                      # a Tuesday absent from every series
assert MISSING.dayofweek == 1 and MISSING in cal
EXDATE = pd.Timestamp("2026-06-11")                       # bonus ex-date for AAA, well after the gap
assert EXDATE in cal and (cal.get_loc(EXDATE) - cal.get_loc(MISSING)) > 70
rng = np.random.default_rng(7)

def make_symbol(seed_px, exdate=None):
    n = len(cal)
    close = seed_px * np.exp(np.cumsum(rng.normal(0, 0.012, n)))
    open_ = close * (1 + rng.normal(0, 0.004, n))
    high = np.maximum(open_, close) * (1 + abs(rng.normal(0, 0.003, n)))
    low = np.minimum(open_, close) * (1 - abs(rng.normal(0, 0.003, n)))
    vol = rng.integers(100_000, 2_000_000, n).astype(float)
    df = pd.DataFrame({"date": cal, "open": open_, "high": high, "low": low, "close": close,
                       "volume": vol, "ex_date": False})
    if exdate is not None:
        df.loc[df["date"] == exdate, "ex_date"] = True
    return df[df["date"] != MISSING].reset_index(drop=True)   # the Tuesday is in NO series

frames = []
for s, px in zip(SYMS, (50.0, 300.0, 1200.0)):
    d = make_symbol(px, EXDATE if s == "AAA" else None); d["symbol"] = s; frames.append(d)
PANEL = pd.concat(frames, ignore_index=True).sort_values(["symbol", "date"]).reset_index(drop=True)
k = make_symbol(100_000.0); k["open"] = np.nan                 # index: no open, like KSE100 rows
KSE = k.drop(columns="ex_date")
OLD_UNION = pd.DatetimeIndex(sorted(set(PANEL["date"].unique()) | set(KSE["date"])))
RESEARCH = cal                                                 # the accepted gap IS a session

# in-process replacements (nothing on disk is touched)
F.load_all_clean = lambda symbols=None: PANEL.copy()
class _DL:
    @staticmethod
    def load_index(name="KSE100"): return KSE.copy()
    @staticmethod
    def research_calendar(): return RESEARCH
F.data_loader = _DL
F.config.SECTORS = {"AAA": "Banks", "BBB": "Banks", "CCC": "Oil"}

# ---- 1. gap flagged and spanning labels voided ---------------------------------------
aaa = PANEL[PANEL.symbol == "AAA"].drop(columns="symbol")
new = F.build_symbol_features(aaa, KSE, F.exchange_calendar(PANEL, KSE))
old = F.build_symbol_features(aaa, KSE, OLD_UNION)
wed = new.index[new["date"] == MISSING + pd.Timedelta(days=1)][0]   # the Wednesday after the gap
mon = wed - 1
check(bool(new.loc[wed, "session_gap"]) and not bool(new.loc[mon, "session_gap"]),
      "research calendar: Wednesday after the missing Tuesday is flagged as a session gap")
check(not old["session_gap"].any(),
      "control: old union-of-observed-dates calendar flags nothing (finding 11 reproduced)")
check(F.exchange_calendar(PANEL, KSE).equals(RESEARCH) and MISSING in F.exchange_calendar(PANEL, KSE),
      "exchange_calendar = research calendar (contains the accepted gap)")
one_d = ["y_ret_1d", "y_dir_1d", "y_ret_1d_open"]
five_d = ["y_ret_5d", "y_dir_5d", "y_vol_5d", "y_ret_5d_open", "y_dir_5d_open"]
check(new.loc[mon, one_d].isna().all() and new.loc[mon - 1, one_d].notna().all(),
      "1d labels (close and next-open) voided on the row before the gap, kept one row earlier")
check(new.loc[mon - 4:mon, five_d].isna().all().all() and new.loc[mon - 5, five_d].notna().all(),
      "5d labels (close, vol and next-open) voided on the five rows before the gap, kept on the sixth")
check(new.loc[mon - 20:mon, ["y_ret_21d", "y_dir_21d"]].isna().all().all()
      and new.loc[mon - 21, ["y_ret_21d", "y_dir_21d"]].notna().all(),
      "21d labels voided on the 21 rows before the gap")
check(old.loc[mon - 4:mon, five_d].notna().all().all() and old.loc[mon, one_d].notna().all(),
      "control: the same labels are NOT voided under the old calendar")
check(new.loc[wed, "ret_1d"] != new.loc[wed, "ret_1d"] and new.loc[wed + 62, "ret_63d"] != new.loc[wed + 62, "ret_63d"]
      and new.loc[wed + 63, "ret_63d"] == new.loc[wed + 63, "ret_63d"],
      "lookback features whose window contains the gap are blanked (ret_1d at the gap, ret_63d for 63 rows)")

# ---- 2. hand-computed open-based targets ---------------------------------------------
t = 100
c, o = aaa["close"].to_numpy(), aaa["open"].to_numpy()
exp_1d = c[t + 1] / o[t + 1] - 1
exp_5d = c[t + 5] / o[t + 1] - 1
check(np.isclose(new.loc[t, "y_ret_1d_open"], exp_1d) and np.isclose(new.loc[t, "y_ret_5d_open"], exp_5d),
      f"open-based targets equal hand-computed values (1d {exp_1d:+.5f}, 5d {exp_5d:+.5f})")
check(new.loc[t, "y_dir_5d_open"] == float(exp_5d > 0), "y_dir_5d_open is the sign of y_ret_5d_open")
check(not np.isclose(new.loc[t, "y_ret_1d_open"], new.loc[t, "y_ret_1d"]), "open-based differs from close-to-close (entry is open[t+1], not close[t])")
check(np.isclose(new.loc[t, "y_ret_5d"], c[t + 5] / c[t] - 1) and np.isclose(new.loc[t, "y_ret_1d"], c[t + 1] / c[t] - 1),
      "existing close-to-close targets unchanged")

# ---- 3. ex-date inside the window voids the open-based targets ------------------------
ex = new.index[new["date"] == EXDATE][0]
check(new.loc[ex - 1, ["y_ret_1d_open", "y_ret_1d"]].isna().all() and new.loc[ex - 2, ["y_ret_1d_open", "y_ret_1d"]].notna().all(),
      "ex-date at t+1 voids y_ret_1d_open exactly like y_ret_1d")
check(new.loc[ex - 5:ex - 1, ["y_ret_5d_open", "y_dir_5d_open", "y_ret_5d"]].isna().all().all()
      and new.loc[ex - 6, ["y_ret_5d_open", "y_dir_5d_open", "y_ret_5d"]].notna().all()
      and new.loc[ex, ["y_ret_5d_open", "y_ret_5d"]].notna().all(),
      "ex-date anywhere in t+1..t+5 voids y_ret_5d_open / y_dir_5d_open exactly like y_ret_5d (bounded both sides)")
bbb = F.build_symbol_features(PANEL[PANEL.symbol == "BBB"].drop(columns="symbol"), KSE, RESEARCH)
check(bbb.loc[ex - 5:ex - 1, ["y_ret_5d_open", "y_ret_5d"]].notna().all().all(),
      "a symbol without the ex-date keeps its labels on those rows")

# ---- 4. NaN open -> NaN open-based targets -------------------------------------------
idx = F.build_symbol_features(k, KSE, RESEARCH)
check(idx[["y_ret_1d_open", "y_ret_5d_open", "y_dir_5d_open"]].isna().all().all() and idx["y_ret_5d"].notna().sum() > 300,
      "index rows (NaN open) give NaN open-based targets while close-to-close targets remain")

# ---- 5. label-end registry ------------------------------------------------------------
check(all(F.label_end_col(x) in new.columns for x in F.TARGETS)
      and F.label_end_col("y_ret_1d_open") == "end_1d" and F.label_end_col("y_ret_5d_open") == "end_5d"
      and F.label_end_col("y_dir_5d_open") == "end_5d",
      "every target has a label-end column; open twins end where their close twins end")
try:
    F.label_end_col("y_ret_7d"); check(False, "unregistered target raises")
except KeyError:
    check(True, "unregistered target raises KeyError (cannot silently skip the purge)")
check(set(["y_ret_1d_open", "y_ret_5d_open", "y_dir_5d_open"]) <= set(F.TARGETS), "new targets listed in TARGETS")

# ---- 6. project's own mechanical tests on the synthetic panel --------------------------
feat = F.build_all()
check(set(F.FEATURES + F.TARGETS) <= set(feat.columns) and feat["symbol"].nunique() == 3, f"build_all on synthetic panel: {len(feat)} rows")
try:
    F.test_targets_are_future(feat); check(True, "features.test_targets_are_future (incl. open-based) passed")
except AssertionError as e:
    check(False, f"test_targets_are_future: {e}")
try:
    F.test_truncation_invariance(feat); check(True, "features.test_truncation_invariance (features + target horizon) passed")
except AssertionError as e:
    check(False, f"test_truncation_invariance: {e}")

# explicit truncation check on the new columns: cut 10 rows after the gap
cut = cal[cal.get_loc(MISSING) + 10]
tr = PANEL[PANEL["date"] <= cut]
tf = F.build_symbol_features(tr[tr.symbol == "AAA"].drop(columns="symbol"), KSE[KSE["date"] <= cut], RESEARCH[RESEARCH <= cut])
m = new[new["date"] <= cut].merge(tf, on="date", suffixes=("", "_t"))
ok = True
for col in ["y_ret_1d_open", "y_ret_5d_open", "y_dir_5d_open"]:
    end = m[F.label_end_col(col)]
    past = end.notna() & (end <= cut)
    same = np.isclose(m[col], m[col + "_t"], equal_nan=True)
    ok &= bool((same | ~past).all()) and bool(m.loc[~past, col + "_t"].isna().all()) and past.sum() > 250
check(ok, "truncation invariance for the new columns: identical where the label ends by the cut, NaN past it")
# the voiding around the gap is itself truncation-invariant (gap known from the calendar, not the future)
check(bool(m.loc[m["date"] == MISSING - pd.Timedelta(days=1), ["y_ret_5d_open_t", "y_ret_1d_open_t"]].isna().all().all()),
      "gap-voiding reproduced on the truncated panel")

# sanity: the detector refuses a calendar that lacks a panel date
try:
    F.session_gaps(aaa["date"], RESEARCH[RESEARCH != aaa["date"].iloc[5]]); check(False, "off-calendar row raises")
except ValueError:
    check(True, "session_gaps raises when a row is dated off-calendar (would otherwise un-flag gaps)")

# ---- 7. the REAL research_calendar, end to end, on throwaway copies ---------------------
# Sections 1-6 prove the builder does the right thing GIVEN a calendar that holds the gap;
# they say nothing about whether the real pending.csv / sessions.csv -> research_calendar
# -> exchange_calendar path delivers one. The synthetic series become a throwaway raw
# cache (config.RAW_DIR), the records go to a throwaway daily_files dir, and the real
# function is restored. Same pattern as test_session_rules.py; nothing under data/ is touched.
tmp = Path(tempfile.mkdtemp(prefix="psx_feat_")); raw = tmp / "raw"; raw.mkdir()
RAW_COLS = ["date", "open", "high", "low", "close", "volume"]        # the cache's own schema
for s in SYMS:
    PANEL.loc[PANEL.symbol == s, RAW_COLS].to_parquet(raw / f"{s}.parquet", index=False)
for name in config.INDEXES:
    KSE[RAW_COLS].to_parquet(raw / f"{name}.parquet", index=False)
config.RAW_DIR = raw; config.UNIVERSE = list(SYMS)                   # the live universe = SYMS
daily = tmp / "daily"; daily.mkdir()
DL.SESSIONS = daily / "sessions.csv"; DL.PENDING = daily / "pending.csv"; DL.HOLIDAYS = daily / "holidays.csv"
_DL.research_calendar = staticmethod(REAL_RESEARCH_CALENDAR)        # the real function, through features' name


def same_dates(a, b):
    return set(pd.DatetimeIndex(a)) == set(pd.DatetimeIndex(b))


def write_pending(status):
    pd.DataFrame([{"date": MISSING.date(), "status": status, "reason": "test", "first_seen": "", "last_tried": ""}]
                 ).to_csv(DL.PENDING, index=False)


def write_sessions(rows):
    pd.DataFrame(rows, columns=["date", "source", "n_symbols", "n_live", "indices", "complete", "note", "loaded_at", "verified"]
                 ).to_csv(DL.SESSIONS, index=False)


try:
    rc0 = DL.research_calendar()
    check(isinstance(rc0, pd.DatetimeIndex) and same_dates(rc0, OLD_UNION) and MISSING not in rc0,
          "real research_calendar on the throwaway cache = union of cached dates (nothing recorded, nothing accepted)")
    write_pending("open")
    check(MISSING not in DL.research_calendar() and MISSING not in F.exchange_calendar(PANEL, KSE),
          "an OPEN pending day is not a session for research (still expected to be repaired)")
    write_pending("accepted")
    rc1 = DL.research_calendar()
    check(MISSING in rc1 and same_dates(rc1, RESEARCH), "accepted gap: the real calendar now holds the missing Tuesday")
    check(same_dates(F.exchange_calendar(PANEL, KSE), RESEARCH), "exchange_calendar through the real path = research calendar")

    # build_all with the real calendar must reproduce section 1's in-process result row for row
    # (build_all drops rows whose lookbacks were blanked by the gap, so compare after that drop)
    live = F.build_all()
    a = live[live.symbol == "AAA"].reset_index(drop=True)
    # (`new` is per-symbol: the two cross-sectional columns are NaN exactly where ret_21d is, so
    #  dropping on the per-symbol features reproduces build_all's drop)
    exp = new.dropna(subset=[f for f in F.FEATURES if f in new.columns]).reset_index(drop=True)
    same = (len(a) == len(exp) and a["date"].equals(exp["date"])
            and all(np.allclose(a[c].astype(float), exp[c].astype(float), equal_nan=True) for c in F.TARGETS)
            and (a["session_gap"].to_numpy() == exp["session_gap"].to_numpy()).all())
    check(same, f"build_all (real calendar) == section 1's in-process build for AAA, {len(a)} rows after warm-up/gap drop")
    mon_r = a.index[a["date"] == MISSING - pd.Timedelta(days=1)][0]          # the Monday before the gap
    check(a.loc[mon_r - 4:mon_r, five_d].isna().all().all() and a.loc[mon_r - 5, five_d].notna().all()
          and a.loc[mon_r, one_d].isna().all() and a.loc[mon_r - 1, one_d].notna().all(),
          "build_all (real calendar): 5d/1d labels spanning the accepted gap are voided, kept before it")
    check((MISSING + pd.Timedelta(days=1)) not in set(a["date"]) and len(a) < len(aaa),
          "rows whose lookbacks cross the gap are dropped from the scorable panel (blanked features)")
    for name, fn in (("test_targets_are_future", F.test_targets_are_future),
                     ("test_truncation_invariance", F.test_truncation_invariance)):
        try:
            fn(live); check(True, f"features.{name} on the real-calendar panel")
        except AssertionError as e:
            check(False, f"{name} (real calendar): {e}")

    # pit_backtest builds its panel through the same exchange_calendar: identical voiding
    import pit_backtest as PB   # noqa: E402  (import only; the script body is behind __main__)
    PB.EXCLUDED.clear()
    pit = PB.build_features(PANEL.copy())
    pa = pit[pit.symbol == "AAA"].reset_index(drop=True)
    pe = a[~a["ex_date"]].reset_index(drop=True)                  # pit drops ex-date rows as well
    same_pit = (len(pa) == len(pe) and pa["date"].equals(pe["date"])
                and all(np.allclose(pa[c].astype(float), pe[c].astype(float), equal_nan=True) for c in F.TARGETS))
    check(same_pit and PB.EXCLUDED == {}, f"pit_backtest.build_features voids the same rows ({len(pa)} AAA rows, EXCLUDED={PB.EXCLUDED})")

    # A sessions.csv row written because the exchange published NOTHING for the day
    # (n_symbols 0, verified 'unverified') is not evidence of trading; a 'daily files' row is,
    # even for a date the cache lacks; a 'calendar' row (listed holiday, no file) never is.
    HOL = cal[-1] + pd.offsets.BDay(3)
    S2 = cal[-1] + pd.offsets.BDay(1)
    CAL = cal[-1] + pd.offsets.BDay(2)
    write_sessions([
        (HOL.date(), "verification (daily file)", 0, 3, "unverified", False, "unverified: market summary 404 (test)", "", "unverified"),
        (S2.date(), "daily files", 3, 3, "ok", True, "test", "", ""),
        (CAL.date(), "calendar", 0, 3, "", False, "listed holiday, no file (test)", "", ""),
    ])
    rc2 = DL.research_calendar()
    check(HOL not in rc2, "a verification row written with NO file (n_symbols 0, 'unverified') is not a session")
    check(S2 in rc2 and CAL not in rc2 and MISSING in rc2,
          "a 'daily files' row is a session, a calendar row is not, the accepted gap stays")
    ec = F.exchange_calendar(PANEL, KSE)
    check(HOL not in ec and S2 in ec, "exchange_calendar inherits exactly that")
except Exception as exc:  # noqa: BLE001
    import traceback; traceback.print_exc()
    check(False, f"real research_calendar path: {exc!r}")
finally:
    shutil.rmtree(tmp, ignore_errors=True)

print(f"\n{'ALL PASS' if fails == 0 else f'{fails} FAIL'}")
sys.exit(1 if fails else 0)
