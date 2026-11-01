"""PIT universe / coverage / backtest helpers on throwaway copies (review 2026-10-12, finding 5):
sources must come from data/pit_sources (no scratch-folder fallback, loud error if absent);
--no-download never touches the live symbol master; the coverage audit counts
every way a constituent is lost (no file, no rows in window, cleaner refusal, short history,
never liquid) and counts corporate actions only at member time; pit_backtest records the same
exclusions instead of dropping names silently; --from-archive reproduces the membership record.
Second pass (same day): feature warm-up is its own exit (n_no_features) and the liquidity test only
looks at scorable days; an over-long membership window is flagged as a missing recomposition notice;
held_unverified attributes unverified moves to the names a holdings log says were held at the prior
close, and the audit says plainly when no such log exists.
Third pass (same day): the holdings log now exists (backtest.simulate(holdings_log=...), written by
pit_backtest.write_holdings / seed_sweep.write_median_holdings): the join carries gap_factor and a
status naming the bias direction, held_summary gives one row per run (zero-hit runs included), the
overall row of pit_coverage.csv carries the worst run's count and |weight x return| bound (NA, not 0,
without a log), a 'phase' column is accepted for 'offset', and the no-log message says the audit is
not possible until pit_backtest.py has been rerun."""
import contextlib, io, json, os, shutil, sys, tempfile
from pathlib import Path
import pandas as pd
ROOT = str(Path(__file__).resolve().parent); sys.path.insert(0, ROOT); os.chdir(ROOT)
import config, clean, pit_coverage as C, pit_backtest as B, seed_sweep as S
# psx_cv: pit_universe.py (the membership builder with its online symbol master) is not part of
# this project; data/pit_membership.csv is a frozen input. Its sections were removed 2026-10-20.

results = []
def check(ok, msg): results.append(ok); print(("PASS " if ok else "FAIL ") + msg)

tmp = Path(tempfile.mkdtemp(prefix="psx_pit_")); raw = tmp / "raw"; raw.mkdir()
real_raw = config.RAW_DIR
for s in ["OGDC", "LUCK", "HBL", "KSE100", "KSE100PR"]:
    shutil.copy(real_raw / f"{s}.parquet", raw / f"{s}.parquet")
config.RAW_DIR = raw
ogdc, hbl, luck = (pd.read_parquet(raw / f"{s}.parquet") for s in ["OGDC", "HBL", "LUCK"])
ogdc[ogdc.date >= "2020-04-01"].head(120).to_parquet(raw / "SHORTY.parquet", index=False)   # < 300 clean rows
hbl[hbl.date >= "2023-01-01"].to_parquet(raw / "LATE.parquet", index=False)                 # no rows in a 2020-21 window
hbl.to_parquet(raw / "BADMOVE.parquet", index=False)                                        # cleaner made to refuse below
uv = ogdc.copy(); uv.loc[uv.date >= "2020-08-03", ["open", "high", "low", "close"]] *= 1.3   # one +30% step: flagged, not adjusted
uv.to_parquet(raw / "UNVER.parquet", index=False); uv.to_parquet(raw / "EXMEM.parquet", index=False)
th = luck.copy(); th["volume"] = 1; th.to_parquet(raw / "THIN.parquet", index=False)       # never clears the Rs 25m gate
hbl[hbl.date >= "2020-10-01"].to_parquet(raw / "WARMUP.parquet", index=False)              # >= 300 rows, but first scorable row ~Oct 2021
tl = hbl[hbl.date >= "2020-01-01"].copy(); tl.loc[tl.date >= "2020-10-01", "volume"] = 1     # liquid only BEFORE its warm-up ends (~Jan 2021)
tl.to_parquet(raw / "THINLATE.parquet", index=False)
members = pd.DataFrame([
    ("OGDC", "2019-10-01", "2099-12-31"), ("LUCK", "2019-10-01", "2099-12-31"), ("HBL", "2021-04-01", "2099-12-31"),
    ("NOFILE", "2020-04-01", "2099-12-31"), ("SHORTY", "2020-04-01", "2099-12-31"), ("LATE", "2020-04-01", "2021-04-01"),
    ("BADMOVE", "2020-04-01", "2099-12-31"), ("UNVER", "2020-04-01", "2022-04-01"), ("THIN", "2020-04-01", "2099-12-31"),
    ("EXMEM", "2021-04-01", "2099-12-31"),   # its +30% step (2020-08-03) predates membership: must not be counted
    ("WARMUP", "2020-04-01", "2099-12-31"), ("THINLATE", "2020-04-01", "2099-12-31"),
    ("OLD", "2016-04-01", "2019-03-01"),     # interval ends before 2019-06-01: dropped like pit_backtest does
], columns=["symbol", "start", "end"])
mpath = tmp / "membership.csv"; members.to_csv(mpath, index=False)
orig_clean = clean.clean_symbol
def refusing(df, s):
    if s == "BADMOVE":
        raise ValueError("BADMOVE: still has beyond-band moves after adjustment at [datetime.date(2020, 6, 16)]")
    return orig_clean(df, s)
clean.clean_symbol = refusing

# ---- pit_coverage -------------------------------------------------------------------------
C.HOLDINGS = tmp / "no_holdings.csv"   # the record run has no holdings log yet: the audit must say so, not fail
cov = C.run(mpath, tmp / "cov.csv", verbose=False, held_out_path=tmp / "held.csv")
check(not (tmp / "held.csv").exists(), "no holdings log: no held-actions file written")
w = cov[(cov.level == "window") & (cov.start.astype(str) == "2020-04-01")].iloc[0]
check(w.end == pd.Timestamp("2021-04-01").date() and w.n_constituents == 10, f"window 2020-04..2021-04 has 10 constituents ({w.n_constituents}, end {w.end})")
stages = ['n_no_file','n_no_rows','n_cleaner_excluded','n_short_history','n_no_features','n_never_liquid','n_tradeable']
check(tuple(w[stages]) == (1, 1, 1, 1, 1, 2, 3), f"one constituent lost at each stage (two never liquid), 3 tradeable: {dict(w[stages])}")
check(w.excluded_symbols == "BADMOVE:cleaner;LATE:no_rows;NOFILE:no_file;SHORTY:short;THIN:never_liquid;THINLATE:never_liquid;WARMUP:no_features",
      f"exclusion detail: {w.excluded_symbols}")
w2 = cov[(cov.level == "window") & (cov.start.astype(str) == "2021-04-01")].iloc[0]
check("WARMUP" not in w2.excluded_symbols and "THINLATE:never_liquid" in w2.excluded_symbols,
      f"WARMUP tradeable once its features exist; THINLATE still never liquid on scorable days: {w2.excluded_symbols}")
w0 = cov[(cov.level == "window") & (cov.start.astype(str) == "2019-10-01")].iloc[0]
check(w0.days_in_window == 183 and not w0.notice_gap and w.days_in_window == 365 and w.notice_gap,
      f"semi-annual window not flagged ({w0.days_in_window}d), 365-day window flagged as a missing notice ({w.days_in_window}d, {w.notice_gap})")
y20 = cov[(cov.level == "year") & (cov.start.astype(str) == "2020-01-01")].iloc[0]
check(bool(y20.notice_gap) and not bool(cov[(cov.level == "year") & (cov.start.astype(str) == "2019-10-01")].iloc[0].notice_gap),
      "year rows carry the flag only when they overlap an over-long window")
check(C.notice_gaps([(pd.Timestamp("2022-04-01"), pd.Timestamp("2023-04-03"))]) and not C.notice_gaps([(pd.Timestamp("2025-10-01"), pd.Timestamp("2026-03-25"))]),
      "the real 367-day 2022-04..2023-04 window is a notice gap, the 175-day one is not")
check(w.n_unverified_names == 1 and w.unverified_symbols == "UNVER@2020-08-03:+30%", f"unverified move counted once, at member time: {w.unverified_symbols}")
check(w.n_known_action_names == 0 and w.n_verified_universe == 2, f"no known action in that window; OGDC and LUCK are the names from the verified 56 ({w.n_known_action_names}, {w.n_verified_universe})")
last = cov[(cov.level == "window")].iloc[-1]
check(last.n_known_action_events >= 1 and "LUCK" not in str(last.excluded_symbols), f"LUCK's 2025-04-28 split counted as a known action in the last window ({last.n_known_action_events})")
allrow = cov[cov.level == "all"].iloc[0]
check("EXMEM" not in str(allrow.unverified_symbols) and "UNVER@2020-08-03" in str(allrow.unverified_symbols),
      f"EXMEM's pre-membership move excluded from the overall row: {allrow.unverified_symbols}")
common = cov[(cov.level == "window") & (cov.start.astype(str) >= "2020-04-01")]
check(common.n_unverified_events.sum() == allrow.n_unverified_events and common.n_known_action_events.sum() == allrow.n_known_action_events,
      "window rows from 2020-04-01 add up to the overall row")
check((tmp / "cov.csv").exists() and not (tmp / "cov.csv.tmp").exists() and "OLD" not in "".join(cov.excluded_symbols.astype(str)), "csv written atomically; pre-2019 interval ignored")

# first_scorable against the builder the record run uses: HBL's first complete row is its 252nd clean row
_raw = pd.read_parquet(raw / "HBL.parquet"); _raw["symbol"] = "HBL"
_panel, _, _ = C.clean_with_reasons(_raw)
_sd = C.scorable_days(_panel, pd.read_parquet(raw / "KSE100.parquet")); _sc = C.first_scorable(_sd)
check(_sc["HBL"] == pd.Timestamp(_panel.date.iloc[251]) and not _sd["HBL"].iloc[:251].any() and _sd["HBL"].iloc[251],
      f"scorable_days HBL: False for the first 251 clean rows, True at the 252nd ({_sc['HBL'].date()})")

# held-name audit: an unverified move hits whoever held the name at the PRIOR session's close
sessions = pd.DatetimeIndex(sorted(ogdc.date.unique()))
prior = sessions[sessions < pd.Timestamp("2020-08-03")][-1]
hold = pd.DataFrame([
    ("inc", 0, prior, "UNVER", 0.33), ("inc", 0, prior, "OGDC", 0.33),             # held into the +30% step: counted
    ("inc", 1, pd.Timestamp("2020-08-03"), "UNVER", 0.33),                          # bought ON the ex day: not hit
    ("mom", 0, prior, "EXMEM", 0.5),                                                # EXMEM not a member then: event not in the audit
], columns=["variant", "offset", "date", "symbol", "weight"])
hold.to_csv(tmp / "holdings.csv", index=False)
cov2 = C.run(mpath, tmp / "cov2.csv", verbose=False, holdings_path=tmp / "holdings.csv", held_out_path=tmp / "held.csv")
held = pd.read_csv(tmp / "held.csv", parse_dates=["ex_date", "held_on"])
check(list(held.columns) == C.HELD_ACTION_COLS, f"pit_held_actions.csv columns: {list(held.columns)}")
check(len(held) == 1 and held.iloc[0].variant == "inc" and held.iloc[0].offset == 0 and held.iloc[0].symbol == "UNVER"
      and held.iloc[0].held_on == prior and abs(held.iloc[0].raw_return - 0.30) < 0.1
      and abs(held.iloc[0].equity_hit - 0.33 * held.iloc[0].raw_return) < 1e-9 and not held.iloc[0].verified_universe,
      f"held audit: exactly the inc@0 UNVER holding is attributed the +30% move: {held.to_dict('records')}")
check(held.iloc[0].status == "unverified_jump" and 0.7 < held.iloc[0].gap_factor < 0.85,
      f"gap_factor = prev_close/open_after (~1/1.3) and status names a jump ({held.iloc[0].gap_factor:.3f}, {held.iloc[0].status})")
check(list(cov.columns[-3:]) == C.HELD_COLS and bool(cov[C.HELD_COLS].isna().all().all()),
      "no log: the three held columns exist on every row and are NA (not 0)")
check(cov2.drop(columns=C.HELD_COLS).equals(cov.drop(columns=C.HELD_COLS)), "holdings log does not change the coverage counts")
a2 = cov2[cov2.level == "all"].iloc[0]
bound = abs(held.iloc[0].equity_hit)
check(a2.n_held_unverified_moves == 1 and abs(a2.held_unverified_bound - bound) < 1e-9
      and a2.held_unverified_runs == f"inc@0:1/{bound:.4f};inc@1:0/0.0000;mom@0:0/0.0000",
      f"overall row: worst run's count and |weight x return| bound, every run listed incl. zero-hit ones: {a2[C.HELD_COLS].to_dict()}")
check(bool(cov2.loc[cov2.level != "all", C.HELD_COLS].isna().all().all()), "window and year rows stay NA for the held columns")
cov2_disk = pd.read_csv(tmp / "cov2.csv")
check(int(cov2_disk[cov2_disk.level == "all"].n_held_unverified_moves.iloc[0]) == 1 and cov2_disk[cov2_disk.level != "all"].n_held_unverified_moves.isna().all(),
      "the overall-row values and the NA cells survive the CSV round trip")
summ = C.held_summary(held, C.load_holdings(tmp / "holdings.csv"))
check(list(summ.n_events) == [1, 0, 0] and list(summ.n_names) == [1, 0, 0] and abs(summ.sum_abs_hit.iloc[0] - bound) < 1e-9
      and abs(summ.sum_hit.iloc[0] - held.iloc[0].equity_hit) < 1e-9,
      f"held_summary: one row per run, signed and absolute sums: {summ.to_dict('records')}")
check(C.held_summary(held, C.load_holdings(tmp / "holdings.csv"), since="2030-01-01").n_events.sum() == 0,
      "held_summary counts only events on/after `since`")
h_nolog = C.load_holdings(tmp / "absent.csv"); h_min = pd.DataFrame({"date": [prior], "symbol": ["UNVER"]}); h_min.to_csv(tmp / "min.csv", index=False)
hm = C.load_holdings(tmp / "min.csv")
check(h_nolog is None and list(hm.columns) == ["variant", "offset", "date", "symbol", "weight"] and pd.isna(hm.weight.iloc[0]),
      "load_holdings: None without a log; a minimal log gets default variant/offset and NaN weight")
hs = hold.assign(seed=[1, 1, 2, 3]); hs.to_csv(tmp / "seeded.csv", index=False)
check(sorted(C.load_holdings(tmp / "seeded.csv").variant.unique()) == ["inc#seed1", "inc#seed2", "mom#seed3"],
      "load_holdings folds a seed column into the variant label so seeds are not pooled")
hold.rename(columns={"offset": "phase"}).to_csv(tmp / "phased.csv", index=False)
check(list(C.load_holdings(tmp / "phased.csv").offset) == [0, 0, 1, 0], "load_holdings accepts 'phase' as the offset column")
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    C.run(mpath, tmp / "cov3.csv", verbose=True, holdings_path=tmp / "absent.csv", held_out_path=tmp / "held3.csv")
check("HELD-name audit NOT POSSIBLE until pit_backtest.py has been rerun" in buf.getvalue() and not (tmp / "held3.csv").exists(),
      "verbose no-log run prints the explicit 'not possible until pit_backtest.py has been rerun' message")
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    C.run(mpath, tmp / "cov4.csv", verbose=True, holdings_path=tmp / "holdings.csv", held_out_path=tmp / "held4.csv")
check("sum_abs_hit" in buf.getvalue() and "inc" in buf.getvalue() and "mom" in buf.getvalue(), "verbose run with a log prints the per-run summary table")

# the writers the record runs use (no simulation here; backtest's own log test is in test_backtest_bands.py)
rows = [{"variant": "PIT incumbent 5d+hyst", "offset": 0, "date": pd.Timestamp("2020-04-06"), "symbol": "OGDC", "weight": 0.31},
        {"variant": "PIT incumbent 5d+hyst", "offset": 0, "date": pd.Timestamp("2020-04-06"), "symbol": "LUCK", "weight": 0.33}]
hw = B.write_holdings(rows, tmp / "pit_holdings.csv")
back = pd.read_csv(tmp / "pit_holdings.csv", parse_dates=["date"])
check(list(back.columns) == B.HOLDINGS_COLS and len(back) == 2 and back.date.iloc[0] == pd.Timestamp("2020-04-06")
      and not (tmp / "pit_holdings.csv.tmp").exists() and len(hw) == 2, f"pit_backtest.write_holdings: columns, dates, atomic ({list(back.columns)})")
empty = B.write_holdings([], tmp / "pit_holdings_empty.csv")
check(list(pd.read_csv(tmp / "pit_holdings_empty.csv").columns) == B.HOLDINGS_COLS and len(empty) == 0, "write_holdings with no positions writes a header-only file")
check(C.load_holdings(tmp / "pit_holdings.csv").variant.iloc[0] == "PIT incumbent 5d+hyst", "pit_coverage reads what pit_backtest writes")
logs = {("default", 0): (1.5, [{"date": pd.Timestamp("2020-04-06"), "symbol": "OGDC", "weight": 0.3}]),
        (1, 0): (2.0, []), (1, 1): (1.0, []), (2, 0): (3.0, [])}
check(S.median_run(logs) == ("default", 0), f"seed_sweep.median_run picks the lower-middle run of an even count ({S.median_run(logs)})")
check(S.median_run({(1, 0): (2.0, []), (1, 1): (1.0, []), (1, 2): (3.0, [])}) == (1, 0), "median_run on an odd count is the median itself")
hm2, key = S.write_median_holdings(logs, path=tmp / "seed_holdings.csv")
back2 = pd.read_csv(tmp / "seed_holdings.csv")
check(key == ("default", 0) and list(back2.columns) == S.HOLDINGS_COLS and len(back2) == 1 and back2.seed.iloc[0] == "default"
      and back2.offset.iloc[0] == 0 and abs(back2.pr_multiple.iloc[0] - 1.5) < 1e-12 and not (tmp / "seed_holdings.csv.tmp").exists(),
      f"seed_sweep.write_median_holdings writes the median run with its seed, phase and multiple ({back2.to_dict('records')})")

# ---- pit_backtest helpers (no training) ---------------------------------------------------
B.MEMBERSHIP = mpath; B.EXCLUDED.clear()
syms, mem = B.pit_symbols()
check("NOFILE" not in syms and B.EXCLUDED.get("NOFILE", ("",))[0] == "history" and "OLD" not in set(mem.symbol), f"pit_symbols records the no-history constituent: {B.EXCLUDED}")
panel = B.clean_panel(syms)
check("BADMOVE" not in set(panel.symbol) and B.EXCLUDED.get("BADMOVE", ("",))[0] == "cleaner", f"clean_panel records the cleaner refusal: {B.EXCLUDED.get('BADMOVE')}")
feat = B.build_features(panel)
check("SHORTY" not in set(feat.symbol) and B.EXCLUDED.get("SHORTY", ("",))[0] == "features" and "UNVER" in set(feat.symbol), f"build_features records the short history: {B.EXCLUDED.get('SHORTY')}")
ex = B.write_exclusions(tmp / "excl.csv")
check(list(ex.symbol) == ["BADMOVE", "NOFILE", "SHORTY"] and list(ex.stage) == ["cleaner", "history", "features"], f"pit_exclusions.csv: {ex.to_dict('records')}")
dates = pd.DatetimeIndex(sorted(panel.date.unique()))
e = B.eligibility(mem, dates, sorted(panel.symbol.unique()))
check(not e.loc["2020-06-01":"2020-06-05", "HBL"].any() and e.loc["2021-06-01":"2021-06-05", "HBL"].all(), "eligibility mask follows the membership interval")
clean.clean_symbol = orig_clean

shutil.rmtree(tmp, ignore_errors=True)
print(f"\n{sum(results)}/{len(results)} passed")
sys.exit(0 if all(results) else 1)
