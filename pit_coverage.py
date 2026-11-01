"""
Coverage audit of the point-in-time universe (external review 2026-10-12,
finding 5): how many of the names that were actually in the KSE-100 at each
date could the backtest of record actually trade, and how much of the
corporate-action history behind them is letter-verified.

    python pit_coverage.py            # reads data/, writes reports/pit_coverage.csv

Why: "point-in-time" is only a correction if the simulator can trade the
constituents it is pointed at. A constituent drops out of the record run
silently at four places -- no cached history (pit_backtest.pit_symbols),
the cleaner refusing the symbol (clean_panel), fewer than MIN_FEATURE_ROWS
clean rows (build_features), and the point-in-time liquidity gate inside
backtest.simulate (never liquid enough to BUY in that window). Each of
those shrinks the universe back toward the names that are still around
and liquid today, which is the survivor bias the universe was built to
remove. The review also noted that the notebook's "plausibly 1.7-2.2x"
for the un-verified corporate actions in the added names was an argument,
not a measurement. This script measures both: per membership window
(snapshot effective date to the next one -- PSX's semi-annual
recompositions) and per calendar year, it counts the constituents, where
each excluded one was lost, and how many names carry a letter-verified
action (known_actions.csv) versus a flagged-but-unverified move > 15%
that the quarantine leaves in the data as a possible fake loss. Actions
are counted only while the name was a constituent (member_time), so the
window rows add up to the overall row.

Three corrections from the second skeptic pass (2026-10-12):

* Feature warm-up is a fifth exit. A name with >= MIN_FEATURE_ROWS clean
  rows overall still has no probability for its first ~252 sessions
  (range_pos_52w needs a 252-row window; a masked session gap pushes the
  first complete row later still -- TPLRF1's is row 283), because
  pit_backtest.build_features drops every row with a NaN feature. Seven
  constituents listed inside the test window (HALEON, AIRLINK, CPHL,
  IMAGE, PABC, TPLRF1, DHPL) were being called tradeable from their first
  price row. Scorability is now measured per day and symbol with the
  same builder (scorable_days): a name with no complete row inside the
  window is n_no_features, and the liquidity gate is tested only on its
  scorable days. Per day, not "from the first complete row on", because
  a thinly traded name loses its 63-row features again after every
  missing session, so its scorable days come and go (PAKT's first
  complete row is 2024-07-23 after eight years of cached history).
  "Tradeable" therefore means: had a row the model could score AND
  cleared the entry gate on that same day, at least once in the window.
* A window longer than MAX_WINDOW_DAYS means the notice harvest has no
  recomposition for the half-year inside it, so the membership used there
  is stale (the 2022-04-01..2023-04-03 window is 367 days: no Sep-2022
  notice). days_in_window and notice_gap make that visible in the CSV and
  on screen instead of leaving it to the reader to notice.
* Constituent-level counts are an upper bound on the record run's
  exposure to unverified moves; what matters for the 1.20x multiple is
  which HELD names took one. backtest.simulate(holdings_log=...) now
  records its positions (2026-10-12, third pass) and pit_backtest.py
  writes them to reports/pit_holdings.csv (variant, offset, date, symbol,
  weight -- one row per position held at each close). held_unverified()
  joins that log with the member-time unverified events, writes
  reports/pit_held_actions.csv (plus gap_factor and a status naming the
  direction of the possible bias) and prints a per-run summary; the
  overall row of pit_coverage.csv carries the worst run's event count and
  sum |weight x raw_return| as an upper bound on the equity effect. Until
  pit_backtest.py has been rerun with the log the audit says so explicitly
  rather than implying the bound was measured.

Read-only over data/raw, known_actions.csv and the optional holdings log;
no training, no network. The exclusion rules are the record run's own:
pit_backtest.py imports clean_with_reasons() and MIN_FEATURE_ROWS from
here, and first_scorable() uses features.build_symbol_features, so the
audit and the backtest cannot drift apart.

Output: reports/pit_coverage.csv, one row per window / year / overall:
    level, start, end, days_in_window, notice_gap, n_constituents, n_no_file,
    n_no_rows, n_cleaner_excluded, n_short_history, n_no_features,
    n_never_liquid, n_tradeable, pct_tradeable, n_verified_universe,
    n_known_action_names, n_known_action_events, n_unverified_names,
    n_unverified_events, excluded_symbols, unverified_symbols,
    n_held_unverified_moves, held_unverified_bound, held_unverified_runs
    (the last three: NA on every row when no holdings log exists; filled on
    the overall row only, over the common window, once it does)
Optional: reports/pit_held_actions.csv (see held_unverified).
"""

from __future__ import annotations

import os
import sys

import pandas as pd

import backtest  # MIN_ENTRY_LIQUIDITY: the gate the simulator applies, not a copy of it
import clean
import config
import data_loader
from features import FEATURES, build_symbol_features, exchange_calendar

MEMBERSHIP = config.DATA_DIR / "pit_membership.csv"
OUT = config.REPORT_DIR / "pit_coverage.csv"
# Per-day holdings of the record run, written by pit_backtest.write_holdings
# from backtest.simulate(holdings_log=...) (2026-10-12): columns variant,
# offset, date, symbol, weight (position value / equity at that close).
HOLDINGS = config.REPORT_DIR / "pit_holdings.csv"
HELD_OUT = config.REPORT_DIR / "pit_held_actions.csv"
# Overall-row columns filled from the holdings log. NA (not 0) when the log
# is missing, so "not measured" never reads as "nothing happened".
HELD_COLS = ["n_held_unverified_moves", "held_unverified_bound", "held_unverified_runs"]
HELD_ACTION_COLS = ["variant", "offset", "symbol", "ex_date", "held_on", "weight", "raw_return",
                    "gap_factor", "status", "equity_hit", "verified_universe"]

# pit_backtest.pit_symbols keeps intervals that end on or after this date;
# the first snapshot inside that range is effective 2019-10-01.
MEMBERSHIP_SINCE = "2019-06-01"
# KSE100PR history starts here: the common window every PIT verdict uses.
COMMON_START = "2020-04-01"
# pit_backtest.build_features drops a symbol with fewer clean rows than this
# (features need ~250 rows of lookbacks before the first usable row).
MIN_FEATURE_ROWS = 300
# These two are computed across symbols in pit_backtest.build_features from
# ret_21d, so they are present exactly when ret_21d is; the per-symbol
# builder does not produce them.
CROSS_SECTIONAL = ("xsec_rank_21d", "sector_rel_21d")
SYMBOL_FEATURES = [f for f in FEATURES if f not in CROSS_SECTIONAL]
# PSX recomposes the KSE-100 semi-annually (~183 days between effective
# dates). A membership window longer than this can only mean a notice is
# missing from the harvest, and the list in force inside it is stale.
MAX_WINDOW_DAYS = 214

# Printed columns, in order; the CSV carries everything.
TABLE_COLS = ["level", "start", "end", "notice_gap", "n_constituents", "n_no_file", "n_no_rows",
              "n_cleaner_excluded", "n_short_history", "n_no_features", "n_never_liquid", "n_tradeable",
              "pct_tradeable", "n_verified_universe", "n_known_action_names", "n_unverified_names",
              "n_unverified_events"]


def load_membership(path=None) -> pd.DataFrame:
    m = pd.read_csv(path or MEMBERSHIP, parse_dates=["start", "end"])
    return m[m["end"] >= MEMBERSHIP_SINCE].reset_index(drop=True)


def clean_with_reasons(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str], pd.DataFrame]:
    """Clean a long-format raw panel symbol by symbol, recording every refusal.

    Returns (clean panel, {symbol: reason} for symbols the cleaner refused,
    actions found for EVERY symbol -- refused ones included, because the
    unverified move that made the cleaner refuse is exactly the thing this
    audit counts). Same cleaner, same quarantine as clean.py; nothing is
    written.
    """
    frames, excluded, actions = [], {}, []
    for s, df in raw.groupby("symbol"):
        df = df.drop(columns="symbol")
        try:
            cleaned, _, acts = clean.clean_symbol(df, s)
        except Exception as exc:  # noqa: BLE001
            excluded[s] = f"cleaner refused: {str(exc)[:120]}"
            try:
                repaired, _ = clean.repair_ohlc(df.sort_values("date").reset_index(drop=True))
                acts = clean.find_actions(repaired, s)
            except Exception:  # noqa: BLE001  (frame too broken to scan: the refusal is still recorded)
                acts = []
        else:
            cleaned["symbol"] = s
            frames.append(cleaned)
        actions.extend(acts)
    panel = (pd.concat(frames, ignore_index=True).sort_values(["symbol", "date"]).reset_index(drop=True)
             if frames else pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume", "ex_date", "symbol"]))
    acts_df = pd.DataFrame(actions, columns=["symbol", "ex_date", "kind", "prev_close", "open_after",
                                             "factor", "source", "raw_return"])
    acts_df["ex_date"] = pd.to_datetime(acts_df["ex_date"])
    return panel, excluded, acts_df


def liquidity_ok(panel: pd.DataFrame) -> pd.DataFrame:
    """date x symbol: could the name be BOUGHT that day under the simulator's gate?

    Mirrors backtest.simulate: trailing 60-day median rupee value traded,
    min 20 days, shifted one day so only the signal close is used, must
    exceed MIN_ENTRY_LIQUIDITY. Value traded is invariant to the cleaner's
    back-adjustment (price / f times volume x f), so raw or clean gives
    the same answer.
    """
    value = (panel.assign(val=panel["close"] * panel["volume"])
             .pivot(index="date", columns="symbol", values="val"))
    return value.rolling(60, min_periods=20).median().shift(1) > backtest.MIN_ENTRY_LIQUIDITY


def scorable_days(panel: pd.DataFrame, kse: pd.DataFrame) -> pd.DataFrame:
    """date x symbol: did the record run have a probability for the name that
    day? True where the clean row has every per-symbol feature present and
    is not an ex-date row (pit_backtest.build_features drops both). Same
    builder and calendar as the backtest, so gap masking is honoured."""
    calendar = exchange_calendar(panel, kse)
    cols = {}
    for s, df in panel.groupby("symbol"):
        f = build_symbol_features(df.drop(columns="symbol"), kse, calendar)
        ok = f[SYMBOL_FEATURES].notna().all(axis=1) & ~f["ex_date"].astype(bool)
        cols[s] = pd.Series(ok.to_numpy(), index=pd.DatetimeIndex(f["date"]))
    return pd.DataFrame(cols).fillna(False).astype(bool).sort_index()


def first_scorable(scorable: pd.DataFrame) -> dict[str, pd.Timestamp]:
    """symbol -> first scorable date, for the printout; symbols with none are absent."""
    return {s: scorable.index[scorable[s].to_numpy().argmax()] for s in scorable.columns if scorable[s].any()}


def windows(members: pd.DataFrame, last_date: pd.Timestamp) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Membership windows: consecutive breakpoints of every interval start/end
    on or after the first snapshot in range, capped at the last price date."""
    first = members.loc[members["start"] >= "2019-01-01", "start"].min()
    cuts = sorted({d for d in pd.concat([members["start"], members["end"]]) if first <= d <= last_date} | {last_date})
    return [(a, b) for a, b in zip(cuts[:-1], cuts[1:]) if b > a]


def notice_gaps(wins: list[tuple[pd.Timestamp, pd.Timestamp]]) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Windows longer than MAX_WINDOW_DAYS: a recomposition the harvest has
    no notice for, so the membership inside is the previous list."""
    return [(a, b) for a, b in wins if (b - a).days > MAX_WINDOW_DAYS]


def _window_row(level: str, start: pd.Timestamp, end: pd.Timestamp, members: pd.DataFrame,
                raw_dates: dict[str, pd.Series], excluded: dict[str, str], clean_rows: dict[str, int],
                scorable: pd.DataFrame, liq: pd.DataFrame, actions: pd.DataFrame,
                gaps: list[tuple[pd.Timestamp, pd.Timestamp]] = ()) -> dict:
    inwin = members[(members["start"] < end) & (members["end"] > start)]
    cons = sorted(inwin["symbol"].unique())
    lost: dict[str, str] = {}
    for s in cons:
        if s not in raw_dates:
            lost[s] = "no_file"
            continue
        d = raw_dates[s]
        if not ((d >= start) & (d < end)).any():
            lost[s] = "no_rows"
        elif s in excluded:
            lost[s] = "cleaner"
        elif clean_rows.get(s, 0) < MIN_FEATURE_ROWS:
            lost[s] = "short"
        elif s not in scorable.columns or not scorable.loc[(scorable.index >= start) & (scorable.index < end), s].any():
            # enough rows overall, but no complete feature row inside this
            # window (warm-up, or gap masking): no probability, nothing to rank
            lost[s] = "no_features"
        elif s not in liq.columns or not (liq[s].reindex(scorable.index, fill_value=False) & scorable[s]).loc[
                (scorable.index >= start) & (scorable.index < end)].any():
            # the gate is only tested on days the name could be scored: a
            # name liquid during its warm-up and thin afterwards was never buyable
            lost[s] = "never_liquid"
    tradeable = [s for s in cons if s not in lost]
    a = actions[(actions["symbol"].isin(cons)) & (actions["ex_date"] >= start) & (actions["ex_date"] < end)]
    known = a[a["kind"] != "unknown"]
    unver = a[a["kind"] == "unknown"]
    n = len(cons)
    return {
        "level": level, "start": start.date(), "end": end.date(),
        "days_in_window": int((end - start).days),
        # window rows: this window itself is over-long; year/all rows: part
        # of the span sits inside such a window, so its membership is partly stale
        "notice_gap": bool(any(a < end and b > start for a, b in gaps)),
        "n_constituents": n,
        "n_no_file": sum(v == "no_file" for v in lost.values()),
        "n_no_rows": sum(v == "no_rows" for v in lost.values()),
        "n_cleaner_excluded": sum(v == "cleaner" for v in lost.values()),
        "n_short_history": sum(v == "short" for v in lost.values()),
        "n_no_features": sum(v == "no_features" for v in lost.values()),
        "n_never_liquid": sum(v == "never_liquid" for v in lost.values()),
        "n_tradeable": len(tradeable),
        "pct_tradeable": round(100.0 * len(tradeable) / n, 1) if n else float("nan"),
        # names whose corporate actions were read from announcement letters
        # (the 56-name live universe, pass of 2026-09-04); the rest are the
        # "added names" whose large moves are quarantined, not verified
        "n_verified_universe": sum(s in config.UNIVERSE for s in cons),
        "n_known_action_names": int(known["symbol"].nunique()),
        "n_known_action_events": int(len(known)),
        "n_unverified_names": int(unver["symbol"].nunique()),
        "n_unverified_events": int(len(unver)),
        "excluded_symbols": ";".join(f"{s}:{r}" for s, r in sorted(lost.items())),
        "unverified_symbols": ";".join(f"{r.symbol}@{r.ex_date.date()}:{r.raw_return:+.0%}" for r in unver.itertuples()),
    }


def member_time(members: pd.DataFrame, actions: pd.DataFrame) -> pd.DataFrame:
    """Keep only actions dated while the symbol was a constituent. A move in
    a name after it left the index (or before it joined) could not have hit
    a point-in-time holding bought under the eligibility mask, so counting
    it would overstate the exposure; this also makes the window rows add
    up to the overall row."""
    keep = pd.Series(False, index=actions.index)
    for r in members.itertuples():
        keep |= (actions["symbol"] == r.symbol) & (actions["ex_date"] >= r.start) & (actions["ex_date"] < r.end)
    return actions[keep]


def coverage(members: pd.DataFrame, raw: pd.DataFrame, panel: pd.DataFrame, excluded: dict[str, str],
             actions: pd.DataFrame, scorable: pd.DataFrame) -> pd.DataFrame:
    raw_dates = {s: g["date"] for s, g in raw.groupby("symbol")}
    clean_rows = panel.groupby("symbol").size().to_dict()
    liq = liquidity_ok(panel) if len(panel) else pd.DataFrame()
    actions = member_time(members, actions)
    last_date = raw["date"].max()
    wins = windows(members, last_date)
    gaps = notice_gaps(wins)
    rows = [_window_row("window", a, b, members, raw_dates, excluded, clean_rows, scorable, liq, actions, gaps)
            for a, b in wins]
    first_year = int(rows[0]["start"].year) if rows else int(last_date.year)
    for y in range(first_year, int(last_date.year) + 1):
        a, b = pd.Timestamp(f"{y}-01-01"), min(pd.Timestamp(f"{y + 1}-01-01"), last_date)
        a = max(a, pd.Timestamp(rows[0]["start"])) if rows else a
        if b > a:
            rows.append(_window_row("year", a, b, members, raw_dates, excluded, clean_rows, scorable, liq, actions, gaps))
    rows.append(_window_row("all", pd.Timestamp(COMMON_START), last_date, members, raw_dates, excluded,
                            clean_rows, scorable, liq, actions, gaps))
    cov = pd.DataFrame(rows)
    # Stable schema whether or not a holdings log exists: run() fills the
    # overall row when it does; NA otherwise.
    cov["n_held_unverified_moves"] = pd.array([pd.NA] * len(cov), dtype="Int64")
    cov["held_unverified_bound"] = float("nan")
    cov["held_unverified_runs"] = pd.array([pd.NA] * len(cov), dtype="string")
    return cov


def load_holdings(path=None) -> pd.DataFrame | None:
    """The record run's per-day holdings, or None when the log does not exist
    yet. Tolerates a log without variant/offset (one run) or weight (exposure
    then unknown, reported as NaN)."""
    path = path or HOLDINGS
    if not os.path.exists(path):
        return None
    h = pd.read_csv(path, parse_dates=["date"])
    if "offset" not in h.columns and "phase" in h.columns:
        h = h.rename(columns={"phase": "offset"})   # the request named the phase column "phase"
    for col, default in (("variant", "record"), ("offset", 0), ("weight", float("nan"))):
        if col not in h.columns:
            h[col] = default
    if "seed" in h.columns:
        # seed_sweep runs several seeds per variant/phase; keep them apart so
        # the same position is not counted once per seed under one label
        h["variant"] = h["variant"].astype(str) + "#seed" + h["seed"].astype(str)
    h["symbol"] = h["symbol"].astype(str)
    return h[["variant", "offset", "date", "symbol", "weight"]]


def held_unverified(holdings: pd.DataFrame, actions: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """Which HELD names took an unverified move, per variant/phase.

    An unverified move at ex_date is a close-to-close return (raw_return,
    clean.find_actions) that the quarantine leaves in the data, so it hits
    whoever held the name at the close of the previous session. For each
    member-time unverified event, the previous session is looked up on the
    price calendar (not on the log's own dates, which are empty on
    all-cash days) and the event is attributed to every variant/offset
    whose log holds the symbol at that close. weight x raw_return is the
    first-order hit to that run's equity on the day; the sum over events is
    the size of the bias the constituent-level counts could only bound.

    gap_factor is clean.find_actions' prev_close / open_after -- the ratio
    an adjustment WOULD have used had the move been a bonus or split.
    status names the direction of the possible bias: a drop > 15% is what
    an unrecorded bonus/split looks like in unadjusted data, and if it was
    one the holder lost nothing while the run booked a FAKE LOSS (bias
    against the strategy); a jump that size cannot be a bonus and exceeds
    the daily band, so it is a resumption after a suspension (genuine --
    the previous close was stale) or a data error, a fake GAIN only in the
    second case. The join does not decide which; it says who was exposed.
    """
    unver = actions[actions["kind"] == "unknown"]
    sessions = pd.DatetimeIndex(sorted(set(sessions)))
    rows = []
    for ev in unver.itertuples():
        prior = sessions[sessions < ev.ex_date]
        if len(prior) == 0:
            continue
        held_on = prior[-1]
        hit = holdings[(holdings["date"] == held_on) & (holdings["symbol"] == ev.symbol)]
        for r in hit.itertuples():
            rows.append({"variant": r.variant, "offset": int(r.offset), "symbol": ev.symbol,
                         "ex_date": ev.ex_date.date(), "held_on": held_on.date(), "weight": float(r.weight),
                         "raw_return": float(ev.raw_return), "gap_factor": float(ev.factor),
                         "status": "unverified_drop" if float(ev.raw_return) < 0 else "unverified_jump",
                         "equity_hit": float(r.weight) * float(ev.raw_return),
                         "verified_universe": ev.symbol in config.UNIVERSE})
    return pd.DataFrame(rows, columns=HELD_ACTION_COLS
                        ).sort_values(["variant", "offset", "ex_date", "symbol"]).reset_index(drop=True)


def held_summary(held: pd.DataFrame, holdings: pd.DataFrame, since=COMMON_START) -> pd.DataFrame:
    """One row per run (variant, offset) in the holdings log -- runs with no
    hit included, because zero is a measurement -- over events with ex_date
    on/after `since` (the common window every PIT verdict uses):
    n_events, n_names, sum_hit (signed sum of weight x raw_return, the
    first-order equity effect) and sum_abs_hit (its absolute-value sum, the
    upper bound whatever the signs). Sorted by variant then offset."""
    runs = holdings[["variant", "offset"]].drop_duplicates().astype({"offset": int})
    ev = held[pd.to_datetime(held["ex_date"]) >= pd.Timestamp(since)] if len(held) else held
    out = []
    for r in runs.itertuples(index=False):
        sub = ev[(ev["variant"] == r.variant) & (ev["offset"] == r.offset)]
        out.append({"variant": r.variant, "offset": int(r.offset), "n_events": int(len(sub)),
                    "n_names": int(sub["symbol"].nunique()), "sum_hit": float(sub["equity_hit"].sum()),
                    "sum_abs_hit": float(sub["equity_hit"].abs().sum())})
    return pd.DataFrame(out, columns=["variant", "offset", "n_events", "n_names", "sum_hit", "sum_abs_hit"]
                        ).sort_values(["variant", "offset"]).reset_index(drop=True)


def write_csv(df: pd.DataFrame, path) -> None:
    tmp = str(path) + ".tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def run(membership_path=None, out_path=None, verbose: bool = True,
        holdings_path=None, held_out_path=None) -> pd.DataFrame:
    members = load_membership(membership_path)
    syms = sorted(members["symbol"].unique())
    cached = [s for s in syms if data_loader.load_cached(s) is not None]
    raw = data_loader.load_all(cached)
    panel, excluded, actions = clean_with_reasons(raw)
    kse = data_loader.load_index("KSE100")
    scorable = scorable_days(panel, kse) if len(panel) else pd.DataFrame()
    cov = coverage(members, raw, panel, excluded, actions, scorable)
    holdings = load_holdings(holdings_path)
    held = summ = None
    if holdings is not None:
        held = held_unverified(holdings, member_time(members, actions), pd.DatetimeIndex(panel["date"].unique()))
        write_csv(held, held_out_path or HELD_OUT)
        summ = held_summary(held, holdings)
        # Overall row: the WORST run's count and bound. One number has to
        # stand for ten runs (2 variants x 5 phases, more with seeds); the
        # maximum is the only aggregate that is still an upper bound.
        i = cov.index[cov["level"] == "all"]
        cov.loc[i, "n_held_unverified_moves"] = int(summ["n_events"].max()) if len(summ) else 0
        cov.loc[i, "held_unverified_bound"] = float(summ["sum_abs_hit"].max()) if len(summ) else 0.0
        cov.loc[i, "held_unverified_runs"] = ";".join(
            f"{r.variant}@{r.offset}:{r.n_events}/{r.sum_abs_hit:.4f}" for r in summ.itertuples())
    write_csv(cov, out_path or OUT)
    if verbose:
        print(f"PIT membership: {len(syms)} symbols with an interval ending on/after {MEMBERSHIP_SINCE}; "
              f"{len(cached)} have cached history, {len(excluded)} refused by the cleaner")
        for s, r in sorted(excluded.items()):
            print(f"  {s}: {r}")
        with pd.option_context("display.width", 220, "display.max_columns", 40):
            print("\nCoverage per membership window (snapshot effective date .. next), then per year, "
                  f"then the common window from {COMMON_START}:")
            print(cov[TABLE_COLS].to_string(index=False))
        print("tradeable = had a row the model could score (all features present: ~252 sessions after listing, "
              "and again after every masked session gap) AND cleared the Rs 25m entry gate that same day, "
              "at least once in the window")
        late = sorted((d, s) for s, d in first_scorable(scorable).items() if d >= pd.Timestamp(COMMON_START))
        if late:
            print(f"first scorable date inside the common window for {len(late)} names: "
                  + ", ".join(f"{s} {d.date()}" for d, s in late))
        for a, b in notice_gaps(windows(members, raw["date"].max())):
            print(f"NOTICE GAP: window {a.date()}..{b.date()} is {(b - a).days} days -- no recomposition notice "
                  f"found between {a.date()} and {b.date()}; membership inside it is the {a.date()} list")
        mt = member_time(members, actions)
        unv = mt[(mt["kind"] == "unknown") & (mt["ex_date"] >= COMMON_START)]
        inv = unv[unv["symbol"].isin(config.UNIVERSE)]
        print(f"\nUnverified moves > {config.SUSPICIOUS_RETURN:.0%} since {COMMON_START} while a constituent "
              f"(quarantined, not adjusted): {len(unv)} in {unv['symbol'].nunique()} names; "
              f"{len(inv)} of them in the letter-verified 56, {len(unv) - len(inv)} in added names "
              "-- an upper bound on exposure: a constituent the run never held cost it nothing")
        if held is None:
            print(f"HELD-name audit NOT POSSIBLE until pit_backtest.py has been rerun: no holdings log at "
                  f"{holdings_path or HOLDINGS} (written by pit_backtest.write_holdings since 2026-10-12); "
                  "the bias on the record multiple is bounded above by the counts, not measured")
        else:
            print(f"Held names that took an unverified move (from {holdings_path or HOLDINGS}), events with "
                  f"ex_date >= {COMMON_START}; sum_hit = sum of weight x raw_return (first-order equity effect, "
                  "signed), sum_abs_hit = sum of |weight x raw_return| (upper bound):")
            with pd.option_context("display.width", 200):
                print(summ.to_string(index=False))
            if held.empty:
                print("  none: no run held a name at the close before an unverified move")
            else:
                n_before = int((pd.to_datetime(held["ex_date"]) < pd.Timestamp(COMMON_START)).sum())
                print(f"  {len(held)} held events in all ({n_before} before {COMMON_START}: in the file, not in the table)")
            print(f"Saved {held_out_path or HELD_OUT}")
        print(f"Saved {out_path or OUT}")
    return cov


def main(argv: list[str]) -> int:
    run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
