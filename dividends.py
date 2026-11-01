"""
Cash dividends: ex-dates, per-share cash and the ex-date reference price.

Built 2026-10-12 after the external review of tr_window.dividends_panel
(review finding 1, verified by the orchestrator). Three defects lived there:

  1. A book closure AFTER the last known session mapped to the second-last
     session: `calendar.searchsorted(bc_start)` returns len(calendar) for
     any future date, and `calendar[pos - 2]` is then the same row for all
     of them. Sixteen payouts (POL's Rs 72.50 with book closure 2026-10-13
     among them) were credited on 2026-09-17 inside a test ending
     2026-09-18. Here such a row is 'unresolved' and never mapped.
  2. CHCC's identical announcement appears twice in the payouts file and
     was summed twice. Identical (symbol, book_closure, pct) rows are one.
  3. The simulator holds shares in BACK-ADJUSTED units while the panel
     credited RAW rupees per share. That scaling now lives in tr_window.py
     (it needs the clean and raw close panels); this module returns raw
     rupees per raw share, which is what a company actually pays.

Ex-date rule. A buyer must be on the register when the books close, so
the last cum-dividend session is the one whose trade settles on the day
before the closure starts: ex-date = settlement_days(bc_start) sessions
BEFORE the book-closure start, counted on the observed trading calendar.
NCCPL moved PSX equities from T+2 to T+1 on 2026-02-09
(https://www.nccpl.com.pk/transition-to-t1-settlement-cycle -- URL as given
by the review; not fetched here, the work order forbids network calls to
nccpl). Independent corroboration from our own log: POL's book closure
starts Tue 2026-10-13 and the exchange marked it XD on Mon 2026-10-12, one
session before (NOTEBOOK.md, "Monday 2026-10-12 fills"). The T+2 rule had
matched the observed drops for HUBC, LOTCHEM and the bonus events in
known_actions.csv, all of which pre-date the transition.

Interface (work order, shared interfaces):
    ex_dates()                       -> DataFrame[symbol, ex_date, cash, pct,
                                        book_closure, announced, status]
                                        status: resolved | unresolved | unparsed
    cash_on(symbol, date)            -> raw Rs per share going ex that day
    settlement_days(date)            -> 2 before 2026-02-09, 1 from it
    adjusted_reference(symbol, prev_close, date) -> prev_close - cash_on(...)

Payout percentages are of FACE VALUE (Rs 10 unless listed in FACE_VALUE),
the same assumption tr_window.py has carried since 2026-09-19.
"""

from __future__ import annotations

import re

import pandas as pd

import config

PAYOUTS = config.REPORT_DIR / "payouts_2025on.csv"

# NCCPL T+1 settlement from this date; T+2 before it. See module docstring.
T1_SETTLEMENT_FROM = pd.Timestamp("2026-02-09")

FACE_VALUE = {  # (symbol) -> list of (from_date, face_value)
    "KEL": [("2000-01-01", 3.5)],
    "MTL": [("2000-01-01", 10.0), ("2026-06-22", 5.0)],
    "KOHC": [("2000-01-01", 10.0), ("2025-08-25", 2.0)],
    "LUCK": [("2000-01-01", 10.0), ("2025-04-28", 2.0)],
    "SYS": [("2000-01-01", 10.0), ("2025-06-02", 2.0)],
    "UBL": [("2000-01-01", 10.0), ("2025-06-23", 5.0)],
}

# The announcement string, e.g. '40%(F) (D)' or '20%(i) (D)'. Only the
# trailing (D) rows are cash dividends; (B) is a bonus, (R) a right. The
# '(F)/(i)/(ii)' qualifier is OPTIONAL: the PSX page omits it on some rows
# (OGDC '40.50% (D)', book closure 12/03/2025, Rs 4.05/share) and a regex
# that demanded it dropped a real in-universe payout without a trace
# (review 2026-10-12, finding 1 follow-up). A (D) row that still fails
# to parse, or has no parsable book closure (NATF '360%i) (D)', closure
# '-'), is reported with status 'unparsed' rather than silently skipped.
_ANN_RE = re.compile(r"\s*([0-9.]+)\s*%?\s*(?:\((\w+)\))?\s*\((\w)\)")
_CASH_MARK = "(D)"  # presence in the announcement text = the row is a cash dividend
_BC_RE = re.compile(r"\s*(\d{2})/(\d{2})/(\d{4})")  # '13/10/2026 - 19/10/2026'


def face_value(sym: str, day: pd.Timestamp) -> float:
    fv = 10.0
    for start, v in FACE_VALUE.get(sym, []):
        if day >= pd.Timestamp(start):
            fv = v
    return fv


def settlement_days(date) -> int:
    """Sessions between trade and register entry: T+2 until the NCCPL T+1
    transition on 2026-02-09, T+1 from that day (dated by the book-closure
    start, i.e. the date the register is read)."""
    return 1 if pd.Timestamp(date) >= T1_SETTLEMENT_FROM else 2


def price_calendar() -> pd.DatetimeIndex:
    """Observed sessions from the clean parquet (never assume weekdays)."""
    from clean import load_all_clean  # noqa: PLC0415 -- clean imports data_loader; keep this module light
    return pd.DatetimeIndex(sorted(load_all_clean()["date"].unique()))


def parse_payouts(path=None) -> pd.DataFrame:
    """Cash-dividend rows of the payouts file, deduplicated.

    Columns: symbol, pct, book_closure, announced, parsed. The file is the
    PSX payouts page scraped as-is, so the same announcement can appear
    twice (CHCC 40%(F), book closure 06/10/2026, twice on 2026-10-12);
    identical (symbol, book_closure, pct) rows are one payout, not two.

    parsed=False rows carry the '(D)' mark but no usable (pct, book
    closure): pct is NaN where the amount itself did not parse and
    book_closure is NaT where the closure did not. They are kept -- with
    duplicates collapsed on the raw text -- so ex_dates() can list them as
    'unparsed' and a reader of the unresolved list can see that a payout
    exists which the pipeline cannot credit, instead of a count that looks
    complete."""
    p = pd.read_csv(path or PAYOUTS)
    ann_col = "Dividend Announcement"
    bc_col = "Book Closure Date"
    date_col = "Date / Time of Announcement"
    rows = []
    seen_unparsed: set[tuple] = set()
    # Column names carry spaces and a slash, which itertuples() renames to
    # positional _N fields (the old code read r._4 / r._6); dict rows keep
    # the real names.
    for rec in p.to_dict("records"):
        ann = str(rec.get(ann_col, ""))
        m = _ANN_RE.match(ann)
        is_cash = (m is not None and m.group(3) == "D") or _CASH_MARK in ann
        if not is_cash:
            continue  # bonus (B), right (R), or not a payout row at all
        bc_text = str(rec.get(bc_col, ""))
        mb = _BC_RE.match(bc_text)
        announced = pd.to_datetime(rec.get(date_col), errors="coerce") if date_col in rec else pd.NaT
        pct = float(m.group(1)) if m is not None and m.group(3) == "D" else float("nan")
        if m is not None and m.group(3) == "D" and mb:
            bc_start = pd.Timestamp(f"{mb.group(3)}-{mb.group(2)}-{mb.group(1)}")
            rows.append({"symbol": rec["symbol"], "pct": pct, "book_closure": bc_start,
                         "announced": announced, "parsed": True})
            continue
        # (D) in the text but no (pct, closure) pair to credit from.
        key = (rec["symbol"], ann.strip(), bc_text.strip())
        if key in seen_unparsed:
            continue
        seen_unparsed.add(key)
        bc_start = pd.Timestamp(f"{mb.group(3)}-{mb.group(2)}-{mb.group(1)}") if mb else pd.NaT
        rows.append({"symbol": rec["symbol"], "pct": pct, "book_closure": bc_start,
                     "announced": announced, "parsed": False})
    cols = ["symbol", "pct", "book_closure", "announced", "parsed"]
    if not rows:
        return pd.DataFrame(columns=cols)
    d = pd.DataFrame(rows, columns=cols)
    ok = d[d["parsed"]]
    # keep='first' keeps the earliest-listed announcement timestamp. Only
    # fully parsed rows share the (symbol, book_closure, pct) key; unparsed
    # rows (NaN/NaT would otherwise all collapse together) were deduplicated
    # on their raw text above.
    ok = ok.drop_duplicates(subset=["symbol", "book_closure", "pct"], keep="first")
    return pd.concat([ok, d[~d["parsed"]]], ignore_index=True)


def ex_dates(calendar: pd.DatetimeIndex | None = None, payouts=None) -> pd.DataFrame:
    """One row per payout with its ex-date on the observed calendar.

    status 'resolved': book-closure start lies inside [first, last] known
    session and settlement_days sessions exist before it; ex_date is the
    session settlement_days positions before the first session >= bc_start
    (if bc_start is a weekend or holiday, the sessions before it are the
    same ones -- the register is still read at bc_start).
    status 'unresolved': bc_start is after the last known session (the
    calendar does not yet contain the sessions the rule would count), or
    before the first, or there are too few sessions before it. ex_date is
    NaT; the row is NEVER mapped to a calendar boundary. cash is still
    filled (face value taken at bc_start, which is within two sessions of
    the true ex-date) so the amount is visible to whoever resolves it.
    status 'unparsed': the payouts row is marked (D) but its amount or its
    book closure could not be read (see parse_payouts). ex_date NaT, cash
    NaN; pct/book_closure carry whatever part did parse. Never credited,
    never summed -- listed so the gap is visible, not silent."""
    cal = price_calendar() if calendar is None else pd.DatetimeIndex(calendar).sort_values()
    d = parse_payouts(payouts)
    out = []
    for r in d.itertuples(index=False):
        bc = r.book_closure
        if not r.parsed:
            out.append({"symbol": r.symbol, "ex_date": pd.NaT, "cash": float("nan"), "pct": r.pct,
                        "book_closure": bc, "announced": r.announced, "status": "unparsed"})
            continue
        n = settlement_days(bc)
        ex, status = pd.NaT, "unresolved"
        # A closure that precedes its own announcement is a typo in the
        # source (POL 275%(i): announced 2026-02-24, book closure typed
        # 09/03/2025 -- the old code credited Rs 27.50 in March 2025).
        # Not resolvable from the file; listed, never credited.
        typo = pd.notna(r.announced) and bc < r.announced.normalize()
        if not typo and len(cal) and cal[0] <= bc <= cal[-1]:
            pos = int(cal.searchsorted(bc))  # first session >= bc_start
            if pos - n >= 0:
                ex, status = cal[pos - n], "resolved"
        fv_day = ex if status == "resolved" else bc
        out.append({"symbol": r.symbol, "ex_date": ex, "cash": r.pct / 100.0 * face_value(r.symbol, fv_day),
                    "pct": r.pct, "book_closure": bc, "announced": r.announced, "status": status})
    cols = ["symbol", "ex_date", "cash", "pct", "book_closure", "announced", "status"]
    if not out:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(out, columns=cols)


_CACHE: dict[str, pd.DataFrame] = {}


def _resolved() -> pd.DataFrame:
    if "table" not in _CACHE:
        t = ex_dates()
        _CACHE["table"] = t[t["status"] == "resolved"].reset_index(drop=True)
    return _CACHE["table"]


def cash_on(symbol: str, date) -> float:
    """Raw rupees per (raw) share going ex on `date` for `symbol`; 0.0 if none.
    Two payouts sharing an ex-date (final + interim) add up."""
    t = _resolved()
    if t.empty:
        return 0.0
    hit = t[(t["symbol"] == symbol) & (t["ex_date"] == pd.Timestamp(date))]
    return float(hit["cash"].sum()) if len(hit) else 0.0


def adjusted_reference(symbol: str, prev_close: float, date) -> float:
    """Reference price for circuit bands on a cash-dividend ex-date: the
    exchange resets LDCP by the dividend (POL 2026-10-12: 764.29 -> 691.79,
    Rs 72.50), so limit-up/down must be measured from the reduced level.
    Equals prev_close when nothing goes ex."""
    return float(prev_close) - cash_on(symbol, date)
