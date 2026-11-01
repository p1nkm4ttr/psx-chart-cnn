"""
Offline readers for the frozen PSX price snapshot (course project psx_cv).

This module deliberately has NO network code. The research project it was
copied from (psx_ml) downloaded prices from the PSX portal through a session
client; that path was removed on 2026-10-20 when the snapshot was frozen.
Everything here reads parquet files already under data/raw. If a symbol is
missing, the answer is "not in the snapshot" -- never "download it".

Public API (the only names the rest of the project uses):
    raw_path(symbol)            path of a symbol's parquet under data/raw
    load_cached(symbol)         DataFrame or None
    load_index(name)            cached index rows (KSE100 / KSE100PR)
    load_all(symbols)           long-format panel: date, open, high, low, close, volume, symbol
    research_calendar()         every session the exchange is known to have traded (frozen)

Columns per symbol parquet: date, open, high, low, close, volume.
"""

from __future__ import annotations

import pandas as pd

import config

STANDARD_COLS = ["date", "open", "high", "low", "close", "volume"]

# Frozen operational records copied with the snapshot. They are read, never written.
DAILY_DIR = config.DATA_DIR / "daily_files"
SESSIONS = DAILY_DIR / "sessions.csv"
PENDING = DAILY_DIR / "pending.csv"
HOLIDAYS = DAILY_DIR / "holidays.csv"


def raw_path(symbol: str):
    return config.RAW_DIR / f"{symbol}.parquet"


def load_cached(symbol: str) -> pd.DataFrame | None:
    p = raw_path(symbol)
    if p.exists():
        return pd.read_parquet(p)
    return None


def load_index(name: str = "KSE100") -> pd.DataFrame:
    """Cached OHLCV history for an index (benchmark / cross-sectional features)."""
    df = load_cached(name)
    if df is None:
        raise FileNotFoundError(f"no cached data for {name} in the snapshot ({config.RAW_DIR}).")
    return df


def load_all(symbols=None) -> pd.DataFrame:
    """Load every cached symbol into one long-format DataFrame."""
    symbols = symbols or config.UNIVERSE
    frames = []
    for symbol in symbols:
        df = load_cached(symbol)
        if df is None:
            continue
        df = df.copy()
        df["symbol"] = symbol
        frames.append(df)

    if not frames:
        raise FileNotFoundError(f"no cached data in {config.RAW_DIR}; the snapshot is incomplete.")

    return pd.concat(frames, ignore_index=True).sort_values(["symbol", "date"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Exchange calendar for gap detection (features.exchange_calendar)
# ---------------------------------------------------------------------------

def _cache_dates(symbol: str) -> set:
    df = load_cached(symbol)
    if df is None or "date" not in df.columns:
        return set()
    return set(pd.to_datetime(df["date"]).dt.normalize())


def _session_evidence(sess: pd.DataFrame) -> pd.Series:
    """Rows of sessions.csv that evidence trading: a file was loaded or
    verified with at least one symbol, or the day was marked complete. A
    'calendar' row (listed holiday, no file) and a verification attempt that
    found nothing (n_symbols 0) are not sessions. Same rule as the source
    project's load_daily_file._session_evidence (2026-10-12, finding 9)."""
    source = sess.get("source", pd.Series("", index=sess.index)).astype(str).str.strip().str.lower()
    n = pd.to_numeric(sess.get("n_symbols", 0), errors="coerce").fillna(0)
    complete = sess.get("complete", False).astype(str).str.strip().str.lower().isin(["true", "1"])
    return (source != "calendar") & ((n > 0) | complete)


def research_calendar() -> pd.DatetimeIndex:
    """Every date the market is known to have traded, for the feature and
    label builder: the union of the live universe's cached dates, the index
    dates, sessions.csv rows that evidence trading, and ACCEPTED gap dates
    from the frozen pending queue (an accepted gap is a day the exchange
    traded but the cache never got; labels and lookbacks spanning it must
    be voided). Copied in substance from the source project's
    load_daily_file.research_calendar; reads the snapshot only."""
    dates: set = set()
    for s in list(config.UNIVERSE) + list(config.INDEXES):
        dates |= _cache_dates(s)
    if SESSIONS.exists():
        sess = pd.read_csv(SESSIONS)
        if len(sess):
            loaded = sess[_session_evidence(sess)]
            dates |= set(pd.to_datetime(loaded["date"]).dt.normalize())
    if PENDING.exists():
        pend = pd.read_csv(PENDING)
        if len(pend):
            acc = pend[pend["status"].astype(str).str.strip() == "accepted"]
            dates |= set(pd.to_datetime(acc["date"]).dt.normalize())
    return pd.DatetimeIndex(sorted(dates))


def listed_holidays() -> set:
    """Dates in the frozen holidays.csv (PSX's published calendar as of the snapshot)."""
    if not HOLIDAYS.exists():
        return set()
    h = pd.read_csv(HOLIDAYS)
    if "date" not in h.columns or not len(h):
        return set()
    return set(pd.to_datetime(h["date"]).dt.normalize())


def next_session_day(date) -> pd.Timestamp:
    """Next weekday after `date` that is not a listed holiday (the source
    loader's rule, offline)."""
    d = pd.Timestamp(date).normalize()
    hol = listed_holidays()
    while True:
        d = d + pd.offsets.BDay(1)
        if d not in hol:
            return d


if __name__ == "__main__":
    cal = research_calendar()
    print(f"snapshot: {len(list(config.RAW_DIR.glob('*.parquet')))} raw parquet files under {config.RAW_DIR}")
    print(f"research calendar: {len(cal)} sessions, {cal.min().date()} to {cal.max().date()}")
    print("This module has no download path. The data is a frozen snapshot; see data/SNAPSHOT.md.")
