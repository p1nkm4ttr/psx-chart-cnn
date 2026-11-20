"""
Feature engineering for the PSX ML project.

Run:
    python features.py

Reads data/clean/ (run clean.py first), computes ~27 predictive features
plus forward-looking targets, runs leakage tests, and writes a single
long-format table to data/features.parquet.

The one rule that matters: every feature at row t may use only information
available at or before the CLOSE of day t. The signal is computed after
the close; the earliest it can be acted on is day t+1. Targets are the
future the model tries to predict, so they alone may look forward.

Leakage is checked mechanically, not by eye: features are recomputed on a
panel truncated at several cut-off dates and must be bit-identical to the
full-panel values at those dates. If a feature ever peeks at the future,
truncating the future changes it and the test fails. Targets get the
mirror-image check: a label whose end date lies at or before the cut must
be identical on the truncated panel, and a label that reaches past the cut
must be NaN there (no label may be assembled from data outside its stated
horizon).

Review 2026-10-12 (findings 2 and 11):
  * The exchange calendar used for gap detection is data_loader.research_calendar (offline; in the source project it was load_daily_file)
    .research_calendar() (cached dates + index dates + recorded sessions +
    ACCEPTED operational gaps), not just the union of observed rows. A
    session missing from EVERY series used to vanish from the calendar, so
    labels spanning it were never voided.
  * Open-based targets (y_ret_1d_open, y_ret_5d_open, y_dir_5d_open)
    measure what a signal computed after the close of day t can actually
    earn: entry at the NEXT session's open, not at a close that has already
    printed. The close-to-close targets are kept unchanged for comparison.
"""

from __future__ import annotations

import sys
import numpy as np
import pandas as pd

import config
import data_loader
from clean import load_all_clean

# Feature column names, importable by train.py so the two files can never
# disagree about what the model sees.
FEATURES = [
    # momentum
    "ret_1d", "ret_5d", "ret_10d", "ret_21d", "ret_63d",
    "ma20_dist", "ma50_dist", "ma200_dist",
    "rsi_14", "macd_hist",
    # volatility
    "vol_10d", "vol_21d", "atr_14", "gk_vol_21d",
    # volume
    "vol_ratio_20d", "log_value_traded",
    # structure
    "range_pos_52w", "days_since_20d_high", "days_since_20d_low", "gap_open",
    # cross-sectional
    "rel_ret_1d", "rel_ret_21d", "xsec_rank_21d", "sector_rel_21d",
    # calendar
    "day_of_week", "month", "is_ramadan", "results_season",
]

TARGETS = ["y_dir_1d", "y_ret_1d", "y_dir_5d", "y_ret_5d", "y_vol_5d",
           "y_dir_21d", "y_ret_21d",
           # Next-open entry (review 2026-10-12, finding 2): the signal is
           # known after the close of t, so close[t] is not a price anyone
           # can trade at. y_ret_1d_open = close[t+1]/open[t+1]-1 and
           # y_ret_5d_open = close[t+5]/open[t+1]-1 are the returns a
           # next-morning entry could collect.
           "y_ret_1d_open", "y_ret_5d_open", "y_dir_5d_open"]

# Label END column per target: the date of the row that closes the label.
# The walk-forward splitter purges any training row whose label end falls
# inside the test period, so every target MUST be registered here -- an
# unregistered target would be trained with labels that reach into the
# test years. Open-based labels end on the same row as their close-based
# twins (close[t+1] resp. close[t+5]); the entry at open[t+1] does not
# move the end date. train.label_end_col must read this table: its own
# suffix rule ('end_' + last token) would map 'y_ret_5d_open' to a
# non-existent 'end_open' (request to the train.py owner, 2026-10-12).
LABEL_END_COLS = {
    "y_dir_1d": "end_1d", "y_ret_1d": "end_1d", "y_ret_1d_open": "end_1d",
    "y_dir_5d": "end_5d", "y_ret_5d": "end_5d", "y_vol_5d": "end_5d",
    "y_ret_5d_open": "end_5d", "y_dir_5d_open": "end_5d",
    "y_dir_21d": "end_21d", "y_ret_21d": "end_21d",
}
assert set(LABEL_END_COLS) == set(TARGETS), "every target needs a label-end column"


def label_end_col(target: str) -> str:
    """'y_dir_5d' / 'y_ret_5d' / 'y_vol_5d' / 'y_ret_5d_open' -> 'end_5d'."""
    try:
        return LABEL_END_COLS[target]
    except KeyError:
        raise KeyError(f"{target!r} has no registered label-end column; add it to "
                       "features.LABEL_END_COLS or the walk-forward purge cannot see it") from None

# Ramadan start dates (Gregorian), Islamic calendar drifts ~11 days/year.
# Approximate (moon-sighting shifts the true start by a day either way),
# which is fine for a seasonality flag: PSX volumes and intraday patterns
# change noticeably during fasting hours.
RAMADAN_STARTS = [
    "2016-06-06", "2017-05-27", "2018-05-16", "2019-05-06", "2020-04-24",
    "2021-04-13", "2022-04-02", "2023-03-23", "2024-03-11", "2025-03-01",
    "2026-02-18", "2027-02-08",
]


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """Wilder's RSI: 0-100, overbought/oversold oscillator.

    Written as 100*gain/(gain+loss) -- algebraically identical to the
    textbook form but well-defined when a window has no losses (RSI 100).
    Thin PSX stocks have genuinely flat stretches; a dead-flat window
    (no gains AND no losses) reads as neutral 50 rather than NaN, which
    would silently drop the row and misalign everything downstream.
    """
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, min_periods=n).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, min_periods=n).mean()
    return (100 * gain / (gain + loss)).where((gain + loss) > 0, 50.0)


def _days_since_extreme(close: pd.Series, window: int, mode: str) -> pd.Series:
    """Trading days since the rolling-window high (or low) was set.

    Recency of the extreme matters, not just distance from it: a stock
    sitting at a 20-day high set today behaves differently from one that
    set it three weeks ago and drifted.
    """
    fn = np.argmax if mode == "high" else np.argmin
    # argmax over the window returns the position of the extreme within
    # the window; (window-1) - position = days ago.
    pos = close.rolling(window).apply(lambda a: fn(a), raw=True)
    return (window - 1) - pos


# Rows-back each feature reads. A missing SESSION inside that window (the
# symbol has no row for an exchange day: suspension, no trade, or a lost
# download) makes a row-shift statistic mis-measure its horizon, so the
# feature is blanked for every row whose window contains such a gap
# (review 2026-09-28). Windows of 50+ rows are exempt and documented: one
# missing day moves a 200-row mean or a 252-row range by well under 1%,
# whereas blanking them would drop a year of rows after every gap.
FEATURE_WINDOWS = {
    "ret_1d": 1, "gap_open": 1, "rel_ret_1d": 1, "log_value_traded": 1,
    "ret_5d": 5, "ret_10d": 10, "vol_10d": 10, "rsi_14": 14, "atr_14": 14,
    "ret_21d": 21, "vol_21d": 21, "gk_vol_21d": 21, "rel_ret_21d": 21, "ma20_dist": 20,
    "vol_ratio_20d": 20, "days_since_20d_high": 20, "days_since_20d_low": 20, "macd_hist": 35,
    "ret_63d": 63,  # 63 rows: a gap in that window shifts the 3-month return's horizon by a day or two -- masked (it is a return, not a mean)
}
LONG_WINDOW_EXEMPT = ("ma50_dist", "ma200_dist", "range_pos_52w")


def session_gaps(dates: pd.Series, calendar: pd.DatetimeIndex | None) -> pd.Series:
    """True at row t when the step from row t-1 to row t skips at least one
    exchange session (per the calendar, see exchange_calendar)."""
    if calendar is None or len(dates) == 0:
        return pd.Series(False, index=dates.index)
    pos = pd.Series(np.arange(len(calendar)), index=calendar)
    p = pos.reindex(dates).to_numpy()
    if np.isnan(p).any():
        # A row dated off-calendar would make its step NaN and silently
        # un-flag the gap on either side of it. exchange_calendar() always
        # includes the panel's own dates, so this only fires on a caller
        # that built its own calendar.
        raise ValueError("symbol has rows on dates missing from the session calendar")
    step = np.diff(p)
    return pd.Series(np.r_[False, step > 1], index=dates.index)


def exchange_calendar(panel: pd.DataFrame, kse: pd.DataFrame) -> pd.DatetimeIndex:
    """Every session the exchange is known to have traded, for gap detection.

    Primary source is data_loader.research_calendar() (offline; was
    load_daily_file.research_calendar in the source project): cached symbol
    dates, index dates, sessions recorded in sessions.csv and ACCEPTED
    operational gaps. The last group is the point (review 2026-10-12,
    finding 11): a session that is absent from every cached series -- a
    day the pipeline missed and a human accepted as unrecoverable -- is
    invisible to the old "union of observed rows" calendar, so a 5-row
    label around it spanned six real sessions and was never voided. The
    panel's and index's own dates are unioned in as well: the clean panel
    can hold names the live cache does not (ENGRO, delisted), and
    session_gaps needs every row's date on the calendar. The old union is
    the fallback only when the snapshot's calendar files cannot be read."""
    observed = set(panel["date"].unique()) | set(kse["date"])
    # psx_cv (2026-10-20): the research calendar comes from data_loader.research_calendar(),
    # an offline reader of the frozen snapshot (raw caches, sessions.csv, accepted gaps);
    # the source project read it from load_daily_file, which is not part of this project.
    try:
        research = data_loader.research_calendar()
    except Exception as exc:  # noqa: BLE001  (a malformed sessions/pending row must not abort the build)
        print(f"  WARNING: research_calendar failed ({type(exc).__name__}: {exc}); gap calendar = observed dates only")
        research = pd.DatetimeIndex([])
    research = pd.DatetimeIndex(pd.to_datetime(research)).normalize()
    return pd.DatetimeIndex(sorted(observed | set(research)))


def build_symbol_features(df: pd.DataFrame, kse: pd.DataFrame, calendar: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """All single-symbol features. df must be one symbol, date-sorted.
    calendar: every exchange session (see exchange_calendar). When
    given, features whose lookback spans a missing session are blanked and
    targets whose forward window spans one are voided."""
    df = df.sort_values("date").reset_index(drop=True)
    o, h, l, c, v = df["open"], df["high"], df["low"], df["close"], df["volume"]
    out = df[["date", "close", "ex_date"]].copy()
    gap = session_gaps(df["date"], calendar)
    out["session_gap"] = gap.to_numpy()

    # --- momentum ---------------------------------------------------------
    ret1 = c.pct_change()
    out["ret_1d"] = ret1
    for n in (5, 10, 21, 63):
        out[f"ret_{n}d"] = c.pct_change(n)
    for n in (20, 50, 200):
        out[f"ma{n}_dist"] = c / c.rolling(n).mean() - 1
    out["rsi_14"] = _rsi(c)
    # MACD histogram, divided by price so a Rs 40 stock and a Rs 3,500
    # stock are on the same scale.
    ema12, ema26 = c.ewm(span=12).mean(), c.ewm(span=26).mean()
    macd = ema12 - ema26
    out["macd_hist"] = (macd - macd.ewm(span=9).mean()) / c

    # --- volatility -------------------------------------------------------
    out["vol_10d"] = ret1.rolling(10).std()
    out["vol_21d"] = ret1.rolling(21).std()
    # ATR uses true range (includes overnight gaps), normalised by price.
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    out["atr_14"] = tr.ewm(alpha=1 / 14, min_periods=14).mean() / c
    # Garman-Klass: intraday range carries volatility information that
    # close-to-close misses, especially with circuit breakers clipping closes.
    gk = 0.5 * np.log(h / l) ** 2 - (2 * np.log(2) - 1) * np.log(c / o) ** 2
    out["gk_vol_21d"] = np.sqrt(gk.rolling(21).mean())

    # --- volume -----------------------------------------------------------
    out["vol_ratio_20d"] = v / v.rolling(20).mean()
    out["log_value_traded"] = np.log10(c * v + 1)

    # --- structure --------------------------------------------------------
    hi52, lo52 = c.rolling(252).max(), c.rolling(252).min()
    out["range_pos_52w"] = (c - lo52) / (hi52 - lo52).replace(0, np.nan)
    out["days_since_20d_high"] = _days_since_extreme(c, 20, "high")
    out["days_since_20d_low"] = _days_since_extreme(c, 20, "low")
    out["gap_open"] = o / prev_c - 1  # today's open vs yesterday's close

    # --- vs KSE-100 -------------------------------------------------------
    k = kse.sort_values("date").set_index("date")["close"]
    kse_ret1 = k.pct_change().reindex(out["date"]).to_numpy()
    kse_ret21 = k.pct_change(21).reindex(out["date"]).to_numpy()
    out["rel_ret_1d"] = out["ret_1d"] - kse_ret1
    out["rel_ret_21d"] = out["ret_21d"] - kse_ret21

    # --- calendar ---------------------------------------------------------
    out["day_of_week"] = out["date"].dt.dayofweek
    out["month"] = out["date"].dt.month
    ramadan = pd.Series(False, index=out.index)
    for start in RAMADAN_STARTS:
        s = pd.Timestamp(start)
        ramadan |= (out["date"] >= s) & (out["date"] < s + pd.Timedelta(days=30))
    out["is_ramadan"] = ramadan.astype(int)
    # Dec-31 and Jun-30 fiscal year-ends dominate PSX; results cluster in
    # these months and carry announcement-driven volatility.
    out["results_season"] = out["date"].dt.month.isin([1, 2, 4, 7, 8, 10]).astype(int)

    # --- targets (the ONLY forward-looking columns) -----------------------
    out["y_ret_1d"] = c.shift(-1) / c - 1
    out["y_dir_1d"] = (out["y_ret_1d"] > 0).astype(float).where(out["y_ret_1d"].notna())
    # 5-day horizon: one round of transaction costs buys five days of
    # edge instead of one, so a weaker signal can survive them.
    out["y_ret_5d"] = c.shift(-5) / c - 1
    out["y_dir_5d"] = (out["y_ret_5d"] > 0).astype(float).where(out["y_ret_5d"].notna())
    # 21 days ~ one trading month: one round trip of costs spread over a
    # month of edge. Whether any edge survives that far out is the test.
    out["y_ret_21d"] = c.shift(-21) / c - 1
    out["y_dir_21d"] = (out["y_ret_21d"] > 0).astype(float).where(out["y_ret_21d"].notna())
    # Realised vol over the NEXT 5 days -- usually the most learnable
    # target. Built explicitly from the returns at t+1..t+5 so the
    # forward-looking window is impossible to misread.
    fwd = pd.concat([ret1.shift(-i) for i in range(1, 6)], axis=1)
    out["y_vol_5d"] = fwd.std(axis=1).where(fwd.notna().all(axis=1))
    # Next-open entry (review 2026-10-12, finding 2). The signal exists
    # only after the close of t, so the first price it can be executed at
    # is the open of t+1; a close-to-close label credits the overnight gap
    # to a trade that could never have had it. Entry open[t+1], exit
    # close[t+1] (1d) or close[t+5] (5d). Index rows carry NaN opens, so
    # these are NaN there by construction.
    next_open = o.shift(-1)
    out["y_ret_1d_open"] = c.shift(-1) / next_open - 1
    out["y_ret_5d_open"] = c.shift(-5) / next_open - 1
    out["y_dir_5d_open"] = (out["y_ret_5d_open"] > 0).astype(float).where(out["y_ret_5d_open"].notna())

    # Label END dates, one per horizon: the date of the row that closes the
    # label. Not features. The walk-forward splitter uses them to purge any
    # training row whose label reaches into the test period (a symbol with
    # gaps can span the market-day embargo).
    out["end_1d"] = df["date"].shift(-1)
    out["end_5d"] = df["date"].shift(-5)
    out["end_21d"] = df["date"].shift(-21)

    # A target that spans a corporate action ex-date is garbage (its
    # return mixes a price adjustment with a market move): blank it.
    # 1-day targets only span t+1; 5-day windows are poisoned by an
    # ex-date anywhere in t+1..t+5.
    # The open-based twins span the same rows (t+1, resp. t+1..t+5) and are
    # voided on exactly the same rule, so the two label families stay
    # comparable row for row.
    next_is_exdate = df["ex_date"].shift(-1).fillna(False).astype(bool)
    out.loc[next_is_exdate, ["y_dir_1d", "y_ret_1d", "y_ret_1d_open"]] = np.nan
    exdate_in_5d = pd.concat(
        [df["ex_date"].shift(-i).fillna(False) for i in range(1, 6)], axis=1
    ).any(axis=1)
    out.loc[exdate_in_5d, ["y_dir_5d", "y_ret_5d", "y_vol_5d", "y_ret_5d_open", "y_dir_5d_open"]] = np.nan
    exdate_in_21d = pd.concat(
        [df["ex_date"].shift(-i).fillna(False) for i in range(1, 22)], axis=1
    ).any(axis=1)
    # A target whose forward window spans a missing session is not a
    # 1/5/21-session return: void it exactly like an ex-date (review
    # 2026-09-28). Lookback features containing a gap are blanked below.
    g = gap.astype(int)
    for h_, cols in ((1, ["y_dir_1d", "y_ret_1d", "y_ret_1d_open"]),
                     (5, ["y_dir_5d", "y_ret_5d", "y_vol_5d", "y_ret_5d_open", "y_dir_5d_open"]),
                     (21, ["y_dir_21d", "y_ret_21d"])):
        fwd_gap = pd.concat([g.shift(-i).fillna(0) for i in range(1, h_ + 1)], axis=1).sum(axis=1) > 0
        out.loc[fwd_gap.to_numpy(), cols] = np.nan
    for col, w in FEATURE_WINDOWS.items():
        if col in out:
            back_gap = g.rolling(w, min_periods=1).sum() > 0
            out.loc[back_gap.to_numpy(), col] = np.nan
    out.loc[exdate_in_21d, ["y_dir_21d", "y_ret_21d"]] = np.nan

    return out


def build_all() -> pd.DataFrame:
    """Full feature panel: per-symbol features + cross-sectional columns."""
    panel = load_all_clean()
    kse = data_loader.load_index("KSE100")
    # Exchange calendar = every session the market is known to have
    # traded, including accepted gaps no series holds (finding 11).
    calendar = exchange_calendar(panel, kse)

    frames = []
    for symbol, df in panel.groupby("symbol"):
        f = build_symbol_features(df.drop(columns="symbol"), kse, calendar)
        f["symbol"] = symbol
        frames.append(f)
    feat = pd.concat(frames, ignore_index=True)

    # Cross-sectional: computed per DATE across symbols -- same-day data
    # from other stocks is information available at the close, not leakage.
    feat["xsec_rank_21d"] = feat.groupby("date")["ret_21d"].rank(pct=True)
    feat["sector"] = feat["symbol"].map(config.SECTORS)
    sector_mean = feat.groupby(["date", "sector"])["ret_21d"].transform("mean")
    feat["sector_rel_21d"] = feat["ret_21d"] - sector_mean

    # Drop warm-up rows (MA200/52-week windows still filling). Keep rows
    # with NaN targets: the latest rows have no future yet and are exactly
    # what predict_daily.py needs to score.
    feat = feat.dropna(subset=FEATURES).reset_index(drop=True)
    return feat.sort_values(["symbol", "date"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Leakage tests
# ---------------------------------------------------------------------------

def test_truncation_invariance(feat: pd.DataFrame, n_cuts: int = 3) -> None:
    """Features must not change when the future is deleted.

    Rebuild the whole panel from data truncated at several historical
    dates; every feature value at the cut date must match the full-panel
    value exactly. Any feature that peeks forward fails this.
    """
    dates = sorted(feat["date"].unique())
    cuts = [dates[len(dates) // 4], dates[len(dates) // 2], dates[-30]][:n_cuts]

    full_panel = load_all_clean()
    kse = data_loader.load_index("KSE100")
    # Same calendar source as build_all (research calendar incl. accepted
    # gaps), truncated like the data: at the cut date nothing after it is
    # known, the accepted-gap list included.
    calendar = exchange_calendar(full_panel, kse)

    for cut in cuts:
        trunc = full_panel[full_panel["date"] <= cut]
        kse_t = kse[kse["date"] <= cut]
        calendar_t = calendar[calendar <= cut]
        frames = []
        for symbol, df in trunc.groupby("symbol"):
            f = build_symbol_features(df.drop(columns="symbol"), kse_t, calendar_t)
            f["symbol"] = symbol
            frames.append(f)
        tf = pd.concat(frames, ignore_index=True)
        tf["xsec_rank_21d"] = tf.groupby("date")["ret_21d"].rank(pct=True)
        tf["sector"] = tf["symbol"].map(config.SECTORS)
        tf["sector_rel_21d"] = tf["ret_21d"] - tf.groupby(["date", "sector"])["ret_21d"].transform("mean")

        a = feat[feat["date"] == cut].set_index("symbol")[FEATURES].sort_index()
        b = tf[tf["date"] == cut].set_index("symbol")[FEATURES].sort_index()
        b = b.loc[a.index]  # warm-up rows dropped from feat, align on those

        if not np.allclose(a.to_numpy(float), b.to_numpy(float), rtol=1e-9, atol=1e-12, equal_nan=True):
            diff = (a - b).abs().max()
            raise AssertionError(
                f"LEAKAGE at cut {pd.Timestamp(cut).date()}: features changed when "
                f"the future was truncated.\nWorst columns:\n{diff.sort_values(ascending=False).head()}"
            )

        # Targets, the mirror image: a label is a function of the rows
        # inside its horizon and nothing else. With the future deleted, a
        # label whose registered end date is at or before the cut must be
        # unchanged, and one whose end lies past the cut (or is unknown)
        # must be NaN -- the truncated panel cannot know it. This catches a
        # label assembled from data outside its stated horizon, which the
        # walk-forward purge (keyed on the end column) could not protect.
        end_cols = sorted(set(LABEL_END_COLS.values()))
        m = feat.loc[feat["date"] <= cut, ["symbol", "date", *TARGETS, *end_cols]].merge(
            tf[["symbol", "date", *TARGETS]], on=["symbol", "date"], how="left", suffixes=("", "_t"))
        for col in TARGETS:
            full_v, trunc_v = m[col], m[col + "_t"]
            end = m[LABEL_END_COLS[col]]
            ends_in_past = end.notna() & (end <= cut)
            same = np.isclose(full_v, trunc_v, rtol=1e-9, atol=1e-12, equal_nan=True)
            bad = (ends_in_past & ~same) | (~ends_in_past & trunc_v.notna())
            if bad.any():
                raise AssertionError(
                    f"LEAKAGE at cut {pd.Timestamp(cut).date()}: {col} depends on data outside its "
                    f"horizon.\n{m.loc[bad, ['symbol', 'date', col, col + '_t']].head()}"
                )
    print(f"  truncation invariance: OK at {len(cuts)} cut dates "
          f"({len(FEATURES)} features unchanged; {len(TARGETS)} targets bounded by their end dates)")


def test_targets_are_future(feat: pd.DataFrame) -> None:
    """Targets at row t must be reconstructible from FUTURE closes only.

    Reconstructed from the CLEAN price panel, not from row adjacency in
    the feature table -- warm-up/NaN drops can remove interior rows, and
    shift(-1) on the filtered frame would then compare non-adjacent days.
    """
    clean = load_all_clean().sort_values(["symbol", "date"])
    g = clean.groupby("symbol")["close"]
    clean["exp_1d"] = g.shift(-1) / clean["close"] - 1
    clean["exp_5d"] = g.shift(-5) / clean["close"] - 1
    clean["exp_21d"] = g.shift(-21) / clean["close"] - 1
    # Open-based: entry at the NEXT row's open, never at this row's close.
    next_open = clean.groupby("symbol")["open"].shift(-1)
    clean["exp_1d_open"] = g.shift(-1) / next_open - 1
    clean["exp_5d_open"] = g.shift(-5) / next_open - 1

    exp_cols = ["exp_1d", "exp_5d", "exp_21d", "exp_1d_open", "exp_5d_open"]
    m = feat.merge(clean[["symbol", "date", *exp_cols]], on=["symbol", "date"], how="left")
    for col, exp in [("y_ret_1d", "exp_1d"), ("y_ret_5d", "exp_5d"),
                     ("y_ret_21d", "exp_21d"),
                     ("y_ret_1d_open", "exp_1d_open"), ("y_ret_5d_open", "exp_5d_open")]:
        got = m[col]
        ok = np.isclose(got, m[exp], rtol=1e-9, equal_nan=True) | got.isna()
        if not ok.all():
            bad = m.loc[~ok, ["symbol", "date"]].head()
            raise AssertionError(f"{col} misaligned with future prices:\n{bad}")
    # The direction labels must be the sign of their own return, never of
    # a neighbour's (a copy-paste slip here would be invisible to the AUC).
    for d, r in [("y_dir_1d", "y_ret_1d"), ("y_dir_5d", "y_ret_5d"),
                 ("y_dir_21d", "y_ret_21d"), ("y_dir_5d_open", "y_ret_5d_open")]:
        both = feat[d].notna() & feat[r].notna()
        if (feat[d].isna() != feat[r].isna()).any() or ((feat.loc[both, r] > 0).astype(float) != feat.loc[both, d]).any():
            raise AssertionError(f"{d} is not the sign of {r}")
    print("  target alignment: OK (1d, 5d, 21d close-to-close and 1d, 5d next-open returns match future prices)")


def main() -> int:
    path = config.DATA_DIR / "features.parquet"
    if path.exists() and "--force" not in sys.argv:   # 2026-11-07: data/ is a frozen snapshot (data/SNAPSHOT.md)
        print(f"refusing to overwrite {path}: data/ is the frozen snapshot recorded in data/SNAPSHOT.md "
              f"(every image, model and result here was built from it). A new snapshot is a new record; pass --force only for that.")
        return 2
    print("Building features from cleaned data...\n")
    feat = build_all()

    print("Leakage tests (the file is written only if they pass; 2026-11-07, review finding 3):")
    test_targets_are_future(feat)
    test_truncation_invariance(feat)
    feat.to_parquet(path, index=False)

    n_pred = feat["y_ret_1d"].isna().sum()
    print(f"Rows:      {len(feat):,} ({feat['symbol'].nunique()} symbols)")
    print(f"Dates:     {feat['date'].min().date()} to {feat['date'].max().date()}")
    print(f"Features:  {len(FEATURES)}   Targets: {len(TARGETS)}")
    print(f"Rows with no target yet (for live prediction): {n_pred}")

    print(f"\nSaved: {path}")
    print("Next step: train.py (walk-forward, baseline first)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
