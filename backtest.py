"""
Honest backtest of the direction model.

Run:
    python backtest.py

Strategy: after each close, rank stocks by the model's predicted
probability that tomorrow is an up day. Hold the top TOP_N (equal weight)
among those above PROB_MIN; everything else is cash. Orders execute at
the NEXT morning's open -- the signal cannot be traded at the close that
produced it.

Realism rules:
  - Predictions are strictly out-of-sample: the same walk-forward scheme
    as train.py, so the model scoring year Y was trained only on years
    before Y (with an embargo gap).
  - Costs: 0.125% per side (~0.25% round trip: commission + CDC/SECP +
    slippage). Every entry and exit pays it.
  - Circuit breakers: if a stock opens within 0.1pp of that session's
    price band (CIRCUIT_RULES where verified, a causal trailing estimate
    before that -- see band_regime_series) measured from the exchange's
    reference price (previous close, less any cash dividend going ex that
    day), the trade is assumed unfillable -- no buying into a limit-up
    open, no selling into a limit-down open (you keep holding).
  - Suspensions/delistings: a suspended stock is held frozen at its last
    price; a delisted one (ENGRO, Jan 2025) is force-sold at its final
    close.
  - Participation is checked against each day's traded value so the
    simulated orders could actually have been absorbed by the market.

Benchmarks: KSE-100 buy-and-hold, and an equal-weight daily-rebalanced
portfolio of the same 56 stocks (cost-free -- a deliberately hard bar).
If the strategy can't beat those after costs, it isn't a strategy.

SURVIVORSHIP CAVEAT: the universe was screened in Aug 2026 on names that
are large and liquid TODAY. Every strategy row below trades only
survivors; the KSE-100 row does not. The equal-weight universe row is
therefore inflated, and every strategy-vs-index gap carries an unknown
bias in the strategy's favour that the liquidity gate does not remove.
A median that beats the index by a whisker is inside that bias.

Outputs: reports/backtest_daily.csv, reports/tearsheet.png.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor

import benchmarks
import config
import data_loader
from clean import load_all_clean
from features import FEATURES
from train import LGBM_PARAMS, label_end_col, walk_forward_splits

# --- strategy knobs --------------------------------------------------------
TOP_N = 3            # concentrated enough to express the signal, diversified enough to survive one bad name
PROB_MIN = 0.50      # don't go long a stock the model thinks will fall
COST_PER_SIDE = 0.00125
# Circuit-breaker band, VERIFIED entries only (review 2026-10-12, finding
# 3). Each row: (first session it is known to apply to, band as a fraction
# of the reference price, how it was verified). Only two observations
# exist; the day the band moved from 9.5% to 10% between them is unknown,
# so the 9.5% rule is carried until the 10% observation. Any date before
# the first row gets the trailing ESTIMATE from limit_gap_series(), and
# band_pct() labels it so. config.py is not edited this round, hence the
# table lives here (work order, shared interfaces).
CIRCUIT_RULES = [
    ("2026-08-13", 0.095, "broker terminal GetUpperLowerCap, 12/13 symbols"),
    ("2026-09-28", 0.10, "OGDC limit-up fill 347.86 = 316.24 x 1.10, demo terminal"),
]
# A rupee floor on the band (PSX is believed to widen the band for very
# cheap shares so that one tick is not the whole band) is NOT implemented:
# no fill or terminal row has verified its size, and the estimator below
# already ignores shares under Rs 50 so a floor cannot bias the regime.
CIRCUIT_MIN_RS = None
# An open within 0.1pp of the band is a locked market you can't realistically
# trade against: limit_gap = band - LOCK_MARGIN.
LOCK_MARGIN = 0.001
# Default limit gap when no per-date series is supplied (the 9.5% rule of
# 2026-08-13 less the margin). simulate() always uses the per-date series.
LIMIT_GAP = 0.094

# Point-in-time liquidity gate: enter a stock only if its trailing 60-day
# median value traded, AS OF THE SIGNAL DATE, clears this bar. The screen
# picked names liquid TODAY; without this gate the simulator trades them
# in years when they were nearly dead -- at prices nobody could deal in.
MIN_ENTRY_LIQUIDITY = 25_000_000  # Rs/day

# One tick of spread per side on top of commission. Negligible for a
# Rs 500 stock, ~0.25%/side for a Rs 4 one -- which is exactly why cheap
# volatile names look like free money under a flat-percentage cost model.
TICK = 0.01
START_CAPITAL = 1_000_000  # Rs
MAX_PARTICIPATION = 0.10   # of the volume assumed available around the open
# ASSUMPTION (stated 2026-09-19): an order placed at the open can draw on
# this share of the DAY's traded value. The cap used to be applied to the
# whole day's volume, which is not available at the open. 0.5 is a judgment,
# not a measurement; the notebook says so.
OPEN_VOLUME_SHARE = 0.5


BAND_REGIMES = np.array([0.05, 0.075, 0.10])  # the plausible PSX band sizes
BAND_WINDOW_MONTHS = 7                          # trailing months in the regime median


def band_regime_series(prices: pd.DataFrame) -> pd.Series:
    """Empirical daily price-band REGIME per session, ESTIMATED causally.

    PSX's circuit-breaker band has changed over the years; a single 9.4%
    threshold mis-classifies earlier limit-locked opens, and no
    authoritative dated table exists for the years before CIRCUIT_RULES.
    So the band is inferred from the data: for each month, the 99.9th
    percentile of absolute close-to-close moves among stocks priced above
    Rs 50 (so no rupee floor can be the binding limit; one wild day is not
    a band) is snapped to the nearest regime in BAND_REGIMES, and the
    regime for a month is the median of the snapped values of the
    BAND_WINDOW_MONTHS months BEFORE it -- a regime has to persist to
    count.

    Causal by construction (review 2026-10-12, finding 3): the old version
    used a CENTRED 7-month median, so prices from up to three months in
    the future set the threshold a trade was tested against -- truncating
    the history changed Feb-2020's threshold from 7.4% to 4.9% and
    Jul-2024's from 9.9% to 7.4%. Here a session in month M sees months
    M-7..M-1 only; the current month is excluded because its percentile is
    not known until the month ends. Appending later data cannot move an
    earlier value (test_backtest_bands.py checks this by truncation).

    This is an ESTIMATE, not the rule book: it detects a regime change
    only after the new band has been the trailing-window median, i.e.
    about four months late, and a month without any move near the band
    reads as the band below it. Where a verified rule exists, band_pct()
    and limit_gap_by_day() use that instead. The one exception to strict
    causality is the first month of the history, which has no trailing
    months and takes its own snapped value (2016-08, four years before the
    first test year); panel months BEFORE the first qualifying month (none
    on the real panel) take that same value rather than a later regime or
    a KeyError (verifier 2026-10-12)."""
    p = prices.sort_values(["symbol", "date"]).copy()
    p["ret"] = p.groupby("symbol")["close"].pct_change().abs()
    p = p[(p["close"] > 50) & (p["volume"] > 0)]
    monthly = p.groupby(p["date"].dt.to_period("M"))["ret"].quantile(0.999)
    snapped = monthly.apply(lambda x: BAND_REGIMES[np.argmin(np.abs(BAND_REGIMES - min(x, 0.11)))])
    # Months are a complete PeriodIndex so a month with no qualifying rows
    # (an outage) still occupies a slot in the window rather than letting
    # the window reach further back.
    # The month range is the PANEL's, not the first qualifying month's: a
    # panel whose early months have no share above Rs 50 used to KeyError
    # on those days (or, reindexed, pick a later regime). Identical to the
    # old series whenever the first panel month qualifies, as 2016-08 does.
    all_months = pd.period_range(prices["date"].min().to_period("M"), prices["date"].max().to_period("M"), freq="M")
    snapped = snapped.reindex(all_months).astype(float)
    trailing = snapped.shift(1).rolling(BAND_WINDOW_MONTHS, min_periods=1).median()
    trailing = trailing.ffill()                 # a window of only-missing months keeps the last regime
    first = snapped.first_valid_index()
    if first is None:                           # nothing above Rs 50 anywhere: widest regime, still 'estimated'
        trailing[:] = float(BAND_REGIMES.max())
    else:
        trailing.loc[:first] = float(snapped[first])   # startup exception, see docstring
    trailing = trailing.ffill()
    days = pd.DatetimeIndex(sorted(prices["date"].unique()))
    return pd.Series([float(trailing[d.to_period("M")]) for d in days], index=days)


def limit_gap_series(prices: pd.DataFrame) -> pd.Series:
    """Estimated limit gap per session = band_regime_series - LOCK_MARGIN
    (an open within 0.1pp of the band is a locked market). Trailing-only;
    see band_regime_series. Does NOT apply CIRCUIT_RULES -- use
    limit_gap_by_day() for the series the simulator trades against."""
    return band_regime_series(prices) - LOCK_MARGIN


# Kept so scripts written against the old name still run; the function
# behind it is now causal.
band_regimes = limit_gap_series


def _verified_rule(date) -> tuple[float, str] | None:
    """The CIRCUIT_RULES row in force on `date`, or None before the first."""
    d = pd.Timestamp(date).normalize()
    hit = None
    for date_from, pct, source in CIRCUIT_RULES:
        if d >= pd.Timestamp(date_from):
            hit = (pct, source)
    return hit


_REGIME_CACHE: dict[str, pd.Series] = {}


def band_pct(date, prices: pd.DataFrame | None = None) -> tuple[float, str]:
    """Circuit-breaker band in force for the session on `date`, as
    (fraction, 'verified'|'estimated').

    'verified' comes from CIRCUIT_RULES. 'estimated' is the causal trailing
    estimate from band_regime_series over `prices` (the clean panel is
    loaded once and cached when none is given); a date after the last
    session in the panel carries the last estimate forward, a date before
    the first carries the first one back -- both still labelled estimated.
    The driver's no-chase cap for the next session goes through here."""
    rule = _verified_rule(date)
    if rule is not None:
        return float(rule[0]), "verified"
    if prices is None:
        if "clean" not in _REGIME_CACHE:
            _REGIME_CACHE["clean"] = band_regime_series(load_all_clean())
        series = _REGIME_CACHE["clean"]
    else:
        series = band_regime_series(prices)
    d = pd.Timestamp(date).normalize()
    v = series.asof(d)
    if pd.isna(v):  # before the first observed session
        v = series.iloc[0]
    return float(v), "estimated"


def limit_gap_by_day(prices: pd.DataFrame, dates: pd.DatetimeIndex | None = None) -> tuple[pd.Series, pd.Series]:
    """(limit_gap, source) per session for the simulator: the verified rule
    less LOCK_MARGIN where CIRCUIT_RULES covers the date, the causal
    estimate everywhere else. `dates` defaults to the panel's sessions."""
    est = limit_gap_series(prices)
    if dates is not None:
        est = est.reindex(pd.DatetimeIndex(dates)).ffill().bfill()
    source = pd.Series("estimated", index=est.index, dtype=object)
    for date_from, pct, _src in CIRCUIT_RULES:
        covered = est.index >= pd.Timestamp(date_from)
        est.loc[covered] = pct - LOCK_MARGIN
        source.loc[covered] = "verified"
    return est, source


def _dividends_module():
    """dividends.py (another author, 2026-10-12). Imported lazily so the
    backtest still runs -- with the old prev-close reference and a printed
    note -- if the module is missing."""
    try:
        import dividends as DV  # noqa: PLC0415
    except ImportError:
        print("NOTE: dividends.py not found; limit checks use the previous close "
              "unadjusted on cash-dividend ex-dates.")
        return None
    return DV


def limit_reference(close_ffill: pd.DataFrame, raw_close: pd.DataFrame | None = None,
                    table: pd.DataFrame | None = None) -> pd.DataFrame:
    """Reference price (date x symbol) that limit-up/down opens are measured
    from: the previous close, reduced by any cash dividend going ex that
    day (review 2026-10-12, finding 3).

    The exchange resets LDCP by the dividend on the ex-date (POL
    2026-10-12: 764.29 -> 691.79 for Rs 72.50), so against the raw
    previous close a normal ex-date open looks limit-down and a fill that
    actually happened is refused. dividends.adjusted_reference() gives the
    reduced level in RAW rupees; the simulator's panel is back-adjusted, so
    the result is rescaled by clean/raw of the previous session (the same
    basis as tr_window.dividends_panel). Without a raw panel the factor is
    1. `table` is dividends.ex_dates() output (injected by tests); by
    default it is resolved on the panel's own calendar.

    COVERAGE (stated 2026-10-12): the payouts file starts in 2025, so the
    adjustment exists only for ex-dates 2025-02-06 onward. Every earlier
    session -- all of the 2020-2024 test years -- keeps the unadjusted
    previous close as the reference, and an ex-date open there can still
    be refused as limit-down the way POL's 2026-10-12 fill would have been.
    Historical per-symbol dividend data is not available free (NOTEBOOK.md,
    dividend bias note), so this is recorded, not fixed.

    WITHOUT a raw panel (verifier 2026-10-12): the dividend is raw rupees
    and the price is back-adjusted, so subtracting it unscaled overstates
    the cut wherever a later bonus/split shrank the clean series (MTL
    2025-03-03: Rs 45 off a 0.5x-adjusted price; six such cells on the
    real panel: MTL x3, SYS, UBL x2). The previous raw close is therefore
    read per symbol from the archive (data_loader.load_cached, data/raw,
    no network); a cell with no archive row for the previous session is
    left UNADJUSTED and counted in a printed note. Raw rupees are never
    taken off an adjusted price."""
    ref = close_ffill.shift(1)
    DV = _dividends_module()
    if DV is None:
        return ref
    if table is None:
        table = DV.ex_dates(calendar=close_ffill.index)
    res = table[table["status"] == "resolved"]
    if res.empty:
        return ref
    if raw_close is not None:
        raw_prev = raw_close.reindex(index=close_ffill.index, columns=close_ffill.columns).ffill().shift(1)
    else:
        raw_prev = _archive_prev_close(close_ffill, [s for s in res["symbol"].unique() if s in close_ffill.columns])
    skipped = 0
    for d, s in zip(res["ex_date"], res["symbol"]):
        if d not in ref.index or s not in ref.columns:
            continue
        prev_clean, prev_raw = ref.at[d, s], raw_prev.at[d, s]
        if not (np.isfinite(prev_clean) and np.isfinite(prev_raw) and prev_raw > 0):
            if np.isfinite(prev_clean) and DV.cash_on(s, d) != 0.0:
                skipped += 1   # a dividend the simulator could not scale: cell left as the previous close
            continue
        if DV.cash_on(s, d) == 0.0:
            continue
        ref.at[d, s] = DV.adjusted_reference(s, prev_raw, d) * prev_clean / prev_raw
    if skipped:
        print(f"NOTE: limit reference: {skipped} cash-dividend cell(s) left unadjusted -- no raw close to "
              "scale the dividend into back-adjusted prices (pass raw_close to simulate for these)")
    return ref


def _archive_prev_close(close_ffill: pd.DataFrame, symbols) -> pd.DataFrame:
    """Previous-session RAW close (date x symbol) for `symbols`, from the
    cached archive (data_loader.load_cached: one parquet per symbol under
    data/raw, read-only, no network), aligned to the clean panel's calendar
    and forward-filled then shifted exactly like the raw panel simulate()
    is normally given. A symbol without an archive file is a NaN column,
    so limit_reference leaves its cells unadjusted and counts them."""
    cols = {}
    for s in symbols:
        df = data_loader.load_cached(s)
        if df is None or len(df) == 0 or "close" not in df.columns:
            continue
        df = df.sort_values("date").drop_duplicates("date", keep="last")
        cols[s] = pd.Series(df["close"].astype(float).to_numpy(), index=pd.DatetimeIndex(pd.to_datetime(df["date"])))
    raw = pd.DataFrame(cols, index=close_ffill.index if not cols else None)
    return raw.reindex(index=close_ffill.index, columns=close_ffill.columns).ffill().shift(1)


def _next_session(date) -> pd.Timestamp:
    """Next weekday after `date` that is not a listed holiday (the loader's
    rule, load_daily_file.next_session_day); plain next weekday if the
    holiday file cannot be read. Same fallback as predict_daily._next_session
    so the sheet and this module project the calendar identically."""
    try:
        # psx_cv: offline rule from the frozen holidays.csv (data_loader.next_session_day);
        # the source project asked load_daily_file, which is not part of this project.
        return data_loader.next_session_day(pd.Timestamp(date))
    except Exception:  # noqa: BLE001 -- holiday file unreadable: fall back to the next weekday
        return pd.Timestamp(date).normalize() + pd.offsets.BDay(1)


_FWD_XD_CACHE: dict[pd.Timestamp, dict[str, float]] = {}


def forward_xd_cash(next_date) -> dict[str, float]:
    """symbol -> raw Rs/share going ex on `next_date` for payouts whose book
    closure starts AFTER the last cached session (review 2026-10-12,
    finding 3, second pass).

    dividends.ex_dates() places ex-dates on the OBSERVED calendar and marks
    a closure beyond its last session 'unresolved' (cash_on() = 0). That is
    right for the simulator, whose calendar is complete, and wrong for the
    one call that matters live: the evening sheet's ex-date is tomorrow,
    always one session past the cache. On Friday 2026-10-09's sheet POL's
    Rs 72.50 (book closure Tue 2026-10-13) was unresolved, so the bare
    no_chase_caps printed 840.71 against the exchange's 760.96; the right
    number only came out because predict_daily.caps_for subtracted the
    dividend before calling here. The projection now lives in this module
    so no_chase_caps is correct on its own (record_exits and any other
    direct caller get the same answer as the sheet).

    Rule, identical to dividends.ex_dates(): the calendar is extended with
    the loader's next-session rule (weekdays less listed holidays) and the
    ex-date is settlement_days(bc) sessions before the first session on or
    after the closure start. A row counts when that lands on `next_date`.
    Only 'unresolved' rows are summed, so a row the module resolves itself
    (cash_on > 0) is never subtracted twice. Typo rows (closure before its
    own announcement) are skipped, as the module skips them. Cached per
    next_date because ex_dates() reloads the clean parquet; tests that
    monkeypatch dividends.ex_dates must clear _FWD_XD_CACHE."""
    nd = pd.Timestamp(next_date).normalize()
    if nd in _FWD_XD_CACHE:
        return _FWD_XD_CACHE[nd]
    out: dict[str, float] = {}
    DV = _dividends_module()
    if DV is not None:
        try:
            t = DV.ex_dates()
            u = t[(t["status"] == "unresolved") & t["book_closure"].notna()]
            for r in u.itertuples(index=False):
                bc = pd.Timestamp(r.book_closure).normalize()
                if bc <= nd or (pd.notna(r.announced) and bc < pd.Timestamp(r.announced).normalize()):
                    continue
                n = DV.settlement_days(bc)
                d, k = nd, 0
                while d < bc and k <= n:      # k = sessions from nd to the first session >= bc
                    d = _next_session(d)
                    k += 1
                if k == n:
                    out[r.symbol] = out.get(r.symbol, 0.0) + float(r.cash)
        except Exception as exc:  # noqa: BLE001 -- payouts file unreadable: no forward adjustment, say so once
            print(f"  (forward ex-date check skipped: {type(exc).__name__}: {exc})")
    _FWD_XD_CACHE[nd] = out
    return out


def xd_cash_on(symbol: str, next_date) -> float:
    """Raw Rs/share going ex on `next_date` for `symbol`: the dividends
    module's resolved amount plus the forward-projected one (a row is one
    or the other, never both). 0.0 if none or if dividends.py is missing."""
    DV = _dividends_module()
    if DV is None:
        return 0.0
    nd = pd.Timestamp(next_date).normalize()
    return float(DV.cash_on(symbol, nd)) + forward_xd_cash(nd).get(symbol, 0.0)


def no_chase_caps(symbol: str, close: float, date, next_date=None,
                  cash: float | None = None) -> tuple[float, float]:
    """(upper_cap, lower_lock) for the NEXT session after `date`, from
    today's official `close` in raw rupees. Correct on its own, including
    the live case where the dividend's book closure lies past the cached
    calendar (xd_cash_on projects it; review 2026-10-12, finding 3).

    The band is band_pct(next session) -- the rule in force on the day the
    order would trade, verified or estimated -- applied to the reference
    the exchange will use that day: today's close less any cash dividend
    going ex on the next session (today's close unchanged if none, or if
    dividends.py is missing). Rounded INWARD to 2dp (floor on the upper
    cap, ceil on the lower lock), the convention predict_daily.py has used
    since 2026-08-13 and that matched the broker terminal's caps; the
    product is rounded to 6dp first so float noise (e.g. 1.1 * 100 =
    110.00000000000001) cannot flip a cent.

    POL, Friday 2026-10-09: close 764.29, Rs 72.50 ex on Monday ->
    reference 691.79, 10% band -> upper 760.96, lower 622.62. Against the
    unadjusted close the caps would have been 840.71 / 687.87, and the
    actual Monday fill at 687.80 would have read as limit-down.

    `next_date` defaults to data_loader.next_session_day(date) (next
    weekday that is not a listed holiday); pass it explicitly to pin it.
    `cash` overrides the dividend lookup: pass the Rs/share the caller has
    already established (0.0 = "close is the reference, subtract nothing").
    A caller that has ALREADY taken the dividend off `close` must pass
    cash=0.0, or the live T+1 case is subtracted twice."""
    import math  # noqa: PLC0415

    next_date = pd.Timestamp(_next_session(date) if next_date is None else next_date).normalize()
    pct, _source = band_pct(next_date)
    ref = float(close) - (xd_cash_on(symbol, next_date) if cash is None else float(cash))
    upper = math.floor(round(ref * (1 + pct) * 100, 6)) / 100
    lower = math.ceil(round(ref * (1 - pct) * 100, 6)) / 100
    return upper, lower


def oos_probabilities(feat: pd.DataFrame, target: str = "y_dir_1d") -> pd.DataFrame:
    """Walk-forward out-of-sample P(up over the horizon) for every test row."""
    parts = []
    for year, tr, te in walk_forward_splits(feat["date"], feat[label_end_col(target)]):
        train_rows = feat.loc[tr].dropna(subset=[target])
        model = LGBMClassifier(**LGBM_PARAMS).fit(
            train_rows[FEATURES], train_rows[target].astype(int)
        )
        test_rows = feat[te]
        parts.append(
            pd.DataFrame(
                {
                    "date": test_rows["date"].values,
                    "symbol": test_rows["symbol"].values,
                    "prob_up": model.predict_proba(test_rows[FEATURES])[:, 1],
                }
            )
        )
        print(f"  {year}: trained on {len(train_rows):,} rows, scored {len(parts[-1]):,}")
    return pd.concat(parts, ignore_index=True)


def oos_vol_panel(feat: pd.DataFrame) -> pd.DataFrame:
    """Walk-forward out-of-sample predicted 5-day vol, same scheme as probs.

    Sizing on volatility is only honest if the volatility forecast is
    itself out-of-sample -- otherwise the weights quietly encode the
    future.
    """
    parts = []
    for year, tr, te in walk_forward_splits(feat["date"], feat["end_5d"]):
        train_rows = feat.loc[tr].dropna(subset=["y_vol_5d"])
        model = LGBMRegressor(**LGBM_PARAMS).fit(
            train_rows[FEATURES], train_rows["y_vol_5d"]
        )
        test_rows = feat[te]
        parts.append(
            pd.DataFrame(
                {
                    "date": test_rows["date"].values,
                    "symbol": test_rows["symbol"].values,
                    "pred_vol": model.predict(test_rows[FEATURES]),
                }
            )
        )
        print(f"  {year}: vol model on {len(train_rows):,} rows")
    return pd.concat(parts, ignore_index=True)


def _rebalance_to_target(
    d, sig_day, rank, buy_list, keep_list, hold, state,
    open_px, close_ffill, gap, value_traded, liq, vol_panel,
    vpm, top_n, weight_mode, vol_target, side_cost, limit_gap=LIMIT_GAP,
):
    """Trade the portfolio toward explicit target weights.

    Needed for the sizing test: the drift path only buys entries and sells
    exits, so winners grow and the realised weights are whatever the
    market made them. To compare weighting SCHEMES the portfolio has to
    actually be pushed to its targets -- and the extra rebalancing trades
    must pay costs like any other, which is part of what is being tested.
    """
    intended = sorted(
        set(buy_list) | {s for s in hold if s in keep_list},
        key=lambda s: rank.get(s, 1e9),
    )[:top_n]

    # Entry gates apply to names not already held.
    ok = []
    for s in intended:
        o = open_px.at[d, s] if s in open_px.columns else np.nan
        if not o > 0 or gap.at[d, s] >= limit_gap:
            continue
        if s not in hold:
            liquid = liq.at[d, s] if s in liq.columns else np.nan
            if not liquid > MIN_ENTRY_LIQUIDITY:
                continue
        ok.append(s)

    equity = state["cash"] + sum(hold[s] * close_ffill.at[sig_day, s] for s in hold)

    weights = {}
    if ok:
        if weight_mode == "invvol" and vol_panel is not None:
            inv = {}
            for s in ok:
                v = vol_panel.at[sig_day, s] if s in vol_panel.columns else np.nan
                if v is not None and np.isfinite(v) and v > 0:
                    inv[s] = 1.0 / v
            if inv:
                tot = sum(inv.values())
                weights = {s: w / tot for s, w in inv.items()}
        if not weights:
            weights = {s: 1.0 / len(ok) for s in ok}

    exposure = 1.0
    if vol_target and vpm is not None and weights and vol_panel is not None:
        port_vol = sum(
            w * vol_panel.at[sig_day, s]
            for s, w in weights.items()
            if s in vol_panel.columns and np.isfinite(vol_panel.at[sig_day, s])
        )
        target = vpm.get(sig_day, np.nan)
        if np.isfinite(target) and port_vol > 0:
            exposure = min(1.0, target / port_vol)  # never levered

    targets = {s: equity * exposure * w for s, w in weights.items()}
    for s in hold:
        targets.setdefault(s, 0.0)

    # Sells first, so their proceeds are available to fund the buys.
    for s in list(targets):
        o = open_px.at[d, s] if s in open_px.columns else np.nan
        if not o > 0 or s not in hold:
            continue
        delta = targets[s] - hold[s] * o
        if delta >= -equity * 0.005:  # no dust trades
            continue
        if gap.at[d, s] <= -limit_gap:  # cannot sell into a locked-down open
            continue
        day_cap = MAX_PARTICIPATION * OPEN_VOLUME_SHARE * value_traded.at[d, s]
        if not day_cap > 0:
            continue
        sellable = min(hold[s], -delta / o, day_cap / o)
        value = sellable * o
        hold[s] -= sellable
        if hold[s] * o < 1:
            hold.pop(s)
        c = side_cost(o)
        state["cash"] += value * (1 - c)
        state["cost"] += value * c
        state["traded"] += value
        state["max_part"] = max(state["max_part"], value / value_traded.at[d, s])

    for s, tgt in targets.items():
        o = open_px.at[d, s] if s in open_px.columns else np.nan
        if not o > 0 or tgt <= 0:
            continue
        delta = tgt - hold.get(s, 0.0) * o
        if delta <= equity * 0.005:
            continue
        day_cap = MAX_PARTICIPATION * OPEN_VOLUME_SHARE * value_traded.at[d, s]
        spend = min(delta, state["cash"], day_cap if day_cap > 0 else 0.0)
        if spend <= 0:
            continue
        c = side_cost(o)
        shares = spend / (o * (1 + c))
        hold[s] = hold.get(s, 0.0) + shares
        state["cash"] -= spend
        state["cost"] += shares * o * c
        state["traded"] += shares * o
        state["max_part"] = max(state["max_part"], shares * o / value_traded.at[d, s])


def simulate(
    prices: pd.DataFrame,
    probs: pd.DataFrame,
    top_n: int = TOP_N,
    prob_min: float = PROB_MIN,
    keep_rank: int | None = None,
    cost: float = COST_PER_SIDE,
    rebalance_every: int = 1,
    rebalance_offset: int = 0,
    vol_panel: pd.DataFrame | None = None,
    weight_mode: str | None = None,
    vol_target: bool = False,
    raw_close: pd.DataFrame | None = None,
    eligible: pd.DataFrame | None = None,
    dividends: pd.DataFrame | None = None,
    holdings_log: list[dict] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Daily portfolio simulation with costs, limits and delistings.

    keep_rank adds hysteresis: a stock is BOUGHT only when it enters the
    top top_n, but SOLD only when it falls below rank keep_rank. With 14
    stocks and a noisy signal, the top-3 membership flips constantly;
    hysteresis cuts turnover (and its costs) by an order of magnitude
    while holding roughly the same stocks. None means keep_rank = top_n
    (sell the moment a stock leaves the buy list).

    holdings_log (review 2026-10-12, finding 5): when a list is given, one
    dict {"date", "symbol", "weight"} is appended per position held after
    EACH session's close -- frozen/suspended names included, at their last
    close -- with weight = shares x close / equity. The coverage audit
    (pit_coverage.held_unverified) joins it with the unverified >15% moves
    to say which held names took one, which the constituent-level counts
    could only bound. Pure observation: the default None leaves curve and
    stats bit-identical (test_backtest_bands.py section 6 proves it).
    """
    open_px = prices.pivot(index="date", columns="symbol", values="open")
    close_px = prices.pivot(index="date", columns="symbol", values="close")
    value_traded = (
        prices.assign(val=prices["close"] * prices["volume"])
        .pivot(index="date", columns="symbol", values="val")
    )
    close_ffill = close_px.ffill()
    # Tick cost must be charged in the price units of the day, not on a
    # back-adjusted series (a 9-for-1 split otherwise makes the historical
    # tick look 9x larger). raw_close is the unadjusted close panel; it also
    # scales the cash dividend in the limit reference below.
    raw_given = raw_close is not None
    if raw_close is None:
        raw_close = close_px
    # Limit-up/down is measured from the exchange's reference price, which
    # on a cash-dividend ex-date is the previous close LESS the dividend --
    # not the previous close (review 2026-10-12, finding 3). The reference
    # gets the caller's raw panel or NONE: substituting the clean panel as
    # "raw" would subtract raw rupees from adjusted prices (verifier).
    gap = open_px / limit_reference(close_ffill, raw_close if raw_given else None) - 1
    last_date = prices.groupby("symbol")["date"].max()
    # Trailing 60d median turnover, shifted one day so the gate only uses
    # information available at the signal close.
    liq = value_traded.rolling(60, min_periods=20).median().shift(1)

    prob_panel = probs.pivot(index="date", columns="symbol", values="prob_up")
    days = prob_panel.index.intersection(close_px.index).sort_values()
    # Per-date price-band limit: verified rule where one exists, causal
    # (trailing-only) estimate before that -- not one constant, and never a
    # value that later prices could change.
    limit_by_day, _band_source = limit_gap_by_day(prices, close_px.index)

    keep_rank = keep_rank or top_n
    # eligible: date x symbol boolean -- a name may be BOUGHT only when it was
    # in the index on the signal date (point-in-time universe). Holdings that
    # drop out are not force-sold; the rank rule handles exits as usual.
    # dividends: date x symbol cash per share, credited on the ex-date to
    # positions held at the prior close, so a total-return curve can be
    # compared with the total-return KSE100.
    if eligible is not None:
        eligible = eligible.reindex(index=close_px.index, columns=close_px.columns).fillna(False)
    if dividends is not None:
        dividends = dividends.reindex(index=close_px.index, columns=close_px.columns).fillna(0.0)
    total_dividends = 0.0
    cash, hold = float(START_CAPITAL), {}  # symbol -> shares
    # The curve starts AT starting capital on the first signal day, so the
    # multiple is final/START_CAPITAL. (Before 2026-09-19 it started after
    # the first trade day and divided by that day's equity: 5.30x vs 5.35x.)
    rows = [{"date": days[0], "equity": float(START_CAPITAL), "n_held": 0,
             "cash": float(START_CAPITAL)}]
    total_cost, total_traded, max_part = 0.0, 0.0, 0.0
    # Mutable box so the rebalance helper can report cash/cost back without
    # a class; the drift path keeps using the plain locals.
    state = {"cash": cash, "cost": 0.0, "traded": 0.0, "max_part": 0.0}

    vpm = None
    if vol_panel is not None and vol_target:
        # Point-in-time median predicted vol: the expanding median of the
        # daily cross-sectional median, so the target never uses a level
        # the strategy could not have known yet.
        daily_med = vol_panel.median(axis=1)
        vpm = daily_med.expanding(min_periods=20).median()

    def side_cost(px: float, d=None, sym=None) -> float:
        # Commission+slippage plus one tick of spread, in the RAW price
        # units of that day. The zero-cost variant stays truly zero: it
        # measures the signal, not the world.
        if cost == 0:
            return 0.0
        tick_px = px
        if d is not None and sym is not None and sym in raw_close.columns:
            rp = raw_close.at[d, sym] if d in raw_close.index else np.nan
            if np.isfinite(rp) and rp > 0:
                tick_px = rp
        return cost + TICK / tick_px

    def record_holdings(d, equity: float) -> None:
        # Called at every point a curve row is appended for session d, so
        # the log has exactly one row per held position per session. The
        # first row (days[0], nothing held yet) contributes none.
        if holdings_log is None:
            return
        for s in hold:
            value = hold[s] * close_ffill.at[d, s]
            holdings_log.append({"date": d, "symbol": s,
                                 "weight": value / equity if equity > 0 else np.nan})

    for i in range(1, len(days)):
        d, sig_day = days[i], days[i - 1]
        # rebalance_offset shifts WHICH days are rebalance days. With a
        # 21-day cadence there are 21 equally arbitrary choices; a real
        # edge should survive all of them, so this is the robustness knob.
        trade_today = (i - 1 - rebalance_offset) % rebalance_every == 0

        # Dividends going ex today accrue to what was held at yesterday's close.
        if dividends is not None and hold:
            paid = sum(hold[s] * float(dividends.at[d, s]) for s in hold if s in dividends.columns)
            if paid > 0:
                cash += paid
                total_dividends += paid

        # Signals from yesterday's close: what to buy, what still to keep.
        p = prob_panel.loc[sig_day].dropna()
        if eligible is not None:
            ok_syms = eligible.loc[sig_day]
            p = p[[s for s in p.index if s in ok_syms.index and bool(ok_syms[s])] + [s for s in hold if s in p.index and s not in ok_syms.index[ok_syms]]]
            p = p[~p.index.duplicated()]
        rank = p.rank(ascending=False)
        buy_list = set(p[p > prob_min].nlargest(top_n).index)
        keep_list = set(rank[rank <= keep_rank].index) | buy_list

        # Delistings: only a KNOWN delisting (config.DELISTED, with a date)
        # is cash-settled at the last price. A symbol whose data merely ends
        # (outage, suspension) stays held, frozen at its last close -- a
        # trailing data gap must not become a fictional sale.
        for sym in [s for s in hold
                    if s in config.DELISTED and d > pd.Timestamp(config.DELISTED[s])]:
            proceeds = hold.pop(sym) * close_ffill.at[sig_day, sym] * (1 - cost)
            cash += proceeds
            total_cost += proceeds * cost

        if not trade_today:
            equity = cash + sum(hold[s] * close_ffill.at[d, s] for s in hold)
            rows.append({"date": d, "equity": equity, "n_held": len(hold), "cash": cash})
            record_holdings(d, equity)
            continue

        if weight_mode is not None:
            # Hand the running totals to the helper (delisting proceeds
            # above land in the plain locals) and take them back after.
            state.update({"cash": cash, "cost": total_cost,
                          "traded": total_traded, "max_part": max_part})
            _rebalance_to_target(
                d, sig_day, rank, buy_list, keep_list, hold, state,
                open_px, close_ffill, gap, value_traded, liq, vol_panel,
                vpm, top_n, weight_mode, vol_target, side_cost, limit_by_day.at[d],
            )
            cash = state["cash"]
            total_cost, total_traded = state["cost"], state["traded"]
            max_part = state["max_part"]
            equity = cash + sum(hold[s] * close_ffill.at[d, s] for s in hold)
            rows.append({"date": d, "equity": equity, "n_held": len(hold), "cash": cash})
            record_holdings(d, equity)
            continue

        # Sells at the open (blocked on limit-down opens and suspensions).
        for sym in [s for s in hold if s not in keep_list]:
            o = open_px.at[d, sym] if sym in open_px.columns else np.nan
            if not o > 0 or gap.at[d, sym] <= -limit_by_day.at[d]:
                continue
            # Participation cap: the market can only absorb so much. Sell
            # at most MAX_PARTICIPATION of the day's traded value; the
            # rest stays held and is retried on following days. Without
            # this, thin-stock "profits" are pure fiction -- the screen
            # admitted names that are liquid TODAY but were nearly dead
            # in 2019-21, and unconstrained fills there produced 3,900%
            # participation days.
            day_cap = MAX_PARTICIPATION * OPEN_VOLUME_SHARE * value_traded.at[d, sym]
            if not day_cap > 0:
                continue
            sellable = min(hold[sym], day_cap / o)
            value = sellable * o
            hold[sym] -= sellable
            if hold[sym] * o < 1:  # dust
                hold.pop(sym)
            c = side_cost(o, d, sym)
            cash += value * (1 - c)
            total_cost += value * c
            total_traded += value
            max_part = max(max_part, value / value_traded.at[d, sym])

        # Buys at the open (skipped on limit-up opens and suspensions),
        # filling free slots in signal-rank order.
        buys = []
        for sym in sorted(buy_list - set(hold), key=lambda s: rank[s]):
            if len(hold) + len(buys) >= top_n:
                break
            o = open_px.at[d, sym] if sym in open_px.columns else np.nan
            liquid = liq.at[d, sym] if sym in liq.columns else np.nan
            if o > 0 and gap.at[d, sym] < limit_by_day.at[d] and liquid > MIN_ENTRY_LIQUIDITY:
                buys.append(sym)
        if buys:
            equity_now = cash + sum(
                hold[s] * close_ffill.at[sig_day, s] for s in hold
            )
            slot = equity_now / top_n
            for sym in buys:
                # Same participation cap on the way in: an entry bigger
                # than a slice of the day's turnover couldn't have filled
                # at the open price. Whatever doesn't fit stays in cash.
                day_cap = MAX_PARTICIPATION * OPEN_VOLUME_SHARE * value_traded.at[d, sym]
                spend = min(slot, cash, day_cap if day_cap > 0 else 0.0)
                if spend <= 0:
                    continue
                o = open_px.at[d, sym]
                c = side_cost(o, d, sym)
                shares = spend / (o * (1 + c))
                hold[sym] = hold.get(sym, 0.0) + shares
                cash -= spend
                total_cost += shares * o * c
                total_traded += shares * o
                max_part = max(max_part, shares * o / value_traded.at[d, sym])

        equity = cash + sum(hold[s] * close_ffill.at[d, s] for s in hold)
        rows.append({"date": d, "equity": equity, "n_held": len(hold), "cash": cash})
        record_holdings(d, equity)

    curve = pd.DataFrame(rows).set_index("date")
    stats = {
        "total_costs": total_cost,
        "total_traded": total_traded,
        "max_participation": max_part,
        "total_dividends": total_dividends,
    }
    return curve, stats


def index_multiple(days: pd.DatetimeIndex, name: str = "KSE100") -> float:
    """KSE-100 buy-and-hold multiple over exactly the simulated window.

    Every verdict is "does the median phase beat the index", so the index
    must be measured on the same days as the strategy -- not a number
    typed into a file on the day it was last looked at. (It was: 4.25x,
    which drifted to 4.13x as the window grew.)
    """
    k = data_loader.load_index(name).set_index("date")["close"].reindex(days).ffill()
    return float(k.iloc[-1] / k.iloc[0])


def perf(equity: pd.Series, label: str, rf: pd.Series | None = None) -> dict:
    ret = equity.pct_change().dropna()
    years = len(ret) / 250
    cagr = (equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1
    dd = equity / equity.cummax() - 1
    out = {
        "strategy": label,
        "final_multiple": round(equity.iloc[-1] / equity.iloc[0], 2),
        "cagr": f"{cagr:.1%}",
        "ann_vol": f"{ret.std() * np.sqrt(250):.1%}",
        "sharpe_rf0": round(ret.mean() / ret.std() * np.sqrt(250), 2),
        "max_drawdown": f"{dd.min():.1%}",
        "hit_rate": f"{(ret > 0).mean():.1%}",
    }
    if rf is not None:
        # Sharpe vs the investor's REAL alternative: rolling T-bills at
        # 7-22%, not cash at zero. This is the number that decides
        # whether equity risk was paid for.
        xs = ret - rf.reindex(ret.index).fillna(0.0)
        out["sharpe_xs"] = round(xs.mean() / xs.std() * np.sqrt(250), 2)
    return out


def main() -> int:
    feat = pd.read_parquet(config.DATA_DIR / "features.parquet")
    feat = feat[~feat["ex_date"]].copy()
    prices = load_all_clean()
    raw_close = data_loader.load_all().pivot(index="date", columns="symbol", values="close")
    lim, src = limit_gap_by_day(prices)
    regimes = (lim + LOCK_MARGIN).round(3)
    changes = regimes[regimes.ne(regimes.shift()) | src.ne(src.shift())]
    print("Price-band regimes (trailing ESTIMATE from the data until the first "
          "verified rule; verified rows from CIRCUIT_RULES):")
    for d, v in changes.items():
        print(f"  from {d.date()}: +/-{v:.1%}  [{src.at[d]}]")

    print("Generating out-of-sample predictions, 1-day horizon (walk-forward)...")
    probs = oos_probabilities(feat)
    print("Same again for the 5-day horizon...")
    probs5 = oos_probabilities(feat, target="y_dir_5d")
    print("And the 21-day horizon...")
    probs21 = oos_probabilities(feat, target="y_dir_21d")

    print("\nSimulating strategy variants...")
    # One question per variant:
    #   naive      -- 1d signal traded daily at full cost. (Does the obvious thing work?)
    #   gross      -- same with zero cost. (Is there any signal at all?)
    #   hysteresis -- 1d signal, buy top-3, sell only below rank 8, full cost.
    #   5d         -- 5-day signal, trade every 5th day, full cost.
    #                 (Does one cost spread over five days of edge survive?)
    #   5d+hyst    -- 5-day signal traded every 5th day WITH hysteresis.
    naive_curve, naive_stats = simulate(prices, probs, raw_close=raw_close)
    gross_curve, _ = simulate(prices, probs, cost=0.0, raw_close=raw_close)
    curve, stats = simulate(prices, probs, keep_rank=8, raw_close=raw_close)
    curve5, stats5 = simulate(prices, probs5, rebalance_every=5, raw_close=raw_close)
    curve5h, stats5h = simulate(prices, probs5, keep_rank=8, rebalance_every=5, raw_close=raw_close)
    gross5_curve, _ = simulate(prices, probs5, cost=0.0, rebalance_every=5, raw_close=raw_close)

    # --- 21-day horizon test (prespecified 2026-08-17) -------------------
    curve21, stats21 = simulate(prices, probs21, rebalance_every=21, raw_close=raw_close)
    curve21h, stats21h = simulate(prices, probs21, keep_rank=8, rebalance_every=21, raw_close=raw_close)
    gross21_curve, _ = simulate(prices, probs21, cost=0.0, rebalance_every=21, raw_close=raw_close)

    # --- volatility-scaled sizing test (prespecified 2026-08-17) ---------
    print("\nOut-of-sample volatility forecasts for the sizing test...")
    volp = oos_vol_panel(feat).pivot(index="date", columns="symbol", values="pred_vol")
    common = dict(probs=probs5, keep_rank=8, rebalance_every=5, vol_panel=volp, raw_close=raw_close)
    eqw_curve, eqw_stats = simulate(prices, weight_mode="equal", **common)
    ivw_curve, ivw_stats = simulate(prices, weight_mode="invvol", **common)
    ivt_curve, ivt_stats = simulate(prices, weight_mode="invvol", vol_target=True, **common)

    # Benchmarks over the same days.
    days = curve.index
    kse = data_loader.load_index("KSE100").set_index("date")["close"].reindex(days).ffill()
    kse_curve = kse / kse.iloc[0] * START_CAPITAL

    close_px = prices.pivot(index="date", columns="symbol", values="close")
    ew_ret = close_px.pct_change().loc[days].mean(axis=1).fillna(0)
    ew_curve = (1 + ew_ret).cumprod() * START_CAPITAL

    rf = benchmarks.rf_daily(days)
    tbill = benchmarks.tbill_curve(days, START_CAPITAL)

    table = pd.DataFrame(
        [
            perf(naive_curve["equity"], f"1d signal, top-{TOP_N} daily churn, after costs", rf),
            perf(gross_curve["equity"], f"1d signal, top-{TOP_N} daily churn, ZERO costs", rf),
            perf(curve["equity"], f"1d signal, top-{TOP_N} hysteresis, after costs", rf),
            perf(curve5["equity"], f"5d signal, top-{TOP_N} 5-day rebalance, after costs", rf),
            perf(curve5h["equity"], f"5d signal, top-{TOP_N} 5-day + hysteresis, after costs", rf),
            perf(gross5_curve["equity"], f"5d signal, top-{TOP_N} 5-day rebalance, ZERO costs", rf),
            perf(curve21["equity"], "21d signal, monthly rebalance, after costs", rf),
            perf(curve21h["equity"], "21d signal, monthly + hysteresis, after costs", rf),
            perf(gross21_curve["equity"], "21d signal, monthly rebalance, ZERO costs", rf),
            perf(eqw_curve["equity"], "SIZING control: rebalanced, EQUAL weights", rf),
            perf(ivw_curve["equity"], "SIZING V1: rebalanced, INVERSE-VOL weights", rf),
            perf(ivt_curve["equity"], "SIZING V2: V1 + vol-targeted exposure", rf),
            perf(kse_curve, "KSE-100 buy & hold", rf),
            perf(ew_curve, "equal-weight universe (no costs)", rf),
            perf(tbill, "T-BILLS rolled (SBP policy-rate proxy)", rf),
        ]
    )
    print()
    print(table.to_string(index=False))
    print("\nsharpe_xs = Sharpe vs rolling T-bills (the real alternative), not vs cash at 0.")
    print(benchmarks.dividend_note(config.UNIVERSE))

    for label, c, s in [
        ("1d daily churn", naive_curve, naive_stats),
        ("1d hysteresis", curve, stats),
        ("5d rebalance", curve5, stats5),
        ("5d + hysteresis", curve5h, stats5h),
        ("21d monthly", curve21, stats21),
        ("21d monthly + hysteresis", curve21h, stats21h),
        ("sizing control (equal)", eqw_curve, eqw_stats),
        ("sizing V1 (inverse-vol)", ivw_curve, ivw_stats),
        ("sizing V2 (vol-targeted)", ivt_curve, ivt_stats),
    ]:
        daily_turnover = s["total_traded"] / len(c) / c["equity"].mean()
        print(f"\n{label}: costs Rs {s['total_costs']:,.0f} "
              f"({s['total_costs'] / START_CAPITAL:.1%} of starting capital), "
              f"turnover {daily_turnover:.1%}/day, "
              f"max participation {s['max_participation']:.2%} of a day's traded value")
        if s["max_participation"] > MAX_PARTICIPATION:
            print("  *** WARNING: some orders exceed 10% of that day's traded value;")
            print("  *** returns are not fully collectable at this capital level.")

    # Tearsheet ------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11, 7), sharex=True, height_ratios=[2.2, 1],
        gridspec_kw={"hspace": 0.08},
    )
    for series, label in [
        (curve5h["equity"], "5d signal, 5-day rebalance + hysteresis (after costs)"),
        (curve5["equity"], "5d signal, 5-day rebalance (after costs)"),
        (curve["equity"], "1d signal, hysteresis (after costs)"),
        (kse_curve, "KSE-100 buy & hold"),
        (ew_curve, "Equal-weight universe (no costs)"),
    ]:
        ax1.plot(series.index, series / START_CAPITAL, label=label, linewidth=1.2)
    ax1.set_yscale("log")
    ax1.set_ylabel("Growth of Rs 1 (log scale)")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(alpha=0.3)
    ax1.set_title("PSX ML strategy -- walk-forward out-of-sample backtest")

    dd = curve["equity"] / curve["equity"].cummax() - 1
    kse_dd = kse_curve / kse_curve.cummax() - 1
    ax2.fill_between(dd.index, dd, 0, alpha=0.5, label="Model")
    ax2.plot(kse_dd.index, kse_dd, linewidth=1, label="KSE-100")
    ax2.set_ylabel("Drawdown")
    ax2.legend(loc="lower left", fontsize=9)
    ax2.grid(alpha=0.3)

    out_png = config.REPORT_DIR / "tearsheet.png"
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    curve.to_csv(config.REPORT_DIR / "backtest_daily.csv")
    curve5h.to_csv(config.REPORT_DIR / "backtest_daily_5d.csv")
    print(f"\nSaved: {out_png}")
    print(f"Saved: {config.REPORT_DIR / 'backtest_daily.csv'}")

    print("\nRemember: this describes the past. The only test that matters")
    print("next is paper trading (predict_daily.py).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
