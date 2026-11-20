"""
Clean the raw PSX data: repair OHLC quirks and back-adjust for corporate
actions (bonus shares, splits, rights issues).

Run:
    python clean.py

Why this exists: PSX companies issue bonus shares constantly, and the raw
data is UNADJUSTED. A 100% bonus halves the price overnight -- the holder
lost nothing, but raw returns show -50%. Left in, the model learns that
catastrophic crashes are routine, and a backtest "buys" those crashes for
fake profit. This is the single most dangerous data problem in the project.

How adjustment works:
  - Verified actions come from known_actions.csv (announced ratio and
    ex-date, read from PSX announcement letters). These are applied
    whatever their size -- a 10% bonus is a -9% fake drop the 15% detector
    can never see, and there were ~30 of them in this universe.
  - Large cash dividends (HUBC, NBP, NPL, LOTCHEM) are NOT adjusted: this
    project's prices are price-only, so the like-for-like benchmark is
    KSE100PR (price index); KSE100 as published is TOTAL-RETURN (dividends
    reinvested) and is compared only against a curve with the strategy's
    own dividends credited (tr_window.py / dividends.py; NOTEBOOK.md
    "Benchmark correction", 2026-09-19). The row is flagged so no target
    spans it.
  - Anything else moving more than config.SUSPICIOUS_RETURN is caught by
    the detector, FLAGGED and reported UNVERIFIED -- never adjusted
    (quarantine, 2026-09-19): an unexplained gap could be a genuine crash.
    If it is a corporate action, verify it against the announcement and
    add it to the file; note that a gap-derived factor bundles any
    same-day dividend into the ratio and overstates it by a few percent.
  - All rows BEFORE the ex-date are divided by the factor (volume is
    multiplied), so recent prices stay at today's traded levels and
    history is scaled to match -- standard back-adjustment.
  - A factor that is slightly wrong only distorts the ONE return spanning
    the ex-date; every other return is a ratio of two prices scaled by
    the same constant. Those spanning rows are marked ex_date=True so
    features/training can drop them entirely.

Output: data/clean/<SYMBOL>.parquet with columns
    date, open, high, low, close, volume, ex_date
plus reports/corporate_actions.csv listing every adjustment applied.
"""

from __future__ import annotations

import numpy as np
import sys
import pandas as pd

import config
import data_loader

# Verified corporate actions live in known_actions.csv (project root, in git):
#   symbol, ex_date, kind (bonus | split | right | dividend), factor, source, note
# Built 2026-09-04 from PSX announcement letters (dps.psx.com.pk), read one by
# one. factor is the share multiplier (1.20 = 20% bonus, 5 = 5-for-1 split).
# A blank factor on a bonus/right means the announcement confirmed the event
# but no letter stated the ratio: the factor is then derived from the
# overnight gap (prev_close / open). kind == dividend means a large cash
# dividend went ex that day: the price is NOT adjusted (prices here are
# price-only and are benchmarked against KSE100PR, the price index; KSE100
# is total-return and only meets a dividend-credited curve, see tr_window.py),
# but the row is flagged so targets spanning it are voided rather than
# learned as a crash.
#
# The 15% threshold detector below stays as a SAFETY NET for events the file
# does not know about (i.e. anything after 2026-09-04). Those are FLAGGED
# (targets spanning them voided) and reported as UNVERIFIED, never adjusted
# -- verify them against the announcements and add them to the file, after
# which they are applied like any other known action.
KNOWN_ACTIONS_PATH = config.PROJECT_DIR / "known_actions.csv"

# A derived factor below this is more likely a genuine move than a
# corporate action. UNVERIFIED detections are never adjusted whatever their
# size (quarantine above); this threshold only decides which of them the
# end-of-run warning in main() asks a human to look at. Known (announced)
# actions are exempt: a 3% bonus is real even though its 2.9% gap would
# never trip the detector.
MIN_PLAUSIBLE_FACTOR = 1.10


def load_known_actions() -> pd.DataFrame:
    if not KNOWN_ACTIONS_PATH.exists():
        return pd.DataFrame(columns=["symbol", "ex_date", "kind", "factor", "source", "note"])
    k = pd.read_csv(KNOWN_ACTIONS_PATH, parse_dates=["ex_date"])
    k["factor"] = pd.to_numeric(k["factor"], errors="coerce")
    return k


def repair_ohlc(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Widen high/low so open and close always sit inside the range.

    The raw feed has rows where the open sits a few paisa outside the
    day's high-low range (a known quirk of the PSX portal data). The
    open/close prices are the traded facts; high/low are the suspect
    fields, so widen those.
    """
    df = df.copy()
    # Thin days sometimes arrive as open=0 / low=0 with a real close (no
    # opening trade was recorded). Zero is not a price: fall back to the
    # close so downstream gap/ratio maths can't divide by zero.
    for col in ["open", "high", "low"]:
        df.loc[df[col] <= 0, col] = np.nan
    df["open"] = df["open"].fillna(df["close"])
    fixed_high = df[["open", "high", "close"]].max(axis=1)
    fixed_low = df[["open", "low", "close"]].min(axis=1)
    n_fixed = int(((fixed_high != df["high"]) | (fixed_low != df["low"])).sum())
    df["high"], df["low"] = fixed_high, fixed_low
    return df, n_fixed


def find_actions(df: pd.DataFrame, symbol: str) -> list[dict]:
    """Known actions from the verified file, plus threshold detections as a net."""
    ret = df["close"].pct_change()
    actions, known_dates = [], set()

    known = load_known_actions()
    for k in known[known["symbol"] == symbol].itertuples():
        hit = df.index[df["date"] == k.ex_date]
        if len(hit) == 0:
            print(f"    WARNING {symbol}: known action on {k.ex_date.date()} has no price row -- skipped")
            continue
        i = int(hit[0])
        if i == 0:
            continue
        prev_close, open_after = df.loc[i - 1, "close"], df.loc[i, "open"]
        if k.kind == "dividend":
            factor, source = 1.0, "announced dividend (flag only, no price adjustment)"
        elif pd.notna(k.factor):
            factor, source = float(k.factor), "announced"
        else:
            factor, source = prev_close / open_after, "announced event, gap-derived ratio"
        known_dates.add(k.ex_date)
        actions.append({"symbol": symbol, "ex_date": k.ex_date, "kind": k.kind,
                        "prev_close": prev_close, "open_after": open_after,
                        "factor": round(float(factor), 4), "source": source,
                        "raw_return": round(float(ret[i]), 4)})

    # Safety net: big moves the file does not explain.
    for i in df.index[ret.abs() > config.SUSPICIOUS_RETURN]:
        ex_date = df.loc[i, "date"]
        if ex_date in known_dates:
            continue
        prev_close, open_after = df.loc[i - 1, "close"], df.loc[i, "open"]
        actions.append({"symbol": symbol, "ex_date": ex_date, "kind": "unknown",
                        "prev_close": prev_close, "open_after": open_after,
                        "factor": round(float(prev_close / open_after), 4),
                        "source": "UNVERIFIED gap-derived (not in known_actions.csv)",
                        "raw_return": round(float(ret[i]), 4)})
    return sorted(actions, key=lambda a: a["ex_date"])


def _applies(act: dict) -> bool:
    """Does this action change prices? Dividends never do; announced bonus /
    split / rights always do; an unverified detection only if its factor is
    big enough to be a corporate action rather than a genuine move."""
    if act["kind"] == "dividend":
        return False
    if act["source"].startswith("UNVERIFIED"):
        # QUARANTINE (2026-09-19): an unexplained large gap is never adjusted
        # away -- it could be a genuine crash. The row is flagged so targets
        # spanning it are voided; a human verifies it and adds it to
        # known_actions.csv, after which it is applied like any other.
        return False
    return act["factor"] > 1.0


def adjust(df: pd.DataFrame, actions: list[dict]) -> pd.DataFrame:
    """Back-adjust prices for every action, oldest history scaled most.

    Every known action's ex-date row is flagged, adjusted or not: the flag
    is what tells features.py to void any target that spans the day."""
    df = df.copy()
    df["ex_date"] = False

    for act in actions:
        flagged = True  # every known action AND every unverified large move
        if flagged:
            df.loc[df["date"] == act["ex_date"], "ex_date"] = True
        if not _applies(act):
            continue
        before = df["date"] < act["ex_date"]
        for col in ["open", "high", "low", "close"]:
            df.loc[before, col] /= act["factor"]
        df.loc[before, "volume"] *= act["factor"]

    return df


def clean_symbol(df: pd.DataFrame, symbol: str) -> tuple[pd.DataFrame, dict, list[dict]]:
    df = df.sort_values("date").reset_index(drop=True)
    # Volume arrives as a nullable integer; adjustment scales it by a float.
    df["volume"] = df["volume"].astype("float64")
    df, n_ohlc_fixed = repair_ohlc(df)
    actions = find_actions(df, symbol)
    df = adjust(df, actions)

    # After adjustment nothing should move more than a day's circuit band
    # allows. PSX bands are a PERCENTAGE or roughly Rs 1, whichever is
    # greater -- so a Rs 3.60 stock can legally move ~28% in a day (BOP
    # did exactly that in the July 2023 rally). Percentage-only intuition
    # fails on low-priced stocks; allow the rupee floor with margin.
    resid = df["close"].pct_change().abs()
    allowed = np.maximum(config.SUSPICIOUS_RETURN, 1.2 / df["close"].shift(1))
    # Flagged ex-date rows are exempt: a Rs 35 dividend going ex is a real
    # 15% price drop that we deliberately leave in (and void as a target).
    bad = df.loc[(resid > allowed) & ~df["ex_date"], "date"].dt.date.tolist()
    if bad:
        raise ValueError(f"{symbol}: still has beyond-band moves after adjustment at {bad}")

    info = {
        "symbol": symbol,
        "rows": len(df),
        "ohlc_repaired": n_ohlc_fixed,
        "actions_adjusted": sum(_applies(a) for a in actions),
        "flagged_only": sum((not _applies(a)) and a["kind"] != "unknown" for a in actions),
        # unverified = an UNVERIFIED detection that was price-adjusted. Since
        # the 2026-09-19 quarantine _applies() is False for every UNVERIFIED
        # row, so this is 0 by construction and stays as a tripwire: a
        # non-zero here means the quarantine was bypassed. (Sub-threshold
        # detections in cheap names are rupee-floor moves, not actions.)
        "unverified": sum(a["source"].startswith("UNVERIFIED") and _applies(a) for a in actions),
        "max_abs_return_after": round(float(resid[~df["ex_date"]].max()), 4),
    }
    return df, info, actions


def load_all_clean(symbols=None) -> pd.DataFrame:
    """Long-format DataFrame of cleaned data -- use this from features.py on."""
    symbols = symbols or config.UNIVERSE
    frames = []
    for symbol in symbols:
        p = config.CLEAN_DIR / f"{symbol}.parquet"
        if p.exists():
            df = pd.read_parquet(p)
            df["symbol"] = symbol
            frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no cleaned data in {config.CLEAN_DIR}. Run `python clean.py` first.")
    return pd.concat(frames, ignore_index=True).sort_values(["symbol", "date"]).reset_index(drop=True)


def main() -> int:
    print("Cleaning raw data...\n")
    try:
        all_raw = data_loader.load_all()
    except FileNotFoundError as exc:
        print(exc)
        return 1

    existing = sorted(config.CLEAN_DIR.glob("*.parquet"))
    if existing and "--force" not in sys.argv:   # 2026-11-07: data/ is a frozen snapshot (data/SNAPSHOT.md)
        print(f"refusing to overwrite {len(existing)} files in {config.CLEAN_DIR}: data/ is the frozen snapshot "
              f"recorded in data/SNAPSHOT.md. A new snapshot is a new record; pass --force only for that.")
        return 2

    infos, all_actions = [], []
    for symbol, df in all_raw.groupby("symbol"):
        df, info, actions = clean_symbol(df.drop(columns="symbol"), symbol)
        df.to_parquet(config.CLEAN_DIR / f"{symbol}.parquet", index=False)
        infos.append(info)
        all_actions.extend(actions)

    report = pd.DataFrame(infos).sort_values("symbol")
    with pd.option_context("display.width", 160):
        print(report.to_string(index=False))

    if all_actions:
        actions_df = pd.DataFrame(all_actions).sort_values(["symbol", "ex_date"])
        path = config.REPORT_DIR / "corporate_actions.csv"
        actions_df.to_csv(path, index=False)
        print(f"\nAdjustments applied ({len(actions_df)}):")
        with pd.option_context("display.width", 160):
            print(actions_df.to_string(index=False))
        print(f"\nSaved: {path}")
        n_unverified = int((actions_df["source"].str.startswith("UNVERIFIED")
                            & (actions_df["factor"] >= MIN_PLAUSIBLE_FACTOR)).sum())
        if n_unverified:
            print(
                f"\n*** {n_unverified} UNVERIFIED move(s) >{config.SUSPICIOUS_RETURN:.0%} are not in "
                "known_actions.csv. Check the PSX announcement letters and add them\n"
                "*** (bonus/split/right with the ratio, or dividend) before trusting any\n"
                "*** backtest that spans those dates."
            )

    print(f"\nCleaned data written to {config.CLEAN_DIR}")
    print("Next step: features.py (build on load_all_clean(), not the raw data)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
