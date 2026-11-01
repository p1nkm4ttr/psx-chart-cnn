"""
Data quality report for downloaded PSX data.

Run:
    python check_data.py

Before you model anything, you need to know what's wrong with the data.
Bad data produces confident, wrong models -- and in trading a confident
wrong model costs real money.

This script checks for:
  - short history (not enough rows to learn from)
  - illiquidity (you couldn't actually trade it)
  - zero-volume days (stock didn't trade; the "price" is stale)
  - OHLC violations (high < low, close outside the high-low range)
  - suspicious jumps (>15% moves are usually bonus shares or splits,
    not real price moves -- these WILL corrupt your returns)
  - calendar gaps (long stretches with no data)

Writes reports/data_quality.csv and prints a summary.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config
import data_loader


def check_symbol(df: pd.DataFrame, symbol: str) -> tuple[dict, pd.DataFrame]:
    """Return a summary dict and a table of individual suspicious rows."""
    df = df.sort_values("date").reset_index(drop=True)
    ret = df["close"].pct_change()

    ohlc_bad = (
        (df["high"] < df["low"])
        | (df["close"] > df["high"] + 1e-9)
        | (df["close"] < df["low"] - 1e-9)
        | (df["open"] > df["high"] + 1e-9)
        | (df["open"] < df["low"] - 1e-9)
    )

    zero_vol = df["volume"].fillna(0) <= 0
    suspicious = ret.abs() > config.SUSPICIOUS_RETURN

    # Longest run of consecutive calendar days with no data. PSX has plenty of
    # legitimate holidays, so only very long gaps are worth worrying about.
    day_gaps = df["date"].diff().dt.days
    max_gap = int(day_gaps.max()) if len(df) > 1 else 0

    avg_vol = float(df["volume"].tail(250).mean()) if len(df) else 0.0
    avg_value = float((df["close"] * df["volume"]).tail(250).mean()) if len(df) else 0.0

    summary = {
        "symbol": symbol,
        "rows": len(df),
        "start": df["date"].min().date() if len(df) else None,
        "end": df["date"].max().date() if len(df) else None,
        "avg_volume_1y": round(avg_vol),
        "avg_value_1y_m": round(avg_value / 1e6, 1),  # Rs millions/day
        "zero_volume_days": int(zero_vol.sum()),
        "ohlc_violations": int(ohlc_bad.sum()),
        "suspicious_moves": int(suspicious.sum()),
        "max_gap_days": max_gap,
        "nan_close": int(df["close"].isna().sum()),
    }

    problems = []
    if summary["rows"] < config.MIN_TRADING_DAYS:
        problems.append(f"only {summary['rows']} rows")
    # Liquidity: pass on either share count or rupee value traded --
    # high-priced stocks (INDU ~Rs 2,000/share) fail the share test while
    # moving plenty of actual money.
    if avg_vol < config.MIN_AVG_VOLUME and avg_value < config.MIN_AVG_VALUE_TRADED:
        problems.append(f"thin volume ({avg_vol:,.0f}/day, Rs {avg_value / 1e6:,.1f}m/day)")
    if summary["ohlc_violations"]:
        problems.append(f"{summary['ohlc_violations']} OHLC violations")
    if summary["suspicious_moves"]:
        problems.append(f"{summary['suspicious_moves']} moves >{config.SUSPICIOUS_RETURN:.0%}")
    if max_gap > 30:
        problems.append(f"{max_gap}-day gap")
    if summary["zero_volume_days"] > len(df) * 0.05:
        problems.append(f"{summary['zero_volume_days']} no-trade days")

    summary["verdict"] = "; ".join(problems) if problems else "clean"

    flagged = df.loc[suspicious | ohlc_bad].copy()
    if len(flagged):
        flagged["symbol"] = symbol
        flagged["return"] = ret[flagged.index]
        flagged["reason"] = np.where(
            ohlc_bad[flagged.index], "ohlc_violation", "large_move"
        )
        flagged = flagged[["symbol", "date", "open", "high", "low", "close", "volume", "return", "reason"]]

    return summary, flagged


def main() -> int:
    print("Loading cached data...\n")
    try:
        all_data = data_loader.load_all()
    except FileNotFoundError as exc:
        print(exc)
        return 1

    summaries, flagged_frames = [], []
    for symbol, df in all_data.groupby("symbol"):
        s, f = check_symbol(df.drop(columns="symbol"), symbol)
        summaries.append(s)
        if len(f):
            flagged_frames.append(f)

    report = pd.DataFrame(summaries).sort_values("symbol")

    with pd.option_context("display.width", 200, "display.max_columns", 50):
        print(report.to_string(index=False))

    report_path = config.REPORT_DIR / "data_quality.csv"
    report.to_csv(report_path, index=False)

    print(f"\nSaved: {report_path}")

    if flagged_frames:
        flagged = pd.concat(flagged_frames, ignore_index=True).sort_values(["symbol", "date"])
        flagged_path = config.REPORT_DIR / "flagged_rows.csv"
        flagged.to_csv(flagged_path, index=False)
        print(f"Saved: {flagged_path}  ({len(flagged)} rows to eyeball)")

    clean = report[report["verdict"] == "clean"]
    print(f"\n{'=' * 60}")
    print(f"Clean symbols: {len(clean)}/{len(report)}")

    if len(clean) < len(report):
        print("\nSymbols with issues:")
        for _, row in report[report["verdict"] != "clean"].iterrows():
            print(f"  {row['symbol']:8s} {row['verdict']}")
        print(
            "\nMost 'large moves' are bonus shares or stock splits, which are very\n"
            "common on PSX. Open reports/flagged_rows.csv and cross-check a few\n"
            "dates against the PSX announcement letters (offline: known_actions.csv) before deciding\n"
            "whether they're real. Unadjusted splits are the single most common\n"
            "reason a backtest shows fake profits."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
