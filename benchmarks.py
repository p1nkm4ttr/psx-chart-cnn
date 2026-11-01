"""
Non-equity benchmarks and measurement corrections.

Two jobs:
  1. The risk-free alternative. Pakistani T-bills paid 7-22% over the
     test window -- an investor's real alternative was never "cash at
     zero", so Sharpe ratios computed against rf=0 flatter every equity
     strategy AND the index. This module builds a daily T-bill
     compounding curve and daily rf returns for excess-Sharpe maths.
  2. The dividend blind spot. All our PRICES are price-only; PSX large
     caps yield 6-10% cash. The index side is NOT symmetric: KSE100 as
     published is a TOTAL-RETURN index (dividends reinvested), KSE100PR
     is the price-only one (NOTEBOOK.md "Benchmark correction", 2026-09-19).
     So a price-only strategy curve is compared with KSE100PR, and with
     KSE100 only once its own dividends are credited (tr_window.py via
     dividends.py). dividend_note() quantifies the order of magnitude of
     the strategy-side omission from current screener yields -- an
     estimate to keep us honest, not a fix. (The earlier reading "both
     sides omit dividends, the bias partially cancels" was wrong.)

Rate series: SBP policy rate as a proxy for short T-bill yield (cutoffs
track it within ~1pp). Steps hardcoded from SBP announcement dates;
assumed flat at the last listed step beyond it -- refresh after each SBP MPC.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# (effective date, policy rate %) -- SBP monetary policy announcements.
POLICY_RATE_STEPS = [
    ("2019-07-17", 13.25),
    ("2020-03-18", 12.50), ("2020-03-27", 11.00), ("2020-04-17", 9.00),
    ("2020-05-18", 8.00), ("2020-06-26", 7.00),
    ("2021-09-21", 7.25), ("2021-11-22", 8.75), ("2021-12-17", 9.75),
    ("2022-04-08", 12.25), ("2022-05-24", 13.75), ("2022-07-08", 15.00),
    ("2022-11-28", 16.00),
    ("2023-01-24", 17.00), ("2023-03-03", 20.00), ("2023-04-05", 21.00),
    ("2023-06-27", 22.00),
    ("2024-06-11", 20.50), ("2024-07-30", 19.50), ("2024-09-13", 17.50),
    ("2024-11-05", 15.00), ("2024-12-17", 13.00),
    ("2025-01-28", 12.00), ("2025-05-06", 11.00),
    # refreshed 2026-09-20 from press coverage of SBP MPC statements:
    # 50bp cut to 10.5% (MPC 2025-12-15, effective 12-16); held Jan/Mar 2026;
    # +100bp to 11.5% at the 2026-04-27 MPC (first hike since 2023); held
    # June/July/Sept-14 2026 (11.5%). Beyond the last row the series is FLAT by assumption.
    ("2025-12-16", 10.50), ("2026-04-28", 11.50),
]


def rf_daily(dates: pd.DatetimeIndex) -> pd.Series:
    """Daily risk-free return for each trading date (annual -> per-day)."""
    steps = pd.Series(
        {pd.Timestamp(d): r / 100.0 for d, r in POLICY_RATE_STEPS}
    ).sort_index()
    annual = steps.reindex(steps.index.union(dates)).ffill().reindex(dates)
    # ~250 trading days a year; compounding on trading days only
    return (1 + annual) ** (1 / 250) - 1


def tbill_curve(dates: pd.DatetimeIndex, start_capital: float) -> pd.Series:
    """Growth of start_capital rolled in T-bills across the given dates."""
    daily = rf_daily(dates)
    return start_capital * (1 + daily).cumprod()


def dividend_note(universe: list[str]) -> str:
    """Order-of-magnitude note on the dividend blind spot.

    psx_cv (2026-10-20): the source project fetched current screener yields
    through the psxdata package here; this project has no network path, so
    the note is a fixed reminder. The measured gap in the source project was
    KSE100 (total return) 5.79x vs KSE100PR (price only) 3.94x over
    2020-04-01 to 2026-09-18, about 6%/yr."""
    return (
        "dividend note: strategy returns are price-only; KSE100 is total-return, "
        "KSE100PR price-only. Compare price-only curves with KSE100PR, or with "
        "KSE100 only after crediting the strategy's own dividends (tr_window.py). "
        f"({len(universe)} names; no live yields in the offline snapshot.)"
    )
