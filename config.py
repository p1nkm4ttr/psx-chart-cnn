"""
Central configuration for the PSX ML project.
Edit this file to change which stocks and dates you work with.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Folders
# ---------------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"          # one parquet file per symbol, as downloaded
CLEAN_DIR = DATA_DIR / "clean"      # after quality checks and adjustments
REPORT_DIR = PROJECT_DIR / "reports"

for _d in (RAW_DIR, CLEAN_DIR, REPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Universe
# ---------------------------------------------------------------------------
# Expanded 2026-08-13 via the prespecified screen in screen_universe.py:
# KSE-100 equity constituents with >= Rs 50m/day traded (30d avg), plus the
# original 14 retained for continuity. 56 names. Liquidity matters more
# than anything else -- thin stocks produce prices you could never trade at.
# ENGRO delisted 2025-01 (training only); ENGROH is its listed successor.
UNIVERSE = [
    "AGP", "AICL", "AIRLINK", "ATRL", "BAHL", "BOP", "CHCC", "CNERGY",
    "CPHL", "DGKC", "ENGRO", "ENGROH", "FABL", "FATIMA", "FCCL", "FFC",
    "FFL", "GAL", "GHNI", "GLAXO", "HBL", "HCAR", "HUBC", "ILP", "INDU",
    "JVDC", "KEL", "KOHC", "LOTCHEM", "LUCK", "MARI", "MCB", "MEBL",
    "MLCF", "MTL", "NATF", "NBP", "NML", "NPL", "OGDC", "PAEL", "PIBTL",
    "PIOC", "POL", "PPL", "PSO", "PSX", "PTC", "SAZEW", "SEARL", "SNGP",
    "SSGC", "SYS", "TPLRF1", "TRG", "UBL",
]

# Sector map for cross-sectional features (relative strength within
# sector), using PSX's own sector names throughout.
SECTORS = {
    "OGDC": "OIL & GAS EXPLORATION COMPANIES", "PPL": "OIL & GAS EXPLORATION COMPANIES",
    "MARI": "OIL & GAS EXPLORATION COMPANIES", "POL": "OIL & GAS EXPLORATION COMPANIES",
    "PSO": "OIL & GAS MARKETING COMPANIES", "SSGC": "OIL & GAS MARKETING COMPANIES",
    "SNGP": "OIL & GAS MARKETING COMPANIES",
    "ATRL": "REFINERY", "CNERGY": "REFINERY",
    "HBL": "COMMERCIAL BANKS", "MCB": "COMMERCIAL BANKS", "UBL": "COMMERCIAL BANKS",
    "MEBL": "COMMERCIAL BANKS", "BOP": "COMMERCIAL BANKS", "NBP": "COMMERCIAL BANKS",
    "FABL": "COMMERCIAL BANKS", "BAHL": "COMMERCIAL BANKS",
    "LUCK": "CEMENT", "DGKC": "CEMENT", "MLCF": "CEMENT", "FCCL": "CEMENT",
    "PIOC": "CEMENT", "CHCC": "CEMENT", "KOHC": "CEMENT",
    "ENGRO": "FERTILIZER", "FFC": "FERTILIZER", "FATIMA": "FERTILIZER",
    "ENGROH": "INV. BANKS / INV. COS. / SECURITIES COS.",
    "PSX": "INV. BANKS / INV. COS. / SECURITIES COS.",
    "HUBC": "POWER GENERATION & DISTRIBUTION", "KEL": "POWER GENERATION & DISTRIBUTION",
    "NPL": "POWER GENERATION & DISTRIBUTION",
    "INDU": "AUTOMOBILE ASSEMBLER", "GAL": "AUTOMOBILE ASSEMBLER",
    "GHNI": "AUTOMOBILE ASSEMBLER", "SAZEW": "AUTOMOBILE ASSEMBLER",
    "HCAR": "AUTOMOBILE ASSEMBLER", "MTL": "AUTOMOBILE ASSEMBLER",
    "LOTCHEM": "CHEMICAL",
    "PTC": "TECHNOLOGY & COMMUNICATION", "TRG": "TECHNOLOGY & COMMUNICATION",
    "SYS": "TECHNOLOGY & COMMUNICATION", "AIRLINK": "TECHNOLOGY & COMMUNICATION",
    "PAEL": "CABLE & ELECTRICAL GOODS",
    "NML": "TEXTILE COMPOSITE", "ILP": "TEXTILE COMPOSITE",
    "SEARL": "PHARMACEUTICALS", "GLAXO": "PHARMACEUTICALS",
    "CPHL": "PHARMACEUTICALS", "AGP": "PHARMACEUTICALS",
    "PIBTL": "TRANSPORT",
    "JVDC": "PROPERTY", "TPLRF1": "REAL ESTATE INVESTMENT TRUST",
    "AICL": "INSURANCE",
    "NATF": "FOOD & PERSONAL CARE PRODUCTS", "FFL": "FOOD & PERSONAL CARE PRODUCTS",
}

# Symbols that no longer trade. Their cached history stays (it is useful
# training data and unrecoverable once the portal's 10-year window rolls
# past it), but the loader must not try to refresh them: the source has
# no new rows to give and spends a slow multi-chunk retry discovering
# that, every single evening. Map symbol -> last trading date.
DELISTED = {
    "ENGRO": "2025-01-03",  # merged into ENGROH (Engro Holdings)
}

# Index history downloaded alongside the stocks: KSE-100 is the benchmark
# every strategy must beat, and the base for cross-sectional features.
# KSE100 is PSX's TOTAL-RETURN index (dividends reinvested); KSE100PR is the
# price-only series (history from 2020-04-01). A price-only strategy must be
# judged against KSE100PR; see NOTEBOOK.md "Benchmark correction" (2026-09-19).
INDEXES = ["KSE100", "KSE100PR"]

# ---------------------------------------------------------------------------
# Date range
# ---------------------------------------------------------------------------
# ~10 years gives enough data to train and still hold out several years for
# honest walk-forward testing. Includes the 2017-19 bear market, the 2020
# covid crash and the 2022-23 currency crisis -- you want those regimes in
# there, otherwise the model only ever learns what a bull market looks like.
START_DATE = "2015-01-01"
END_DATE = None  # None means "up to today"

# ---------------------------------------------------------------------------
# Data quality thresholds
# ---------------------------------------------------------------------------
# A daily move larger than this is almost always a corporate action (bonus
# shares, splits, rights issues) rather than a real price move. PSX circuit
# breakers cap genuine daily moves around 10%.
SUSPICIOUS_RETURN = 0.15

# PSX circuit breaker: next session's price band is +/-9.5% of today's
# official close, rounded INWARD to 2dp (floor on the upper cap, ceil on
# the lower lock). Verified 2026-08-13 against a broker terminal's own
# published caps: exact match on 12/13 symbols; the 13th (FFC) showed a
# stale +/-10% row — re-check if caps ever look off by ~1%.
# SUPERSEDED 2026-10-12: the sheet, the backtest and the exit recorder read
# backtest.CIRCUIT_RULES (dated, verified entries: 9.5% from 2026-08-13, 10%
# from 2026-09-28) and dividend-adjusted references via backtest.no_chase_caps;
# this constant is kept for any external reader and is not consulted by them.
CIRCUIT_BREAKER_PCT = 0.095

# Symbols with fewer than this many trading days are dropped -- not enough
# history to learn anything from.
MIN_TRADING_DAYS = 500

# Minimum average daily volume (shares) to be considered tradeable.
MIN_AVG_VOLUME = 50_000

# Share count alone penalises high-priced stocks (INDU trades ~19k shares
# a day but at Rs ~2,000 each, that's real money changing hands). Rupee
# value traded is the fairer liquidity test: pass if either bar is met.
MIN_AVG_VALUE_TRADED = 20_000_000  # Rs 20m/day
