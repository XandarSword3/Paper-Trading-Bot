"""Central configuration for the V4 system."""
import os

V4_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(V4_ROOT, "data")
REPORTS_DIR = os.path.join(V4_ROOT, "reports")
TRIALS_LOG = os.path.join(V4_ROOT, "trials_log.csv")
MANIFEST_PATH = os.path.join(DATA_DIR, "MANIFEST.json")

# WP-02 universe registry (Parquet + JSON manifest; registry state, not market data).
UNIVERSE_REGISTRY_DIR = os.path.join(DATA_DIR, "universe_registry")

# WP-04 shared feature store (Parquet batches + JSON manifest; derived features, not market data).
FEATURE_STORE_DIR = os.path.join(DATA_DIR, "feature_store")

# WP-07 portfolio backtester run artifacts (Parquet + JSON manifest; simulation outputs, not market data).
BACKTEST_DIR = os.path.join(DATA_DIR, "backtests")

# WP-08 regime-state outputs (Parquet + JSON manifest; derived state records, not market data).
REGIME_DIR = os.path.join(DATA_DIR, "regime")

# Binance USDⓈ-M futures (perp) and spot REST base URLs.
FAPI_BASE = "https://fapi.binance.com"
SPOT_BASE = "https://api.binance.com"

# Default universe — liquid USDⓈ-M perpetuals.
DEFAULT_SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]

# Timeframes supported by the data engine.
TIMEFRAMES = ["1m", "5m", "15m", "1h", "4h", "1d"]

# Binance USDⓈ-M VIP0 fee schedule (fraction, not %).
TAKER_FEE = 0.0005
MAKER_FEE = 0.0002

# HTTP
REQUEST_TIMEOUT = 30
MAX_RETRIES = 5
