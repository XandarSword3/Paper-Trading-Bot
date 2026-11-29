"""WP-06 historical Kline backfill and expanded instrument coverage.

Data-engineering package: downloads, validates and persists historical
OHLCV Kline data for explicitly selected instruments. NOT a strategy-
research package; does NOT establish trading eligibility or historical
universe membership. See ``v4_system/BACKFILL.md``.
"""
from v4_system.backfill.models import (
    BackfillError, BackfillRequest, BackfillResult, CoverageReport,
    FetchError, HoldoutError, InstrumentSelection, SelectionError,
    ValidationError, ValidationReport,
    MARKET_TYPE_TO_DATASET_TOKEN, MARKET_TYPE_TO_FETCH_KIND,
    MARKET_TYPE_TO_ENDPOINT, SUPPORTED_EXCHANGES, SUPPORTED_MARKET_TYPES)
from v4_system.backfill.selection import (
    SUPPORTED_TIMEFRAMES, expand_requests, load_manifest, make_request,
    parse_instrument, validate_timeframe)
from v4_system.backfill.guard import (
    PROTECTED_WINDOWS, excluded_windows, guard_range, subtract_protected)
from v4_system.backfill.validate import dedupe_klines, validate_klines
from v4_system.backfill.registry_resolver import resolve_instrument
from v4_system.backfill.engine import backfill_request, backfill_requests

__all__ = [
    # models
    "BackfillError", "BackfillRequest", "BackfillResult", "CoverageReport",
    "FetchError", "HoldoutError", "InstrumentSelection", "SelectionError",
    "ValidationError", "ValidationReport",
    "MARKET_TYPE_TO_DATASET_TOKEN", "MARKET_TYPE_TO_FETCH_KIND",
    "MARKET_TYPE_TO_ENDPOINT", "SUPPORTED_EXCHANGES", "SUPPORTED_MARKET_TYPES",
    # selection
    "SUPPORTED_TIMEFRAMES", "expand_requests", "load_manifest", "make_request",
    "parse_instrument", "validate_timeframe",
    # guard
    "PROTECTED_WINDOWS", "excluded_windows", "guard_range",
    "subtract_protected",
    # validate
    "dedupe_klines", "validate_klines",
    # registry resolution
    "resolve_instrument",
    # engine
    "backfill_request", "backfill_requests",
]
