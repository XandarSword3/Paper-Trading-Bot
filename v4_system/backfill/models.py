"""Data models for the WP-06 historical Kline backfill engine.

WP-06 is a DATA-ENGINEERING package: it downloads, validates and persists
historical OHLCV Kline data for explicitly selected instruments. It is NOT
a strategy-research package and does NOT establish trading eligibility or
historical universe membership.

All timestamps are timezone-aware UTC. Event time (candle open time) is
distinct from retrieval time and from availability time; historical bulk
downloads never fabricate ``available_at``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import pandas as pd


class BackfillError(ValueError):
    """Base error for backfill validation/selection failures."""


class SelectionError(BackfillError):
    """Invalid or ambiguous instrument/timeframe/range selection."""


class HoldoutError(BackfillError):
    """Requested range overlaps a protected/holdout window."""


class ValidationError(BackfillError):
    """Downloaded Kline data failed validation."""


class FetchError(BackfillError):
    """Exchange fetch failed after retries."""


def _ts(value, field_name: str) -> pd.Timestamp:
    if value is None:
        raise ValueError(f"{field_name} is required")
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        raise ValueError(f"{field_name} must be timezone-aware, got {value!r}")
    return ts.tz_convert("UTC")


def _opt_ts(value, field_name: str) -> Optional[pd.Timestamp]:
    if value is None:
        return None
    return _ts(value, field_name)


# ---------------------------------------------------------------------------
# Instrument selection
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class InstrumentSelection:
    """One explicitly selected instrument for backfill.

    ``instrument_id`` is the canonical WP-02 composite id
    ``{exchange}:{market_type}:{native_symbol}``. ``exchange``,
    ``market_type`` and ``native_symbol`` are derived from it (never
    independently supplied, so they cannot disagree).
    """
    instrument_id: str
    exchange: str
    market_type: str
    native_symbol: str
    # Optional WP-02 registry metadata (enrichment only; never required
    # for the download itself).
    base_asset: str = ""
    quote_asset: str = ""
    registered_in_universe: bool = False

    @property
    def dataset_market_token(self) -> str:
        """Dataset-name market token matching existing convention."""
        return MARKET_TYPE_TO_DATASET_TOKEN[self.market_type]

    @property
    def dataset_name(self) -> str:
        """Base dataset name prefix (without timeframe)."""
        return f"{self.native_symbol}_{self.dataset_market_token}"

    def to_dict(self) -> dict:
        return {
            "instrument_id": self.instrument_id,
            "exchange": self.exchange,
            "market_type": self.market_type,
            "native_symbol": self.native_symbol,
            "base_asset": self.base_asset,
            "quote_asset": self.quote_asset,
            "registered_in_universe": self.registered_in_universe,
        }


# market_type -> (dataset token, kline fetcher kind, source endpoint)
MARKET_TYPE_TO_DATASET_TOKEN = {
    "usdm_perp": "perp",
    "spot": "spot",
}
MARKET_TYPE_TO_FETCH_KIND = {
    "usdm_perp": "perp",
    "spot": "spot",
}
MARKET_TYPE_TO_ENDPOINT = {
    "usdm_perp": "fapi/v1/klines",
    "spot": "api/v3/klines",
}
SUPPORTED_MARKET_TYPES = tuple(MARKET_TYPE_TO_DATASET_TOKEN.keys())
SUPPORTED_EXCHANGES = ("binance",)


# ---------------------------------------------------------------------------
# Backfill request
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BackfillRequest:
    """One explicit backfill request: instrument + timeframe + range.

    ``start`` and ``end`` are inclusive UTC bounds on candle OPEN time.
    ``end`` may be None meaning "up to the last closed candle now".
    """
    instrument: InstrumentSelection
    timeframe: str
    start: pd.Timestamp
    end: Optional[pd.Timestamp] = None
    dry_run: bool = False
    chunk_bars: int = 50000

    def __post_init__(self):
        object.__setattr__(self, "start", _ts(self.start, "start"))
        object.__setattr__(self, "end", _opt_ts(self.end, "end"))
        if self.end is not None and self.end <= self.start:
            raise SelectionError("end must be after start")
        if self.chunk_bars < 1:
            raise SelectionError("chunk_bars must be >= 1")

    @property
    def dataset_name(self) -> str:
        return f"{self.instrument.dataset_name}_{self.timeframe}"

    def to_dict(self) -> dict:
        return {
            "instrument": self.instrument.to_dict(),
            "timeframe": self.timeframe,
            "start": self.start.isoformat(),
            "end": self.end.isoformat() if self.end is not None else None,
            "dry_run": self.dry_run,
            "chunk_bars": self.chunk_bars,
            "dataset_name": self.dataset_name,
        }


# ---------------------------------------------------------------------------
# Validation / coverage reports
# ---------------------------------------------------------------------------

@dataclass
class ValidationReport:
    """Result of validating a fetched Kline DataFrame."""
    ok: bool
    rows: int = 0
    duplicates: int = 0
    out_of_order: int = 0
    invalid_ohlcv: int = 0
    negative_volume: int = 0
    missing_intervals: int = 0
    expected_rows: int = 0
    first_open: Optional[pd.Timestamp] = None
    last_open: Optional[pd.Timestamp] = None
    full_coverage: bool = False
    issues: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "ok": self.ok, "rows": self.rows, "duplicates": self.duplicates,
            "out_of_order": self.out_of_order, "invalid_ohlcv": self.invalid_ohlcv,
            "negative_volume": self.negative_volume,
            "missing_intervals": self.missing_intervals,
            "expected_rows": self.expected_rows,
            "first_open": str(self.first_open) if self.first_open is not None else None,
            "last_open": str(self.last_open) if self.last_open is not None else None,
            "full_coverage": self.full_coverage, "issues": list(self.issues),
        }


@dataclass
class CoverageReport:
    """Coverage of a requested range after backfill."""
    dataset_name: str
    instrument_id: str
    timeframe: str
    requested_start: pd.Timestamp
    requested_end: pd.Timestamp
    rows: int = 0
    first_open: Optional[pd.Timestamp] = None
    last_open: Optional[pd.Timestamp] = None
    expected_rows: int = 0
    missing_intervals: int = 0
    full_coverage: bool = False
    excluded_windows: list = field(default_factory=list)  # holdout splits
    resumed: bool = False

    def to_dict(self) -> dict:
        return {
            "dataset_name": self.dataset_name,
            "instrument_id": self.instrument_id,
            "timeframe": self.timeframe,
            "requested_start": self.requested_start.isoformat(),
            "requested_end": self.requested_end.isoformat(),
            "rows": self.rows,
            "first_open": str(self.first_open) if self.first_open is not None else None,
            "last_open": str(self.last_open) if self.last_open is not None else None,
            "expected_rows": self.expected_rows,
            "missing_intervals": self.missing_intervals,
            "full_coverage": self.full_coverage,
            "excluded_windows": [list(w) for w in self.excluded_windows],
            "resumed": self.resumed,
        }


@dataclass
class BackfillResult:
    """Outcome of one backfill request."""
    request: BackfillRequest
    status: str  # "completed" | "dry_run" | "no_data" | "failed"
    coverage: Optional[CoverageReport] = None
    validation: Optional[ValidationReport] = None
    error: str = ""
    notes: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status in ("completed", "dry_run", "no_data")

    def to_dict(self) -> dict:
        return {
            "request": self.request.to_dict(),
            "status": self.status,
            "coverage": self.coverage.to_dict() if self.coverage else None,
            "validation": self.validation.to_dict() if self.validation else None,
            "error": self.error,
            "notes": list(self.notes),
        }
