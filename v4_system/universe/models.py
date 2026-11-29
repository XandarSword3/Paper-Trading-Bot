"""Data model for the V4 universe registry (WP-02).

All timestamps are timezone-aware UTC. Four clocks are kept distinct,
consistent with WP-A provenance semantics:

- ``source_effective_at`` — when the EXCHANGE says an event became
  effective (e.g. Binance ``onboardDate``), when explicitly provided.
  Never used for point-in-time availability.
- ``observed_at`` / ``evaluated_at`` — when V4 actually received or
  computed the record (receipt time). This is the canonical
  availability time for registry records (``available_basis="receipt"``).
- ``ingested_at`` — when the record was written to the registry store.
- ``available_at`` — explicit availability column mirroring
  ``observed_at``/``evaluated_at`` for receipt-basis records; null only
  when no receipt evidence exists (never fabricated).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Optional

import pandas as pd

from v4_system.data_engine import pit

# Eligibility decision values.
DECISION_ELIGIBLE = "eligible"
DECISION_INELIGIBLE = "ineligible"
DECISION_UNASSESSED = "unassessed"
DECISION_POLICY_ERROR = "policy_error"
DECISIONS = (DECISION_ELIGIBLE, DECISION_INELIGIBLE,
             DECISION_UNASSESSED, DECISION_POLICY_ERROR)

# Scope value for general (non-family) eligibility.
SCOPE_GENERAL = "general"

# Exchange trading statuses we normalize. Raw exchange strings are
# preserved verbatim in observations; this enum is the normalized view.
STATUS_TRADING = "TRADING"
STATUS_BREAK = "BREAK"
STATUS_HALT = "HALT"
STATUS_SETTLING = "SETTLING"
STATUS_PENDING = "PENDING_TRADING"
STATUS_CLOSED = "CLOSED"
STATUS_OTHER = "OTHER"

# Statuses meaning the instrument is NOT currently tradable on the
# exchange. Kept separate from eligibility decisions — exchange status
# is market state, eligibility is policy state.
NON_TRADING_STATUSES = frozenset({
    STATUS_BREAK, STATUS_HALT, STATUS_SETTLING, STATUS_PENDING,
    STATUS_CLOSED,
})


def normalize_exchange_status(raw: Optional[str]) -> str:
    """Map a raw exchange status string to the normalized vocabulary."""
    if raw is None:
        return STATUS_OTHER
    up = str(raw).strip().upper()
    if up in (STATUS_TRADING, STATUS_BREAK, STATUS_HALT, STATUS_SETTLING,
              STATUS_PENDING, STATUS_CLOSED):
        return up
    return STATUS_OTHER


def _ts(value, field_name: str) -> pd.Timestamp:
    """Coerce to tz-aware UTC Timestamp or raise ValueError."""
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


def _iso(ts: Optional[pd.Timestamp]) -> Optional[str]:
    return ts.isoformat() if ts is not None else None


def _parse_ts(value) -> Optional[pd.Timestamp]:
    if value is None:
        return None
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


@dataclass(frozen=True)
class InstrumentRecord:
    """Stable instrument identity.

    ``instrument_id`` is a documented composite identity
    ``{exchange}:{market_type}:{native_symbol}`` — Binance provides no
    permanent numeric instrument id, so the composite is the stable key.
    Symbols are NOT assumed globally unique; the exchange+market prefix
    disambiguates (BTCUSDT spot vs BTCUSDT perp vs BTCUSDT on another
    exchange are distinct instruments).
    """
    instrument_id: str
    exchange: str
    market_type: str          # e.g. "spot", "usdm_perp"
    native_symbol: str        # symbol as reported by the exchange
    base_asset: str
    quote_asset: str
    settlement_asset: str = ""
    contract_type: str = ""   # e.g. "PERPETUAL", "SPOT"

    def validate(self) -> None:
        for name in ("instrument_id", "exchange", "market_type",
                     "native_symbol", "base_asset", "quote_asset"):
            if not getattr(self, name):
                raise ValueError(f"InstrumentRecord.{name} is required")
        if self.instrument_id != (
                f"{self.exchange}:{self.market_type}:{self.native_symbol}"):
            raise ValueError(
                f"instrument_id {self.instrument_id!r} does not match "
                f"composite identity "
                f"{self.exchange}:{self.market_type}:{self.native_symbol!r}")


@dataclass(frozen=True)
class InstrumentObservation:
    """One append-only metadata observation of an instrument.

    Recorded only when the normalized metadata differs from the
    instrument's latest observation (or on first sighting) — identical
    re-discovery is idempotent and produces no new row.
    """
    instrument_id: str
    observed_at: pd.Timestamp          # receipt time (canonical availability)
    exchange_status_raw: str           # verbatim exchange status string
    exchange_status: str               # normalized status
    metadata: dict                     # normalized metadata payload
    metadata_hash: str                 # sha256 of canonical metadata JSON
    source_effective_at: Optional[pd.Timestamp] = None  # exchange-claimed effective time
    batch_id: str = ""
    ingested_at: Optional[pd.Timestamp] = None
    available_at: Optional[pd.Timestamp] = None
    available_basis: str = "receipt"
    available_ref: str = ""

    def __post_init__(self):
        object.__setattr__(self, "observed_at",
                           _ts(self.observed_at, "observed_at"))
        object.__setattr__(self, "source_effective_at",
                           _opt_ts(self.source_effective_at,
                                   "source_effective_at"))
        object.__setattr__(self, "ingested_at",
                           _opt_ts(self.ingested_at, "ingested_at"))
        object.__setattr__(self, "available_at",
                           _opt_ts(self.available_at, "available_at"))
        if self.available_basis == "unknown" and self.available_at is not None:
            raise ValueError("available_basis='unknown' forbids available_at")
        if self.available_basis != "unknown" and self.available_at is None:
            # Default: receipt observations are available at receipt time.
            object.__setattr__(self, "available_at", self.observed_at)


@dataclass(frozen=True)
class DiscoveryRun:
    """Record of one discovery operation against an exchange source."""
    run_id: str
    adapter: str
    started_at: pd.Timestamp
    finished_at: Optional[pd.Timestamp]
    status: str                        # "complete" | "partial" | "failed"
    markets: dict = field(default_factory=dict)  # market -> {status, count, error}
    batch_id: str = ""
    notes: str = ""

    def __post_init__(self):
        object.__setattr__(self, "started_at",
                           _ts(self.started_at, "started_at"))
        object.__setattr__(self, "finished_at",
                           _opt_ts(self.finished_at, "finished_at"))


@dataclass(frozen=True)
class EligibilityPolicy:
    """Versioned eligibility policy.

    ``scope`` is ``"general"`` for universe membership or a family name
    (e.g. ``"carry"``, ``"microstructure"``) for family-specific
    eligibility. ``spec`` is a validated requirements document:

        {"requirements": [{"field": ..., "op": ..., "value": ...}]}

    Policies are immutable once registered; a new version is a new row.
    """
    policy_id: str
    version: int
    scope: str
    spec: dict
    created_at: pd.Timestamp
    created_by: str = ""
    notes: str = ""

    def __post_init__(self):
        object.__setattr__(self, "created_at",
                           _ts(self.created_at, "created_at"))
        if not self.policy_id:
            raise ValueError("policy_id is required")
        if not isinstance(self.version, int) or self.version < 1:
            raise ValueError("version must be a positive int")
        if not self.scope:
            raise ValueError("scope is required")

    def spec_json(self) -> str:
        return json.dumps(self.spec, sort_keys=True, default=str)


@dataclass(frozen=True)
class EligibilityEvaluation:
    """Append-only record of one policy evaluation for one instrument."""
    evaluation_id: str
    instrument_id: str
    scope: str
    policy_id: str
    policy_version: int
    decision: str
    reason: str
    evaluated_at: pd.Timestamp
    inputs_hash: str = ""
    inputs: dict = field(default_factory=dict)
    observation_id: Optional[int] = None   # observation the eval was based on
    batch_id: str = ""
    ingested_at: Optional[pd.Timestamp] = None
    available_at: Optional[pd.Timestamp] = None
    available_basis: str = "receipt"
    available_ref: str = ""

    def __post_init__(self):
        object.__setattr__(self, "evaluated_at",
                           _ts(self.evaluated_at, "evaluated_at"))
        object.__setattr__(self, "ingested_at",
                           _opt_ts(self.ingested_at, "ingested_at"))
        object.__setattr__(self, "available_at",
                           _opt_ts(self.available_at, "available_at"))
        if self.decision not in DECISIONS:
            raise ValueError(f"invalid decision {self.decision!r}")
        if self.available_basis == "unknown" and self.available_at is not None:
            raise ValueError("available_basis='unknown' forbids available_at")
        if self.available_basis != "unknown" and self.available_at is None:
            object.__setattr__(self, "available_at", self.evaluated_at)


@dataclass(frozen=True)
class EligibilityTransition:
    """Recorded state transition (eligibility decision or exchange status)."""
    transition_id: str
    instrument_id: str
    kind: str                       # "eligibility" | "exchange_status"
    scope: str                      # "general"/family for eligibility; "" for status
    from_state: str
    to_state: str
    reason: str
    effective_at: pd.Timestamp      # when the new state became known
    policy_id: str = ""
    policy_version: Optional[int] = None
    evaluation_id: Optional[str] = None
    observation_id: Optional[int] = None

    def __post_init__(self):
        object.__setattr__(self, "effective_at",
                           _ts(self.effective_at, "effective_at"))
