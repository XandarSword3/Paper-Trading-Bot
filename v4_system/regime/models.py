"""Data model for the V4 regime-state infrastructure (WP-08).

A *state space* is an immutable, versioned taxonomy of possible regime
labels. A *regime state* is one typed estimate of market state for a
declared scope at a decision timestamp, produced by a versioned
estimator from WP-04 features.

This is an ENGINEERING PROTOTYPE. It defines contracts, versioning,
typed outputs, scope representation, point-in-time handling and
persistence — it does NOT fit any regime model to real data and does
NOT approve a canonical regime taxonomy.

Timestamp semantics (distinct clocks, never conflated):

- ``decision_time`` — the instant the state is decision-ready (event
  time). For candle-derived inputs this aligns with WP-04
  ``decision_time`` (close of last fully-closed source bar).
- ``observation_window_start`` / ``observation_window_end`` — the input
  observation interval the estimator consumed.
- ``computed_at`` — when the state was actually computed (computation
  time). A state computed today from historical data was NOT available
  at its historical ``decision_time``.
- ``available_at`` / ``available_basis`` — availability of the DERIVED
  state. WP-08 has no approved mechanism to establish canonical
  availability of derived regime outputs, so ``available_basis``
  defaults to ``"unknown"`` and ``available_at`` is NEVER fabricated.
  This mirrors WP-04's derived-feature availability limitation.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

import pandas as pd


class RegimeError(ValueError):
    """Base error for regime-infrastructure validation failures."""


class StateSpaceError(RegimeError):
    """Invalid state-space definition or registration."""


class StateError(RegimeError):
    """Invalid regime-state record."""


class OutputError(RegimeError):
    """Invalid typed native estimator output."""


class EstimatorError(RegimeError):
    """Estimator interface / request / result validation failure."""


class PersistenceError(RegimeError):
    """Regime-store persistence / integrity failure."""


# ---------------------------------------------------------------------------
# Timestamp helpers
# ---------------------------------------------------------------------------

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


def _iso(ts) -> Optional[str]:
    return ts.isoformat() if ts is not None else None


def _parse_ts(value) -> Optional[pd.Timestamp]:
    if value is None:
        return None
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


# ---------------------------------------------------------------------------
# Scope
# ---------------------------------------------------------------------------

class ScopeType(str, Enum):
    """Declared scope of a regime state.

    The infrastructure REPRESENTS these scopes; it does not automatically
    compute all of them. Which scopes are relevant is an owner decision.
    """
    INSTRUMENT = "instrument"      # single instrument-specific state
    MARKET = "market"              # market-wide state (e.g. an exchange)
    UNIVERSE = "universe"          # universe-level state
    ASSET_GROUP = "asset_group"    # a declared group of instruments


SCOPE_TYPES = tuple(s.value for s in ScopeType)


@dataclass(frozen=True)
class Scope:
    """A declared scope for a regime state.

    ``scope_type`` is a ``ScopeType`` value. ``instrument_ids`` lists the
    instruments the state applies to: exactly one for ``instrument``
    scope; zero or more for market/universe/asset_group scopes (empty
    means "all instruments in that scope domain" — the meaning is
    declared by the estimator/consumer, not assumed here).
    ``scope_key`` is an optional human/machine label (e.g. exchange name,
    universe policy id, asset-group name).
    """
    scope_type: str
    instrument_ids: tuple = ()
    scope_key: str = ""

    def __post_init__(self):
        if self.scope_type not in SCOPE_TYPES:
            raise StateError(f"unknown scope_type {self.scope_type!r}")
        object.__setattr__(self, "instrument_ids",
                           tuple(sorted(set(self.instrument_ids))))
        if self.scope_type == ScopeType.INSTRUMENT.value:
            if len(self.instrument_ids) != 1:
                raise StateError(
                    "instrument scope requires exactly one instrument_id")
        # market/universe/asset_group may have zero or more instruments.

    @property
    def is_instrument(self) -> bool:
        return self.scope_type == ScopeType.INSTRUMENT.value

    def to_dict(self) -> dict:
        return {
            "scope_type": self.scope_type,
            "instrument_ids": list(self.instrument_ids),
            "scope_key": self.scope_key,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Scope":
        return cls(scope_type=d["scope_type"],
                   instrument_ids=tuple(d.get("instrument_ids") or ()),
                   scope_key=d.get("scope_key", ""))


# ---------------------------------------------------------------------------
# State space (taxonomy)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StateSpaceLabel:
    """One label within a state space.

    ``label_id`` is the stable machine-readable identifier; ``label`` is
    an optional human-readable display string; ``description`` and
    ``metadata`` carry optional semantics. The MEANING of a label is
    defined by the state-space version — it must not silently change.
    """
    label_id: str
    label: str = ""
    description: str = ""
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.label_id or not isinstance(self.label_id, str):
            raise StateSpaceError("label_id must be a non-empty string")

    def to_dict(self) -> dict:
        return {
            "label_id": self.label_id, "label": self.label,
            "description": self.description,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "StateSpaceLabel":
        return cls(label_id=d["label_id"], label=d.get("label", ""),
                   description=d.get("description", ""),
                   metadata=dict(d.get("metadata") or {}))


@dataclass(frozen=True)
class StateSpace:
    """An immutable, versioned regime taxonomy.

    ``state_space_id`` + ``version`` identify it. ``labels`` are the
    possible states. ``content_hash`` is a stable hash of the canonical
    content (labels + description), used for idempotent registration and
    integrity. A version is immutable: changing labels or semantics
    requires a new version.
    """
    state_space_id: str
    version: int
    labels: tuple  # tuple[StateSpaceLabel, ...]
    description: str = ""
    created_at: Optional[pd.Timestamp] = None
    authoritative: bool = False   # False => illustrative/test-only

    def __post_init__(self):
        if not self.state_space_id or not isinstance(self.state_space_id, str):
            raise StateSpaceError("state_space_id must be a non-empty string")
        if not isinstance(self.version, int) or self.version < 1:
            raise StateSpaceError("version must be a positive int")
        if not self.labels:
            raise StateSpaceError(f"{self.state_space_id}: at least one label required")
        ids = [l.label_id for l in self.labels]
        if len(set(ids)) != len(ids):
            raise StateSpaceError(
                f"{self.state_space_id}: duplicate label_id {ids}")
        object.__setattr__(self, "created_at",
                           _opt_ts(self.created_at, "created_at"))

    @property
    def key(self) -> str:
        return f"{self.state_space_id}@v{self.version}"

    @property
    def label_ids(self) -> tuple:
        return tuple(l.label_id for l in self.labels)

    def label(self, label_id: str) -> Optional[StateSpaceLabel]:
        for l in self.labels:
            if l.label_id == label_id:
                return l
        return None

    def has_label(self, label_id: str) -> bool:
        return self.label(label_id) is not None

    def content_hash(self) -> str:
        """Stable hash of canonical content (labels + description)."""
        parts = {
            "state_space_id": self.state_space_id,
            "version": self.version,
            "description": self.description,
            "labels": [l.to_dict() for l in self.labels],
        }
        raw = json.dumps(parts, sort_keys=True, default=str)
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    def to_dict(self) -> dict:
        return {
            "state_space_id": self.state_space_id,
            "version": self.version,
            "description": self.description,
            "labels": [l.to_dict() for l in self.labels],
            "created_at": _iso(self.created_at),
            "authoritative": self.authoritative,
            "content_hash": self.content_hash(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "StateSpace":
        return cls(
            state_space_id=d["state_space_id"], version=int(d["version"]),
            labels=tuple(StateSpaceLabel.from_dict(l)
                         for l in d.get("labels", [])),
            description=d.get("description", ""),
            created_at=_parse_ts(d.get("created_at")),
            authoritative=bool(d.get("authoritative", False)),
        )


# ---------------------------------------------------------------------------
# Native estimator outputs (typed)
# ---------------------------------------------------------------------------

# Registry populated by outputs.py concrete subclasses.
_NATIVE_OUTPUT_REGISTRY: dict = {}


def register_native_output(output_type: str, cls) -> None:
    _NATIVE_OUTPUT_REGISTRY[output_type] = cls


def deserialize_native_output(d: dict):
    """Deserialize a native-output dict to its concrete type."""
    if not isinstance(d, dict) or "output_type" not in d:
        raise OutputError("native output dict missing output_type")
    otype = d["output_type"]
    cls = _NATIVE_OUTPUT_REGISTRY.get(otype)
    if cls is None:
        # Ensure concrete subclasses are registered.
        import v4_system.regime.outputs  # noqa: F401
        cls = _NATIVE_OUTPUT_REGISTRY.get(otype)
    if cls is None:
        raise OutputError(f"unknown native output_type {otype!r}")
    return cls.from_dict(d)


class NativeOutput:
    """Base class for typed estimator outputs.

    Each subclass preserves a DISTINCT native semantics. There is NO
    universal regime score and NO silent conversion between types.
    ``validate(state_space)`` checks the output against the state-space
    labels it references.
    """
    output_type: str = "base"

    def validate(self, state_space: StateSpace) -> None:
        raise NotImplementedError

    def to_dict(self) -> dict:
        raise NotImplementedError

    @classmethod
    def from_dict(cls, d: dict):
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Regime state record
# ---------------------------------------------------------------------------

# Lifecycle / validity status of a state record.
STATUS_ESTIMATED = "estimated"
STATUS_MISSING = "missing"
STATUS_STALE = "stale"
STATUS_INVALID = "invalid"
STATE_STATUSES = (STATUS_ESTIMATED, STATUS_MISSING, STATUS_STALE,
                  STATUS_INVALID)

# Availability basis for derived regime states. WP-08 has no approved
# mechanism for canonical availability of derived outputs.
AVAILABLE_BASIS_UNKNOWN = "unknown"
AVAILABLE_BASIS_RECEIPT = "receipt"
AVAILABLE_BASES = (AVAILABLE_BASIS_UNKNOWN, AVAILABLE_BASIS_RECEIPT)


@dataclass(frozen=True)
class RegimeState:
    """One typed regime-state estimate.

    A regime label is CONTEXT, not a trade instruction. This record does
    not imply a strategy decision, opportunity or allocation.
    """
    state_id: str
    state_space_id: str
    state_space_version: int
    label_id: str
    scope: Scope
    decision_time: pd.Timestamp
    observation_window_start: pd.Timestamp
    observation_window_end: pd.Timestamp
    estimator_id: str
    estimator_version: str
    feature_set_id: str
    feature_set_version: int
    data_mode: str
    native_output: NativeOutput
    computed_at: pd.Timestamp
    provenance: dict = field(default_factory=dict)
    label: str = ""                       # display label (resolved)
    status: str = STATUS_ESTIMATED
    valid_from: Optional[pd.Timestamp] = None
    valid_until: Optional[pd.Timestamp] = None
    available_at: Optional[pd.Timestamp] = None
    available_basis: str = AVAILABLE_BASIS_UNKNOWN
    batch_id: str = ""

    def __post_init__(self):
        # state_id may be empty in a pre-persistence draft; the service
        # assigns one before commit_states. Persisted records require it.
        if self.state_id is None:
            raise StateError("state_id must be a string (may be empty draft)")
        if not self.state_space_id:
            raise StateError("state_space_id required")
        if not isinstance(self.state_space_version, int) or \
                self.state_space_version < 1:
            raise StateError("state_space_version must be a positive int")
        if not self.label_id:
            raise StateError("label_id required")
        if not self.estimator_id or not self.estimator_version:
            raise StateError("estimator_id and estimator_version required")
        if not self.feature_set_id:
            raise StateError("feature_set_id required")
        if not isinstance(self.feature_set_version, int) or \
                self.feature_set_version < 1:
            raise StateError("feature_set_version must be a positive int")
        if self.data_mode not in ("event_time_only", "availability_aware"):
            raise StateError(f"unknown data_mode {self.data_mode!r}")
        if self.status not in STATE_STATUSES:
            raise StateError(f"unknown status {self.status!r}")
        object.__setattr__(self, "decision_time",
                           _ts(self.decision_time, "decision_time"))
        object.__setattr__(self, "observation_window_start",
                           _ts(self.observation_window_start,
                              "observation_window_start"))
        object.__setattr__(self, "observation_window_end",
                           _ts(self.observation_window_end,
                              "observation_window_end"))
        object.__setattr__(self, "computed_at",
                           _ts(self.computed_at, "computed_at"))
        object.__setattr__(self, "valid_from",
                           _opt_ts(self.valid_from, "valid_from"))
        object.__setattr__(self, "valid_until",
                           _opt_ts(self.valid_until, "valid_until"))
        object.__setattr__(self, "available_at",
                           _opt_ts(self.available_at, "available_at"))
        # Observation window must contain the decision time.
        if not (self.observation_window_start <= self.decision_time
                <= self.observation_window_end):
            raise StateError(
                "decision_time must lie within the observation window")
        # Validity interval sanity.
        if self.valid_from is not None and self.valid_until is not None \
                and self.valid_from > self.valid_until:
            raise StateError("valid_from must be <= valid_until")
        # Availability: never fabricate. unknown forbids available_at.
        if self.available_basis not in AVAILABLE_BASES:
            raise StateError(f"unknown available_basis {self.available_basis!r}")
        if self.available_basis == AVAILABLE_BASIS_UNKNOWN \
                and self.available_at is not None:
            raise StateError(
                "available_basis='unknown' forbids available_at")
        if self.available_basis == AVAILABLE_BASIS_RECEIPT \
                and self.available_at is None:
            raise StateError(
                "available_basis='receipt' requires available_at")

    @property
    def state_space_key(self) -> str:
        return f"{self.state_space_id}@v{self.state_space_version}"

    def to_dict(self) -> dict:
        return {
            "state_id": self.state_id,
            "state_space_id": self.state_space_id,
            "state_space_version": self.state_space_version,
            "label_id": self.label_id,
            "label": self.label,
            "scope": self.scope.to_dict(),
            "decision_time": _iso(self.decision_time),
            "observation_window_start": _iso(self.observation_window_start),
            "observation_window_end": _iso(self.observation_window_end),
            "estimator_id": self.estimator_id,
            "estimator_version": self.estimator_version,
            "feature_set_id": self.feature_set_id,
            "feature_set_version": self.feature_set_version,
            "data_mode": self.data_mode,
            "native_output": self.native_output.to_dict(),
            "computed_at": _iso(self.computed_at),
            "provenance": dict(self.provenance),
            "status": self.status,
            "valid_from": _iso(self.valid_from),
            "valid_until": _iso(self.valid_until),
            "available_at": _iso(self.available_at),
            "available_basis": self.available_basis,
            "batch_id": self.batch_id,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "RegimeState":
        return cls(
            state_id=d["state_id"],
            state_space_id=d["state_space_id"],
            state_space_version=int(d["state_space_version"]),
            label_id=d["label_id"], label=d.get("label", ""),
            scope=Scope.from_dict(d["scope"]),
            decision_time=_parse_ts(d["decision_time"]),
            observation_window_start=_parse_ts(d["observation_window_start"]),
            observation_window_end=_parse_ts(d["observation_window_end"]),
            estimator_id=d["estimator_id"],
            estimator_version=d["estimator_version"],
            feature_set_id=d["feature_set_id"],
            feature_set_version=int(d["feature_set_version"]),
            data_mode=d["data_mode"],
            native_output=deserialize_native_output(d["native_output"]),
            computed_at=_parse_ts(d["computed_at"]),
            provenance=dict(d.get("provenance") or {}),
            status=d.get("status", STATUS_ESTIMATED),
            valid_from=_parse_ts(d.get("valid_from")),
            valid_until=_parse_ts(d.get("valid_until")),
            available_at=_parse_ts(d.get("available_at")),
            available_basis=d.get("available_basis", AVAILABLE_BASIS_UNKNOWN),
            batch_id=d.get("batch_id", ""),
        )
