"""Data model for the V4 shared feature store (WP-04).

A *feature definition* describes one reusable, versioned calculation.
A *feature set* groups exact definition versions into an immutable,
reproducible collection. A *materialization* is one committed Parquet
batch of computed feature rows plus its lineage.

Timestamp semantics follow WP-A / the data engine:

- ``decision_time`` — the UTC instant at which a feature row is
  decision-ready. For candle-derived features this is the close time of
  the last fully-closed source bar (bar open time + interval). It is an
  EVENT time, not an availability time.
- ``materialized_at`` — when the feature rows were actually computed and
  committed. This is computation/ingestion time, NOT availability.
- Derived features do NOT receive a canonical ``available_at``: the
  repository has no approved mechanism for recording availability of
  derived features, and fabricating one from event time, candle close
  time, archive download time or computation time is forbidden. See
  ``FEATURE_STORE.md`` for the documented limitation.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Optional

import pandas as pd


class FeatureStoreError(ValueError):
    """Base error for feature-store validation failures."""


class DefinitionError(FeatureStoreError):
    """Invalid feature definition or feature set."""


class ComputationError(FeatureStoreError):
    """Feature computation failed (missing data, bad inputs, ...)."""


class MaterializationError(FeatureStoreError):
    """Materialization persistence / integrity failure."""


# ---------------------------------------------------------------------------
# Data modes
# ---------------------------------------------------------------------------

DATA_MODE_EVENT_TIME = "event_time_only"
DATA_MODE_AVAILABILITY = "availability_aware"
DATA_MODES = (DATA_MODE_EVENT_TIME, DATA_MODE_AVAILABILITY)

# Human-readable limitation labels attached to every result so a consumer
# cannot silently treat event-time-only output as strict-PIT.
PIT_LABEL_EVENT_TIME = "EVENT-TIME ONLY — HISTORICAL AVAILABILITY UNKNOWN"
PIT_LABEL_AVAILABILITY = (
    "AVAILABILITY-AWARE INPUTS — DERIVED-FEATURE AVAILABILITY NOT ESTABLISHED")


# ---------------------------------------------------------------------------
# Source kinds a feature definition may depend on
# ---------------------------------------------------------------------------

KIND_OHLCV = "ohlcv_bars"        # candle bars: open/high/low/close/volume
KIND_FUNDING = "funding"         # funding-rate settlement series
KIND_CROSS_ASSET = "cross_asset"  # another instrument's OHLCV bars
SOURCE_KINDS = (KIND_OHLCV, KIND_FUNDING, KIND_CROSS_ASSET)


# ---------------------------------------------------------------------------
# Feature definition
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FeatureDefinition:
    """One versioned, immutable feature calculation.

    ``feature_id`` is the stable logical name; ``version`` is a positive
    int. Changing calculation semantics REQUIRES a new version — an
    existing (feature_id, version) pair is immutable.

    ``computer`` names the registered computation function (see
    ``compute.py``); ``params`` are validated by that computer.
    ``lookback_bars`` is the number of source bars required before the
    first non-NaN output (warmup); ``lookback_seconds`` is an optional
    wall-clock equivalent for non-bar sources.
    """
    feature_id: str
    version: int
    description: str
    computer: str
    params: dict = field(default_factory=dict)
    source_kinds: tuple = (KIND_OHLCV,)
    timeframe: Optional[str] = None        # required source timeframe, or None=any
    output_fields: tuple = ()              # output column names (>=1)
    lookback_bars: int = 0
    lookback_seconds: float = 0.0
    scope: str = "any"                     # "any" or a market/instrument scope tag
    missing_data: str = "nan"              # "nan" — never fabricate
    causality: str = "event_time"          # all WP-04 features are causal
    implementation: str = ""               # free-text impl identity/version

    def __post_init__(self):
        if not self.feature_id or not isinstance(self.feature_id, str):
            raise DefinitionError("feature_id must be a non-empty string")
        if not isinstance(self.version, int) or self.version < 1:
            raise DefinitionError("version must be a positive int")
        if not self.description:
            raise DefinitionError(f"{self.feature_id}: description required")
        if not self.computer:
            raise DefinitionError(f"{self.feature_id}: computer required")
        if not self.output_fields:
            raise DefinitionError(f"{self.feature_id}: output_fields required")
        if len(set(self.output_fields)) != len(self.output_fields):
            raise DefinitionError(f"{self.feature_id}: duplicate output_fields")
        for k in self.source_kinds:
            if k not in SOURCE_KINDS:
                raise DefinitionError(
                    f"{self.feature_id}: unknown source_kind {k!r}")
        if self.missing_data != "nan":
            raise DefinitionError(
                f"{self.feature_id}: WP-04 only supports missing_data='nan'")
        if self.causality != "event_time":
            raise DefinitionError(
                f"{self.feature_id}: WP-04 features are event-time causal")

    @property
    def key(self) -> str:
        return f"{self.feature_id}@v{self.version}"

    def to_dict(self) -> dict:
        return {
            "feature_id": self.feature_id,
            "version": self.version,
            "description": self.description,
            "computer": self.computer,
            "params": dict(self.params),
            "source_kinds": list(self.source_kinds),
            "timeframe": self.timeframe,
            "output_fields": list(self.output_fields),
            "lookback_bars": self.lookback_bars,
            "lookback_seconds": self.lookback_seconds,
            "scope": self.scope,
            "missing_data": self.missing_data,
            "causality": self.causality,
            "implementation": self.implementation,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureDefinition":
        return cls(
            feature_id=d["feature_id"], version=int(d["version"]),
            description=d["description"], computer=d["computer"],
            params=dict(d.get("params") or {}),
            source_kinds=tuple(d.get("source_kinds") or (KIND_OHLCV,)),
            timeframe=d.get("timeframe"),
            output_fields=tuple(d.get("output_fields") or ()),
            lookback_bars=int(d.get("lookback_bars", 0)),
            lookback_seconds=float(d.get("lookback_seconds", 0.0)),
            scope=d.get("scope", "any"),
            missing_data=d.get("missing_data", "nan"),
            causality=d.get("causality", "event_time"),
            implementation=d.get("implementation", ""),
        )


# ---------------------------------------------------------------------------
# Feature set
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FeatureSetMember:
    feature_id: str
    version: int

    @property
    def key(self) -> str:
        return f"{self.feature_id}@v{self.version}"

    def to_dict(self) -> dict:
        return {"feature_id": self.feature_id, "version": self.version}

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureSetMember":
        return cls(feature_id=d["feature_id"], version=int(d["version"]))


@dataclass(frozen=True)
class FeatureSet:
    """An immutable, versioned collection of exact feature versions.

    ``set_id`` + ``version`` identify it; ``members`` are the exact
    (feature_id, version) pairs in deterministic order. ``schema_hash``
    is a stable hash of the ordered member keys + output fields, used to
    detect schema drift across materializations.
    """
    set_id: str
    version: int
    members: tuple  # tuple[FeatureSetMember, ...]
    description: str = ""
    params: dict = field(default_factory=dict)
    created_at: Optional[pd.Timestamp] = None

    def __post_init__(self):
        if not self.set_id or not isinstance(self.set_id, str):
            raise DefinitionError("set_id must be a non-empty string")
        if not isinstance(self.version, int) or self.version < 1:
            raise DefinitionError("version must be a positive int")
        if not self.members:
            raise DefinitionError(f"{self.set_id}: at least one member required")
        keys = [m.key for m in self.members]
        if len(set(keys)) != len(keys):
            raise DefinitionError(f"{self.set_id}: duplicate member {keys}")

    @property
    def key(self) -> str:
        return f"{self.set_id}@v{self.version}"

    @property
    def member_keys(self) -> tuple:
        return tuple(m.key for m in self.members)

    def schema_hash(self, definitions: dict) -> str:
        """Stable hash of ordered member keys + their output fields."""
        parts = []
        for m in self.members:
            fd = definitions.get(m.key)
            fields = list(fd.output_fields) if fd else ["<missing>"]
            parts.append({"member": m.key, "outputs": fields})
        raw = json.dumps(parts, sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    def to_dict(self) -> dict:
        return {
            "set_id": self.set_id,
            "version": self.version,
            "description": self.description,
            "members": [m.to_dict() for m in self.members],
            "params": dict(self.params),
            "created_at": self.created_at.isoformat()
            if self.created_at is not None else None,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureSet":
        return cls(
            set_id=d["set_id"], version=int(d["version"]),
            members=tuple(FeatureSetMember.from_dict(m)
                          for m in d.get("members", [])),
            description=d.get("description", ""),
            params=dict(d.get("params") or {}),
            created_at=(pd.Timestamp(d["created_at"])
                        if d.get("created_at") else None),
        )


# ---------------------------------------------------------------------------
# Materialization record (manifest entry, not the parquet itself)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MaterializationRecord:
    """Manifest metadata for one committed feature batch.

    ``batch_id`` is unique per materialization; ``path`` is the
    repo-relative Parquet file. ``data_mode`` records how the inputs
    were treated (event-time vs availability-aware). ``materialized_at``
    is computation time. ``lineage`` captures source dataset references,
    instrument ids, timeframe, input range and definition/set versions.
    """
    batch_id: str
    set_id: str
    set_version: int
    schema_hash: str
    data_mode: str
    timeframe: str
    instruments: tuple
    materialized_at: pd.Timestamp
    path: str
    rows: int
    sha256: str
    lineage: dict = field(default_factory=dict)
    operation: str = ""
    note: str = ""

    def to_dict(self) -> dict:
        return {
            "batch_id": self.batch_id,
            "set_id": self.set_id,
            "set_version": self.set_version,
            "schema_hash": self.schema_hash,
            "data_mode": self.data_mode,
            "timeframe": self.timeframe,
            "instruments": list(self.instruments),
            "materialized_at": self.materialized_at.isoformat(),
            "path": self.path,
            "rows": self.rows,
            "sha256": self.sha256,
            "lineage": dict(self.lineage),
            "operation": self.operation,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "MaterializationRecord":
        return cls(
            batch_id=d["batch_id"], set_id=d["set_id"],
            set_version=int(d["set_version"]), schema_hash=d["schema_hash"],
            data_mode=d["data_mode"], timeframe=d["timeframe"],
            instruments=tuple(d.get("instruments") or ()),
            materialized_at=pd.Timestamp(d["materialized_at"]),
            path=d["path"], rows=int(d["rows"]), sha256=d["sha256"],
            lineage=dict(d.get("lineage") or {}),
            operation=d.get("operation", ""), note=d.get("note", ""),
        )
