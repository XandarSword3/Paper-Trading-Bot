"""Canonical data-provenance model for the V4 data engine (WP-A).

Three distinct clocks are represented and must never be conflated:

- **Event time** — when the underlying market observation occurred. For
  candles this is the candle OPEN time (the DataFrame index); for event
  series it is the exchange timestamp. Physical column names are
  unchanged by this module.
- **Availability time** — the ``available_at`` column: the earliest time
  the observation could legitimately be considered available to a
  strategy. Only *evidence-backed* values are allowed: a locally
  recorded receipt timestamp (``receipt``) or an independently
  documented publication timestamp (``exchange_published`` /
  ``vendor_published``). Unknown availability stays null/NaT. This
  module NEVER derives ``available_at`` from event time, ingestion time
  or archive download time.
- **Ingestion time** — ``ingested_at``: when THIS system acquired or
  recorded the observation, carried per-row together with ``batch_id``
  linking the row to an immutable acquisition-batch record stored in
  the dataset's manifest entry. ``fetched_at`` in the manifest remains
  the manifest-generation timestamp (last save) for backward
  compatibility; it is NOT per-row ingestion time.

Acquisition batches
--------------------
A dataset may be built from several acquisition runs (bulk archive,
later REST tail refresh, live recording). Each run is an
``AcquisitionBatch`` with a unique ``batch_id``. Rows acquired in that
run carry ``batch_id`` + ``ingested_at``; rows from earlier runs keep
their original values. ``store.save`` merges batch records into the
manifest so every ``batch_id`` referenced by rows resolves to exactly
one immutable batch description.

Schema versioning
-----------------
``PROVENANCE_SCHEMA_VERSION`` versions the manifest ``provenance``
block. Manifests without the block are legacy (schema unknown,
batches unrecorded) and remain readable. Writers always emit the
current version; readers tolerate missing/older versions and reject
newer-than-supported versions on write.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping, Optional

import pandas as pd

PROVENANCE_SCHEMA_VERSION = 1

# Evidence bases for a row's ``available_at`` value. "unknown" means no
# availability evidence exists — available_at must then be null.
AVAILABILITY_BASES = (
    "receipt",              # locally recorded receipt timestamp (e.g. _recv_ts)
    "exchange_published",   # independently documented exchange publication time
    "vendor_published",     # independently documented third-party publication time
    "unknown",              # no availability evidence
)

# How the event timestamp itself was produced.
EVENT_TIME_QUALITY = (
    "exchange_timestamp",   # timestamp supplied by the exchange/vendor feed
    "derived",              # computed locally from other timestamps
    "unknown",              # no reliable event-time evidence
)

# How the observation was acquired.
SOURCE_TYPES = (
    "rest_api",             # exchange REST endpoint
    "bulk_archive",         # bulk historical archive download
    "live_ws",              # live websocket recording
    "manual",               # hand-assembled / one-off
    "unknown",
)

# Row-level column names (physical schema).
COL_BATCH_ID = "batch_id"
COL_INGESTED_AT = "ingested_at"
COL_AVAILABLE_BASIS = "available_basis"


class ProvenanceError(ValueError):
    """Raised when provenance metadata is invalid."""


def _utcnow() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def _normalize_ts(value, field_name: str) -> pd.Timestamp:
    """Coerce ``value`` to a tz-aware UTC Timestamp or raise."""
    if value is None:
        raise ProvenanceError(f"{field_name} is required")
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        raise ProvenanceError(f"{field_name} must be timezone-aware, got {value!r}")
    return ts.tz_convert("UTC")


@dataclass(frozen=True)
class AcquisitionBatch:
    """Immutable record of one acquisition run.

    ``ingested_at`` is when this system acquired the observations —
    NOT when they became available to a strategy and NOT the manifest
    generation time.
    """
    batch_id: str
    source: str
    source_type: str
    ingested_at: pd.Timestamp
    endpoint: str = ""
    method: str = ""
    schema_version: int = PROVENANCE_SCHEMA_VERSION
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "source": self.source,
            "source_type": self.source_type,
            "endpoint": self.endpoint,
            "method": self.method,
            "ingested_at": self.ingested_at.isoformat(),
            "schema_version": self.schema_version,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "AcquisitionBatch":
        return cls(
            batch_id=str(d["batch_id"]),
            source=str(d.get("source", "")),
            source_type=str(d.get("source_type", "unknown")),
            endpoint=str(d.get("endpoint", "")),
            method=str(d.get("method", "")),
            ingested_at=_normalize_ts(d["ingested_at"], "ingested_at"),
            schema_version=int(d.get("schema_version", PROVENANCE_SCHEMA_VERSION)),
            notes=str(d.get("notes", "")),
        )


def new_batch(source: str, source_type: str, *, endpoint: str = "",
              method: str = "", ingested_at=None,
              notes: str = "") -> AcquisitionBatch:
    """Create a validated acquisition batch with a unique id.

    ``batch_id`` embeds the UTC ingestion second plus a random suffix —
    unique per run, human-sortable, and never reused.
    """
    ts = _normalize_ts(ingested_at if ingested_at is not None else _utcnow(),
                       "ingested_at")
    batch_id = f"{ts.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    batch = AcquisitionBatch(
        batch_id=batch_id, source=source, source_type=source_type,
        endpoint=endpoint, method=method, ingested_at=ts, notes=notes)
    validate_batch(batch)
    return batch


def validate_batch(batch: AcquisitionBatch) -> None:
    """Validate an AcquisitionBatch; raise ProvenanceError on violation."""
    if not batch.batch_id or not isinstance(batch.batch_id, str):
        raise ProvenanceError("batch_id must be a non-empty string")
    if not batch.source:
        raise ProvenanceError(f"batch {batch.batch_id}: source is required")
    if batch.source_type not in SOURCE_TYPES:
        raise ProvenanceError(
            f"batch {batch.batch_id}: source_type {batch.source_type!r} "
            f"not in {SOURCE_TYPES}")
    if batch.schema_version != PROVENANCE_SCHEMA_VERSION:
        raise ProvenanceError(
            f"batch {batch.batch_id}: unsupported schema_version "
            f"{batch.schema_version} (supported: {PROVENANCE_SCHEMA_VERSION})")
    _normalize_ts(batch.ingested_at, f"batch {batch.batch_id} ingested_at")


def validate_batch_dict(d: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a serialized batch dict; return it unchanged."""
    try:
        batch = AcquisitionBatch.from_dict(d)
    except (KeyError, TypeError, ProvenanceError) as exc:
        raise ProvenanceError(f"invalid acquisition batch record: {exc}") from exc
    validate_batch(batch)
    return dict(d)


def stamp_rows(df: pd.DataFrame, batch: AcquisitionBatch,
               *, available_at=None,
               available_basis: Optional[str] = None) -> pd.DataFrame:
    """Return ``df`` with per-row ingestion provenance columns added.

    Sets ``ingested_at`` (batch ingestion time, UTC) and ``batch_id`` on
    every row of ``df``. The caller MUST pass only the newly acquired
    observations — this function does not merge with existing data.

    Optionally sets ``available_at`` / ``available_basis`` — but ONLY
    when real availability evidence exists. ``available_basis`` must be
    one of AVAILABILITY_BASES; ``"unknown"`` requires ``available_at``
    to be None/NaT. This function never invents availability.
    """
    validate_batch(batch)
    out = df.copy()
    out[COL_INGESTED_AT] = pd.Timestamp(batch.ingested_at)
    out[COL_BATCH_ID] = batch.batch_id
    if available_at is not None or available_basis is not None:
        basis = available_basis or "unknown"
        if basis not in AVAILABILITY_BASES:
            raise ProvenanceError(
                f"available_basis {basis!r} not in {AVAILABILITY_BASES}")
        if basis == "unknown" and available_at is not None:
            raise ProvenanceError(
                "available_basis='unknown' forbids a non-null available_at")
        if basis != "unknown" and available_at is None:
            raise ProvenanceError(
                f"available_basis={basis!r} requires a non-null available_at")
        out["available_at"] = available_at
        out[COL_AVAILABLE_BASIS] = basis
    return out


def batches_from_manifest_provenance(prov: Optional[Mapping[str, Any]]) -> dict:
    """Extract the ``batches`` map from a manifest ``provenance`` block.

    Returns {} for missing/legacy provenance. Raises ProvenanceError if
    the schema version is newer than supported.
    """
    if not prov:
        return {}
    version = int(prov.get("schema_version", 0) or 0)
    if version > PROVENANCE_SCHEMA_VERSION:
        raise ProvenanceError(
            f"manifest provenance schema_version {version} is newer than "
            f"supported {PROVENANCE_SCHEMA_VERSION}")
    batches = prov.get("batches") or {}
    if not isinstance(batches, Mapping):
        raise ProvenanceError("manifest provenance.batches must be an object")
    return dict(batches)


def merge_batch_into_provenance(prov: Optional[Mapping[str, Any]],
                               batch: AcquisitionBatch) -> dict[str, Any]:
    """Return a new provenance block with ``batch`` added immutably.

    Existing batch records are preserved verbatim; a conflicting
    re-submission of the same batch_id with different content raises.
    """
    validate_batch(batch)
    out = dict(prov or {})
    version = int(out.get("schema_version", 0) or 0)
    if version > PROVENANCE_SCHEMA_VERSION:
        raise ProvenanceError(
            f"manifest provenance schema_version {version} is newer than "
            f"supported {PROVENANCE_SCHEMA_VERSION}")
    out["schema_version"] = PROVENANCE_SCHEMA_VERSION
    batches = dict(out.get("batches") or {})
    existing = batches.get(batch.batch_id)
    if existing is not None:
        if dict(existing) != batch.to_dict():
            raise ProvenanceError(
                f"batch_id {batch.batch_id} already recorded with different "
                f"content; batch records are immutable")
    else:
        batches[batch.batch_id] = batch.to_dict()
    out["batches"] = batches
    return out


def row_batch_ids(df: pd.DataFrame) -> set:
    """Distinct non-null batch_ids referenced by a dataset's rows."""
    if COL_BATCH_ID not in df.columns:
        return set()
    vals = df[COL_BATCH_ID].dropna().unique()
    return {str(v) for v in vals}


def validate_rows_against_batches(df: pd.DataFrame,
                                  known_batch_ids) -> None:
    """Ensure every row batch_id resolves to a recorded batch.

    Rows without batch provenance (legacy data) are allowed — their
    ingestion provenance is simply unknown. Rows WITH a batch_id must
    resolve, otherwise the manifest and data would disagree.
    """
    referenced = row_batch_ids(df)
    missing = referenced - set(known_batch_ids)
    if missing:
        raise ProvenanceError(
            f"dataset rows reference unrecorded batch_ids: {sorted(missing)}")
