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

import hashlib
import json as _json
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

# Bases eligible to establish the CANONICAL ``available_at`` consumed by
# PIT. Only ``receipt`` proves the observation was actually delivered
# through a V4-connected channel at that time. Publication timestamps
# (exchange/vendor) are retained as source evidence in the registry but
# CANNOT backdate strategy accessibility — a strategy that only learns
# of the data via its own receipt path was not able to consume it at
# the earlier publication time.
CANONICAL_AVAILABILITY_BASES = frozenset({"receipt"})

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
COL_AVAILABLE_REF = "available_ref"
COL_EVENT_TIME_QUALITY = "event_time_quality"
# Availability-evidence provenance: WHICH batch produced the availability
# evidence, and a stable id into the manifest evidence registry. These
# are independent of ``batch_id`` (latest acquisition) — an observation
# acquired in batch B may carry availability evidence from batch A.
COL_EVIDENCE_BATCH_ID = "evidence_batch_id"
COL_EVIDENCE_ID = "availability_evidence_id"

# Columns that are provenance metadata, NOT market-data payload. Payload
# comparisons for conflict detection exclude exactly these.
PROVENANCE_COLUMNS = frozenset({
    COL_BATCH_ID, COL_INGESTED_AT, COL_AVAILABLE_BASIS,
    COL_AVAILABLE_REF, COL_EVENT_TIME_QUALITY, "available_at",
    COL_EVIDENCE_BATCH_ID, COL_EVIDENCE_ID,
})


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
               available_basis: Optional[str] = None,
               available_ref: Optional[str] = None,
               event_time_quality: str = "exchange_timestamp") -> pd.DataFrame:
    """Return ``df`` with per-row ingestion provenance columns added.

    Sets ``ingested_at`` (batch ingestion time, UTC), ``batch_id`` and
    ``event_time_quality`` on every row of ``df``. The caller MUST pass
    only the newly acquired observations — this function does not merge
    with existing data.

    Optionally sets ``available_at`` / ``available_basis`` /
    ``available_ref`` — but ONLY when real availability evidence
    exists. ``available_basis`` must be one of AVAILABILITY_BASES;
    ``"unknown"`` requires ``available_at`` to be None/NaT.
    ``available_ref`` is a free-text pointer to the supporting evidence
    (e.g. a batch id, receipt field name, or document reference) — it
    identifies WHICH evidence backs the timestamp, which the basis
    category alone cannot. This function never invents availability.

    NOTE: ``available_at``/``available_basis`` record the availability
    CLAIM of the stamped evidence. Only ``receipt``-basis claims are
    canonical-eligible for PIT; publication/vendor claims are preserved
    in the evidence registry by ``merge_observations`` but cannot
    backdate strategy accessibility. Persisted canonical availability
    is enforced by ``store.save``.
    """
    validate_batch(batch)
    out = df.copy()
    out[COL_INGESTED_AT] = pd.Timestamp(batch.ingested_at)
    out[COL_BATCH_ID] = batch.batch_id
    out[COL_EVENT_TIME_QUALITY] = event_time_quality
    if available_at is not None or available_basis is not None \
            or available_ref is not None:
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
        if available_ref is not None and available_at is None:
            raise ProvenanceError(
                "available_ref requires a non-null available_at")
        out["available_at"] = available_at
        out[COL_AVAILABLE_BASIS] = basis
        if available_ref is not None:
            out[COL_AVAILABLE_REF] = available_ref
        # Evidence provenance: the batch that produced THIS evidence and
        # a stable per-observation registry id — independent of the row's
        # acquisition batch_id (which may later be superseded).
        out[COL_EVIDENCE_BATCH_ID] = batch.batch_id
        av_series = out["available_at"]
        ref_series = out[COL_AVAILABLE_REF] if COL_AVAILABLE_REF in out \
            else pd.Series([None] * len(out), index=out.index)
        ids = [
            evidence_id(batch.batch_id, et, av, basis, ref)
            if pd.notna(av) else pd.NA
            for et, av, ref in zip(out.index, av_series, ref_series)
        ]
        out[COL_EVIDENCE_ID] = pd.array(ids, dtype="string")
    return out


def evidence_id(batch_id: str, event_time, available_at, basis: str,
                ref: Optional[str]) -> str:
    """Stable identifier for one availability-evidence record.

    Deterministic in (originating batch, observation event time,
    timestamp, basis, ref) so the same evidence re-observed in later
    merges maps to the same id — repeated ingestion never creates
    duplicate evidence records, and evidence for one observation can
    never collide with evidence for another.
    """
    ts = pd.Timestamp(available_at)
    try:
        et = pd.Timestamp(event_time).isoformat()
    except (TypeError, ValueError):
        et = str(event_time)
    raw = f"{batch_id}|{et}|{ts.isoformat()}|{basis}|{ref or ''}"
    return "ev-" + hashlib.sha256(raw.encode()).hexdigest()[:16]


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


# ---------------------------------------------------------------------------
# Observation identity and conflict-aware merge (WP-A follow-up)
# ---------------------------------------------------------------------------


def payload_columns(df: pd.DataFrame) -> list:
    """Market-data columns of ``df`` (everything except provenance)."""
    return [c for c in df.columns if c not in PROVENANCE_COLUMNS]


def _payload_value(v):
    """Normalize a cell value for deterministic hashing.

    Parquet round-trips return numpy scalars (np.int64, np.float64,
    np.bool_) while freshly parsed records carry python natives; without
    normalization the same logical payload hashes differently before and
    after persistence. ``.item()`` converts numpy scalars to natives.
    """
    if hasattr(v, "item") and not isinstance(v, (str, bytes)):
        try:
            v = v.item()
        except (ValueError, AttributeError):
            pass
    # Missing-like values must hash identically in memory and after a
    # parquet round-trip: pandas uses NaN in object columns while parquet
    # may surface None (or vice versa). Normalize all of them to None.
    if v is None:
        return None
    try:
        if bool(pd.isna(v)):
            return None
    except (TypeError, ValueError):
        pass
    # Parquet may promote an int column to float64 (e.g. when nulls are
    # present); 1 and 1.0 are the same logical value for hashing.
    if isinstance(v, float) and v.is_integer() and abs(v) < 2**53:
        return int(v)
    return v


def payload_hash(row: pd.Series, cols: list) -> str:
    """Deterministic sha256 of a row's market-data payload."""
    payload = {c: _json.dumps(_payload_value(row[c]), default=str,
                              sort_keys=True)
               for c in cols}
    return hashlib.sha256(
        _json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _avail_key(row: pd.Series):
    """Sort key for availability evidence: (has_ts, -ts_as_ns, basis_rank).

    Only bases in ``CANONICAL_AVAILABILITY_BASES`` (currently ``receipt``)
    are eligible — publication/vendor timestamps are source evidence,
    not proof of V4 accessibility. Among eligible evidence the earliest
    timestamp wins; ties break deterministically by batch_id.
    'unknown' basis never supplies a timestamp.
    """
    av = row.get("available_at")
    if av is None or (isinstance(av, float) and pd.isna(av)) \
            or pd.isna(av):
        return (0, 0, 9, "")
    ts = pd.Timestamp(av)
    basis = str(row.get(COL_AVAILABLE_BASIS) or "unknown")
    if basis not in CANONICAL_AVAILABILITY_BASES:
        # Publication/vendor timestamps are source evidence only — they
        # never establish canonical strategy accessibility.
        return (0, 0, 9, "")
    rank = {"receipt": 0}.get(basis, 3)
    # max() semantics: has-evidence first, then EARLIEST ts (via -ns),
    # then strongest basis (via -rank), then batch_id.
    return (1, -ts.value, -rank, str(row.get(COL_BATCH_ID) or ""))


def _merge_exact_duplicate(rows: list) -> pd.Series:
    """Merge identical-payload observations, preserving best evidence.

    The surviving row keeps the LATEST acquisition provenance
    (ingested_at/batch_id — most recent observation of the same fact)
    while ``available_at``/``available_basis``/``available_ref`` take the
    EARLIEST canonical-eligible evidence across all duplicates
    (availability is a
    property of the information, not of the latest download). Ties are
    broken deterministically by basis priority then batch_id.
    """
    # Latest acquisition wins the row shell.
    def acq_key(r):
        ing = r.get(COL_INGESTED_AT)
        ing_ns = pd.Timestamp(ing).value if ing is not None \
            and not pd.isna(ing) else -(10**30)
        return (ing_ns, str(r.get(COL_BATCH_ID) or ""))
    survivor = max(rows, key=acq_key)
    out = survivor.copy()
    # Earliest valid availability evidence across duplicates: max() on
    # (has_evidence, -timestamp_ns, -basis_rank...) prefers rows WITH
    # evidence, then the earliest timestamp, then basis priority.
    best = max(rows, key=_avail_key)
    if _avail_key(best)[0] == 1:
        out["available_at"] = best.get("available_at")
        out[COL_AVAILABLE_BASIS] = best.get(COL_AVAILABLE_BASIS)
        for col in (COL_AVAILABLE_REF, COL_EVIDENCE_BATCH_ID,
                    COL_EVIDENCE_ID):
            if col in best.index and pd.notna(best.get(col)):
                out[col] = best.get(col)
            elif col in out.index:
                out[col] = pd.NA
    else:
        # No valid evidence anywhere -> availability stays unknown.
        out["available_at"] = pd.NaT
        out[COL_AVAILABLE_BASIS] = "unknown"
        for col in (COL_AVAILABLE_REF, COL_EVIDENCE_BATCH_ID,
                    COL_EVIDENCE_ID):
            if col in out.index:
                out[col] = pd.NA
    return out


def _evidence_record(row: pd.Series, key, dataset: str) -> dict:
    """Build the registry record for one row's availability evidence.

    Evidence is bound to the exact payload hash so it can never be
    applied to a different payload version.
    """
    pcols = [c for c in row.index if c not in PROVENANCE_COLUMNS]
    return {
        "evidence_id": str(row.get(COL_EVIDENCE_ID)),
        "dataset": dataset,
        "event_time": str(key),
        "payload_sha256": payload_hash(row, pcols),
        "batch_id": str(row.get(COL_EVIDENCE_BATCH_ID) or ""),
        "available_at": str(pd.Timestamp(row.get("available_at")))
            if pd.notna(row.get("available_at")) else None,
        "available_basis": str(row.get(COL_AVAILABLE_BASIS) or ""),
        "available_ref": str(row.get(COL_AVAILABLE_REF))
            if pd.notna(row.get(COL_AVAILABLE_REF)) else None,
    }


def collect_evidence_records(df: pd.DataFrame,
                             dataset: str = "") -> list:
    """All distinct availability-evidence records referenced by ``df``.

    Used by ``store.save`` to register canonical row evidence; merge
    additionally preserves non-canonical evidence via its own return.
    """
    if COL_EVIDENCE_ID not in df.columns:
        return []
    mask = df[COL_EVIDENCE_ID].notna()
    recs = {}
    for idx, row in df[mask].iterrows():
        rec = _evidence_record(row, idx, dataset)
        recs[rec["evidence_id"]] = rec
    return list(recs.values())


def validate_evidence_references(df: pd.DataFrame,
                                 known_batch_ids) -> None:
    """Referential-integrity checks for availability evidence.

    - ``evidence_batch_id`` must resolve to a recorded acquisition batch.
    - ``availability_evidence_id`` requires ``available_at`` AND
      ``evidence_batch_id`` (evidence without a timestamp or origin is
      meaningless).
    - Unknown availability (null ``available_at``) must not carry an
      evidence id.
    """
    if COL_EVIDENCE_ID not in df.columns:
        return
    sub = df[df[COL_EVIDENCE_ID].notna() | df["available_at"].notna()] \
        if "available_at" in df.columns else df[df[COL_EVIDENCE_ID].notna()]
    for idx, row in sub.iterrows():
        eid = row.get(COL_EVIDENCE_ID)
        has_eid = eid is not None and isinstance(eid, str) \
            and not pd.isna(eid)
        av = row.get("available_at")
        has_av = av is not None and not pd.isna(av)
        eb = row.get(COL_EVIDENCE_BATCH_ID)
        has_eb = eb is not None and not pd.isna(eb)
        if has_eid and not has_av:
            raise ProvenanceError(
                f"{idx}: availability_evidence_id present but "
                f"available_at is null")
        if has_av and not has_eid and COL_EVIDENCE_ID in df.columns:
            # Legacy/manual availability without registry id: allowed,
            # but it can never claim evidence-batch provenance.
            pass
        if has_eid and not has_eb:
            raise ProvenanceError(
                f"{idx}: availability_evidence_id present but "
                f"evidence_batch_id is null")
        if has_eb:
            if str(eb) not in set(known_batch_ids):
                raise ProvenanceError(
                    f"{idx}: evidence_batch_id {eb!r} does not resolve "
                    f"to a recorded acquisition batch")


def merge_observations(existing: pd.DataFrame, new: pd.DataFrame,
                       *, dataset: str = "") -> tuple:
    """Provenance-aware merge of stored ``existing`` and freshly fetched
    ``new`` observations.

    Observation identity = the DataFrame index (event time) within one
    dataset; the dataset name encodes instrument/kind/timeframe. Both
    inputs must have a unique, non-null index — duplicates inside either
    input are Case C (ambiguous identity) and raise ProvenanceError.

    Returns ``(merged_df, conflicts, evidence_records)``:

    - ``conflicts``: audit records for the manifest conflict ledger.
    - ``evidence_records``: every distinct availability-evidence record
      observed in the inputs (canonical AND non-canonical), so the
      manifest evidence registry preserves all independently recorded
      evidence for the exact observation — not just the canonical one.

    - **Exact duplicate** (identical market-data payload): rows are
      merged; earliest valid availability evidence is preserved WITH
      its own evidence provenance (``evidence_batch_id`` /
      ``availability_evidence_id`` — the batch that produced the
      evidence, which may differ from the surviving ``batch_id``);
      latest acquisition provenance wins the row shell; superseded
      batch_ids are recorded in the ledger.
    - **Conflicting observation** (same key, different payload): the
      EXISTING stored observation is kept unchanged (fail-safe: no
      silent overwrite, no availability inheritance across payloads)
      and a conflict record — including BOTH sides' full evidence
      provenance — is appended for audit. Resolution is deterministic.
    """
    for label, df in (("existing", existing), ("new", new)):
        if df.index.has_duplicates:
            dup = df.index[df.index.duplicated(keep=False)].unique()
            raise ProvenanceError(
                f"{dataset or '<dataset>'}: ambiguous observation "
                f"identity — {label} input has duplicate event-time keys "
                f"{list(dup[:5])}")
        if df.index.isna().any():
            raise ProvenanceError(
                f"{dataset or '<dataset>'}: {label} input has null "
                f"event-time keys")

    conflicts = []
    evidence_records = {}

    def _evidence_of(row, key):
        """Register the row's availability evidence (if any)."""
        eid = row.get(COL_EVIDENCE_ID)
        if eid is None or (not isinstance(eid, str)) or pd.isna(eid):
            return None
        eid = str(eid)
        if eid in evidence_records:
            return evidence_records[eid]
        rec = _evidence_record(row, key, dataset)
        evidence_records[eid] = rec
        return rec

    ex_sorted = existing.sort_index()
    new_sorted = new.sort_index()
    common = ex_sorted.index.intersection(new_sorted.index)

    replacements = {}   # key -> merged Series (exact duplicates)
    for key in sorted(common, key=str):
        er = ex_sorted.loc[key]
        nr = new_sorted.loc[key]
        if isinstance(er, pd.DataFrame):  # defensive; index unique above
            er, nr = er.iloc[0], nr.iloc[0]
        # Register BOTH sides' availability evidence before any merge
        # decision — non-canonical evidence must survive in the registry.
        _evidence_of(er, key)
        _evidence_of(nr, key)
        # Payload identity requires the same payload column set; schema
        # drift between the two observations is itself a conflict.
        e_cols = [c for c in er.index if c not in PROVENANCE_COLUMNS]
        n_cols = [c for c in nr.index if c not in PROVENANCE_COLUMNS]
        if set(e_cols) != set(n_cols):
            e_hash = n_hash = None
        else:
            e_hash = payload_hash(er, e_cols)
            n_hash = payload_hash(nr, n_cols)
        if e_hash is not None and e_hash == n_hash:
            merged_row = _merge_exact_duplicate([er, nr])
            replacements[key] = merged_row
            superseded = sorted({
                str(r.get(COL_BATCH_ID)) for r in (er, nr)
                if pd.notna(r.get(COL_BATCH_ID))})
            kept_batch = str(merged_row.get(COL_BATCH_ID) or "")
            dropped = [b for b in superseded if b != kept_batch]
            if dropped:
                conflicts.append({
                    "dataset": dataset, "event_time": str(key),
                    "payload_sha256": e_hash,
                    "reason": "exact_duplicate_merged",
                    "resolution": "merged_provenance",
                    "kept_batch_id": kept_batch,
                    "superseded_batch_ids": dropped,
                })
        else:
            # Conflicting payloads (or schema drift): keep existing,
            # audit the conflict. Never inherit availability across
            # different payloads. BOTH sides' evidence stays auditable.
            conflicts.append({
                "dataset": dataset, "event_time": str(key),
                "existing_payload_sha256": e_hash,
                "new_payload_sha256": n_hash,
                "existing_batch_id": str(er.get(COL_BATCH_ID) or ""),
                "new_batch_id": str(nr.get(COL_BATCH_ID) or ""),
                "existing_ingested_at": str(er.get(COL_INGESTED_AT))
                    if pd.notna(er.get(COL_INGESTED_AT)) else None,
                "new_ingested_at": str(nr.get(COL_INGESTED_AT))
                    if pd.notna(nr.get(COL_INGESTED_AT)) else None,
                "existing_available_at": str(er.get("available_at"))
                    if pd.notna(er.get("available_at")) else None,
                "new_available_at": str(nr.get("available_at"))
                    if pd.notna(nr.get("available_at")) else None,
                "existing_available_basis": str(
                    er.get(COL_AVAILABLE_BASIS) or "")
                    if pd.notna(er.get(COL_AVAILABLE_BASIS)) else None,
                "new_available_basis": str(
                    nr.get(COL_AVAILABLE_BASIS) or "")
                    if pd.notna(nr.get(COL_AVAILABLE_BASIS)) else None,
                "existing_available_ref": str(er.get(COL_AVAILABLE_REF))
                    if pd.notna(er.get(COL_AVAILABLE_REF)) else None,
                "new_available_ref": str(nr.get(COL_AVAILABLE_REF))
                    if pd.notna(nr.get(COL_AVAILABLE_REF)) else None,
                "existing_evidence_id": str(er.get(COL_EVIDENCE_ID))
                    if pd.notna(er.get(COL_EVIDENCE_ID)) else None,
                "new_evidence_id": str(nr.get(COL_EVIDENCE_ID))
                    if pd.notna(nr.get(COL_EVIDENCE_ID)) else None,
                "existing_evidence_batch_id": str(
                    er.get(COL_EVIDENCE_BATCH_ID) or "")
                    if pd.notna(er.get(COL_EVIDENCE_BATCH_ID)) else None,
                "new_evidence_batch_id": str(
                    nr.get(COL_EVIDENCE_BATCH_ID) or "")
                    if pd.notna(nr.get(COL_EVIDENCE_BATCH_ID)) else None,
                "reason": "payload_conflict",
                "resolution": "kept_existing",
            })

    # Non-overlapping new rows pass through; overlapping exact-dup keys
    # are replaced by their merged row; conflicting keys keep existing.
    new_only = new_sorted[~new_sorted.index.isin(common)]
    parts = [ex_sorted]
    if len(new_only):
        parts.append(new_only)
    merged = pd.concat(parts)
    if replacements:
        rep_keys = list(replacements.keys())
        merged = merged[~merged.index.isin(rep_keys)]
        rep_df = pd.DataFrame(
            {k: v for k, v in replacements.items()}).T
        rep_df.index = pd.Index(rep_keys, name=merged.index.name)
        merged = pd.concat([merged, rep_df])
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()

    # Register canonical evidence on surviving rows not covered above
    # (existing-only rows and non-overlapping new rows).
    if COL_EVIDENCE_ID in merged.columns:
        ev_mask = merged[COL_EVIDENCE_ID].notna()
        for idx, row in merged[ev_mask].iterrows():
            _evidence_of(row, idx)

    return merged, conflicts, list(evidence_records.values())
