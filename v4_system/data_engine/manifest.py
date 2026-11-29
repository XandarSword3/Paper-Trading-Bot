"""Dataset provenance manifest.

Every persisted dataset gets an entry recording source endpoint, symbol,
row count, date range, fetch timestamp and a sha256 of the parquet file —
same discipline as research/data/_update_manifest, extended with the
endpoint path so perp vs spot vs futures-data sources are distinguishable.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone

import pandas as pd

from v4_system.config import MANIFEST_PATH
from v4_system.data_engine import provenance


def _load() -> dict:
    if os.path.exists(MANIFEST_PATH):
        try:
            with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def read_entry(name: str) -> dict | None:
    """Return the manifest entry for ``name`` (or None if absent)."""
    return _load().get(name)


def read_provenance(name: str) -> dict | None:
    """Return the ``provenance`` block of ``name``'s manifest entry.

    None means the dataset predates the provenance schema (legacy) or
    has no recorded acquisition batches.
    """
    entry = read_entry(name)
    if not entry:
        return None
    prov = entry.get("provenance")
    return dict(prov) if isinstance(prov, dict) else None


def update_manifest(
    name: str,
    df: pd.DataFrame,
    parquet_path: str,
    *,
    source: str,
    symbol: str,
    timeframe: str | None = None,
    extra: dict | None = None,
    batches: dict | None = None,
    conflicts: list | None = None,
    evidence: list | None = None,
) -> None:
    with open(parquet_path, "rb") as f:
        file_hash = hashlib.sha256(f.read()).hexdigest()

    manifest = _load()
    entry = {
        "source": source,
        "symbol": symbol,
        "timeframe": timeframe,
        "rows": int(len(df)),
        "start": str(df.index[0]) if len(df) else None,
        "end": str(df.index[-1]) if len(df) else None,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "sha256": file_hash,
    }
    if extra:
        entry.update(extra)

    # Provenance block: every save emits the current schema version and
    # accumulates immutable acquisition-batch records. Existing batches
    # are preserved verbatim; a conflicting re-submission of the same
    # batch_id raises (batch records are immutable).
    prev_prov = (manifest.get(name) or {}).get("provenance")
    prov = dict(prev_prov or {})
    if prov:
        version = int(prov.get("schema_version", 0) or 0)
        if version > provenance.PROVENANCE_SCHEMA_VERSION:
            raise provenance.ProvenanceError(
                f"manifest provenance schema_version {version} is newer "
                f"than supported {provenance.PROVENANCE_SCHEMA_VERSION}")
    prov["schema_version"] = provenance.PROVENANCE_SCHEMA_VERSION
    batch_map = dict(prov.get("batches") or {})
    for batch_id, batch_dict in (batches or {}).items():
        validated = provenance.validate_batch_dict(batch_dict)
        existing = batch_map.get(batch_id)
        if existing is not None and dict(existing) != validated:
            raise provenance.ProvenanceError(
                f"batch_id {batch_id} already recorded with different "
                f"content; batch records are immutable")
        batch_map[batch_id] = validated
    prov["batches"] = batch_map

    # Conflict ledger: audit records for payload conflicts and
    # exact-duplicate merges. Deduplicated by SEMANTIC key (dataset +
    # event_time + payload hashes + reason) so repeated refreshes that
    # re-observe the same conflict/merge do not grow the ledger, while
    # genuinely different conflicts at the same key are preserved.
    if conflicts:
        def _dedup_key(rec):
            return json.dumps({
                "dataset": rec.get("dataset"),
                "event_time": rec.get("event_time"),
                "reason": rec.get("reason"),
                "existing_payload_sha256": rec.get("existing_payload_sha256"),
                "new_payload_sha256": rec.get("new_payload_sha256"),
                "payload_sha256": rec.get("payload_sha256"),
            }, sort_keys=True, default=str)
        ledger = list(prov.get("conflicts") or [])
        seen = {_dedup_key(c) for c in ledger}
        for rec in conflicts:
            key = _dedup_key(rec)
            if key not in seen:
                ledger.append(rec)
                seen.add(key)
        prov["conflicts"] = ledger

    # Evidence registry: immutable availability-evidence records keyed by
    # evidence_id. Same id + same content is idempotent; same id with
    # different content is rejected.
    if evidence:
        registry = dict(prov.get("evidence") or {})
        for rec in evidence:
            eid = rec["evidence_id"]
            existing = registry.get(eid)
            if existing is not None and dict(existing) != dict(rec):
                raise provenance.ProvenanceError(
                    f"evidence_id {eid} already registered with different "
                    f"content; evidence records are immutable")
            registry[eid] = dict(rec)
        prov["evidence"] = registry

    entry["provenance"] = prov

    manifest[name] = entry

    os.makedirs(os.path.dirname(MANIFEST_PATH), exist_ok=True)
    # Atomic replace: a failed manifest write never corrupts the previous
    # valid manifest, and the .tmp file is never read as the manifest.
    tmp = f"{MANIFEST_PATH}.tmp-{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, MANIFEST_PATH)
