"""Parquet + JSON-manifest persistence for the shared feature store (WP-04).

Follows the same conventions as the WP-02 universe store and the data
engine: immutable Parquet batch files, a single authoritative JSON
manifest, OS-level locking for concurrent writers, atomic manifest
publication, checksum/row-count integrity, and orphan detection.

Layout under ``root``::

    MANIFEST.json          authoritative index (definitions, sets, batches)
    _state/registry.lock   OS byte-range lock
    batches/<batch_id>.parquet   immutable materialized feature rows

The manifest is the ONLY visibility point: readers never discover data
from Parquet files that are not referenced by the committed manifest.
Committed batch files are never overwritten in place; a new
materialization is a new immutable file.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from v4_system.feature_store.models import (
    FeatureDefinition, FeatureSet, MaterializationError,
    MaterializationRecord)

MANIFEST_NAME = "MANIFEST.json"
LOCK_REL = os.path.join("_state", "registry.lock")
BATCHES_DIR = "batches"
SCHEMA_VERSION = 1


def _utcnow() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def _iso(ts) -> str:
    return pd.Timestamp(ts).isoformat()


def _parse(value):
    if value is None:
        return None
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _Lock:
    """OS byte-range lock (msvcrt on Windows, fcntl on POSIX)."""

    def __init__(self, path: str):
        self.path = path
        self._fh = None

    def acquire(self, timeout: float = 30.0) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self._fh = open(self.path, "a+b")
        deadline = time.time() + timeout
        while True:
            try:
                self._lock()
                return
            except OSError:
                if time.time() > deadline:
                    self._fh.close()
                    self._fh = None
                    raise TimeoutError(
                        f"could not acquire feature-store lock {self.path}")
                time.sleep(0.05)

    def _lock(self) -> None:
        self._fh.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(self._fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    def release(self) -> None:
        if self._fh is None:
            return
        try:
            self._fh.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self._fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
        finally:
            self._fh.close()
            self._fh = None


class FeatureStore:
    """Feature-definition registry + materialization store."""

    def __init__(self, root: str):
        self.root = root
        self._manifest_path = os.path.join(root, MANIFEST_NAME)
        self._lock_path = os.path.join(root, LOCK_REL)
        self._manifest: dict = self._load_manifest()
        self._in_txn = False
        self._dirty = False

    # ------------------------------------------------------------------
    # Manifest IO
    # ------------------------------------------------------------------
    def _empty_manifest(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "definitions": {},
            "feature_sets": {},
            "materializations": {},
            "commits": [],
        }

    def _load_manifest(self) -> dict:
        if not os.path.exists(self._manifest_path):
            return self._empty_manifest()
        try:
            with open(self._manifest_path, "r", encoding="utf-8") as f:
                m = json.load(f)
        except Exception as exc:
            raise MaterializationError(
                f"cannot read feature-store manifest {self._manifest_path}: "
                f"{exc}") from exc
        for key in ("definitions", "feature_sets", "materializations",
                    "commits"):
            m.setdefault(key, {}) if key != "commits" else m.setdefault(
                key, [])
        return m

    def _write_manifest(self, manifest: dict) -> None:
        os.makedirs(self.root, exist_ok=True)
        tmp = f"{self._manifest_path}.tmp-{os.getpid()}-{uuid.uuid4().hex[:6]}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, default=str)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self._manifest_path)

    # ------------------------------------------------------------------
    # Locking / transactions
    # ------------------------------------------------------------------
    def _acquire_lock(self, timeout: float = 30.0) -> None:
        self._lock = _Lock(self._lock_path)
        self._lock.acquire(timeout)

    def _release_lock(self) -> None:
        if getattr(self, "_lock", None) is not None:
            self._lock.release()
            self._lock = None

    @contextmanager
    def transaction(self, operation: str = "", note: str = ""):
        """Serialized read-modify-write with atomic manifest commit."""
        self._acquire_lock()
        try:
            # Reload committed state under the lock so concurrent writers
            # serialize correctly.
            self._manifest = self._load_manifest()
            self._in_txn = True
            self._dirty = False
            try:
                yield self
            except Exception:
                self._in_txn = False
                self._dirty = False
                raise
            if self._dirty:
                self.commit(operation=operation, note=note)
            self._in_txn = False
            self._dirty = False
        finally:
            self._release_lock()

    def commit(self, operation: str = "", note: str = "") -> Optional[str]:
        """Publish the current manifest state atomically."""
        commit_id = (f"c-{_utcnow().strftime('%Y%m%dT%H%M%SZ')}-"
                     f"{uuid.uuid4().hex[:8]}")
        self._manifest["commits"].append({
            "commit_id": commit_id,
            "committed_at": _iso(_utcnow()),
            "operation": operation,
            "note": note,
        })
        self._write_manifest(self._manifest)
        self._dirty = False
        return commit_id

    def _require_txn(self) -> None:
        if not self._in_txn:
            raise MaterializationError(
                "mutation requires an active transaction() context")

    def reload(self) -> None:
        self._manifest = self._load_manifest()

    def close(self) -> None:
        pass

    def __enter__(self) -> "FeatureStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Definitions
    # ------------------------------------------------------------------
    def register_definition(self, fd: FeatureDefinition) -> None:
        self._require_txn()
        existing = self._manifest["definitions"].get(fd.key)
        if existing is not None:
            if dict(existing) != fd.to_dict():
                raise MaterializationError(
                    f"definition {fd.key} already registered with different "
                    f"content; definitions are immutable")
            return  # idempotent
        self._manifest["definitions"][fd.key] = fd.to_dict()
        self._dirty = True

    def get_definition(self, feature_id: str,
                       version: Optional[int] = None
                       ) -> Optional[FeatureDefinition]:
        if version is None:
            # latest version for feature_id
            versions = [int(k.rsplit("@v", 1)[1])
                        for k in self._manifest["definitions"]
                        if k.startswith(f"{feature_id}@v")]
            if not versions:
                return None
            version = max(versions)
        key = f"{feature_id}@v{version}"
        d = self._manifest["definitions"].get(key)
        return FeatureDefinition.from_dict(d) if d else None

    def list_definitions(self) -> list[FeatureDefinition]:
        return [FeatureDefinition.from_dict(d)
                for d in self._manifest["definitions"].values()]

    # ------------------------------------------------------------------
    # Feature sets
    # ------------------------------------------------------------------
    def register_feature_set(self, fs: FeatureSet) -> None:
        self._require_txn()
        # Validate all members resolve to registered definitions.
        for m in fs.members:
            if self.get_definition(m.feature_id, m.version) is None:
                raise MaterializationError(
                    f"feature set {fs.key} references unregistered "
                    f"{m.key}")
        existing = self._manifest["feature_sets"].get(fs.key)
        if existing is not None:
            if dict(existing) != fs.to_dict():
                raise MaterializationError(
                    f"feature set {fs.key} already registered with "
                    f"different content; sets are immutable")
            return
        self._manifest["feature_sets"][fs.key] = fs.to_dict()
        self._dirty = True

    def get_feature_set(self, set_id: str,
                        version: Optional[int] = None) -> Optional[FeatureSet]:
        if version is None:
            versions = [int(k.rsplit("@v", 1)[1])
                        for k in self._manifest["feature_sets"]
                        if k.startswith(f"{set_id}@v")]
            if not versions:
                return None
            version = max(versions)
        key = f"{set_id}@v{version}"
        d = self._manifest["feature_sets"].get(key)
        return FeatureSet.from_dict(d) if d else None

    def list_feature_sets(self) -> list[FeatureSet]:
        return [FeatureSet.from_dict(d)
                for d in self._manifest["feature_sets"].values()]

    # ------------------------------------------------------------------
    # Materializations
    # ------------------------------------------------------------------
    def _batch_path(self, batch_id: str) -> str:
        return os.path.join(self.root, BATCHES_DIR, f"{batch_id}.parquet")

    def commit_materialization(self, df: pd.DataFrame,
                               record: MaterializationRecord) -> str:
        """Write an immutable Parquet batch and register it in the manifest.

        Must be called inside ``transaction()``. The Parquet file is
        written to a temp path, validated, atomically moved, and only then
        referenced by the manifest (published on transaction commit).
        """
        self._require_txn()
        if record.batch_id in self._manifest["materializations"]:
            raise MaterializationError(
                f"batch_id {record.batch_id} already committed")
        os.makedirs(os.path.join(self.root, BATCHES_DIR), exist_ok=True)
        final = self._batch_path(record.batch_id)
        tmp = f"{final}.tmp-{os.getpid()}-{uuid.uuid4().hex[:6]}"
        try:
            df.to_parquet(tmp, index=False)
            check = pd.read_parquet(tmp)
            if len(check) != len(df) or list(check.columns) != list(df.columns):
                raise MaterializationError(
                    f"parquet validation failed for {record.batch_id}")
        except Exception:
            try:
                os.remove(tmp)
            except OSError:
                pass
            raise
        os.replace(tmp, final)
        sha = _sha256_file(final)
        rec = MaterializationRecord(
            batch_id=record.batch_id, set_id=record.set_id,
            set_version=record.set_version, schema_hash=record.schema_hash,
            data_mode=record.data_mode, timeframe=record.timeframe,
            instruments=record.instruments,
            materialized_at=record.materialized_at, path=record.path,
            rows=len(df), sha256=sha, lineage=record.lineage,
            operation=record.operation, note=record.note)
        self._manifest["materializations"][record.batch_id] = rec.to_dict()
        self._dirty = True
        return record.batch_id

    def get_materialization(self, batch_id: str
                            ) -> Optional[MaterializationRecord]:
        d = self._manifest["materializations"].get(batch_id)
        return MaterializationRecord.from_dict(d) if d else None

    def list_materializations(self, set_id: Optional[str] = None
                              ) -> list[MaterializationRecord]:
        recs = [MaterializationRecord.from_dict(d)
                for d in self._manifest["materializations"].values()]
        if set_id is not None:
            recs = [r for r in recs if r.set_id == set_id]
        return sorted(recs, key=lambda r: r.materialized_at)

    def load_materialization(self, batch_id: str) -> pd.DataFrame:
        rec = self.get_materialization(batch_id)
        if rec is None:
            raise MaterializationError(f"unknown batch_id {batch_id!r}")
        path = os.path.join(self.root, rec.path)
        if not os.path.exists(path):
            raise MaterializationError(
                f"materialization file missing: {rec.path}")
        # Integrity first: checksum before parsing, so a corrupt file is
        # rejected as MaterializationError rather than a parquet error.
        if _sha256_file(path) != rec.sha256:
            raise MaterializationError(
                f"checksum mismatch for batch {batch_id}")
        df = pd.read_parquet(path)
        if len(df) != rec.rows:
            raise MaterializationError(
                f"row count mismatch for batch {batch_id}: "
                f"{len(df)} != {rec.rows}")
        return df

    # ------------------------------------------------------------------
    # Integrity / orphans
    # ------------------------------------------------------------------
    def verify_integrity(self) -> dict:
        """Verify every committed materialization's file + checksum."""
        problems = []
        ok = True
        for batch_id, d in self._manifest["materializations"].items():
            rec = MaterializationRecord.from_dict(d)
            path = os.path.join(self.root, rec.path)
            if not os.path.exists(path):
                problems.append(f"missing file for {batch_id}: {rec.path}")
                ok = False
                continue
            if _sha256_file(path) != rec.sha256:
                problems.append(f"checksum mismatch for {batch_id}")
                ok = False
            df = pd.read_parquet(path)
            if len(df) != rec.rows:
                problems.append(
                    f"row count mismatch for {batch_id}: "
                    f"{len(df)} != {rec.rows}")
                ok = False
        return {"ok": ok, "problems": problems,
                "materializations": len(self._manifest["materializations"])}

    def _referenced_paths(self) -> set:
        refs = set()
        for d in self._manifest["materializations"].values():
            refs.add(d["path"].replace("/", os.sep))
        return refs

    def orphaned_files(self) -> list[str]:
        """Batch files on disk not referenced by the committed manifest."""
        bdir = os.path.join(self.root, BATCHES_DIR)
        if not os.path.isdir(bdir):
            return []
        refs = self._referenced_paths()
        out = []
        for f in os.listdir(bdir):
            if not f.endswith(".parquet"):
                continue
            rel = os.path.join(BATCHES_DIR, f)
            if rel not in refs:
                out.append(rel)
        return sorted(out)

    def cleanup_orphans(self) -> list[str]:
        removed = []
        for rel in self.orphaned_files():
            path = os.path.join(self.root, rel)
            try:
                os.remove(path)
                removed.append(rel)
            except OSError:
                pass
        return removed
