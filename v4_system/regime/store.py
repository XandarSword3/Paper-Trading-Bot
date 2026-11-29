"""Parquet + JSON-manifest persistence for WP-08 regime states.

Follows the same conventions as WP-04 (feature store) and WP-02 (universe
registry): immutable Parquet batch files for tabular state records, a
single authoritative JSON manifest for versioned state-space and
estimator-spec definitions, OS-level locking for concurrent writers,
atomic manifest publication, checksum/row-count integrity, and orphan
detection.

Layout under ``root``::

    MANIFEST.json                 authoritative index
    _state/registry.lock          OS byte-range lock
    states/<batch_id>.parquet     immutable regime-state rows

The manifest is the ONLY visibility point. Committed state files are
never overwritten in place; a new materialization is a new immutable
file. No SQLite/DuckDB.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from contextlib import contextmanager
from typing import Optional

import pandas as pd

from v4_system.regime.estimator import EstimatorSpec
from v4_system.regime.models import (
    PersistenceError, RegimeState, StateSpace)

MANIFEST_NAME = "MANIFEST.json"
LOCK_REL = os.path.join("_state", "registry.lock")
STATES_DIR = "states"
SCHEMA_VERSION = 1


def _utcnow() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def _iso(ts) -> str:
    return pd.Timestamp(ts).isoformat()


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
                        f"could not acquire regime-store lock {self.path}")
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


class StateBatchRecord:
    """Manifest metadata for one committed state Parquet batch."""

    def __init__(self, batch_id: str, path: str, rows: int, sha256: str,
                 scope_type: str, state_space_key: str, estimator_key: str,
                 data_mode: str, materialized_at, lineage: dict,
                 operation: str = "", note: str = ""):
        self.batch_id = batch_id
        self.path = path
        self.rows = rows
        self.sha256 = sha256
        self.scope_type = scope_type
        self.state_space_key = state_space_key
        self.estimator_key = estimator_key
        self.data_mode = data_mode
        self.materialized_at = materialized_at
        self.lineage = lineage
        self.operation = operation
        self.note = note

    def to_dict(self) -> dict:
        return {
            "batch_id": self.batch_id, "path": self.path, "rows": self.rows,
            "sha256": self.sha256, "scope_type": self.scope_type,
            "state_space_key": self.state_space_key,
            "estimator_key": self.estimator_key, "data_mode": self.data_mode,
            "materialized_at": _iso(self.materialized_at),
            "lineage": dict(self.lineage), "operation": self.operation,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "StateBatchRecord":
        return cls(
            batch_id=d["batch_id"], path=d["path"], rows=int(d["rows"]),
            sha256=d["sha256"], scope_type=d.get("scope_type", ""),
            state_space_key=d.get("state_space_key", ""),
            estimator_key=d.get("estimator_key", ""),
            data_mode=d.get("data_mode", ""),
            materialized_at=pd.Timestamp(d["materialized_at"]),
            lineage=dict(d.get("lineage") or {}),
            operation=d.get("operation", ""), note=d.get("note", ""))


class RegimeStore:
    """Persistence for state spaces, estimator specs and state batches."""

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
            "state_spaces": {},
            "estimators": {},
            "state_batches": {},
            "commits": [],
        }

    def _load_manifest(self) -> dict:
        if not os.path.exists(self._manifest_path):
            return self._empty_manifest()
        try:
            with open(self._manifest_path, "r", encoding="utf-8") as f:
                m = json.load(f)
        except Exception as exc:
            raise PersistenceError(
                f"cannot read regime-store manifest {self._manifest_path}: "
                f"{exc}") from exc
        for key in ("state_spaces", "estimators", "state_batches"):
            m.setdefault(key, {})
        m.setdefault("commits", [])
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
        self._acquire_lock()
        try:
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
        commit_id = (f"c-{_utcnow().strftime('%Y%m%dT%H%M%SZ')}-"
                     f"{uuid.uuid4().hex[:8]}")
        self._manifest["commits"].append({
            "commit_id": commit_id, "committed_at": _iso(_utcnow()),
            "operation": operation, "note": note})
        self._write_manifest(self._manifest)
        self._dirty = False
        return commit_id

    def _require_txn(self) -> None:
        if not self._in_txn:
            raise PersistenceError(
                "mutation requires an active transaction() context")

    def reload(self) -> None:
        self._manifest = self._load_manifest()

    def close(self) -> None:
        pass

    def __enter__(self) -> "RegimeStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------------
    # State spaces (immutable, in manifest)
    # ------------------------------------------------------------------
    def register_state_space(self, ss: StateSpace) -> None:
        self._require_txn()
        existing = self._manifest["state_spaces"].get(ss.key)
        if existing is not None:
            if dict(existing) != ss.to_dict():
                raise PersistenceError(
                    f"state space {ss.key} already registered with "
                    f"different content; versions are immutable")
            return
        self._manifest["state_spaces"][ss.key] = ss.to_dict()
        self._dirty = True

    def get_state_space(self, state_space_id: str,
                        version: Optional[int] = None
                        ) -> Optional[StateSpace]:
        if version is None:
            versions = [int(k.rsplit("@v", 1)[1])
                        for k in self._manifest["state_spaces"]
                        if k.startswith(f"{state_space_id}@v")]
            if not versions:
                return None
            version = max(versions)
        d = self._manifest["state_spaces"].get(f"{state_space_id}@v{version}")
        return StateSpace.from_dict(d) if d else None

    def list_state_spaces(self) -> list:
        return [StateSpace.from_dict(d)
                for d in self._manifest["state_spaces"].values()]

    # ------------------------------------------------------------------
    # Estimator specs (immutable, in manifest)
    # ------------------------------------------------------------------
    def register_estimator(self, spec: EstimatorSpec) -> None:
        self._require_txn()
        key = f"{spec.estimator_id}@{spec.estimator_version}"
        existing = self._manifest["estimators"].get(key)
        if existing is not None:
            if dict(existing) != spec.to_dict():
                raise PersistenceError(
                    f"estimator {key} already registered with different "
                    f"content")
            return
        self._manifest["estimators"][key] = spec.to_dict()
        self._dirty = True

    def get_estimator(self, estimator_id: str,
                      estimator_version: Optional[str] = None
                      ) -> Optional[EstimatorSpec]:
        if estimator_version is None:
            # latest by string sort is not meaningful; require explicit
            # version for determinism. Return first match if only one.
            matches = [k for k in self._manifest["estimators"]
                       if k.startswith(f"{estimator_id}@")]
            if not matches:
                return None
            estimator_version = matches[0].rsplit("@", 1)[1]
        d = self._manifest["estimators"].get(
            f"{estimator_id}@{estimator_version}")
        return EstimatorSpec.from_dict(d) if d else None

    def list_estimators(self) -> list:
        return [EstimatorSpec.from_dict(d)
                for d in self._manifest["estimators"].values()]

    # ------------------------------------------------------------------
    # State batches (Parquet, append-only)
    # ------------------------------------------------------------------
    def _state_path(self, batch_id: str) -> str:
        return os.path.join(self.root, STATES_DIR, f"{batch_id}.parquet")

    def commit_states(self, states: list, batch_id: Optional[str] = None,
                      lineage: Optional[dict] = None,
                      operation: str = "", note: str = "") -> str:
        """Write an immutable Parquet batch of RegimeState rows.

        Must be called inside ``transaction()``. Returns ``batch_id``.
        """
        self._require_txn()
        if not states:
            raise PersistenceError("commit_states requires >=1 state")
        for s in states:
            if not s.state_id:
                raise PersistenceError(
                    "cannot persist a state with empty state_id")
        if batch_id is None:
            batch_id = (f"rs-{_utcnow().strftime('%Y%m%dT%H%M%SZ')}-"
                        f"{uuid.uuid4().hex[:8]}")
        if batch_id in self._manifest["state_batches"]:
            raise PersistenceError(f"batch_id {batch_id} already committed")
        os.makedirs(os.path.join(self.root, STATES_DIR), exist_ok=True)
        final = self._state_path(batch_id)
        tmp = f"{final}.tmp-{os.getpid()}-{uuid.uuid4().hex[:6]}"
        # Serialize states to a flat DataFrame (native_output as JSON).
        rows = [s.to_dict() for s in states]
        for r in rows:
            r["native_output"] = json.dumps(r["native_output"], default=str)
            r["scope"] = json.dumps(r["scope"], default=str)
            r["provenance"] = json.dumps(r["provenance"], default=str)
        df = pd.DataFrame(rows)
        try:
            df.to_parquet(tmp, index=False)
            check = pd.read_parquet(tmp)
            if len(check) != len(df) or list(check.columns) != list(df.columns):
                raise PersistenceError(
                    f"parquet validation failed for {batch_id}")
        except Exception:
            try:
                os.remove(tmp)
            except OSError:
                pass
            raise
        os.replace(tmp, final)
        sha = _sha256_file(final)
        # Derive batch-level metadata from the states.
        scope_type = states[0].scope.scope_type if states else ""
        ss_key = states[0].state_space_key if states else ""
        est_key = (f"{states[0].estimator_id}@{states[0].estimator_version}"
                   if states else "")
        data_mode = states[0].data_mode if states else ""
        rec = StateBatchRecord(
            batch_id=batch_id, path=os.path.join(STATES_DIR,
                                                 f"{batch_id}.parquet"),
            rows=len(df), sha256=sha, scope_type=scope_type,
            state_space_key=ss_key, estimator_key=est_key,
            data_mode=data_mode, materialized_at=_utcnow(),
            lineage=dict(lineage or {}), operation=operation, note=note)
        self._manifest["state_batches"][batch_id] = rec.to_dict()
        self._dirty = True
        return batch_id

    def get_state_batch(self, batch_id: str) -> Optional[StateBatchRecord]:
        d = self._manifest["state_batches"].get(batch_id)
        return StateBatchRecord.from_dict(d) if d else None

    def list_state_batches(self, state_space_key: Optional[str] = None
                           ) -> list:
        recs = [StateBatchRecord.from_dict(d)
                for d in self._manifest["state_batches"].values()]
        if state_space_key is not None:
            recs = [r for r in recs if r.state_space_key == state_space_key]
        return sorted(recs, key=lambda r: r.materialized_at)

    def load_states(self, batch_id: str) -> list:
        """Load and deserialize RegimeState records from a batch."""
        rec = self.get_state_batch(batch_id)
        if rec is None:
            raise PersistenceError(f"unknown batch_id {batch_id!r}")
        path = os.path.join(self.root, rec.path)
        if not os.path.exists(path):
            raise PersistenceError(f"state file missing: {rec.path}")
        if _sha256_file(path) != rec.sha256:
            raise PersistenceError(f"checksum mismatch for batch {batch_id}")
        df = pd.read_parquet(path)
        if len(df) != rec.rows:
            raise PersistenceError(
                f"row count mismatch for batch {batch_id}: "
                f"{len(df)} != {rec.rows}")
        states = []
        for _, row in df.iterrows():
            d = row.to_dict()
            d["native_output"] = json.loads(d["native_output"])
            d["scope"] = json.loads(d["scope"])
            d["provenance"] = json.loads(d["provenance"])
            states.append(RegimeState.from_dict(d))
        return states

    # ------------------------------------------------------------------
    # Integrity / orphans
    # ------------------------------------------------------------------
    def verify_integrity(self) -> dict:
        problems = []
        ok = True
        for batch_id, d in self._manifest["state_batches"].items():
            rec = StateBatchRecord.from_dict(d)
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
                "state_batches": len(self._manifest["state_batches"])}

    def _referenced_paths(self) -> set:
        return {d["path"].replace("/", os.sep)
                for d in self._manifest["state_batches"].values()}

    def orphaned_files(self) -> list:
        sdir = os.path.join(self.root, STATES_DIR)
        if not os.path.isdir(sdir):
            return []
        refs = self._referenced_paths()
        out = []
        for f in os.listdir(sdir):
            if not f.endswith(".parquet"):
                continue
            rel = os.path.join(STATES_DIR, f)
            if rel not in refs:
                out.append(rel)
        return sorted(out)

    def cleanup_orphans(self) -> list:
        removed = []
        for rel in self.orphaned_files():
            path = os.path.join(self.root, rel)
            try:
                os.remove(path)
                removed.append(rel)
            except OSError:
                pass
        return removed
