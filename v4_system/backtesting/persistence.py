"""Parquet + JSON-manifest persistence for portfolio backtest runs (WP-07).

Follows the same conventions as WP-02 / WP-04: immutable Parquet artifact
files per run, a single authoritative JSON manifest, OS-level locking,
atomic manifest publication, SHA-256/row-count integrity and orphan
detection. No SQLite, DuckDB or other database.

Layout under ``root``::

    MANIFEST.json                 authoritative run index
    _state/registry.lock          OS byte-range lock
    runs/<run_id>/equity.parquet  equity curve
    runs/<run_id>/fills.parquet   fills
    runs/<run_id>/orders.parquet  orders
    runs/<run_id>/intents.parquet intents
    runs/<run_id>/rejections.parquet  rejected intents
    runs/<run_id>/funding.parquet funding events
    runs/<run_id>/positions.parquet   final positions
    runs/<run_id>/breaches.parquet    constraint breaches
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

MANIFEST_NAME = "MANIFEST.json"
LOCK_REL = os.path.join("_state", "registry.lock")
RUNS_DIR = "runs"
SCHEMA_VERSION = 1

ARTIFACTS = ("equity", "fills", "orders", "intents", "rejections",
             "funding", "positions", "breaches")


class RunStoreError(ValueError):
    pass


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
                    raise TimeoutError(f"lock timeout {self.path}")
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


class RunStore:
    """Persist portfolio backtest run artifacts + manifest."""

    def __init__(self, root: str):
        self.root = root
        self._manifest_path = os.path.join(root, MANIFEST_NAME)
        self._lock_path = os.path.join(root, LOCK_REL)
        self._manifest = self._load_manifest()
        self._in_txn = False
        self._dirty = False

    def _empty_manifest(self) -> dict:
        return {"schema_version": SCHEMA_VERSION, "runs": {}, "commits": []}

    def _load_manifest(self) -> dict:
        if not os.path.exists(self._manifest_path):
            return self._empty_manifest()
        try:
            with open(self._manifest_path, "r", encoding="utf-8") as f:
                m = json.load(f)
        except Exception as exc:
            raise RunStoreError(f"cannot read manifest: {exc}") from exc
        m.setdefault("runs", {})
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

    def commit(self, operation: str = "", note: str = "") -> str:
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
            raise RunStoreError("mutation requires transaction()")

    def reload(self) -> None:
        self._manifest = self._load_manifest()

    def close(self) -> None:
        pass

    def __enter__(self) -> "RunStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Run persistence
    # ------------------------------------------------------------------
    def _run_dir(self, run_id: str) -> str:
        return os.path.join(self.root, RUNS_DIR, run_id)

    def save_run(self, result, config_dict: dict,
                 data_mode: str = "event_time_only") -> str:
        """Persist a BacktestResult's artifacts + manifest entry.

        Must be called inside ``transaction()``. Returns run_id.
        """
        self._require_txn()
        run_id = result.run_id
        if run_id in self._manifest["runs"]:
            raise RunStoreError(f"run_id {run_id} already committed")
        run_dir = self._run_dir(run_id)
        os.makedirs(run_dir, exist_ok=True)
        artifacts = {
            "equity": result.equity_curve,
            "fills": result.fills,
            "orders": result.orders,
            "intents": result.intents,
            "rejections": result.rejections,
            "funding": result.funding_events,
            "positions": result.positions_final,
            "breaches": result.constraint_breaches,
        }
        artifact_meta = {}
        for name, df in artifacts.items():
            path = os.path.join(run_dir, f"{name}.parquet")
            tmp = f"{path}.tmp-{os.getpid()}-{uuid.uuid4().hex[:6]}"
            df.to_parquet(tmp, index=False)
            check = pd.read_parquet(tmp)
            if len(check) != len(df):
                os.remove(tmp)
                raise RunStoreError(f"parquet validation failed {name}")
            os.replace(tmp, path)
            rel = os.path.join(RUNS_DIR, run_id, f"{name}.parquet")
            artifact_meta[name] = {
                "path": rel, "rows": len(df), "sha256": _sha256_file(path)}
        config_hash = result.config.compute_hash()
        self._manifest["runs"][run_id] = {
            "run_id": run_id,
            "config": config_dict,
            "config_hash": config_hash,
            "data_mode": data_mode,
            "created_at": _iso(_utcnow()),
            "status": "completed",
            "metrics": result.metrics,
            "integrity": result.integrity,
            "limitations": result.limitations,
            "artifacts": artifact_meta,
        }
        self._dirty = True
        return run_id

    def get_run(self, run_id: str) -> Optional[dict]:
        return self._manifest["runs"].get(run_id)

    def list_runs(self) -> list[dict]:
        return [self._manifest["runs"][k] for k in
                sorted(self._manifest["runs"])]

    def load_artifact(self, run_id: str, name: str) -> pd.DataFrame:
        rec = self._manifest["runs"].get(run_id)
        if rec is None:
            raise RunStoreError(f"unknown run_id {run_id!r}")
        meta = rec["artifacts"].get(name)
        if meta is None:
            raise RunStoreError(f"run {run_id} has no artifact {name!r}")
        path = os.path.join(self.root, meta["path"])
        if not os.path.exists(path):
            raise RunStoreError(f"artifact missing: {meta['path']}")
        if _sha256_file(path) != meta["sha256"]:
            raise RunStoreError(f"checksum mismatch {run_id}/{name}")
        df = pd.read_parquet(path)
        if len(df) != meta["rows"]:
            raise RunStoreError(f"row count mismatch {run_id}/{name}")
        return df

    def verify_integrity(self) -> dict:
        problems = []
        ok = True
        for run_id, rec in self._manifest["runs"].items():
            for name, meta in rec["artifacts"].items():
                path = os.path.join(self.root, meta["path"])
                if not os.path.exists(path):
                    problems.append(f"missing {run_id}/{name}")
                    ok = False
                    continue
                if _sha256_file(path) != meta["sha256"]:
                    problems.append(f"checksum {run_id}/{name}")
                    ok = False
                if len(pd.read_parquet(path)) != meta["rows"]:
                    problems.append(f"rows {run_id}/{name}")
                    ok = False
        return {"ok": ok, "problems": problems,
                "runs": len(self._manifest["runs"])}

    def orphaned_files(self) -> list[str]:
        refs = set()
        for rec in self._manifest["runs"].values():
            for meta in rec["artifacts"].values():
                refs.add(meta["path"].replace("/", os.sep))
        out = []
        runs_dir = os.path.join(self.root, RUNS_DIR)
        if not os.path.isdir(runs_dir):
            return []
        for run_id in os.listdir(runs_dir):
            rdir = os.path.join(runs_dir, run_id)
            if not os.path.isdir(rdir):
                continue
            for f in os.listdir(rdir):
                if f.endswith(".parquet"):
                    rel = os.path.join(RUNS_DIR, run_id, f)
                    if rel not in refs:
                        out.append(rel)
        return sorted(out)

    def cleanup_orphans(self) -> list[str]:
        removed = []
        for rel in self.orphaned_files():
            try:
                os.remove(os.path.join(self.root, rel))
                removed.append(rel)
            except OSError:
                pass
        return removed
