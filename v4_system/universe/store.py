"""Parquet + JSON-manifest persistence for the universe registry (WP-02).

The registry is relational state (instruments + append-only
observations/evaluations/transitions + versioned policies), not market
data. Per the project constraint, persistence uses Parquet files and a
JSON manifest — NOT SQLite/DuckDB. This is NOT a second provenance
system: provenance columns reuse WP-A semantics (batch_id, ingested_at,
available_at/available_basis/available_ref) and timestamps follow the
same UTC/tz-aware rules as ``data_engine.pit``.

Layout (``root`` is a directory, e.g. ``v4_system/data/universe_registry``)::

    MANIFEST.json                  committed registry state (commit point)
    _state/registry.lock           OS-level write lock
    instruments/<commit>.parquet   immutable instrument-master snapshots
    observations/<commit>.parquet  append-only observation batches
    evaluations/<commit>.parquet   append-only evaluation batches
    transitions/<commit>.parquet   append-only transition batches
    discovery_runs/<commit>.parquet append-only discovery-run batches
    policies/<commit>.parquet      append-only policy-version batches

Every Parquet file is immutable and uniquely named per commit. No
transaction ever modifies or replaces a file referenced by the last
committed manifest, so a crash before manifest publication leaves the
previous committed state fully readable.

Commit protocol (no database transactions — Parquet has none)::

    1. acquire the registry lock (msvcrt/fcntl, OS-released on crash)
    2. snapshot in-memory state (begin)
    3. apply mutations to in-memory DataFrames
    4. write changed datasets to ``*.tmp-<pid>-<seq>`` files
    5. validate each temp file by reading it back (rows + columns)
    6. move temp files to final locations (os.replace, atomic)
    7. write MANIFEST.json.tmp-<pid>-<seq>, fsync, os.replace  <- COMMIT

A Parquet file on disk that is NOT referenced by the committed manifest
(current dataset entries or the manifest's commits history) is an
orphan: it is never loaded as committed data. Orphans arise only from a
crash between steps 6 and 7 and are detectable via ``orphaned_files()``
and removable via ``cleanup_orphans()`` — they are never silently
treated as valid. Superseded historical snapshots remain referenced by
the commits history and are preserved, never deleted as orphans.

Readers use only committed manifest entries: ``UniverseStore`` loads
the manifest and reads exactly the referenced files. A malformed
manifest, missing file, checksum mismatch, schema mismatch or unreadable
Parquet raises ``RegistryIntegrityError`` — the store never silently
reconstructs a registry from incomplete evidence.

All timestamps are stored as ISO-8601 UTC strings; lexicographic order
equals chronological order for this format (same rule as the previous
SQLite store).
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import uuid
from contextlib import contextmanager
from typing import Optional

import numpy as np
import pandas as pd

try:
    import msvcrt  # Windows byte-range lock (auto-released on process death)
except ImportError:  # pragma: no cover - non-Windows fallback
    msvcrt = None
try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None

SCHEMA_VERSION = 1
MANIFEST_NAME = "MANIFEST.json"
LOCK_REL = os.path.join("_state", "registry.lock")

# Logical datasets. "snapshot" datasets are rewritten whole each commit
# (current-state master records); "append" datasets gain one new Parquet
# batch file per commit and are never rewritten.
SNAPSHOT_DATASETS = ("instruments",)
APPEND_DATASETS = ("observations", "evaluations", "transitions",
                   "discovery_runs", "policies")
DATASETS = SNAPSHOT_DATASETS + APPEND_DATASETS

# Column order per dataset (public row-dict keys — unchanged from the
# SQLite schema so registry.py and consumers see identical fields).
COLUMNS: dict[str, list[str]] = {
    "instruments": [
        "instrument_id", "exchange", "market_type", "native_symbol",
        "base_asset", "quote_asset", "settlement_asset", "contract_type",
        "first_observed_at", "last_observed_at", "created_at", "updated_at",
    ],
    "observations": [
        "observation_id", "instrument_id", "observed_at",
        "source_effective_at", "exchange_status_raw", "exchange_status",
        "metadata_json", "metadata_hash", "batch_id", "ingested_at",
        "available_at", "available_basis", "available_ref",
    ],
    "discovery_runs": [
        "run_id", "adapter", "started_at", "finished_at", "status",
        "markets_json", "batch_id", "notes",
    ],
    "policies": [
        "policy_id", "version", "scope", "spec_json", "created_at",
        "created_by", "notes",
    ],
    "evaluations": [
        "evaluation_id", "instrument_id", "scope", "policy_id",
        "policy_version", "decision", "reason", "evaluated_at",
        "inputs_hash", "inputs_json", "observation_id", "batch_id",
        "ingested_at", "available_at", "available_basis", "available_ref",
    ],
    "transitions": [
        "transition_id", "instrument_id", "kind", "scope", "from_state",
        "to_state", "reason", "effective_at", "policy_id",
        "policy_version", "evaluation_id", "observation_id",
    ],
}

# Nullable integer columns (stored as pandas Int64 in Parquet).
INT_COLS: dict[str, set[str]] = {
    "observations": {"observation_id"},
    "policies": {"version"},
    "evaluations": {"policy_version", "observation_id"},
    "transitions": {"policy_version", "observation_id"},
}


class RegistryIntegrityError(RuntimeError):
    """Raised when the committed manifest or referenced Parquet files
    fail validation. The store refuses to serve possibly-incomplete
    state rather than silently reconstructing it."""


def _iso(ts) -> Optional[str]:
    if ts is None:
        return None
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    return t.tz_convert("UTC").isoformat()


def _parse(value) -> Optional[pd.Timestamp]:
    if value is None:
        return None
    t = pd.Timestamp(value)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    return t.tz_convert("UTC")


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _clean(v):
    """Normalize a pandas scalar for a public row dict."""
    if v is None:
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def _records(df: pd.DataFrame) -> list[dict]:
    return [{k: _clean(v) for k, v in row.items()}
            for row in df.to_dict("records")]


def _record(series: pd.Series) -> dict:
    return {k: _clean(v) for k, v in series.items()}


_tmp_seq = itertools.count()


class UniverseStore:
    """Parquet + manifest store. One directory = one registry.

    The store keeps the committed state in memory (pandas DataFrames)
    for fast queries. Mutations happen inside ``transaction()`` and are
    published atomically by ``commit()`` via the manifest.
    """

    def __init__(self, root: str):
        self.root = os.path.abspath(root)
        os.makedirs(self.root, exist_ok=True)
        os.makedirs(os.path.join(self.root, "_state"), exist_ok=True)
        for ds in DATASETS:
            os.makedirs(os.path.join(self.root, ds), exist_ok=True)
        self._manifest_path = os.path.join(self.root, MANIFEST_NAME)
        self._lock_path = os.path.join(self.root, LOCK_REL)

        self._dfs: dict[str, pd.DataFrame] = {}
        self._manifest: dict = {}
        self._snapshot: Optional[dict[str, pd.DataFrame]] = None
        self._base_len: dict[str, int] = {}
        self._lock_fh = None
        self._load_committed()

    # ------------------------------------------------------------------
    # Lifecycle / locking
    # ------------------------------------------------------------------
    def close(self) -> None:
        self._release_lock()

    def __enter__(self) -> "UniverseStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _acquire_lock(self, timeout: float = 30.0) -> None:
        """Acquire the registry write lock (blocking with timeout).

        Uses the same OS primitives as ``data_engine.live_recorder``:
        ``msvcrt.locking`` on Windows, ``fcntl.flock`` on POSIX. The lock
        is held by the open file handle and released by the OS if the
        process dies — no stale-lock cleanup is ever needed.
        """
        if self._lock_fh is not None:
            return  # already held (re-entrant within this instance)
        import time
        deadline = time.monotonic() + timeout
        while True:
            fh = open(self._lock_path, "a+b")
            try:
                if msvcrt is not None:
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                elif fcntl is not None:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                else:  # pragma: no cover - no locking primitive available
                    self._lock_fh = fh
                    return
                self._lock_fh = fh
                return
            except (OSError, IOError):
                fh.close()
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"could not acquire registry lock {self._lock_path} "
                        f"within {timeout}s")
                time.sleep(0.05)

    def _release_lock(self) -> None:
        fh = self._lock_fh
        self._lock_fh = None
        if fh is None:
            return
        try:
            if msvcrt is not None:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        except (OSError, IOError):
            pass
        try:
            fh.close()
        except OSError:
            pass

    @contextmanager
    def transaction(self, operation: str = "", note: str = ""):
        """Atomic read-modify-write unit.

        Acquires the registry lock, snapshots state, yields for the
        caller's mutations, then commits (manifest replace = commit
        point) or rolls back on exception. Readers in other processes
        see either the previous committed manifest or the complete new
        one — never a partial combination.
        """
        self._acquire_lock()
        # Refresh from disk under the lock: another process may have
        # committed since this store was opened. Without this, a second
        # writer would build its manifest from a stale base and silently
        # drop the first writer's committed batches.
        self._load_committed()
        self.begin()
        try:
            yield self
            self.commit(operation=operation, note=note)
        except Exception:
            self.rollback()
            raise
        finally:
            self._release_lock()

    # ------------------------------------------------------------------
    # Transaction state
    # ------------------------------------------------------------------
    def begin(self) -> None:
        """Snapshot current working state for a later commit/rollback."""
        self._snapshot = {k: df.copy(deep=True)
                          for k, df in self._dfs.items()}
        self._base_len = {k: len(df) for k, df in self._dfs.items()}

    def rollback(self) -> None:
        """Discard pending mutations, restoring the last committed state."""
        if self._snapshot is not None:
            self._dfs = self._snapshot
            self._snapshot = None
            self._base_len = {}

    def commit(self, operation: str = "", note: str = "") -> Optional[str]:
        """Publish pending mutations atomically. Returns commit_id or None.

        Must be called inside ``transaction()`` (or after ``begin()``).
        No-op when nothing changed.
        """
        dirty = self._dirty_datasets()
        if not dirty:
            self._snapshot = None
            self._base_len = {}
            return None
        if self._snapshot is None:
            raise RuntimeError("commit() requires begin()/transaction()")

        commit_id = self._new_commit_id()
        committed_at = _iso(pd.Timestamp.now(tz="UTC"))
        new_entries: dict[str, dict] = {}

        # 1-3. Write changed datasets to temp files, validate, move.
        # Every dataset file is IMMUTABLE and uniquely named per commit:
        # no transaction ever modifies or replaces a file referenced by
        # the last committed manifest. A crash before manifest publish
        # therefore leaves the previous committed state fully readable;
        # the unreferenced new file is simply an orphan.
        for ds in dirty:
            if ds in SNAPSHOT_DATASETS:
                df = self._dfs[ds]
                rel = f"{ds}/{commit_id}.parquet"
                final = os.path.join(self.root, rel)
                tmp = self._tmp_path(final)
                try:
                    df.to_parquet(tmp, index=False)
                    self._validate_parquet(tmp, df, ds)
                except Exception:
                    self._remove_quiet(tmp)
                    raise
                os.replace(tmp, final)
                new_entries[ds] = {
                    "type": "snapshot", "path": rel,
                    "sha256": _sha256_file(final), "rows": int(len(df)),
                    "updated_at": committed_at,
                }
            else:
                base = self._base_len.get(ds, 0)
                new_df = self._dfs[ds].iloc[base:]
                if len(new_df) == 0:
                    continue
                final = os.path.join(self.root, ds, f"{commit_id}.parquet")
                tmp = self._tmp_path(final)
                try:
                    new_df.to_parquet(tmp, index=False)
                    self._validate_parquet(tmp, new_df, ds)
                except Exception:
                    self._remove_quiet(tmp)
                    raise
                os.replace(tmp, final)
                new_entries[ds] = {
                    "type": "append",
                    "path": f"{ds}/{commit_id}.parquet",
                    "sha256": _sha256_file(final), "rows": int(len(new_df)),
                    "committed_at": committed_at,
                }

        # 4. Build and atomically replace the manifest (commit point).
        manifest = self._build_manifest(commit_id, committed_at,
                                        operation, note, new_entries)
        self._write_manifest(manifest)

        self._manifest = manifest
        self._snapshot = None
        self._base_len = {}
        return commit_id

    def _dirty_datasets(self) -> list[str]:
        if self._snapshot is None:
            return []
        dirty = []
        for ds in DATASETS:
            cur = self._dfs[ds]
            snap = self._snapshot[ds]
            if len(cur) != len(snap) or not cur.equals(snap):
                dirty.append(ds)
        return dirty

    # ------------------------------------------------------------------
    # Manifest IO
    # ------------------------------------------------------------------
    def _new_commit_id(self) -> str:
        ts = pd.Timestamp.now(tz="UTC").strftime("%Y%m%dT%H%M%SZ")
        return f"c-{ts}-{uuid.uuid4().hex[:8]}"

    def _tmp_path(self, final: str) -> str:
        return f"{final}.tmp-{os.getpid()}-{next(_tmp_seq)}"

    @staticmethod
    def _remove_quiet(path: str) -> None:
        try:
            os.remove(path)
        except OSError:
            pass

    def _validate_parquet(self, path: str, df: pd.DataFrame,
                          dataset: str) -> None:
        check = pd.read_parquet(path)
        if len(check) != len(df):
            raise RegistryIntegrityError(
                f"parquet validation failed for {dataset}: "
                f"rows {len(check)} != {len(df)}")
        if list(check.columns) != list(df.columns):
            raise RegistryIntegrityError(
                f"parquet validation failed for {dataset}: columns differ")

    def _build_manifest(self, commit_id: str, committed_at: str,
                        operation: str, note: str,
                        new_entries: dict[str, dict]) -> dict:
        manifest = json.loads(json.dumps(self._manifest))  # deep copy
        manifest.setdefault("schema_version", SCHEMA_VERSION)
        manifest["registry"] = "universe_registry"
        manifest["updated_at"] = committed_at
        datasets = manifest.setdefault("datasets", {})

        for ds, entry in new_entries.items():
            if entry["type"] == "snapshot":
                datasets[ds] = entry
            else:
                d = datasets.setdefault(ds, {"type": "append", "batches": []})
                d.setdefault("batches", []).append({
                    "commit_id": commit_id,
                    "path": entry["path"],
                    "sha256": entry["sha256"],
                    "rows": entry["rows"],
                    "committed_at": entry["committed_at"],
                })

        commits = manifest.setdefault("commits", [])
        commits.append({
            "commit_id": commit_id,
            "committed_at": committed_at,
            "operation": operation,
            "note": note,
            "files": {ds: {"path": e["path"], "rows": e["rows"]}
                      for ds, e in new_entries.items()},
        })
        if "created_at" not in manifest:
            manifest["created_at"] = committed_at
        return manifest

    def _write_manifest(self, manifest: dict) -> None:
        tmp = f"{self._manifest_path}.tmp-{os.getpid()}-{next(_tmp_seq)}"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(manifest, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self._manifest_path)
        except Exception:
            self._remove_quiet(tmp)
            raise

    def _load_committed(self) -> None:
        """Load committed state from manifest + referenced Parquet files.

        Only manifest-referenced files are read. Any integrity problem
        raises RegistryIntegrityError — no silent reconstruction.
        """
        self._dfs = {ds: self._empty_df(ds) for ds in DATASETS}
        self._manifest = {}
        if not os.path.exists(self._manifest_path):
            return  # fresh registry

        try:
            with open(self._manifest_path, "r", encoding="utf-8") as f:
                manifest = json.load(f)
        except (json.JSONDecodeError, OSError) as exc:
            raise RegistryIntegrityError(
                f"universe registry manifest is unreadable: {exc}") from exc
        if not isinstance(manifest, dict):
            raise RegistryIntegrityError(
                "universe registry manifest is not a JSON object")

        version = manifest.get("schema_version")
        if not isinstance(version, int) or version > SCHEMA_VERSION:
            raise RegistryIntegrityError(
                f"universe registry schema_version {version!r} is newer "
                f"than supported {SCHEMA_VERSION}")

        datasets = manifest.get("datasets", {})
        if not isinstance(datasets, dict):
            raise RegistryIntegrityError("manifest 'datasets' is not an object")

        for ds in DATASETS:
            entry = datasets.get(ds)
            if entry is None:
                continue  # dataset never committed -> empty
            frames = []
            if entry.get("type") == "snapshot":
                files = [{"path": entry.get("path"),
                          "sha256": entry.get("sha256"),
                          "rows": entry.get("rows")}]
            elif entry.get("type") == "append":
                files = entry.get("batches", [])
            else:
                raise RegistryIntegrityError(
                    f"dataset {ds!r} has unknown type {entry.get('type')!r}")

            for fdesc in files:
                rel = fdesc.get("path")
                if not rel:
                    raise RegistryIntegrityError(
                        f"dataset {ds!r} has a batch without a path")
                path = os.path.join(self.root, rel)
                if not os.path.exists(path):
                    raise RegistryIntegrityError(
                        f"manifest references missing file: {rel}")
                expected_sha = fdesc.get("sha256")
                if expected_sha:
                    actual_sha = _sha256_file(path)
                    if actual_sha != expected_sha:
                        raise RegistryIntegrityError(
                            f"checksum mismatch for {rel}: "
                            f"manifest {expected_sha} != file {actual_sha}")
                try:
                    df = pd.read_parquet(path)
                except Exception as exc:
                    raise RegistryIntegrityError(
                        f"unreadable parquet {rel}: {exc}") from exc
                if list(df.columns) != COLUMNS[ds]:
                    raise RegistryIntegrityError(
                        f"schema mismatch for {rel}: columns "
                        f"{list(df.columns)} != {COLUMNS[ds]}")
                expected_rows = fdesc.get("rows")
                if expected_rows is not None and len(df) != int(expected_rows):
                    raise RegistryIntegrityError(
                        f"row-count mismatch for {rel}: "
                        f"manifest {expected_rows} != file {len(df)}")
                frames.append(df)

            if frames:
                combined = pd.concat(frames, ignore_index=True)
            else:
                combined = self._empty_df(ds)
            # Re-assert dtypes (parquet round-trip may widen ints).
            for c in INT_COLS.get(ds, ()):
                combined[c] = combined[c].astype("Int64")
            self._dfs[ds] = combined.reset_index(drop=True)

        self._manifest = manifest

    def _empty_df(self, ds: str) -> pd.DataFrame:
        df = pd.DataFrame(columns=COLUMNS[ds])
        for c in INT_COLS.get(ds, ()):
            df[c] = df[c].astype("Int64")
        return df

    def reload(self) -> None:
        """Discard in-memory state and reload the committed manifest.

        Use after another process may have committed. Pending
        (uncommitted) mutations are lost.
        """
        self.rollback()
        self._load_committed()

    # ------------------------------------------------------------------
    # Integrity / maintenance
    # ------------------------------------------------------------------
    def verify_integrity(self) -> dict:
        """Re-validate the committed manifest and referenced files.

        Returns a report dict; raises RegistryIntegrityError on any
        problem. Does not modify state.
        """
        report = {"manifest": self._manifest_path, "datasets": {},
                  "ok": True}
        for ds in DATASETS:
            entry = self._manifest.get("datasets", {}).get(ds)
            if entry is None:
                report["datasets"][ds] = {"committed": False}
                continue
            if entry.get("type") == "snapshot":
                files = [{"path": entry.get("path"),
                          "sha256": entry.get("sha256"),
                          "rows": entry.get("rows")}]
            else:
                files = entry.get("batches", [])
            n = 0
            for fdesc in files:
                path = os.path.join(self.root, fdesc["path"])
                if not os.path.exists(path):
                    raise RegistryIntegrityError(
                        f"missing committed file {fdesc['path']}")
                if fdesc.get("sha256") and \
                        _sha256_file(path) != fdesc["sha256"]:
                    raise RegistryIntegrityError(
                        f"checksum mismatch {fdesc['path']}")
                n += int(fdesc.get("rows", 0))
            report["datasets"][ds] = {"committed": True, "rows": n,
                                      "files": len(files)}
        return report

    def _referenced_paths(self) -> set:
        """All Parquet paths referenced by the committed manifest.

        Includes BOTH the currently-live dataset entries AND every file
        ever recorded in the manifest's ``commits`` log. Historical
        snapshot files superseded by a newer snapshot remain referenced
        by the commits history, so they are retained (never treated as
        orphans and never deleted by ``cleanup_orphans``).
        """
        refs = set()

        def _add(rel):
            if rel:
                refs.add(rel.replace("/", os.sep))

        datasets = self._manifest.get("datasets", {})
        for ds in DATASETS:
            entry = datasets.get(ds)
            if entry is None:
                continue
            if entry.get("type") == "snapshot":
                _add(entry.get("path"))
            elif entry.get("type") == "append":
                for b in entry.get("batches", []):
                    _add(b.get("path"))
        for commit in self._manifest.get("commits", []):
            for fdesc in commit.get("files", {}).values():
                _add(fdesc.get("path"))
        return refs

    def orphaned_files(self) -> list[str]:
        """Parquet files on disk NOT referenced by the committed manifest.

        Orphans are never loaded as committed data; they are leftovers
        from interrupted writes (a file written but whose commit never
        published) and can be removed explicitly. Files referenced by
        the manifest's commits history — including superseded historical
        snapshots — are NOT orphans and are preserved.
        """
        referenced = self._referenced_paths()
        orphans = []
        for ds in DATASETS:
            d = os.path.join(self.root, ds)
            candidates = [os.path.join(d, f) for f in os.listdir(d)
                          if f.endswith(".parquet")] \
                if os.path.isdir(d) else []
            for path in candidates:
                if not os.path.exists(path):
                    continue
                rel = os.path.relpath(path, self.root)
                if rel not in referenced:
                    orphans.append(rel)
        return sorted(orphans)

    def cleanup_orphans(self) -> list[str]:
        """Remove orphaned Parquet files. Returns removed relative paths."""
        removed = []
        for rel in self.orphaned_files():
            path = os.path.join(self.root, rel)
            try:
                os.remove(path)
                removed.append(rel)
            except OSError:
                pass
        return removed

    # ------------------------------------------------------------------
    # Row builders (model -> row dict)
    # ------------------------------------------------------------------
    @staticmethod
    def _obs_row(obs) -> dict:
        return {
            "instrument_id": obs.instrument_id,
            "observed_at": _iso(obs.observed_at),
            "source_effective_at": _iso(obs.source_effective_at),
            "exchange_status_raw": obs.exchange_status_raw,
            "exchange_status": obs.exchange_status,
            "metadata_json": json.dumps(obs.metadata, sort_keys=True,
                                        default=str),
            "metadata_hash": obs.metadata_hash,
            "batch_id": obs.batch_id,
            "ingested_at": _iso(obs.ingested_at),
            "available_at": _iso(obs.available_at),
            "available_basis": obs.available_basis,
            "available_ref": obs.available_ref,
        }

    @staticmethod
    def _run_row(run) -> dict:
        return {
            "run_id": run.run_id,
            "adapter": run.adapter,
            "started_at": _iso(run.started_at),
            "finished_at": _iso(run.finished_at),
            "status": run.status,
            "markets_json": json.dumps(run.markets, sort_keys=True,
                                       default=str),
            "batch_id": run.batch_id,
            "notes": run.notes,
        }

    @staticmethod
    def _policy_row(policy) -> dict:
        return {
            "policy_id": policy.policy_id,
            "version": policy.version,
            "scope": policy.scope,
            "spec_json": policy.spec_json(),
            "created_at": _iso(policy.created_at),
            "created_by": policy.created_by,
            "notes": policy.notes,
        }

    @staticmethod
    def _eval_row(ev) -> dict:
        return {
            "evaluation_id": ev.evaluation_id,
            "instrument_id": ev.instrument_id,
            "scope": ev.scope,
            "policy_id": ev.policy_id,
            "policy_version": ev.policy_version,
            "decision": ev.decision,
            "reason": ev.reason,
            "evaluated_at": _iso(ev.evaluated_at),
            "inputs_hash": ev.inputs_hash,
            "inputs_json": json.dumps(ev.inputs, sort_keys=True, default=str),
            "observation_id": ev.observation_id,
            "batch_id": ev.batch_id,
            "ingested_at": _iso(ev.ingested_at),
            "available_at": _iso(ev.available_at),
            "available_basis": ev.available_basis,
            "available_ref": ev.available_ref,
        }

    @staticmethod
    def _trans_row(tr) -> dict:
        return {
            "transition_id": tr.transition_id,
            "instrument_id": tr.instrument_id,
            "kind": tr.kind,
            "scope": tr.scope,
            "from_state": tr.from_state,
            "to_state": tr.to_state,
            "reason": tr.reason,
            "effective_at": _iso(tr.effective_at),
            "policy_id": tr.policy_id,
            "policy_version": tr.policy_version,
            "evaluation_id": tr.evaluation_id,
            "observation_id": tr.observation_id,
        }

    @staticmethod
    def _inst_row(rec, observed_at, now) -> dict:
        obs = _iso(observed_at)
        return {
            "instrument_id": rec.instrument_id,
            "exchange": rec.exchange,
            "market_type": rec.market_type,
            "native_symbol": rec.native_symbol,
            "base_asset": rec.base_asset,
            "quote_asset": rec.quote_asset,
            "settlement_asset": rec.settlement_asset,
            "contract_type": rec.contract_type,
            "first_observed_at": obs,
            "last_observed_at": obs,
            "created_at": now,
            "updated_at": now,
        }

    # ------------------------------------------------------------------
    # Internal mutation helpers
    # ------------------------------------------------------------------
    def _require_active(self) -> None:
        if self._snapshot is None:
            raise RuntimeError(
                "store mutation requires an active transaction()")

    def _append(self, ds: str, row: dict) -> None:
        self._require_active()
        new = pd.DataFrame([row], columns=COLUMNS[ds])
        for c in INT_COLS.get(ds, ()):
            new[c] = new[c].astype("Int64")
        self._dfs[ds] = pd.concat([self._dfs[ds], new], ignore_index=True)

    def _next_obs_id(self) -> int:
        df = self._dfs["observations"]
        if len(df) == 0:
            return 1
        return int(df["observation_id"].max()) + 1

    # ------------------------------------------------------------------
    # Instruments
    # ------------------------------------------------------------------
    def upsert_instrument(self, rec, observed_at) -> bool:
        """Insert instrument if new; refresh last_observed_at always.

        Returns True if the instrument row was newly created.
        """
        self._require_active()
        now = _iso(pd.Timestamp.now(tz="UTC"))
        obs = _iso(observed_at)
        df = self._dfs["instruments"]
        mask = df["instrument_id"] == rec.instrument_id
        if not mask.any():
            row = self._inst_row(rec, observed_at, now)
            new = pd.DataFrame([row], columns=COLUMNS["instruments"])
            self._dfs["instruments"] = pd.concat(
                [df, new], ignore_index=True)
            return True
        idx = df.index[mask][0]
        self._dfs["instruments"].loc[idx, "last_observed_at"] = obs
        self._dfs["instruments"].loc[idx, "updated_at"] = now
        self._dfs["instruments"].loc[idx, "base_asset"] = rec.base_asset
        self._dfs["instruments"].loc[idx, "quote_asset"] = rec.quote_asset
        self._dfs["instruments"].loc[idx, "settlement_asset"] = \
            rec.settlement_asset
        self._dfs["instruments"].loc[idx, "contract_type"] = rec.contract_type
        return False

    def get_instrument(self, instrument_id: str) -> Optional[dict]:
        df = self._dfs["instruments"]
        hit = df[df["instrument_id"] == instrument_id]
        return _record(hit.iloc[0]) if len(hit) else None

    def list_instruments(self) -> list[dict]:
        df = self._dfs["instruments"].sort_values("instrument_id")
        return _records(df)

    # ------------------------------------------------------------------
    # Observations
    # ------------------------------------------------------------------
    def latest_observation(self, instrument_id: str) -> Optional[dict]:
        df = self._obs_for(instrument_id)
        if len(df) == 0:
            return None
        df = df.sort_values("observed_at", kind="stable")
        return _record(df.iloc[-1])

    def observation_at_or_before(self, instrument_id: str,
                                 as_of) -> Optional[dict]:
        df = self._obs_for(instrument_id)
        if len(df) == 0:
            return None
        cutoff = _iso(as_of)
        df = df[df["observed_at"] <= cutoff]
        if len(df) == 0:
            return None
        df = df.sort_values("observed_at", kind="stable")
        return _record(df.iloc[-1])

    def observations_for_instrument(self, instrument_id: str) -> list[dict]:
        df = self._obs_for(instrument_id).sort_values(
            ["observed_at"], kind="stable")
        return _records(df)

    def _obs_for(self, instrument_id: str) -> pd.DataFrame:
        return self._dfs["observations"][
            self._dfs["observations"]["instrument_id"] == instrument_id]

    def insert_observation(self, obs) -> int:
        obs_id = self._next_obs_id()
        row = self._obs_row(obs)
        row["observation_id"] = obs_id
        # Reorder to match COLUMNS.
        row = {k: row[k] for k in COLUMNS["observations"]}
        self._append("observations", row)
        return obs_id

    # ------------------------------------------------------------------
    # Discovery runs
    # ------------------------------------------------------------------
    def insert_run(self, run) -> None:
        self._append("discovery_runs", self._run_row(run))

    def get_run(self, run_id: str) -> Optional[dict]:
        df = self._dfs["discovery_runs"]
        hit = df[df["run_id"] == run_id]
        return _record(hit.iloc[0]) if len(hit) else None

    def list_runs(self) -> list[dict]:
        df = self._dfs["discovery_runs"].sort_values("started_at",
                                                     kind="stable")
        return _records(df)

    # ------------------------------------------------------------------
    # Policies
    # ------------------------------------------------------------------
    def insert_policy(self, policy) -> None:
        self._append("policies", self._policy_row(policy))

    def get_policy(self, policy_id: str, version: int) -> Optional[dict]:
        df = self._dfs["policies"]
        hit = df[(df["policy_id"] == policy_id) & (df["version"] == version)]
        return _record(hit.iloc[0]) if len(hit) else None

    def latest_policy_version(self, policy_id: str) -> Optional[int]:
        df = self._dfs["policies"]
        hit = df[df["policy_id"] == policy_id]
        if len(hit) == 0:
            return None
        return int(hit["version"].max())

    def list_policies(self, scope: Optional[str] = None) -> list[dict]:
        df = self._dfs["policies"]
        if scope is not None:
            df = df[df["scope"] == scope]
        df = df.sort_values(["policy_id", "version"])
        return _records(df)

    # ------------------------------------------------------------------
    # Evaluations
    # ------------------------------------------------------------------
    def insert_evaluation(self, ev) -> None:
        self._append("evaluations", self._eval_row(ev))

    def latest_evaluation(self, instrument_id: str, scope: str,
                          as_of=None,
                          exclude_evaluation_id: Optional[str] = None
                          ) -> Optional[dict]:
        df = self._evals_for(instrument_id, scope, as_of)
        if exclude_evaluation_id is not None:
            df = df[df["evaluation_id"] != exclude_evaluation_id]
        if len(df) == 0:
            return None
        df = df.sort_values("evaluated_at", kind="stable")
        return _record(df.iloc[-1])

    def evaluations_for_instrument(self, instrument_id: str,
                                   scope: Optional[str] = None,
                                   as_of=None) -> list[dict]:
        df = self._dfs["evaluations"]
        df = df[df["instrument_id"] == instrument_id]
        if scope is not None:
            df = df[df["scope"] == scope]
        if as_of is not None:
            df = df[df["evaluated_at"] <= _iso(as_of)]
        df = df.sort_values("evaluated_at", kind="stable")
        return _records(df)

    def evaluations_for_universe(self, scope: str, as_of=None,
                                 policy_id: Optional[str] = None,
                                 policy_version: Optional[int] = None
                                 ) -> list[dict]:
        """Latest evaluation per instrument for a scope at/before as_of.

        When ``policy_id``/``policy_version`` are given, only evaluations
        of that policy are considered — i.e. the universe as it would
        have been reconstructed under that specific policy version.
        """
        df = self._dfs["evaluations"]
        df = df[df["scope"] == scope]
        if as_of is not None:
            df = df[df["evaluated_at"] <= _iso(as_of)]
        if policy_id is not None:
            df = df[df["policy_id"] == policy_id]
        if policy_version is not None:
            df = df[df["policy_version"] == policy_version]
        if len(df) == 0:
            return []
        # Latest per instrument: stable sort by evaluated_at ascending
        # (ties keep insertion/index order), then take last per group.
        df = df.sort_values("evaluated_at", kind="stable")
        latest = df.groupby("instrument_id", sort=False).tail(1)
        latest = latest.sort_values("instrument_id")
        return _records(latest)

    def _evals_for(self, instrument_id: str, scope: str,
                   as_of=None) -> pd.DataFrame:
        df = self._dfs["evaluations"]
        df = df[(df["instrument_id"] == instrument_id)
                & (df["scope"] == scope)]
        if as_of is not None:
            df = df[df["evaluated_at"] <= _iso(as_of)]
        return df

    # ------------------------------------------------------------------
    # Transitions
    # ------------------------------------------------------------------
    def insert_transition(self, tr) -> None:
        self._append("transitions", self._trans_row(tr))

    def transitions_for(self, instrument_id: str, kind: Optional[str] = None,
                        scope: Optional[str] = None,
                        as_of=None) -> list[dict]:
        df = self._dfs["transitions"]
        df = df[df["instrument_id"] == instrument_id]
        if kind is not None:
            df = df[df["kind"] == kind]
        if scope is not None:
            df = df[df["scope"] == scope]
        if as_of is not None:
            df = df[df["effective_at"] <= _iso(as_of)]
        df = df.sort_values("effective_at", kind="stable")
        return _records(df)

    def latest_transition(self, instrument_id: str, kind: str,
                          scope: str = "", as_of=None) -> Optional[dict]:
        df = self._dfs["transitions"]
        df = df[(df["instrument_id"] == instrument_id)
                & (df["kind"] == kind) & (df["scope"] == scope)]
        if as_of is not None:
            df = df[df["effective_at"] <= _iso(as_of)]
        if len(df) == 0:
            return None
        df = df.sort_values("effective_at", kind="stable")
        return _record(df.iloc[-1])
