"""Persistence tests for the WP-02 universe registry Parquet store.

Covers Parquet serialization, JSON manifest integrity, append-only
history, commit/visibility boundaries, crash safety, orphan handling,
concurrent writers and WP-A provenance preservation. All fixtures are
deterministic — no live exchange API calls.
"""
from __future__ import annotations

import json
import os

import pandas as pd
import pytest

from v4_system.universe import (
    DiscoveryRun, EligibilityEvaluation, EligibilityPolicy,
    EligibilityTransition, InstrumentObservation, UniverseRegistry,
    UniverseStore,
)
from v4_system.universe.identity import build_instrument
from v4_system.universe.models import (
    DECISION_ELIGIBLE, SCOPE_GENERAL,
)
from v4_system.universe.store import (
    APPEND_DATASETS, COLUMNS, DATASETS, RegistryIntegrityError,
)

T0 = pd.Timestamp("2026-01-01 00:00:00", tz="UTC")
T1 = pd.Timestamp("2026-01-02 00:00:00", tz="UTC")
T2 = pd.Timestamp("2026-01-03 00:00:00", tz="UTC")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rec(symbol="BTCUSDT", base="BTC", quote="USDT", mkt="spot"):
    return build_instrument("binance", mkt, symbol, base, quote,
                            settlement_asset=quote, contract_type="SPOT")


def _obs(rec, at, status="TRADING", meta=None, batch_id="b1"):
    meta = meta if meta is not None else {"exchange_status_raw": status}
    return InstrumentObservation(
        instrument_id=rec.instrument_id, observed_at=at,
        exchange_status_raw=status,
        exchange_status=status, metadata=meta, metadata_hash="h" + str(at),
        batch_id=batch_id, ingested_at=at, available_at=at,
        available_basis="receipt", available_ref="test receipt")


def _run(run_id="run-1", status="complete"):
    return DiscoveryRun(run_id=run_id, adapter="test", started_at=T0,
                        finished_at=T0, status=status,
                        markets={"spot": {"status": "ok", "count": 1}},
                        batch_id="b1")


def _policy(pid="p", version=1, scope=SCOPE_GENERAL, req=None):
    return EligibilityPolicy(
        policy_id=pid, version=version, scope=scope,
        spec={"requirements": req if req is not None else [
            {"field": "exchange_status", "op": "eq", "value": "TRADING"}]},
        created_at=T0)


def _eval(iid, decision=DECISION_ELIGIBLE, at=T1, pid="p", ver=1,
          scope=SCOPE_GENERAL):
    return EligibilityEvaluation(
        evaluation_id=f"ev-{iid}-{at}", instrument_id=iid, scope=scope,
        policy_id=pid, policy_version=ver, decision=decision,
        reason="test", evaluated_at=at, inputs_hash="ih", inputs={},
        batch_id="b1")


def _trans(iid, kind="eligibility", scope=SCOPE_GENERAL,
           frm="unassessed", to=DECISION_ELIGIBLE, at=T1):
    return EligibilityTransition(
        transition_id=f"tr-{iid}-{at}", instrument_id=iid, kind=kind,
        scope=scope, from_state=frm, to_state=to, reason="test",
        effective_at=at, policy_id="p", policy_version=1)


def _seed(store):
    """Commit one instrument + observation + run + policy + eval + trans."""
    rec = _rec()
    obs = _obs(rec, T0)
    with store.transaction("seed"):
        store.insert_run(_run())
        store.upsert_instrument(rec, T0)
        store.insert_observation(obs)
        store.insert_policy(_policy())
        store.insert_evaluation(_eval(rec.instrument_id, at=T1))
        store.insert_transition(_trans(rec.instrument_id, at=T1))
    return rec, obs


def _manifest(store):
    with open(os.path.join(store.root, "MANIFEST.json"),
              encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Parquet serialization / manifest
# ---------------------------------------------------------------------------

def test_parquet_files_created_for_all_datasets(tmp_path):
    store = UniverseStore(str(tmp_path / "reg"))
    rec, _ = _seed(store)
    root = store.root
    # instruments snapshot in its own dir; append batches in per-dataset dirs.
    inst_files = [f for f in os.listdir(os.path.join(root, "instruments"))
                  if f.endswith(".parquet")]
    assert len(inst_files) == 1
    for ds in APPEND_DATASETS:
        files = [f for f in os.listdir(os.path.join(root, ds))
                 if f.endswith(".parquet")]
        assert len(files) == 1, f"{ds} should have 1 batch file"
    store.close()


def test_manifest_references_correct_files(tmp_path):
    store = UniverseStore(str(tmp_path / "reg"))
    _seed(store)
    man = _manifest(store)
    assert man["schema_version"] == 1
    assert man["registry"] == "universe_registry"
    for ds in DATASETS:
        entry = man["datasets"][ds]
        if entry["type"] == "snapshot":
            path = os.path.join(store.root, entry["path"])
            assert os.path.exists(path)
            assert entry["rows"] == 1
        else:
            assert len(entry["batches"]) == 1
            b = entry["batches"][0]
            path = os.path.join(store.root, b["path"])
            assert os.path.exists(path)
            assert b["rows"] == 1
            assert b["commit_id"]
            assert b["committed_at"]
    store.close()


def test_manifest_checksum_and_rowcount_match(tmp_path):
    store = UniverseStore(str(tmp_path / "reg"))
    _seed(store)
    man = _manifest(store)
    for ds in DATASETS:
        entry = man["datasets"][ds]
        files = ([entry] if entry["type"] == "snapshot"
                 else entry["batches"])
        for fdesc in files:
            path = os.path.join(store.root, fdesc["path"])
            import hashlib
            sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
            assert sha == fdesc["sha256"]
            df = pd.read_parquet(path)
            assert len(df) == fdesc["rows"]
            assert list(df.columns) == COLUMNS[ds]
    store.close()


def test_roundtrip_all_record_types(tmp_path):
    store = UniverseStore(str(tmp_path / "reg"))
    rec, obs = _seed(store)
    iid = rec.instrument_id
    # Read back through the store API.
    assert store.get_instrument(iid)["native_symbol"] == "BTCUSDT"
    assert store.latest_observation(iid)["exchange_status"] == "TRADING"
    assert store.get_run("run-1")["status"] == "complete"
    assert store.get_policy("p", 1)["scope"] == SCOPE_GENERAL
    assert store.latest_evaluation(iid, SCOPE_GENERAL)["decision"] == \
        DECISION_ELIGIBLE
    assert store.transitions_for(iid)[0]["to_state"] == DECISION_ELIGIBLE
    store.close()


# ---------------------------------------------------------------------------
# Append-only / idempotency / versioning
# ---------------------------------------------------------------------------

def test_append_only_batches_accumulate(tmp_path):
    store = UniverseStore(str(tmp_path / "reg"))
    rec = _rec()
    with store.transaction("d1"):
        store.upsert_instrument(rec, T0)
        store.insert_observation(_obs(rec, T0, meta={"v": 1}))
    with store.transaction("d2"):
        store.insert_observation(_obs(rec, T1, meta={"v": 2}))
    man = _manifest(store)
    obs_entry = man["datasets"]["observations"]
    assert len(obs_entry["batches"]) == 2
    # Both observations present after reopen.
    store2 = UniverseStore(store.root)
    assert len(store2.observations_for_instrument(rec.instrument_id)) == 2
    store.close(); store2.close()


def test_instruments_snapshot_single_file(tmp_path):
    store = UniverseStore(str(tmp_path / "reg"))
    rec = _rec()
    with store.transaction("d1"):
        store.upsert_instrument(rec, T0)
    with store.transaction("d2"):
        store.upsert_instrument(rec, T1)  # update last_observed_at
    man = _manifest(store)
    assert man["datasets"]["instruments"]["type"] == "snapshot"
    # Immutable per-commit snapshots: two commits -> two files, both kept.
    inst_dir = os.path.join(store.root, "instruments")
    files = sorted(f for f in os.listdir(inst_dir)
                   if f.endswith(".parquet"))
    assert len(files) == 2
    # Manifest points at the snapshot written by the LATEST commit
    # (commit_ids share a second-resolution timestamp, so alphabetical
    # order is not commit order — use the commits log instead).
    snap_path = man["datasets"]["instruments"]["path"]
    assert snap_path == man["commits"][-1]["files"]["instruments"]["path"]
    assert os.path.basename(snap_path) in files
    store2 = UniverseStore(store.root)
    assert store2.get_instrument(rec.instrument_id)["last_observed_at"] \
        is not None
    store.close(); store2.close()


def test_policy_versions_preserved(tmp_path):
    store = UniverseStore(str(tmp_path / "reg"))
    with store.transaction("p1"):
        store.insert_policy(_policy(pid="vol", version=1))
    with store.transaction("p2"):
        store.insert_policy(_policy(pid="vol", version=2,
                                    req=[{"field": "x", "op": "exists"}]))
    store2 = UniverseStore(store.root)
    assert store2.latest_policy_version("vol") == 2
    assert store2.get_policy("vol", 1) is not None
    assert store2.get_policy("vol", 2) is not None
    store.close(); store2.close()


def test_transitions_preserved(tmp_path):
    store = UniverseStore(str(tmp_path / "reg"))
    rec = _rec()
    with store.transaction("t"):
        store.upsert_instrument(rec, T0)
        store.insert_transition(_trans(rec.instrument_id, frm="a", to="b",
                                        at=T0))
        store.insert_transition(_trans(rec.instrument_id, frm="b", to="c",
                                        at=T1))
    store2 = UniverseStore(store.root)
    trs = store2.transitions_for(rec.instrument_id)
    assert [(t["from_state"], t["to_state"]) for t in trs] == \
        [("a", "b"), ("b", "c")]
    store.close(); store2.close()


def test_pit_consistency_after_reopen(tmp_path):
    store = UniverseStore(str(tmp_path / "reg"))
    rec = _rec()
    with store.transaction("d"):
        store.upsert_instrument(rec, T0)
        store.insert_observation(_obs(rec, T0))
    with store.transaction("e1"):
        store.insert_evaluation(_eval(rec.instrument_id, at=T1))
    with store.transaction("e2"):
        store.insert_evaluation(_eval(rec.instrument_id,
                                      decision="ineligible", at=T2))
    # Snapshot PIT results before reopen.
    before_t1 = store.evaluations_for_universe(SCOPE_GENERAL, as_of=T1)
    before_t2 = store.evaluations_for_universe(SCOPE_GENERAL, as_of=T2)
    store.close()
    store2 = UniverseStore(store.root)
    after_t1 = store2.evaluations_for_universe(SCOPE_GENERAL, as_of=T1)
    after_t2 = store2.evaluations_for_universe(SCOPE_GENERAL, as_of=T2)
    assert [r["decision"] for r in before_t1] == \
           [r["decision"] for r in after_t1]
    assert [r["decision"] for r in before_t2] == \
           [r["decision"] for r in after_t2]
    assert after_t1[0]["decision"] == DECISION_ELIGIBLE
    store2.close()


# ---------------------------------------------------------------------------
# Integrity / schema
# ---------------------------------------------------------------------------

def test_schema_version_too_new_rejected(tmp_path):
    root = str(tmp_path / "reg")
    store = UniverseStore(root)
    _seed(store)
    store.close()
    man = _manifest(store)
    man["schema_version"] = 999
    with open(os.path.join(root, "MANIFEST.json"), "w") as f:
        json.dump(man, f)
    with pytest.raises(RegistryIntegrityError):
        UniverseStore(root)


def test_malformed_manifest_rejected(tmp_path):
    root = str(tmp_path / "reg")
    store = UniverseStore(root)
    _seed(store)
    store.close()
    with open(os.path.join(root, "MANIFEST.json"), "w") as f:
        f.write("{not valid json")
    with pytest.raises(RegistryIntegrityError):
        UniverseStore(root)


def test_missing_referenced_file_rejected(tmp_path):
    root = str(tmp_path / "reg")
    store = UniverseStore(root)
    _seed(store)
    store.close()
    man = _manifest(store)
    victim = man["datasets"]["observations"]["batches"][0]["path"]
    os.remove(os.path.join(root, victim))
    with pytest.raises(RegistryIntegrityError):
        UniverseStore(root)


def test_checksum_mismatch_rejected(tmp_path):
    root = str(tmp_path / "reg")
    store = UniverseStore(root)
    _seed(store)
    store.close()
    man = _manifest(store)
    victim = man["datasets"]["observations"]["batches"][0]["path"]
    # Corrupt the parquet bytes without updating the manifest checksum.
    with open(os.path.join(root, victim), "ab") as f:
        f.write(b"corruption")
    with pytest.raises(RegistryIntegrityError):
        UniverseStore(root)


def test_corrupt_parquet_rejected(tmp_path):
    root = str(tmp_path / "reg")
    store = UniverseStore(root)
    _seed(store)
    store.close()
    man = _manifest(store)
    victim = man["datasets"]["observations"]["batches"][0]["path"]
    vpath = os.path.join(root, victim)
    # Overwrite with garbage AND fix the manifest checksum so the
    # checksum check passes — the parquet read itself must then fail.
    with open(vpath, "wb") as f:
        f.write(b"not a parquet file")
    import hashlib
    man["datasets"]["observations"]["batches"][0]["sha256"] = \
        hashlib.sha256(b"not a parquet file").hexdigest()
    with open(os.path.join(root, "MANIFEST.json"), "w") as f:
        json.dump(man, f)
    with pytest.raises(RegistryIntegrityError):
        UniverseStore(root)


def test_verify_integrity_ok(tmp_path):
    store = UniverseStore(str(tmp_path / "reg"))
    _seed(store)
    report = store.verify_integrity()
    assert report["ok"] is True
    assert report["datasets"]["observations"]["committed"] is True
    store.close()


# ---------------------------------------------------------------------------
# Orphans / crash safety
# ---------------------------------------------------------------------------

def test_orphan_file_not_loaded_and_detectable(tmp_path):
    root = str(tmp_path / "reg")
    store = UniverseStore(root)
    rec = _rec()
    with store.transaction("d"):
        store.upsert_instrument(rec, T0)
        store.insert_observation(_obs(rec, T0, meta={"v": "committed"}))
    store.close()
    # Simulate a crash after parquet move but before manifest publish:
    # drop an unreferenced parquet into the observations dir.
    orphan_dir = os.path.join(root, "observations")
    orphan_path = os.path.join(orphan_dir, "c-crash-orphan.parquet")
    df = pd.DataFrame([{
        "observation_id": 999, "instrument_id": rec.instrument_id,
        "observed_at": _iso(T2), "source_effective_at": None,
        "exchange_status_raw": "TRADING", "exchange_status": "TRADING",
        "metadata_json": "{}", "metadata_hash": "orphan",
        "batch_id": "orphan", "ingested_at": _iso(T2),
        "available_at": _iso(T2), "available_basis": "receipt",
        "available_ref": "orphan",
    }], columns=COLUMNS["observations"])
    df["observation_id"] = df["observation_id"].astype("Int64")
    df.to_parquet(orphan_path, index=False)

    store2 = UniverseStore(root)
    # Orphan is NOT visible as committed data.
    obs = store2.observations_for_instrument(rec.instrument_id)
    assert len(obs) == 1
    assert obs[0]["metadata_hash"] != "orphan"
    # But it IS detectable and cleanable.
    assert "observations" + os.sep + "c-crash-orphan.parquet" in \
        store2.orphaned_files() or \
        "observations/c-crash-orphan.parquet" in store2.orphaned_files()
    removed = store2.cleanup_orphans()
    assert len(removed) == 1
    assert not os.path.exists(orphan_path)
    store2.close()


def test_crash_during_parquet_write_rolls_back(tmp_path, monkeypatch):
    root = str(tmp_path / "reg")
    store = UniverseStore(root)
    rec = _rec()
    with store.transaction("d"):
        store.upsert_instrument(rec, T0)
        store.insert_observation(_obs(rec, T0))
    store.close()
    before = _manifest(store)

    store2 = UniverseStore(root)
    # Force parquet write to fail mid-commit.
    monkeypatch.setattr(pd.DataFrame, "to_parquet",
                        lambda *a, **k: (_ for _ in ()).throw(
                            RuntimeError("disk full")))
    with pytest.raises(RuntimeError):
        with store2.transaction("bad"):
            store2.insert_observation(_obs(rec, T1, meta={"v": "bad"}))
    monkeypatch.undo()
    store2.close()
    # Manifest unchanged; no partial commit.
    after = _manifest(store)
    assert after == before
    store3 = UniverseStore(root)
    assert len(store3.observations_for_instrument(rec.instrument_id)) == 1
    store3.close()


def test_crash_before_manifest_publish_leaves_orphan_not_partial(
        tmp_path, monkeypatch):
    root = str(tmp_path / "reg")
    store = UniverseStore(root)
    rec = _rec()
    with store.transaction("d"):
        store.upsert_instrument(rec, T0)
        store.insert_observation(_obs(rec, T0))
    store.close()
    before = _manifest(store)

    store2 = UniverseStore(root)
    # Fail AFTER parquet files are moved but BEFORE manifest replace.
    monkeypatch.setattr(store2, "_write_manifest",
                        lambda m: (_ for _ in ()).throw(
                            RuntimeError("manifest write failed")))
    with pytest.raises(RuntimeError):
        with store2.transaction("bad"):
            store2.insert_observation(_obs(rec, T1, meta={"v": "bad"}))
    monkeypatch.undo()
    store2.close()
    # Manifest still the old one; reader sees old state only.
    after = _manifest(store)
    assert after == before
    store3 = UniverseStore(root)
    assert len(store3.observations_for_instrument(rec.instrument_id)) == 1
    # The moved-but-unreferenced parquet is an orphan, not committed data.
    orphans = store3.orphaned_files()
    assert any("observations" in o for o in orphans)
    store3.cleanup_orphans()
    store3.close()


def test_crash_during_manifest_replace_keeps_old_manifest(
        tmp_path, monkeypatch):
    root = str(tmp_path / "reg")
    store = UniverseStore(root)
    rec = _rec()
    with store.transaction("d"):
        store.upsert_instrument(rec, T0)
        store.insert_observation(_obs(rec, T0))
    store.close()
    before = _manifest(store)

    store2 = UniverseStore(root)
    real_replace = os.replace

    def flaky_replace(src, dst):
        if dst.endswith("MANIFEST.json"):
            raise OSError("simulated replace failure")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", flaky_replace)
    with pytest.raises(OSError):
        with store2.transaction("bad"):
            store2.insert_observation(_obs(rec, T1, meta={"v": "bad"}))
    monkeypatch.undo()
    store2.close()
    after = _manifest(store)
    assert after == before
    store3 = UniverseStore(root)
    assert len(store3.observations_for_instrument(rec.instrument_id)) == 1
    store3.close()


# ---------------------------------------------------------------------------
# Crash-window tests for immutable snapshot integrity (scenarios A-F)
# ---------------------------------------------------------------------------

def test_scenario_a_crash_before_snapshot_publication(tmp_path,
                                                      monkeypatch):
    """Fail during temp snapshot creation; previous committed state intact."""
    root = str(tmp_path / "reg")
    store = UniverseStore(root)
    rec = _rec()
    with store.transaction("d1"):
        store.upsert_instrument(rec, T0)
    store.close()
    before = _manifest(store)

    store2 = UniverseStore(root)
    monkeypatch.setattr(pd.DataFrame, "to_parquet",
                        lambda *a, **k: (_ for _ in ()).throw(
                            RuntimeError("disk full")))
    with pytest.raises(RuntimeError):
        with store2.transaction("bad"):
            store2.upsert_instrument(rec, T1)  # would change snapshot
    monkeypatch.undo()
    store2.close()
    assert _manifest(store) == before
    store3 = UniverseStore(root)
    assert store3.get_instrument(rec.instrument_id)["last_observed_at"] \
        == _iso(T0)
    store3.close()


def test_scenario_b_crash_after_snapshot_before_manifest(tmp_path,
                                                         monkeypatch):
    """KEY: crash after new immutable snapshot S2 is written but before
    manifest M2 is published. M1 must still load S1; S2 is an orphan."""
    root = str(tmp_path / "reg")
    store = UniverseStore(root)
    rec = _rec()
    with store.transaction("d1"):
        store.upsert_instrument(rec, T0)
    store.close()
    m1 = _manifest(store)
    s1_rel = m1["datasets"]["instruments"]["path"]
    s1_sha = m1["datasets"]["instruments"]["sha256"]
    s1_path = os.path.join(root, s1_rel)

    store2 = UniverseStore(root)
    # Fail AFTER the new snapshot file is moved into instruments/ but
    # BEFORE the manifest is replaced.
    monkeypatch.setattr(store2, "_write_manifest",
                        lambda m: (_ for _ in ()).throw(
                            RuntimeError("manifest write failed")))
    with pytest.raises(RuntimeError):
        with store2.transaction("d2"):
            store2.upsert_instrument(rec, T1)  # changes snapshot -> S2
    monkeypatch.undo()
    store2.close()

    # Manifest is still M1.
    assert _manifest(store) == m1
    # S1 file is untouched and still matches its committed checksum.
    import hashlib
    assert hashlib.sha256(open(s1_path, "rb").read()).hexdigest() == s1_sha
    # A second snapshot file now exists in instruments/ (the orphan S2).
    inst_files = sorted(f for f in os.listdir(os.path.join(root,
                                                           "instruments"))
                        if f.endswith(".parquet"))
    assert len(inst_files) == 2

    store3 = UniverseStore(root)
    # Reader loads S1 (T0), NOT the orphan S2 (T1).
    assert store3.get_instrument(rec.instrument_id)["last_observed_at"] \
        == _iso(T0)
    # S2 is detected as an orphan; S1 is not.
    orphans = store3.orphaned_files()
    assert any(o.startswith("instruments" + os.sep) for o in orphans)
    assert not any(o.replace("/", os.sep) == s1_rel for o in orphans)
    # Cleanup removes the orphan snapshot but preserves the committed S1.
    store3.cleanup_orphans()
    remaining = [f for f in os.listdir(os.path.join(root, "instruments"))
                 if f.endswith(".parquet")]
    assert remaining == [os.path.basename(s1_rel)]
    assert os.path.exists(s1_path)
    store3.close()


def test_scenario_c_crash_during_manifest_publication_with_snapshot(
        tmp_path, monkeypatch):
    """os.replace fails on MANIFEST.json while a snapshot change is
    pending: reader sees either full old or full new state, never mixed."""
    root = str(tmp_path / "reg")
    store = UniverseStore(root)
    rec = _rec()
    with store.transaction("d1"):
        store.upsert_instrument(rec, T0)
        store.insert_observation(_obs(rec, T0))
    store.close()
    before = _manifest(store)

    store2 = UniverseStore(root)
    real_replace = os.replace

    def flaky_replace(src, dst):
        if dst.endswith("MANIFEST.json"):
            raise OSError("simulated replace failure")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", flaky_replace)
    with pytest.raises(OSError):
        with store2.transaction("bad"):
            store2.upsert_instrument(rec, T1)   # snapshot change
            store2.insert_observation(_obs(rec, T1, meta={"v": "bad"}))
    monkeypatch.undo()
    store2.close()
    # Old manifest intact; old snapshot + old observation count.
    assert _manifest(store) == before
    store3 = UniverseStore(root)
    assert store3.get_instrument(rec.instrument_id)["last_observed_at"] \
        == _iso(T0)
    assert len(store3.observations_for_instrument(rec.instrument_id)) == 1
    store3.close()


def test_scenario_d_successful_commit_then_reopen_consistent(tmp_path):
    """Commit touching every dataset, close, reopen: all consistent."""
    root = str(tmp_path / "reg")
    store = UniverseStore(root)
    rec, obs = _seed(store)
    iid = rec.instrument_id
    store.close()
    store2 = UniverseStore(root)
    assert store2.get_instrument(iid)["native_symbol"] == "BTCUSDT"
    assert store2.latest_observation(iid)["exchange_status"] == "TRADING"
    assert store2.get_run("run-1")["status"] == "complete"
    assert store2.get_policy("p", 1) is not None
    assert store2.latest_evaluation(iid, SCOPE_GENERAL)["decision"] == \
        DECISION_ELIGIBLE
    assert store2.transitions_for(iid)[0]["to_state"] == DECISION_ELIGIBLE
    # Integrity check passes on the reopened store.
    assert store2.verify_integrity()["ok"] is True
    store2.close()


def test_scenario_e_repeated_concurrent_commits_no_snapshot_loss(tmp_path):
    """Three writers commit instrument updates in sequence; no snapshot
    is overwritten, no update is lost, manifest always points to latest."""
    root = str(tmp_path / "reg")
    rec = _rec()
    stores = [UniverseStore(root) for _ in range(3)]
    for i, st in enumerate(stores):
        with st.transaction(f"w{i}"):
            st.upsert_instrument(rec, T0 + pd.Timedelta(days=i))
    for st in stores:
        st.close()
    store = UniverseStore(root)
    # Latest writer's timestamp wins; all three snapshots retained.
    inst = store.get_instrument(rec.instrument_id)
    assert inst["last_observed_at"] == _iso(T0 + pd.Timedelta(days=2))
    inst_files = [f for f in os.listdir(os.path.join(root, "instruments"))
                  if f.endswith(".parquet")]
    assert len(inst_files) == 3
    # No orphans: every snapshot is referenced by the commits history.
    assert store.orphaned_files() == []
    store.close()


def test_scenario_f_orphan_cleanup_preserves_committed_and_history(
        tmp_path):
    """Cleanup removes only never-committed files; committed snapshots
    (current + superseded) and all append batches are preserved."""
    root = str(tmp_path / "reg")
    store = UniverseStore(root)
    rec = _rec()
    with store.transaction("d1"):
        store.upsert_instrument(rec, T0)
    with store.transaction("d2"):
        store.upsert_instrument(rec, T1)  # supersedes S1
    store.close()
    # Plant a never-committed orphan snapshot.
    orphan = os.path.join(root, "instruments", "c-crash-orphan.parquet")
    pd.DataFrame([{"x": 1}]).to_parquet(orphan, index=False)

    store2 = UniverseStore(root)
    orphans = store2.orphaned_files()
    assert any("c-crash-orphan" in o for o in orphans)
    # The two committed snapshots are NOT orphans.
    assert not any("instruments" in o and "c-crash-orphan" not in o
                   for o in orphans)
    store2.cleanup_orphans()
    remaining = sorted(f for f in os.listdir(os.path.join(root,
                                                          "instruments"))
                       if f.endswith(".parquet"))
    assert len(remaining) == 2  # S1 + S2 both preserved
    assert not os.path.exists(orphan)
    store2.close()


# ---------------------------------------------------------------------------
# Concurrent writers
# ---------------------------------------------------------------------------

def test_concurrent_writers_do_not_lose_data(tmp_path):
    root = str(tmp_path / "reg")
    store_a = UniverseStore(root)
    store_b = UniverseStore(root)
    rec_a = _rec("AAAUSDT", "AAA", "USDT")
    rec_b = _rec("BBBUSDT", "BBB", "USDT")
    # A commits first.
    with store_a.transaction("a"):
        store_a.upsert_instrument(rec_a, T0)
        store_a.insert_observation(_obs(rec_a, T0))
    # B opened before A committed; its transaction must reload under the
    # lock and see A's data, then add its own without losing A's.
    with store_b.transaction("b"):
        store_b.upsert_instrument(rec_b, T0)
        store_b.insert_observation(_obs(rec_b, T0))
    store_a.close(); store_b.close()
    store_c = UniverseStore(root)
    ids = {i["instrument_id"] for i in store_c.list_instruments()}
    assert rec_a.instrument_id in ids
    assert rec_b.instrument_id in ids
    assert len(store_c.observations_for_instrument(rec_a.instrument_id)) == 1
    assert len(store_c.observations_for_instrument(rec_b.instrument_id)) == 1
    store_c.close()


def test_rollback_discards_pending_mutations(tmp_path):
    store = UniverseStore(str(tmp_path / "reg"))
    rec = _rec()
    with store.transaction("d"):
        store.upsert_instrument(rec, T0)
        store.insert_observation(_obs(rec, T0))
    before = _manifest(store)
    with pytest.raises(RuntimeError):
        with store.transaction("bad"):
            store.insert_observation(_obs(rec, T1, meta={"v": "bad"}))
            raise RuntimeError("boom")
    after = _manifest(store)
    assert after == before
    assert len(store.observations_for_instrument(rec.instrument_id)) == 1
    store.close()


# ---------------------------------------------------------------------------
# Provenance preservation
# ---------------------------------------------------------------------------

def test_unknown_availability_stays_null(tmp_path):
    store = UniverseStore(str(tmp_path / "reg"))
    rec = _rec()
    obs = InstrumentObservation(
        instrument_id=rec.instrument_id, observed_at=T0,
        exchange_status_raw="TRADING", exchange_status="TRADING",
        metadata={"x": 1}, metadata_hash="h",
        available_basis="unknown", available_at=None)
    with store.transaction("d"):
        store.upsert_instrument(rec, T0)
        store.insert_observation(obs)
    row = store.latest_observation(rec.instrument_id)
    assert row["available_at"] is None
    assert row["available_basis"] == "unknown"
    store.close()


def test_source_effective_not_availability(tmp_path):
    store = UniverseStore(str(tmp_path / "reg"))
    rec = _rec()
    # source_effective_at far in the past; available_at must be receipt.
    obs = InstrumentObservation(
        instrument_id=rec.instrument_id, observed_at=T1,
        source_effective_at=T0,
        exchange_status_raw="TRADING", exchange_status="TRADING",
        metadata={"x": 1}, metadata_hash="h",
        available_basis="receipt", available_at=T1)
    with store.transaction("d"):
        store.upsert_instrument(rec, T1)
        store.insert_observation(obs)
    row = store.latest_observation(rec.instrument_id)
    assert row["available_at"] == row["observed_at"]
    assert row["source_effective_at"] != row["available_at"]
    store.close()


def _iso(ts):
    return pd.Timestamp(ts).tz_convert("UTC").isoformat()
