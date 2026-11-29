"""Tests for the canonical data-provenance model (WP-A).

Covers schema validation, timestamp semantics, mixed-provenance
incremental acquisition, and backward compatibility. No exchange
connectivity; all fixtures are deterministic.
"""
from __future__ import annotations

import json

import pandas as pd
import pytest

from v4_system.data_engine import manifest as manifest_mod
from v4_system.data_engine import pit, provenance, refresh, store

T0 = pd.Timestamp("2026-01-01 00:00:00", tz="UTC")
T1 = pd.Timestamp("2026-01-01 01:00:00", tz="UTC")


@pytest.fixture
def store_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(store, "MANIFEST_PATH", str(tmp_path / "MANIFEST.json"))
    monkeypatch.setattr(manifest_mod, "MANIFEST_PATH",
                        str(tmp_path / "MANIFEST.json"))
    return tmp_path


def _df(opens, cols=None):
    idx = pd.DatetimeIndex(opens, tz="UTC")
    data = {"close": [1.0] * len(idx)}
    if cols:
        data.update(cols)
    return pd.DataFrame(data, index=idx)


def _batch(**kw):
    args = dict(source="test source", source_type="rest_api",
                endpoint="test/endpoint", method="test_method",
                ingested_at=T1)
    args.update(kw)
    return provenance.new_batch(**args)


# ---------------------------------------------------------------------------
# Schema tests
# ---------------------------------------------------------------------------

def test_valid_batch_creation_and_roundtrip():
    b = _batch()
    d = b.to_dict()
    b2 = provenance.AcquisitionBatch.from_dict(d)
    assert b2.batch_id == b.batch_id
    assert b2.ingested_at == b.ingested_at
    assert b2.source_type == "rest_api"
    provenance.validate_batch(b2)


def test_batch_requires_source_and_valid_type():
    with pytest.raises(provenance.ProvenanceError):
        _batch(source="")
    with pytest.raises(provenance.ProvenanceError):
        _batch(source_type="bogus")


def test_batch_rejects_unsupported_schema_version():
    b = _batch()
    d = b.to_dict()
    d["schema_version"] = provenance.PROVENANCE_SCHEMA_VERSION + 1
    with pytest.raises(provenance.ProvenanceError):
        provenance.validate_batch_dict(d)


def test_batch_ingested_at_must_be_tz_aware():
    with pytest.raises(provenance.ProvenanceError):
        _batch(ingested_at=pd.Timestamp("2026-01-01 00:00:00"))  # naive


def test_batch_ingested_at_normalized_to_utc():
    ts = pd.Timestamp("2026-01-01 02:00:00", tz="Europe/Paris")
    b = _batch(ingested_at=ts)
    assert b.ingested_at.tzinfo is not None
    assert str(b.ingested_at.tz) in ("UTC", "Etc/UTC") or \
        b.ingested_at.utcoffset() == pd.Timedelta(0)


def test_batch_ids_unique_per_run():
    b1 = _batch()
    b2 = _batch()
    assert b1.batch_id != b2.batch_id


def test_stamp_rows_adds_provenance_columns():
    df = _df([T0])
    b = _batch()
    out = provenance.stamp_rows(df, b)
    assert out["batch_id"].iloc[0] == b.batch_id
    assert out["ingested_at"].iloc[0] == b.ingested_at
    # original untouched
    assert "batch_id" not in df.columns


def test_unknown_availability_stays_null():
    df = _df([T0])
    b = _batch()
    out = provenance.stamp_rows(df, b)  # no availability args
    assert "available_at" not in out.columns or \
        out["available_at"].isna().all()


def test_available_basis_validation():
    df = _df([T0])
    b = _batch()
    with pytest.raises(provenance.ProvenanceError):
        provenance.stamp_rows(df, b, available_basis="bogus")
    with pytest.raises(provenance.ProvenanceError):
        # unknown basis forbids a value
        provenance.stamp_rows(df, b, available_at=T1,
                              available_basis="unknown")
    with pytest.raises(provenance.ProvenanceError):
        # receipt basis requires a value
        provenance.stamp_rows(df, b, available_basis="receipt")
    ok = provenance.stamp_rows(df, b, available_at=T1,
                               available_basis="receipt")
    assert ok["available_at"].iloc[0] == T1
    assert ok["available_basis"].iloc[0] == "receipt"


def test_merge_batch_immutable_conflict():
    b = _batch()
    prov = provenance.merge_batch_into_provenance(None, b)
    prov2 = provenance.merge_batch_into_provenance(prov, b)  # same -> ok
    assert prov2["batches"][b.batch_id]["source"] == b.source
    other = _batch(source="different")
    other = provenance.AcquisitionBatch(
        batch_id=b.batch_id, source=other.source,
        source_type=other.source_type, endpoint=other.endpoint,
        method=other.method, ingested_at=other.ingested_at)
    with pytest.raises(provenance.ProvenanceError):
        provenance.merge_batch_into_provenance(prov, other)


def test_batches_from_manifest_provenance_legacy_and_version():
    assert provenance.batches_from_manifest_provenance(None) == {}
    assert provenance.batches_from_manifest_provenance({}) == {}
    assert provenance.batches_from_manifest_provenance(
        {"schema_version": 1, "batches": {"b1": {}}}) == {"b1": {}}
    with pytest.raises(provenance.ProvenanceError):
        provenance.batches_from_manifest_provenance(
            {"schema_version": 99, "batches": {}})


# ---------------------------------------------------------------------------
# Timestamp semantics
# ---------------------------------------------------------------------------

def test_event_availability_ingestion_are_distinct():
    """Event time (index), available_at, ingested_at, fetched_at are four
    different clocks and must not be conflated."""
    event = T0
    avail = T0 + pd.Timedelta(hours=1)
    ingested = T0 + pd.Timedelta(hours=2)
    df = _df([event])
    b = _batch(ingested_at=ingested)
    stamped = provenance.stamp_rows(df, b, available_at=avail,
                                    available_basis="exchange_published")
    assert stamped.index[0] == event
    assert stamped["available_at"].iloc[0] == avail
    assert stamped["ingested_at"].iloc[0] == ingested
    assert stamped["available_at"].iloc[0] != stamped["ingested_at"].iloc[0]


def test_archive_download_time_is_not_availability():
    """A bulk-archive batch's ingested_at must never populate
    available_at — availability stays unknown unless evidenced."""
    df = _df([T0])
    b = _batch(source_type="bulk_archive", method="archive_download")
    stamped = provenance.stamp_rows(df, b)
    assert "available_at" not in stamped.columns or \
        stamped["available_at"].isna().all()
    assert stamped["ingested_at"].iloc[0] == b.ingested_at


def test_live_receipt_time_preserved_as_availability():
    df = _df([T0])
    recv = T0 + pd.Timedelta(seconds=5)
    b = _batch(source_type="live_ws", method="websocket_record")
    stamped = provenance.stamp_rows(df, b, available_at=recv,
                                    available_basis="receipt")
    assert stamped["available_at"].iloc[0] == recv
    assert stamped["available_basis"].iloc[0] == "receipt"


# ---------------------------------------------------------------------------
# Store/manifest integration
# ---------------------------------------------------------------------------

def test_save_records_batch_and_rows_resolve(store_dir):
    df = _df([T0, T1])
    b = _batch()
    stamped = provenance.stamp_rows(df, b)
    store.save(stamped, "BTCUSDT_perp_1h", source="test", symbol="BTCUSDT",
               timeframe="1h", batches={b.batch_id: b.to_dict()})
    prov = store.load_provenance("BTCUSDT_perp_1h")
    assert prov["schema_version"] == provenance.PROVENANCE_SCHEMA_VERSION
    assert b.batch_id in prov["batches"]
    loaded = store.load("BTCUSDT_perp_1h")
    assert set(loaded["batch_id"].unique()) == {b.batch_id}


def test_save_rejects_unrecorded_batch_id(store_dir):
    df = _df([T0])
    stamped = provenance.stamp_rows(df, _batch())
    with pytest.raises(provenance.ProvenanceError):
        store.save(stamped, "BTCUSDT_perp_1h", source="test",
                   symbol="BTCUSDT", timeframe="1h")  # no batches passed


def test_save_without_batches_still_writes_schema(store_dir):
    store.save(_df([T0]), "BTCUSDT_perp_1h", source="test",
               symbol="BTCUSDT", timeframe="1h")
    prov = store.load_provenance("BTCUSDT_perp_1h")
    assert prov["schema_version"] == provenance.PROVENANCE_SCHEMA_VERSION
    assert prov["batches"] == {}


def test_legacy_manifest_without_provenance_readable(store_dir):
    """A manifest entry lacking 'provenance' reads as legacy/None."""
    store.save(_df([T0]), "BTCUSDT_perp_1h", source="test",
               symbol="BTCUSDT", timeframe="1h")
    # Simulate a legacy entry by stripping the provenance block.
    mpath = store_dir / "MANIFEST.json"
    m = json.loads(mpath.read_text())
    del m["BTCUSDT_perp_1h"]["provenance"]
    mpath.write_text(json.dumps(m))
    assert store.load_provenance("BTCUSDT_perp_1h") is None
    # Dataset still loads fine.
    assert len(store.load("BTCUSDT_perp_1h")) == 1


def test_fetched_at_semantics_preserved(store_dir):
    """fetched_at remains manifest-generation time, distinct from
    per-row ingested_at."""
    b = _batch(ingested_at=T0)  # batch ingested 'yesterday'
    stamped = provenance.stamp_rows(_df([T1]), b)
    store.save(stamped, "BTCUSDT_perp_1h", source="test", symbol="BTCUSDT",
               timeframe="1h", batches={b.batch_id: b.to_dict()})
    entry = manifest_mod.read_entry("BTCUSDT_perp_1h")
    fetched = pd.Timestamp(entry["fetched_at"])
    assert fetched > b.ingested_at  # manifest written now, batch earlier
    loaded = store.load("BTCUSDT_perp_1h")
    assert loaded["ingested_at"].iloc[0] == b.ingested_at


# ---------------------------------------------------------------------------
# Incremental / mixed-provenance tests
# ---------------------------------------------------------------------------

def _seed_dataset(store_dir, name="BTCUSDT_perp_1h"):
    store.save(_df([T0]), name, source="seed", symbol="BTCUSDT",
               timeframe="1h")


def test_two_refreshes_keep_distinct_batches(store_dir, monkeypatch):
    _seed_dataset(store_dir)
    calls = {"n": 0}

    def fake_fetch(symbol, interval, start, end, client=None):
        calls["n"] += 1
        # each refresh returns one new candle
        return _df([T0 + pd.Timedelta(hours=calls["n"])])

    monkeypatch.setitem(refresh.KLINE_FETCHERS, "perp", fake_fetch)

    refresh.refresh_klines_dataset("BTCUSDT_perp_1h", "BTCUSDT", "1h",
                                   as_of=T0 + pd.Timedelta(hours=3))
    refresh.refresh_klines_dataset("BTCUSDT_perp_1h", "BTCUSDT", "1h",
                                   as_of=T0 + pd.Timedelta(hours=4))

    prov = store.load_provenance("BTCUSDT_perp_1h")
    assert len(prov["batches"]) == 2
    loaded = store.load("BTCUSDT_perp_1h")
    # old seed row has no batch; two refreshed rows have distinct batches
    batch_ids = loaded["batch_id"].dropna().unique()
    assert len(batch_ids) == 2
    assert set(batch_ids) <= set(prov["batches"])


def test_refresh_does_not_restamp_old_rows(store_dir, monkeypatch):
    _seed_dataset(store_dir)
    monkeypatch.setitem(refresh.KLINE_FETCHERS, "perp",
                        lambda *a, **k: _df([T0 + pd.Timedelta(hours=1)]))
    refresh.refresh_klines_dataset("BTCUSDT_perp_1h", "BTCUSDT", "1h",
                                   as_of=T0 + pd.Timedelta(hours=2))
    loaded = store.load("BTCUSDT_perp_1h")
    old = loaded.loc[T0]
    new = loaded.loc[T0 + pd.Timedelta(hours=1)]
    assert pd.isna(old["batch_id"])          # seed row: unknown provenance
    assert isinstance(new["batch_id"], str)  # refreshed row: stamped


def test_dedup_prefers_new_provenance(store_dir):
    """When a re-fetch returns an already-stored timestamp, the newer
    batch's provenance wins deterministically (keep='last')."""
    b1 = _batch(ingested_at=T0)
    df1 = provenance.stamp_rows(_df([T0]), b1)
    store.save(df1, "BTCUSDT_perp_1h", source="t", symbol="BTCUSDT",
               timeframe="1h", batches={b1.batch_id: b1.to_dict()})
    b2 = _batch(ingested_at=T1)
    df2 = provenance.stamp_rows(_df([T0]), b2)  # same event time
    store.save(df2, "BTCUSDT_perp_1h", source="t", symbol="BTCUSDT",
               timeframe="1h", batches={b2.batch_id: b2.to_dict()})
    loaded = store.load("BTCUSDT_perp_1h")
    assert loaded["batch_id"].iloc[0] == b2.batch_id
    prov = store.load_provenance("BTCUSDT_perp_1h")
    assert set(prov["batches"]) == {b1.batch_id, b2.batch_id}


def test_empty_refresh_records_no_batch(store_dir):
    _seed_dataset(store_dir)
    # Direct check: _stamp_new_rows on empty df yields no batch.
    out, batches = refresh._stamp_new_rows(_df([]), source="s",
                                           endpoint="e", method="m")
    assert batches is None and len(out) == 0


# ---------------------------------------------------------------------------
# PIT compatibility
# ---------------------------------------------------------------------------

def test_strict_pit_still_rejects_unknown_availability(store_dir):
    store.save(_df([T0, T1]), "BTCUSDT_perp_1h", source="t",
               symbol="BTCUSDT", timeframe="1h")
    out = store.load("BTCUSDT_perp_1h", as_of=T1, strict=True)
    assert len(out) == 0
    # non-strict: only the T0 candle is closed at as_of=T1
    out_ns = store.load("BTCUSDT_perp_1h", as_of=T1, strict=False)
    assert len(out_ns) == 1


def test_provenance_columns_do_not_affect_pit(store_dir):
    b = _batch()
    stamped = provenance.stamp_rows(_df([T0, T1]), b)
    store.save(stamped, "BTCUSDT_perp_1h", source="t", symbol="BTCUSDT",
               timeframe="1h", batches={b.batch_id: b.to_dict()})
    # strict still rejects (no available_at); non-strict keeps closed rows
    assert len(store.load("BTCUSDT_perp_1h", as_of=T1, strict=True)) == 0
    # at as_of=T1 only the T0 candle is closed (T1 candle closes at T0+2h)
    assert len(store.load("BTCUSDT_perp_1h", as_of=T1, strict=False)) == 1
    assert len(store.load("BTCUSDT_perp_1h",
                          as_of=T0 + pd.Timedelta(hours=2),
                          strict=False)) == 2
    # candle closure still enforced
    assert len(store.load("BTCUSDT_perp_1h",
                          as_of=T0 + pd.Timedelta(minutes=30),
                          strict=False)) == 0


def test_load_many_common_cutoff_unchanged(store_dir):
    store.save(_df([T0, T1]), "BTCUSDT_perp_1h", source="t",
               symbol="BTCUSDT", timeframe="1h")
    store.save(_df([T0, T1]), "BTCUSDT_funding", source="t",
               symbol="BTCUSDT", timeframe="funding")
    out = store.load_many(["BTCUSDT_perp_1h", "BTCUSDT_funding"],
                          as_of=T0 + pd.Timedelta(hours=2), strict=False)
    assert len(out["BTCUSDT_perp_1h"]) == 2
    assert len(out["BTCUSDT_funding"]) == 2


# ---------------------------------------------------------------------------
# WP-A follow-up: observation identity and conflict resolution
# ---------------------------------------------------------------------------

def _obs_df(times, close=1.0, **extra):
    idx = pd.DatetimeIndex(times, tz="UTC")
    data = {"close": [close] * len(idx)}
    data.update(extra)
    return pd.DataFrame(data, index=idx)


def _stamped(df, batch, **kw):
    return provenance.stamp_rows(df, batch, **kw)


# -- exact duplicates --------------------------------------------------------

def test_exact_dup_known_vs_unknown_availability():
    """Identical payload: known availability evidence is preserved even
    when the duplicate carries none."""
    b1 = _batch(ingested_at=T0)
    b2 = _batch(ingested_at=T1)
    ex = _stamped(_obs_df([T0]), b1, available_at=T0,
                  available_basis="receipt", available_ref="recv-1")
    new = _stamped(_obs_df([T0]), b2)  # same payload, no availability
    merged, conflicts, _ev = provenance.merge_observations(ex, new,
                                                      dataset="d")
    row = merged.loc[T0]
    assert row["available_at"] == T0
    assert row["available_basis"] == "receipt"
    assert row["available_ref"] == "recv-1"
    assert row["batch_id"] == b2.batch_id  # latest acquisition wins shell
    assert any(c["reason"] == "exact_duplicate_merged" for c in conflicts)


def test_exact_dup_two_receipt_evidences_earliest_wins():
    b1 = _batch(ingested_at=T0)
    b2 = _batch(ingested_at=T1)
    t_early = T0 + pd.Timedelta(minutes=5)
    t_late = T0 + pd.Timedelta(minutes=50)
    ex = _stamped(_obs_df([T0]), b1, available_at=t_late,
                  available_basis="receipt", available_ref="recv-late")
    new = _stamped(_obs_df([T0]), b2, available_at=t_early,
                   available_basis="receipt", available_ref="recv-early")
    merged, _, _ev = provenance.merge_observations(ex, new, dataset="d")
    row = merged.loc[T0]
    assert row["available_at"] == t_early
    assert row["available_ref"] == "recv-early"


def test_exact_dup_two_publication_timestamps():
    """Publication/vendor timestamps are source evidence only: they
    cannot establish canonical strategy availability, so the merged
    observation stays availability-unknown while BOTH claims are
    preserved in the evidence registry."""
    b1 = _batch(ingested_at=T0)
    b2 = _batch(ingested_at=T1)
    ex = _stamped(_obs_df([T0]), b1, available_at=T0,
                  available_basis="exchange_published",
                  available_ref="doc-A")
    new = _stamped(_obs_df([T0]), b2, available_at=T0 + pd.Timedelta(hours=1),
                   available_basis="vendor_published", available_ref="doc-B")
    merged, _, ev = provenance.merge_observations(ex, new, dataset="d")
    row = merged.loc[T0]
    av = row.get("available_at")
    assert av is None or pd.isna(av)   # no canonical availability
    assert row.get("available_basis") in (None, "unknown")
    bases = {r["available_basis"] for r in ev}
    assert bases == {"exchange_published", "vendor_published"}


def test_exact_dup_different_batches_preserves_history():
    b1 = _batch(ingested_at=T0)
    b2 = _batch(ingested_at=T1)
    ex = _stamped(_obs_df([T0]), b1)
    new = _stamped(_obs_df([T0]), b2)
    merged, conflicts, _ev = provenance.merge_observations(ex, new,
                                                      dataset="d")
    assert len(merged) == 1
    rec = [c for c in conflicts if c["reason"] == "exact_duplicate_merged"]
    assert rec and b1.batch_id in rec[0]["superseded_batch_ids"] + [rec[0]["kept_batch_id"]]


def test_repeated_identical_refresh_is_stable():
    b1 = _batch(ingested_at=T0)
    b2 = _batch(ingested_at=T1)
    b3 = _batch(ingested_at=T0 + pd.Timedelta(hours=2))
    ex = _stamped(_obs_df([T0]), b1)
    n1 = _stamped(_obs_df([T0]), b2)
    m1, c1, _e1 = provenance.merge_observations(ex, n1, dataset="d")
    n2 = _stamped(_obs_df([T0]), b3)
    m2, c2, _e2 = provenance.merge_observations(m1, n2, dataset="d")
    assert len(m2) == 1
    assert m2.loc[T0, "batch_id"] == b3.batch_id  # latest acquisition
    av = m2.loc[T0].get("available_at")
    assert av is None or pd.isna(av)


# -- conflicting observations -------------------------------------------------

def test_conflict_existing_known_incoming_unknown():
    b1 = _batch(ingested_at=T0)
    b2 = _batch(ingested_at=T1)
    ex = _stamped(_obs_df([T0], close=1.0), b1, available_at=T0,
                  available_basis="receipt")
    new = _stamped(_obs_df([T0], close=2.0), b2)  # different payload
    merged, conflicts, _ev = provenance.merge_observations(ex, new, dataset="d")
    row = merged.loc[T0]
    assert row["close"] == 1.0            # existing payload kept
    assert row["available_at"] == T0      # its evidence intact
    assert row["batch_id"] == b1.batch_id
    assert conflicts[0]["reason"] == "payload_conflict"
    assert conflicts[0]["resolution"] == "kept_existing"


def test_conflict_existing_unknown_incoming_known():
    b1 = _batch(ingested_at=T0)
    b2 = _batch(ingested_at=T1)
    ex = _stamped(_obs_df([T0], close=1.0), b1)
    new = _stamped(_obs_df([T0], close=2.0), b2, available_at=T1,
                   available_basis="receipt")
    merged, conflicts, _ev = provenance.merge_observations(ex, new, dataset="d")
    row = merged.loc[T0]
    assert row["close"] == 1.0
    av = row.get("available_at")
    assert av is None or pd.isna(av)  # incoming evidence NOT inherited
    assert conflicts[0]["reason"] == "payload_conflict"


def test_conflict_both_known_never_cross_attach():
    b1 = _batch(ingested_at=T0)
    b2 = _batch(ingested_at=T1)
    ex = _stamped(_obs_df([T0], close=1.0), b1, available_at=T0,
                  available_basis="receipt", available_ref="e1")
    new = _stamped(_obs_df([T0], close=9.0), b2, available_at=T1,
                   available_basis="receipt", available_ref="e2")
    merged, _, _ev = provenance.merge_observations(ex, new, dataset="d")
    row = merged.loc[T0]
    assert row["close"] == 1.0
    assert row["available_at"] == T0
    assert row["available_ref"] == "e1"   # evidence stays with its payload


def test_conflict_deterministic_regardless_of_order():
    """Same inputs in swapped roles must not silently flip the winner:
    'existing' always wins by contract, and identical inputs give
    identical outputs."""
    b1 = _batch(ingested_at=T0)
    b2 = _batch(ingested_at=T1)
    ex = _stamped(_obs_df([T0], close=1.0), b1)
    new = _stamped(_obs_df([T0], close=2.0), b2)
    m1, c1, _e1 = provenance.merge_observations(ex, new, dataset="d")
    m2, c2, _e2 = provenance.merge_observations(ex.copy(), new.copy(),
                                           dataset="d")
    pd.testing.assert_frame_equal(m1, m2)
    assert c1 == c2


def test_repeated_conflicts_dedup_in_ledger(store_dir):
    """The same conflict re-detected on successive refreshes is recorded
    once in the manifest ledger."""
    b1 = _batch(ingested_at=T0)
    ex = _stamped(_obs_df([T0], close=1.0), b1)
    store.save(ex, "BTCUSDT_perp_1h", source="t", symbol="BTCUSDT",
               timeframe="1h", batches={b1.batch_id: b1.to_dict()})
    for i in range(2):
        b = _batch(ingested_at=T1 + pd.Timedelta(hours=i))
        new = _stamped(_obs_df([T0], close=2.0), b)
        existing = store.load("BTCUSDT_perp_1h")
        merged, conflicts, _ev = provenance.merge_observations(
            existing, new, dataset="BTCUSDT_perp_1h")
        store.save(merged, "BTCUSDT_perp_1h", source="t", symbol="BTCUSDT",
                   timeframe="1h",
                   batches={b.batch_id: b.to_dict()},
                   conflicts=conflicts)
    prov = store.load_provenance("BTCUSDT_perp_1h")
    payload_conflicts = [c for c in prov.get("conflicts", [])
                         if c["reason"] == "payload_conflict"]
    assert len(payload_conflicts) == 1  # deduplicated


def test_ambiguous_identity_raises(store_dir):
    df = _obs_df([T0, T0])  # duplicate index
    with pytest.raises(provenance.ProvenanceError):
        provenance.merge_observations(df, _obs_df([T1]), dataset="d")
    with pytest.raises(provenance.ProvenanceError):
        provenance.merge_observations(_obs_df([T1]), df, dataset="d")


def test_failed_merge_leaves_store_untouched(store_dir):
    """A ProvenanceError during merge must not partially overwrite the
    persisted dataset (merge happens before save)."""
    b1 = _batch(ingested_at=T0)
    ex = _stamped(_obs_df([T0], close=1.0), b1)
    store.save(ex, "BTCUSDT_perp_1h", source="t", symbol="BTCUSDT",
               timeframe="1h", batches={b1.batch_id: b1.to_dict()})
    before = store.load("BTCUSDT_perp_1h")
    bad = _obs_df([T0, T0])
    with pytest.raises(provenance.ProvenanceError):
        provenance.merge_observations(before, bad, dataset="d")
    after = store.load("BTCUSDT_perp_1h")
    pd.testing.assert_frame_equal(before, after)


def test_conflict_ledger_persists_through_save(store_dir):
    b1 = _batch(ingested_at=T0)
    b2 = _batch(ingested_at=T1)
    ex = _stamped(_obs_df([T0], close=1.0), b1)
    new = _stamped(_obs_df([T0], close=2.0), b2)
    merged, conflicts, _ev = provenance.merge_observations(ex, new,
                                                      dataset="d")
    store.save(merged, "BTCUSDT_perp_1h", source="t", symbol="BTCUSDT",
               timeframe="1h",
               batches={b1.batch_id: b1.to_dict(),
                        b2.batch_id: b2.to_dict()},
               conflicts=conflicts)
    prov = store.load_provenance("BTCUSDT_perp_1h")
    assert any(c["reason"] == "payload_conflict"
               for c in prov.get("conflicts", []))
    # row-level batch references still resolve
    loaded = store.load("BTCUSDT_perp_1h")
    assert loaded["batch_id"].iloc[0] == b1.batch_id


def test_available_ref_requires_available_at():
    b = _batch()
    with pytest.raises(provenance.ProvenanceError):
        provenance.stamp_rows(_obs_df([T0]), b, available_ref="x")


def test_event_time_quality_stamped():
    b = _batch()
    out = provenance.stamp_rows(_obs_df([T0]), b)
    assert out["event_time_quality"].iloc[0] == "exchange_timestamp"


# ---------------------------------------------------------------------------
# WP-A final: separation of ingestion provenance and availability evidence
# ---------------------------------------------------------------------------

def test_batch_b_ingestion_evidence_still_resolves_to_batch_a(store_dir):
    """The Section-2 scenario: identical payload in batch A (receipt
    evidence) and batch B (unknown). Survivor carries batch B's
    acquisition provenance but A's evidence linkage."""
    bA = _batch(ingested_at=T0)
    bB = _batch(ingested_at=T1)
    avail = T0 + pd.Timedelta(minutes=5)
    ex = _stamped(_obs_df([T0]), bA, available_at=avail,
                  available_basis="receipt", available_ref="recv-A")
    new = _stamped(_obs_df([T0]), bB)  # identical payload, unknown avail
    merged, conflicts, ev = provenance.merge_observations(ex, new,
                                                          dataset="d")
    row = merged.loc[T0]
    assert row["batch_id"] == bB.batch_id          # latest acquisition
    assert row["ingested_at"] == bB.ingested_at
    assert row["available_at"] == avail            # earliest evidence
    assert row["evidence_batch_id"] == bA.batch_id # evidence origin = A
    assert str(row["availability_evidence_id"]).startswith("ev-")
    # evidence record resolves to batch A
    recs = {r["evidence_id"]: r for r in ev}
    rec = recs[str(row["availability_evidence_id"])]
    assert rec["batch_id"] == bA.batch_id
    assert rec["available_at"] == str(pd.Timestamp(avail))


def test_evidence_survives_save_load_and_registry(store_dir):
    bA = _batch(ingested_at=T0)
    bB = _batch(ingested_at=T1)
    avail = T0 + pd.Timedelta(minutes=5)
    ex = _stamped(_obs_df([T0]), bA, available_at=avail,
                  available_basis="receipt", available_ref="recv-A")
    new = _stamped(_obs_df([T0]), bB)
    merged, conflicts, ev = provenance.merge_observations(ex, new,
                                                          dataset="d")
    store.save(merged, "BTCUSDT_perp_1h", source="t", symbol="BTCUSDT",
               timeframe="1h",
               batches={bA.batch_id: bA.to_dict(),
                        bB.batch_id: bB.to_dict()},
               conflicts=conflicts, evidence=ev)
    loaded = store.load("BTCUSDT_perp_1h")
    row = loaded.loc[T0]
    assert row["batch_id"] == bB.batch_id
    assert row["evidence_batch_id"] == bA.batch_id
    prov = store.load_provenance("BTCUSDT_perp_1h")
    registry = prov["evidence"]
    eid = str(row["availability_evidence_id"])
    assert eid in registry
    assert registry[eid]["batch_id"] == bA.batch_id
    # both acquisition batches recorded
    assert set(prov["batches"]) == {bA.batch_id, bB.batch_id}


def test_multiple_evidence_records_preserved(store_dir):
    """Two independently valid evidence records for the same exact
    observation are BOTH preserved in the registry; canonical picks the
    earliest defensible timestamp."""
    bA = _batch(ingested_at=T0)
    bB = _batch(ingested_at=T1)
    t_pub = T0 + pd.Timedelta(minutes=1)   # exchange publication
    t_rcpt = T0 + pd.Timedelta(minutes=9)  # our receipt (later)
    ex = _stamped(_obs_df([T0]), bA, available_at=t_pub,
                  available_basis="exchange_published", available_ref="doc")
    new = _stamped(_obs_df([T0]), bB, available_at=t_rcpt,
                   available_basis="receipt", available_ref="recv")
    merged, conflicts, ev = provenance.merge_observations(ex, new,
                                                          dataset="d")
    row = merged.loc[T0]
    # canonical = earliest RECEIPT evidence (10:03-style); the earlier
    # publication timestamp (10:00-style) is retained as source evidence
    # but cannot backdate V4 accessibility.
    assert row["available_at"] == t_rcpt
    assert row["available_basis"] == "receipt"
    # BOTH evidence records preserved in registry
    ids = {r["evidence_id"] for r in ev}
    assert len(ids) == 2
    bases = {r["available_basis"] for r in ev}
    assert bases == {"exchange_published", "receipt"}
    store.save(merged, "BTCUSDT_perp_1h", source="t", symbol="BTCUSDT",
               timeframe="1h",
               batches={bA.batch_id: bA.to_dict(),
                        bB.batch_id: bB.to_dict()},
               conflicts=conflicts, evidence=ev)
    prov = store.load_provenance("BTCUSDT_perp_1h")
    assert len(prov["evidence"]) == 2


def test_repeated_merge_idempotent_no_duplicate_evidence(store_dir):
    bA = _batch(ingested_at=T0)
    bB = _batch(ingested_at=T1)
    avail = T0 + pd.Timedelta(minutes=5)
    ex = _stamped(_obs_df([T0]), bA, available_at=avail,
                  available_basis="receipt")
    new = _stamped(_obs_df([T0]), bB)
    m1, c1, e1 = provenance.merge_observations(ex, new, dataset="d")
    m2, c2, e2 = provenance.merge_observations(m1, new.copy(), dataset="d")
    assert len(e2) == len(e1)  # no duplicate evidence records
    pd.testing.assert_frame_equal(m1, m2)


def test_invalid_evidence_batch_reference_rejected(store_dir):
    bA = _batch(ingested_at=T0)
    df = _stamped(_obs_df([T0]), bA, available_at=T0,
                  available_basis="receipt")
    # Corrupt the evidence batch reference to an unrecorded batch.
    df = df.copy()
    df["evidence_batch_id"] = "nonexistent-batch"
    with pytest.raises(provenance.ProvenanceError):
        store.save(df, "BTCUSDT_perp_1h", source="t", symbol="BTCUSDT",
                   timeframe="1h", batches={bA.batch_id: bA.to_dict()})


def test_evidence_id_without_available_at_rejected(store_dir):
    bA = _batch(ingested_at=T0)
    df = _stamped(_obs_df([T0]), bA)
    df = df.copy()
    df["availability_evidence_id"] = "ev-fake"
    with pytest.raises(provenance.ProvenanceError):
        store.save(df, "BTCUSDT_perp_1h", source="t", symbol="BTCUSDT",
                   timeframe="1h", batches={bA.batch_id: bA.to_dict()})


def test_conflict_ledger_preserves_both_sides_evidence(store_dir):
    bA = _batch(ingested_at=T0)
    bB = _batch(ingested_at=T1)
    ex = _stamped(_obs_df([T0], close=1.0), bA, available_at=T0,
                  available_basis="receipt", available_ref="eA")
    new = _stamped(_obs_df([T0], close=2.0), bB, available_at=T1,
                   available_basis="receipt", available_ref="eB")
    merged, conflicts, ev = provenance.merge_observations(ex, new,
                                                          dataset="d")
    rec = conflicts[0]
    assert rec["existing_evidence_id"] is not None
    assert rec["new_evidence_id"] is not None
    assert rec["existing_evidence_id"] != rec["new_evidence_id"]
    assert rec["existing_evidence_batch_id"] == bA.batch_id
    assert rec["new_evidence_batch_id"] == bB.batch_id
    # rejected side's evidence still registered in the registry
    ids = {r["evidence_id"] for r in ev}
    assert rec["new_evidence_id"] in ids
    # selected row keeps ONLY its own evidence
    row = merged.loc[T0]
    assert row["close"] == 1.0
    assert row["evidence_batch_id"] == bA.batch_id


def test_unknown_availability_has_no_evidence_reference(store_dir):
    b = _batch()
    out = provenance.stamp_rows(_obs_df([T0]), b)  # no availability
    assert "availability_evidence_id" not in out.columns or \
        out["availability_evidence_id"].isna().all()
    assert "evidence_batch_id" not in out.columns or \
        out["evidence_batch_id"].isna().all()


def test_evidence_id_deterministic():
    b = "batch-x"
    i1 = provenance.evidence_id(b, T0, T1, "receipt", "r")
    i2 = provenance.evidence_id(b, T0, T1, "receipt", "r")
    i3 = provenance.evidence_id(b, T0, T1, "receipt", "other")
    assert i1 == i2 and i1 != i3


# ---------------------------------------------------------------------------
# WP-A final verification: canonical availability = strategy-accessible
# ---------------------------------------------------------------------------

def test_publication_does_not_backdate_receipt(store_dir):
    """10:00 publication / 10:03 receipt: canonical availability is the
    receipt time, never the publication time."""
    bA = _batch(ingested_at=T0)
    bB = _batch(ingested_at=T1)
    t_pub = T0                       # exchange publishes at 10:00
    t_rcpt = T0 + pd.Timedelta(minutes=3)  # V4 recorder receives 10:03
    ex = _stamped(_obs_df([T0]), bA, available_at=t_pub,
                  available_basis="exchange_published", available_ref="pub")
    new = _stamped(_obs_df([T0]), bB, available_at=t_rcpt,
                   available_basis="receipt", available_ref="recv_ts")
    merged, _, ev = provenance.merge_observations(ex, new, dataset="d")
    row = merged.loc[T0]
    assert row["available_at"] == t_rcpt
    assert row["available_basis"] == "receipt"
    # publication evidence retained in registry
    assert any(r["available_basis"] == "exchange_published" for r in ev)


def test_vendor_publication_without_v4_access_not_canonical():
    b = _batch()
    out = provenance.stamp_rows(_obs_df([T0]), b,
                                available_at=T0,
                                available_basis="vendor_published")
    # stamping records the claim; canonical reduction happens at merge
    ex = out
    new = provenance.stamp_rows(_obs_df([T0]), _batch(ingested_at=T1))
    merged, _, ev = provenance.merge_observations(ex, new, dataset="d")
    row = merged.loc[T0]
    av = row.get("available_at")
    assert av is None or pd.isna(av)
    assert any(r["available_basis"] == "vendor_published" for r in ev)


def test_multiple_receipt_channels_earliest_wins():
    bA = _batch(ingested_at=T0)
    bB = _batch(ingested_at=T1)
    t1 = T0 + pd.Timedelta(minutes=3)
    t2 = T0 + pd.Timedelta(minutes=7)
    ex = _stamped(_obs_df([T0]), bA, available_at=t2,
                  available_basis="receipt", available_ref="ch-B")
    new = _stamped(_obs_df([T0]), bB, available_at=t1,
                   available_basis="receipt", available_ref="ch-A")
    merged, _, ev = provenance.merge_observations(ex, new, dataset="d")
    row = merged.loc[T0]
    assert row["available_at"] == t1          # earliest actual receipt
    assert row["available_ref"] == "ch-A"
    assert len({r["evidence_id"] for r in ev}) == 2  # both preserved


def test_inaccessible_channel_cannot_set_canonical(store_dir):
    """A publication claim on the ONLY evidence path leaves the
    observation availability-unknown; strict PIT must reject it."""
    bA = _batch(ingested_at=T0)
    bB = _batch(ingested_at=T1)
    ex = _stamped(_obs_df([T0]), bA, available_at=T0,
                  available_basis="exchange_published")
    new = provenance.stamp_rows(_obs_df([T0]), bB)
    merged, _, ev = provenance.merge_observations(ex, new, dataset="d")
    store.save(merged, "BTCUSDT_perp_1h", source="t", symbol="BTCUSDT",
               timeframe="1h",
               batches={bA.batch_id: bA.to_dict(),
                        bB.batch_id: bB.to_dict()},
               evidence=ev)
    loaded = store.load("BTCUSDT_perp_1h", as_of=T0 + pd.Timedelta(hours=1),
                        strict=True)
    assert len(loaded) == 0  # unknown availability -> strict rejects


def test_direct_save_rejects_noncanonical_basis(store_dir):
    """Persisted available_at with a publication basis (bypassing merge)
    is rejected - canonical eligibility is enforced at save."""
    b = _batch()
    df = _stamped(_obs_df([T0]), b, available_at=T0,
                  available_basis="exchange_published")
    with pytest.raises(provenance.ProvenanceError):
        store.save(df, "BTCUSDT_perp_1h", source="t", symbol="BTCUSDT",
                   timeframe="1h", batches={b.batch_id: b.to_dict()})


def test_direct_save_accepts_receipt_basis(store_dir):
    b = _batch()
    df = _stamped(_obs_df([T0]), b, available_at=T0,
                  available_basis="receipt")
    store.save(df, "BTCUSDT_perp_1h", source="t", symbol="BTCUSDT",
               timeframe="1h", batches={b.batch_id: b.to_dict()})
    loaded = store.load("BTCUSDT_perp_1h",
                        as_of=T0 + pd.Timedelta(hours=1), strict=True)
    assert len(loaded) == 1
