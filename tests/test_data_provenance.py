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
