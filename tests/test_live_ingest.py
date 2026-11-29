"""Tests for v4_system.data_engine.live_ingest (WP-E provenance path)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from v4_system.data_engine import live_ingest, manifest as manifest_mod
from v4_system.data_engine import provenance, store

T0 = pd.Timestamp("2026-11-29T08:00:00Z")


def _bookticker(symbol="BTCUSDT", event_ms=None, recv="2026-11-29T08:00:03.500+00:00",
                session="sess-1", **kw):
    rec = {
        "source": "binance", "sampled": True,
        "sample_rule": "first_per_symbol_per_1s_bucket",
        "event_type": "book_ticker",
        "event_time": event_ms if event_ms is not None else int(T0.timestamp() * 1000),
        "update_id": 1, "symbol": symbol,
        "bid_price": "100.0", "bid_qty": "1.0",
        "ask_price": "100.1", "ask_qty": "2.0",
        "transaction_time": event_ms if event_ms is not None else int(T0.timestamp() * 1000),
        "_recv_ts": recv, "stream": "binance_bookticker",
        "session_id": session, "recorder_schema": 1,
    }
    rec.update(kw)
    return rec


def _write_jsonl(data_dir: Path, stream: str, records: list[dict],
                 name="2026-11-29/08-00-00-000000-000001.jsonl") -> Path:
    path = data_dir / stream / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
    return path


@pytest.fixture
def live_dir(tmp_path, monkeypatch):
    d = tmp_path / "live"
    d.mkdir()
    monkeypatch.setattr(store, "DATA_DIR", str(tmp_path / "store"))
    monkeypatch.setattr(store, "MANIFEST_PATH",
                        str(tmp_path / "store" / "MANIFEST.json"))
    monkeypatch.setattr(manifest_mod, "MANIFEST_PATH",
                        str(tmp_path / "store" / "MANIFEST.json"))
    return d


def test_ingest_bookticker_provenance(live_dir):
    _write_jsonl(live_dir, "binance_bookticker", [
        _bookticker("BTCUSDT"), _bookticker("ETHUSDT", recv="2026-11-29T08:00:04+00:00"),
    ])
    report = live_ingest.ingest_stream(live_dir, "binance_bookticker")
    assert report["files"] == 1
    df = store.load("live_binance_bookticker_BTCUSDT")
    row = df.iloc[0]
    assert row["batch_id"] == "live-binance_bookticker-sess-1"
    assert row["available_basis"] == "receipt"
    assert row["available_ref"] == "live:binance_bookticker:sess-1"
    assert str(row["availability_evidence_id"]).startswith("ev-")
    assert row["evidence_batch_id"] == row["batch_id"]
    assert row["available_at"] == pd.Timestamp("2026-11-29T08:00:03.500+00:00")
    assert row["event_time"] == int(T0.timestamp() * 1000)
    prov = store.load_provenance("live_binance_bookticker_BTCUSDT")
    assert "live-binance_bookticker-sess-1" in prov["batches"]
    assert prov["batches"]["live-binance_bookticker-sess-1"]["source_type"] == "live_ws"
    assert len(prov["evidence"]) == 1


def test_ingest_idempotent(live_dir):
    recs = [_bookticker("BTCUSDT"), _bookticker("BTCUSDT", event_ms=int(T0.timestamp()*1000)+1000)]
    _write_jsonl(live_dir, "binance_bookticker", recs)
    live_ingest.ingest_stream(live_dir, "binance_bookticker")
    live_ingest.ingest_stream(live_dir, "binance_bookticker")
    df = store.load("live_binance_bookticker_BTCUSDT")
    assert len(df) == 2  # no duplicates
    prov = store.load_provenance("live_binance_bookticker_BTCUSDT")
    assert len(prov["evidence"]) == 2  # one per observation, no dup records


def test_ingest_sessions_separate_batches(live_dir):
    _write_jsonl(live_dir, "binance_bookticker",
                 [_bookticker("BTCUSDT", session="sess-A")],
                 name="2026-11-29/08-00-00-000000-000001.jsonl")
    _write_jsonl(live_dir, "binance_bookticker",
                 [_bookticker("BTCUSDT", session="sess-B",
                              event_ms=int(T0.timestamp()*1000)+2000,
                              recv="2026-11-29T08:01:00+00:00")],
                 name="2026-11-29/09-00-00-000000-000001.jsonl")
    live_ingest.ingest_stream(live_dir, "binance_bookticker")
    prov = store.load_provenance("live_binance_bookticker_BTCUSDT")
    assert "live-binance_bookticker-sess-A" in prov["batches"]
    assert "live-binance_bookticker-sess-B" in prov["batches"]
    df = store.load("live_binance_bookticker_BTCUSDT")
    assert set(df["batch_id"]) == {"live-binance_bookticker-sess-A",
                                   "live-binance_bookticker-sess-B"}


def test_ingest_malformed_lines_skipped(live_dir):
    path = live_dir / "binance_bookticker" / "2026-11-29" / "f.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(_bookticker("BTCUSDT")) + "\n"
        + "{not json\n"
        + json.dumps(_bookticker("BTCUSDT", event_ms=int(T0.timestamp()*1000)+1000)) + "\n",
        encoding="utf-8")
    report = live_ingest.ingest_stream(live_dir, "binance_bookticker")
    assert report["skipped_lines"] == 1
    df = store.load("live_binance_bookticker_BTCUSDT")
    assert len(df) == 2


def test_ingest_missing_recv_ts_unknown_availability(live_dir):
    rec = _bookticker("BTCUSDT")
    del rec["_recv_ts"]
    _write_jsonl(live_dir, "binance_bookticker", [rec])
    live_ingest.ingest_stream(live_dir, "binance_bookticker")
    df = store.load("live_binance_bookticker_BTCUSDT")
    row = df.iloc[0]
    # batch provenance present, availability honestly unknown
    assert row["batch_id"] == "live-binance_bookticker-sess-1"
    av = row.get("available_at")
    assert av is None or pd.isna(av)


def test_ingest_raw_files_unchanged(live_dir):
    path = _write_jsonl(live_dir, "binance_bookticker", [_bookticker("BTCUSDT")])
    before = path.read_bytes()
    live_ingest.ingest_stream(live_dir, "binance_bookticker")
    assert path.read_bytes() == before


def test_ingest_bybit_liquidations(live_dir):
    rec = {
        "source": "bybit", "sampled": False, "event_type": "liquidation",
        "event_time": int(T0.timestamp() * 1000), "T": 1, "s": "BTCUSDT",
        "S": "Buy", "v": "0.5", "p": "50000.1", "ts": int(T0.timestamp()*1000),
        "_recv_ts": "2026-11-29T08:00:03+00:00",
        "stream": "bybit_liquidations", "session_id": "sess-1",
        "recorder_schema": 1,
    }
    _write_jsonl(live_dir, "bybit_liquidations", [rec])
    live_ingest.ingest_stream(live_dir, "bybit_liquidations")
    df = store.load("live_bybit_liquidations_BTCUSDT")
    assert df.iloc[0]["available_basis"] == "receipt"
    assert df.iloc[0]["S"] == "Buy"


def test_ingest_dry_run_writes_nothing(live_dir):
    _write_jsonl(live_dir, "binance_bookticker", [_bookticker("BTCUSDT")])
    report = live_ingest.ingest_stream(live_dir, "binance_bookticker",
                                       dry_run=True)
    assert report["datasets"]["live_binance_bookticker_BTCUSDT"]["rows"] == 1
    with pytest.raises(FileNotFoundError):
        store.load("live_binance_bookticker_BTCUSDT")


def test_ingest_unknown_stream_rejected(live_dir):
    with pytest.raises(ValueError):
        live_ingest.ingest_stream(live_dir, "nope")
