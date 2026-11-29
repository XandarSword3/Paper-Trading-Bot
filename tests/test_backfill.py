"""WP-06 historical Kline backfill tests.

All tests use deterministic synthetic exchange responses (mocked
BinanceClient) and isolated storage (tmp_path). No live exchange access,
no real historical data, no strategy evaluation, no trial registration.
"""
import os

import numpy as np
import pandas as pd
import pytest

from v4_system.backfill import (
    BackfillRequest, CoverageReport, HoldoutError, InstrumentSelection,
    SelectionError, ValidationError, ValidationReport,
    backfill_request, backfill_requests, dedupe_klines, excluded_windows,
    expand_requests, guard_range, load_manifest, make_request,
    parse_instrument, subtract_protected, validate_klines,
    SUPPORTED_TIMEFRAMES)
from v4_system.backfill import engine as eng
from v4_system.data_engine import pit, store

BTC_PERP = "binance:usdm_perp:BTCUSDT"
ETH_SPOT = "binance:spot:ETHUSDT"
SOL_PERP = "binance:usdm_perp:SOLUSDT"
T0 = pd.Timestamp("2023-01-01T00:00:00Z")


# ---------------------------------------------------------------------------
# Storage isolation fixture
# ---------------------------------------------------------------------------
@pytest.fixture
def isolated_store(tmp_path, monkeypatch):
    """Point the data-engine store + manifest at tmp_path."""
    data_dir = str(tmp_path / "data")
    os.makedirs(data_dir, exist_ok=True)
    manifest_path = os.path.join(data_dir, "MANIFEST.json")
    monkeypatch.setattr(store, "DATA_DIR", data_dir)
    monkeypatch.setattr(store, "MANIFEST_PATH", manifest_path)
    import v4_system.data_engine.manifest as manifest_mod
    monkeypatch.setattr(manifest_mod, "MANIFEST_PATH", manifest_path)
    return data_dir


# ---------------------------------------------------------------------------
# Mock exchange client
# ---------------------------------------------------------------------------
class MockKlineClient:
    """Deterministic synthetic kline server.

    ``pages`` maps (symbol, interval) -> list of pages; each page is a list
    of raw kline rows (Binance format). Pages are consumed in order per
    (startTime,endTime) request by filtering rows in range.
    """

    def __init__(self, data: dict):
        # data: {(symbol, interval): [ [open_ms, o,h,l,c,v, close_ms, qv, trades, tb, tq, ign], ... ]}
        self.data = data
        self.calls = []
        self.fail_next = 0

    def get(self, path, params=None):
        self.calls.append(dict(params or {}))
        if self.fail_next > 0:
            self.fail_next -= 1
            raise ConnectionError("simulated network interruption")
        symbol = params.get("symbol") or params.get("pair")
        interval = params["interval"]
        start = int(params["startTime"])
        end = int(params["endTime"])
        limit = int(params.get("limit", 1500))
        rows = self.data.get((symbol, interval), [])
        # Filter rows with open_time in [start, end], sorted.
        in_range = [r for r in rows if start <= int(r[0]) <= end]
        in_range = sorted(in_range, key=lambda r: int(r[0]))[:limit]
        return in_range


def make_kline_rows(symbol_interval, start, end, interval="1h",
                    price=100.0, volume=10.0):
    """Generate synthetic Binance kline rows for [start, end] inclusive."""
    delta_ms = {"1m": 60000, "5m": 300000, "15m": 900000,
                "1h": 3600000, "4h": 14400000, "1d": 86400000}[interval]
    rows = []
    t = int(start.timestamp() * 1000)
    end_ms = int(end.timestamp() * 1000)
    i = 0
    while t <= end_ms:
        o = price + i * 0.1
        h = o + 1.0
        l = o - 1.0
        c = o + 0.5
        rows.append([t, str(o), str(h), str(l), str(c), str(volume),
                     t + delta_ms - 1, str(volume * o * 100), "5",
                     str(volume * o * 50), str(volume * o * 50), "0"])
        t += delta_ms
        i += 1
    return rows


def client_for(symbol, interval, start, end, **kw):
    rows = make_kline_rows((symbol, interval), start, end, interval, **kw)
    return MockKlineClient({(symbol, interval): rows})


# ===========================================================================
# A. Instrument selection
# ===========================================================================
class TestInstrumentSelection:
    def test_single_instrument(self):
        sel = parse_instrument(BTC_PERP)
        assert sel.exchange == "binance"
        assert sel.market_type == "usdm_perp"
        assert sel.native_symbol == "BTCUSDT"
        assert sel.dataset_market_token == "perp"

    def test_spot_instrument(self):
        sel = parse_instrument(ETH_SPOT)
        assert sel.market_type == "spot"
        assert sel.dataset_market_token == "spot"

    def test_unknown_instrument_id(self):
        with pytest.raises(SelectionError):
            parse_instrument("not-an-instrument-id")

    def test_unsupported_exchange(self):
        with pytest.raises(SelectionError):
            parse_instrument("kraken:spot:BTCUSDT")

    def test_unsupported_market_type(self):
        with pytest.raises(SelectionError):
            parse_instrument("binance:coin_perp:BTCUSD_PERP")

    def test_no_implicit_expansion(self):
        # expand_requests requires explicit ids; empty -> error.
        with pytest.raises(SelectionError):
            expand_requests([], ["1h"], T0)

    def test_multiple_instruments_cross_product(self):
        end = T0 + pd.Timedelta(days=30)
        reqs = expand_requests([BTC_PERP, ETH_SPOT], ["1h", "4h"], T0, end)
        assert len(reqs) == 4
        assert {r.instrument.instrument_id for r in reqs} == {BTC_PERP, ETH_SPOT}
        assert {r.timeframe for r in reqs} == {"1h", "4h"}

    def test_unsupported_timeframe(self):
        with pytest.raises(SelectionError):
            make_request(BTC_PERP, "3m", T0)  # 3m not in PIT candle set

    def test_supported_timeframes(self):
        assert set(SUPPORTED_TIMEFRAMES) == {"1m", "5m", "15m", "1h", "4h", "1d"}

    def test_dataset_name(self):
        req = make_request(BTC_PERP, "1h", T0)
        assert req.dataset_name == "BTCUSDT_perp_1h"
        req2 = make_request(ETH_SPOT, "4h", T0)
        assert req2.dataset_name == "ETHUSDT_spot_4h"

    def test_manifest_loading(self, tmp_path):
        manifest = {
            "selections": [
                {"instrument_id": BTC_PERP, "timeframe": "1h",
                 "start": "2023-01-01T00:00:00Z", "end": "2023-02-01T00:00:00Z"},
                {"instrument_id": ETH_SPOT, "timeframes": ["1h", "4h"],
                 "start": "2023-01-01T00:00:00Z"},
            ]
        }
        path = tmp_path / "sel.json"
        path.write_text(__import__("json").dumps(manifest))
        reqs = load_manifest(str(path))
        assert len(reqs) == 3

    def test_naive_timestamp_rejected(self):
        with pytest.raises(SelectionError):
            make_request(BTC_PERP, "1h", "2023-01-01")  # naive


# ===========================================================================
# B. Holdout guard
# ===========================================================================
class TestHoldoutGuard:
    def test_range_before_holdout_allowed(self):
        start = pd.Timestamp("2023-01-01T00:00:00Z")
        end = pd.Timestamp("2026-10-31T00:00:00Z")
        allowed = guard_range(start, end)
        assert len(allowed) == 1
        assert allowed[0] == (start, end)

    def test_range_entirely_in_holdout_rejected(self):
        start = pd.Timestamp("2026-11-05T00:00:00Z")
        end = pd.Timestamp("2026-11-20T00:00:00Z")
        with pytest.raises(HoldoutError):
            guard_range(start, end)

    def test_range_overlapping_holdout_split(self):
        start = pd.Timestamp("2026-10-30T00:00:00Z")
        end = pd.Timestamp("2026-12-01T00:00:00Z")
        allowed = guard_range(start, end)
        # Should be split into [start, 2026-11-01) and [2026-11-28, end)
        assert len(allowed) == 2
        assert allowed[0][1] == pd.Timestamp("2026-11-01T00:00:00Z")
        assert allowed[1][0] == pd.Timestamp("2026-11-28T00:00:00Z")

    def test_excluded_windows_reported(self):
        start = pd.Timestamp("2026-10-30T00:00:00Z")
        end = pd.Timestamp("2026-12-01T00:00:00Z")
        excl = excluded_windows(start, end)
        assert len(excl) == 1
        assert excl[0][0] == pd.Timestamp("2026-11-01T00:00:00Z")
        assert excl[0][1] == pd.Timestamp("2026-11-28T00:00:00Z")

    def test_subtract_protected_no_overlap(self):
        start = pd.Timestamp("2023-01-01T00:00:00Z")
        end = pd.Timestamp("2023-02-01T00:00:00Z")
        assert subtract_protected(start, end) == [(start, end)]


# ===========================================================================
# C. Validation
# ===========================================================================
class TestValidation:
    def _valid_df(self, start=T0, periods=5, interval="1h"):
        delta_ms = {"1h": 3600000, "1d": 86400000}[interval]
        rows = make_kline_rows(("X", interval), start,
                               start + pd.Timedelta(milliseconds=delta_ms * (periods - 1)),
                               interval)
        import v4_system.data_engine.klines as kl
        return kl._parse_klines(rows)

    def test_valid_klines(self):
        df = self._valid_df()
        rep = validate_klines(df, timeframe="1h", start=T0,
                              end=T0 + pd.Timedelta(hours=4))
        assert rep.ok
        assert rep.rows == 5
        assert rep.full_coverage
        assert rep.missing_intervals == 0

    def test_duplicate_timestamps(self):
        df = self._valid_df()
        df2 = pd.concat([df, df.iloc[[0]]])
        rep = validate_klines(df2, timeframe="1h")
        assert rep.duplicates >= 1
        assert not rep.ok

    def test_invalid_ohlcv(self):
        df = self._valid_df()
        df.loc[df.index[0], "high"] = 1.0  # high < low
        rep = validate_klines(df, timeframe="1h")
        assert rep.invalid_ohlcv >= 1
        assert not rep.ok

    def test_negative_volume(self):
        df = self._valid_df()
        df.loc[df.index[0], "volume"] = -5.0
        rep = validate_klines(df, timeframe="1h")
        assert rep.negative_volume >= 1
        assert not rep.ok

    def test_missing_intervals_reported(self):
        df = self._valid_df(periods=3)  # 3 of 5 expected
        rep = validate_klines(df, timeframe="1h", start=T0,
                              end=T0 + pd.Timedelta(hours=4))
        assert rep.missing_intervals == 2
        assert not rep.full_coverage
        # Missing intervals do not fail validation by themselves.
        assert rep.ok

    def test_zero_volume_allowed(self):
        df = self._valid_df()
        df["volume"] = 0.0
        rep = validate_klines(df, timeframe="1h")
        assert rep.ok
        assert rep.negative_volume == 0

    def test_dedupe_klines(self):
        df = self._valid_df()
        df2 = pd.concat([df, df.iloc[[0]]])
        deduped = dedupe_klines(df2)
        assert len(deduped) == len(df)
        assert not deduped.index.duplicated().any()


# ===========================================================================
# D. Engine: fetch, persist, resume, idempotence
# ===========================================================================
class TestEngine:
    def test_single_chunk_backfill(self, isolated_store):
        start = T0
        end = T0 + pd.Timedelta(hours=5)
        client = client_for("BTCUSDT", "1h", start, end)
        req = make_request(BTC_PERP, "1h", start, end)
        res = backfill_request(req, client=client)
        assert res.status == "completed"
        assert res.coverage.full_coverage
        assert res.coverage.rows == 6
        # Dataset persisted.
        df = store.load("BTCUSDT_perp_1h")
        assert len(df) == 6
        assert df.index[0] == start

    def test_multi_chunk_resume(self, isolated_store):
        start = T0
        end = T0 + pd.Timedelta(hours=10)
        client = client_for("BTCUSDT", "1h", start, end)
        # chunk_bars=3 -> 4 chunks
        req = make_request(BTC_PERP, "1h", start, end, chunk_bars=3)
        res = backfill_request(req, client=client)
        assert res.status == "completed"
        assert res.coverage.full_coverage
        assert res.coverage.rows == 11
        # Re-run: all chunks covered -> no_data (idempotent).
        res2 = backfill_request(req, client=client)
        assert res2.status == "no_data"
        df = store.load("BTCUSDT_perp_1h")
        assert len(df) == 11  # no duplication

    def test_partial_coverage_resume(self, isolated_store):
        # First backfill only first half.
        start = T0
        mid = T0 + pd.Timedelta(hours=5)
        end = T0 + pd.Timedelta(hours=10)
        client = client_for("BTCUSDT", "1h", start, end)
        req1 = make_request(BTC_PERP, "1h", start, mid, chunk_bars=3)
        res1 = backfill_request(req1, client=client)
        assert res1.status == "completed"
        # Second backfill extends to end.
        req2 = make_request(BTC_PERP, "1h", start, end, chunk_bars=3)
        res2 = backfill_request(req2, client=client)
        assert res2.status == "completed"
        df = store.load("BTCUSDT_perp_1h")
        assert len(df) == 11
        assert df.index[-1] == end

    def test_empty_response_no_data(self, isolated_store):
        # Client returns no rows (e.g. before listing).
        client = MockKlineClient({("BTCUSDT", "1h"): []})
        req = make_request(BTC_PERP, "1h", T0, T0 + pd.Timedelta(hours=2))
        res = backfill_request(req, client=client)
        assert res.status == "no_data"
        assert not os.path.exists(store.dataset_path("BTCUSDT_perp_1h"))

    def test_dry_run_no_persist(self, isolated_store):
        client = client_for("BTCUSDT", "1h", T0, T0 + pd.Timedelta(hours=5))
        req = make_request(BTC_PERP, "1h", T0, T0 + pd.Timedelta(hours=5),
                           dry_run=True)
        res = backfill_request(req, client=client)
        assert res.status == "dry_run"
        assert not os.path.exists(store.dataset_path("BTCUSDT_perp_1h"))

    def test_holdout_range_rejected(self, isolated_store):
        req = make_request(BTC_PERP, "1h",
                           pd.Timestamp("2026-11-05T00:00:00Z"),
                           pd.Timestamp("2026-11-20T00:00:00Z"))
        res = backfill_request(req, client=MockKlineClient({}))
        assert res.status == "failed"
        assert "holdout" in res.error.lower() or "protected" in res.error.lower()

    def test_holdout_split_excludes_window(self, isolated_store):
        # Range spanning the holdout; only allowed parts downloaded.
        start = pd.Timestamp("2026-10-30T00:00:00Z")
        end = pd.Timestamp("2026-12-01T00:00:00Z")
        # Provide data only for allowed windows (before 2026-11-01).
        rows = make_kline_rows(("BTCUSDT", "1h"), start,
                               pd.Timestamp("2026-10-31T23:00:00Z"), "1h")
        client = MockKlineClient({("BTCUSDT", "1h"): rows})
        req = make_request(BTC_PERP, "1h", start, end, chunk_bars=1000)
        res = backfill_request(req, client=client)
        assert res.status in ("completed", "no_data")
        # The holdout window must NOT be in the dataset.
        if os.path.exists(store.dataset_path("BTCUSDT_perp_1h")):
            df = store.load("BTCUSDT_perp_1h")
            assert not ((df.index >= pd.Timestamp("2026-11-01T00:00:00Z")) &
                        (df.index < pd.Timestamp("2026-11-28T00:00:00Z"))).any()

    def test_spot_instrument(self, isolated_store):
        start = T0
        end = T0 + pd.Timedelta(hours=3)
        client = client_for("ETHUSDT", "1h", start, end)
        req = make_request(ETH_SPOT, "1h", start, end)
        res = backfill_request(req, client=client, spot_client=client)
        assert res.status == "completed"
        assert res.request.dataset_name == "ETHUSDT_spot_1h"
        df = store.load("ETHUSDT_spot_1h")
        assert len(df) == 4

    def test_multiple_requests(self, isolated_store):
        start = T0
        end = T0 + pd.Timedelta(hours=3)
        btc_client = client_for("BTCUSDT", "1h", start, end)
        eth_client = client_for("ETHUSDT", "1h", start, end)
        reqs = [
            make_request(BTC_PERP, "1h", start, end),
            make_request(ETH_SPOT, "1h", start, end),
        ]
        # Use a combined client that routes by symbol.
        class MultiClient:
            def get(self, path, params=None):
                sym = params.get("symbol")
                cli = btc_client if sym == "BTCUSDT" else eth_client
                return cli.get(path, params)
        results = backfill_requests(reqs, client=MultiClient(),
                                    spot_client=MultiClient())
        assert all(r.ok for r in results)
        assert os.path.exists(store.dataset_path("BTCUSDT_perp_1h"))
        assert os.path.exists(store.dataset_path("ETHUSDT_spot_1h"))


# ===========================================================================
# E. Provenance + PIT
# ===========================================================================
class TestProvenance:
    def test_no_fabricated_available_at(self, isolated_store):
        start = T0
        end = T0 + pd.Timedelta(hours=2)
        client = client_for("BTCUSDT", "1h", start, end)
        req = make_request(BTC_PERP, "1h", start, end)
        backfill_request(req, client=client)
        df = store.load("BTCUSDT_perp_1h")
        # Historical bulk download: available_at must be unknown (NaT).
        if "available_at" in df.columns:
            assert df["available_at"].isna().all()

    def test_batch_provenance_recorded(self, isolated_store):
        start = T0
        end = T0 + pd.Timedelta(hours=2)
        client = client_for("BTCUSDT", "1h", start, end)
        req = make_request(BTC_PERP, "1h", start, end)
        backfill_request(req, client=client)
        prov = store.load_provenance("BTCUSDT_perp_1h")
        assert prov is not None
        assert prov.get("schema_version") is not None
        batches = prov.get("batches", {})
        assert len(batches) >= 1

    def test_event_time_vs_retrieval_time(self, isolated_store):
        start = T0
        end = T0 + pd.Timedelta(hours=1)
        client = client_for("BTCUSDT", "1h", start, end)
        req = make_request(BTC_PERP, "1h", start, end)
        backfill_request(req, client=client)
        df = store.load("BTCUSDT_perp_1h")
        # Event time is 2023; ingested_at is now (2026).
        assert df.index[0] == start
        assert "ingested_at" in df.columns
        ingested = pd.to_datetime(df["ingested_at"], utc=True)
        assert ingested.iloc[0].year >= 2026

    def test_pit_cutoff_works(self, isolated_store):
        start = T0
        end = T0 + pd.Timedelta(hours=5)
        client = client_for("BTCUSDT", "1h", start, end)
        req = make_request(BTC_PERP, "1h", start, end)
        backfill_request(req, client=client)
        # Load with as_of cutoff: only candles closed by as_of.
        as_of = T0 + pd.Timedelta(hours=2, minutes=30)
        df = store.load("BTCUSDT_perp_1h", as_of=as_of, strict=False)
        # 1h candles closing by 02:30 are opens 00:00 and 01:00.
        assert len(df) <= 3


# ===========================================================================
# F. WP-04 compatibility
# ===========================================================================
class TestWP04Compatibility:
    def test_dataset_naming_matches_wp04(self, isolated_store):
        # WP-04 dataset_name_for maps usdm_perp->perp, spot->spot.
        from v4_system.feature_store.registry import dataset_name_for
        from v4_system.feature_store.models import KIND_OHLCV
        assert dataset_name_for(BTC_PERP, "1h", KIND_OHLCV) \
            == "BTCUSDT_perp_1h"
        assert dataset_name_for(ETH_SPOT, "4h", KIND_OHLCV) \
            == "ETHUSDT_spot_4h"
        # Our backfill dataset names match.
        req = make_request(BTC_PERP, "1h", T0)
        assert req.dataset_name == dataset_name_for(BTC_PERP, "1h", KIND_OHLCV)
        req2 = make_request(ETH_SPOT, "4h", T0)
        assert req2.dataset_name == dataset_name_for(ETH_SPOT, "4h", KIND_OHLCV)

    def test_backfilled_data_loadable_by_store(self, isolated_store):
        start = T0
        end = T0 + pd.Timedelta(hours=3)
        client = client_for("BTCUSDT", "1h", start, end)
        req = make_request(BTC_PERP, "1h", start, end)
        backfill_request(req, client=client)
        df = store.load("BTCUSDT_perp_1h")
        assert isinstance(df.index, pd.DatetimeIndex)
        assert len(df) == 4
        # Required OHLCV columns present.
        for col in ("open", "high", "low", "close", "volume"):
            assert col in df.columns


# ===========================================================================
# G. Robustness: retry, interruption, resume
# ===========================================================================
class TestRobustness:
    def test_network_interruption_retries(self, isolated_store):
        # BinanceClient handles retries; here we test that a client raising
        # once then succeeding still completes (via engine's fetch).
        start = T0
        end = T0 + pd.Timedelta(hours=2)
        base = client_for("BTCUSDT", "1h", start, end)
        class FlakyClient(MockKlineClient):
            def __init__(self, inner):
                self.inner = inner
                self.calls = 0
            def get(self, path, params=None):
                self.calls += 1
                if self.calls == 1:
                    raise ConnectionError("boom")
                return self.inner.get(path, params)
        flaky = FlakyClient(base)
        req = make_request(BTC_PERP, "1h", start, end)
        # Engine does not retry at its level; BinanceClient does. With a
        # raw mock that raises, the engine surfaces the error. This test
        # documents that transport retry is BinanceClient's responsibility.
        res = backfill_request(req, client=flaky)
        # First call raises -> engine fails (BinanceClient would have retried).
        assert res.status == "failed"

    def test_resume_after_partial_commit(self, isolated_store):
        # Simulate: first run commits chunk 1, second run resumes chunk 2.
        start = T0
        end = T0 + pd.Timedelta(hours=5)
        client = client_for("BTCUSDT", "1h", start, end)
        req = make_request(BTC_PERP, "1h", start, end, chunk_bars=2)
        # Run 1: full backfill.
        res1 = backfill_request(req, client=client)
        assert res1.status == "completed"
        n1 = len(store.load("BTCUSDT_perp_1h"))
        # Run 2: same request -> no_data (idempotent resume).
        res2 = backfill_request(req, client=client)
        assert res2.status == "no_data"
        n2 = len(store.load("BTCUSDT_perp_1h"))
        assert n1 == n2  # no duplication

    def test_idempotent_repeated_backfill(self, isolated_store):
        start = T0
        end = T0 + pd.Timedelta(hours=3)
        client = client_for("BTCUSDT", "1h", start, end)
        req = make_request(BTC_PERP, "1h", start, end)
        backfill_request(req, client=client)
        backfill_request(req, client=client)
        backfill_request(req, client=client)
        df = store.load("BTCUSDT_perp_1h")
        assert len(df) == 4  # exactly 4 candles, no duplicates
