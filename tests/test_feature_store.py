"""Tests for v4_system.feature_store — WP-04 shared feature store.

All tests use SYNTHETIC data only. No live exchange APIs, no real market
data, no model training, no experiments. These tests verify definition
versioning, causal correctness (no look-ahead), ML-1 parity, multi-asset /
multi-timeframe behavior, point-in-time modes, persistence/crash-safety
and online/offline parity.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from v4_system.feature_store import (
    DATA_MODE_AVAILABILITY, DATA_MODE_EVENT_TIME, FeatureDefinition,
    FeatureSet, FeatureSetMember, FeatureStore, ComputationError,
    DefinitionError, MaterializationError, build_catalog)
from v4_system.feature_store import compute as C
from v4_system.ml_engine import features as ML1

UTC = "UTC"
BAR = pd.Timedelta(hours=1)


# ---------------------------------------------------------------------------
# Synthetic data helpers
# ---------------------------------------------------------------------------

def make_bars(start="2024-01-01", n=400, base=100.0, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n, freq="1h", tz=UTC)
    rets = rng.normal(0.0, 0.001, n)
    close = base * np.exp(np.cumsum(rets))
    openp = np.concatenate([[base], close[:-1]])
    high = np.maximum(openp, close) * (1 + np.abs(rng.normal(0, 0.0005, n)))
    low = np.minimum(openp, close) * (1 - np.abs(rng.normal(0, 0.0005, n)))
    vol = np.abs(rng.normal(1000, 100, n)) + 1.0
    return pd.DataFrame(
        {"open": openp, "high": high, "low": low, "close": close,
         "volume": vol}, index=idx)


def make_funding(start="2024-01-01", end="2024-01-20", rate=0.0001,
                 step_hours=8) -> pd.DataFrame:
    idx = pd.date_range(start, end, freq=f"{step_hours}h", tz=UTC)
    return pd.DataFrame({"fundingRate": rate}, index=idx)


class Loader:
    """Synthetic data_loader: dataset_name -> DataFrame."""

    def __init__(self, bars_by_symbol, funding_by_symbol=None):
        self.bars = bars_by_symbol
        self.funding = funding_by_symbol or {}
        self.calls = []

    def __call__(self, name):
        self.calls.append(name)
        if name.endswith("_funding"):
            sym = name.split("_")[0]
            if sym in self.funding:
                return self.funding[sym]
            raise KeyError(name)
        # {SYMBOL}_{market}_{timeframe}
        sym = name.split("_")[0]
        if sym in self.bars:
            return self.bars[sym]
        raise KeyError(name)


def make_loader(symbols=("BTCUSDT", "ETHUSDT", "SOLUSDT"), n=400,
                seed=0):
    bars = {s: make_bars(seed=seed + i, base=100 + i * 10)
            for i, s in enumerate(symbols)}
    fund = {s: make_funding() for s in symbols}
    return Loader(bars, fund), bars, fund


def iid(symbol, market="usdm_perp"):
    return f"binance:{market}:{symbol}"


def pv_set(set_id="pv", members=None):
    if members is None:
        members = tuple(FeatureSetMember(feature_id=i, version=1) for i in [
            "log_return_w1", "log_return_w4", "log_return_w24",
            "log_return_w72", "log_return_w168", "close_vs_ema20",
            "close_vs_ema50", "close_vs_ema200", "ema_spread_20_50",
            "ema_spread_50_200", "rsi_14", "macd_12_26_9", "atr_14",
            "realized_vol_24", "realized_vol_168", "donchian_pos_20",
            "bollinger_pctb_20", "rel_volume_168"])
    return FeatureSet(set_id=set_id, version=1, members=members,
                      description="price/volume test set")


@pytest.fixture
def fs(tmp_path):
    loader, bars, fund = make_loader()
    store = FeatureStore(str(tmp_path / "fs"), data_loader=loader)
    store.register_catalog()
    store.register_feature_set(pv_set())
    return store


# ---------------------------------------------------------------------------
# A. Feature definitions
# ---------------------------------------------------------------------------

class TestDefinitions:
    def test_catalog_registration(self, fs):
        defs = fs.list_definitions()
        assert len(defs) > 20
        keys = {d.key for d in defs}
        assert "rsi_14@v1" in keys
        assert "log_return_w24@v1" in keys
        assert "funding_latest@v1" in keys

    def test_get_definition_by_id_and_version(self, fs):
        fd = fs.get_definition("rsi_14", 1)
        assert fd is not None
        assert fd.computer == "rsi"
        assert fd.params == {"period": 14}
        assert fd.output_fields == ("rsi_14",)

    def test_definition_immutability(self, fs):
        fd = fs.get_definition("rsi_14", 1)
        # Re-register identical -> idempotent, no error.
        with fs._backend.transaction("t"):
            fs._backend.register_definition(fd)
        # Different content under same key -> rejected.
        bad = FeatureDefinition(
            feature_id="rsi_14", version=1, description="changed",
            computer="rsi", params={"period": 14},
            output_fields=("rsi_14",))
        with pytest.raises(MaterializationError):
            with fs._backend.transaction("t2"):
                fs._backend.register_definition(bad)

    def test_invalid_definition_rejected(self):
        with pytest.raises(DefinitionError):
            FeatureDefinition(feature_id="", version=1, description="x",
                              computer="rsi", output_fields=("a",))
        with pytest.raises(DefinitionError):
            FeatureDefinition(feature_id="x", version=0, description="x",
                              computer="rsi", output_fields=("a",))
        with pytest.raises(DefinitionError):
            FeatureDefinition(feature_id="x", version=1, description="x",
                              computer="rsi", output_fields=())
        with pytest.raises(DefinitionError):
            FeatureDefinition(feature_id="x", version=1, description="x",
                              computer="rsi", output_fields=("a", "a"))

    def test_feature_set_membership_and_versioning(self, fs):
        fset = fs.get_feature_set("pv", 1)
        assert fset is not None
        assert len(fset.members) == 18
        # schema_hash deterministic
        h1 = fset.schema_hash(fs._all_definitions())
        h2 = fset.schema_hash(fs._all_definitions())
        assert h1 == h2 and len(h1) == 16

    def test_feature_set_immutable(self, fs):
        fset = fs.get_feature_set("pv", 1)
        with pytest.raises(MaterializationError):
            with fs._backend.transaction("t"):
                fs._backend.register_feature_set(
                    FeatureSet(set_id="pv", version=1,
                               members=(FeatureSetMember("rsi_14", 1),)))

    def test_feature_set_rejects_unregistered_member(self, fs):
        with pytest.raises(MaterializationError):
            fs.register_feature_set(FeatureSet(
                set_id="bad", version=1,
                members=(FeatureSetMember("nonexistent", 1),)))

    def test_unknown_computer_rejected(self):
        with pytest.raises(ComputationError):
            C.get_computer("does_not_exist")


# ---------------------------------------------------------------------------
# B. Existing feature reuse / ML-1 parity
# ---------------------------------------------------------------------------

class TestML1Parity:
    """Feature-store OHLCV features must numerically match ML-1."""

    # Map ML-1 column -> feature-store column
    MAP = {
        "ret_1h": "log_return_w1", "ret_4h": "log_return_w4",
        "ret_24h": "log_return_w24", "ret_72h": "log_return_w72",
        "ret_168h": "log_return_w168",
        "close_vs_ema20": "close_vs_ema20",
        "close_vs_ema50": "close_vs_ema50",
        "close_vs_ema200": "close_vs_ema200",
        "ema_spread_20_50": "ema_spread_20_50",
        "ema_spread_50_200": "ema_spread_50_200",
        "rsi_14": "rsi_14",
        "macd_line": "macd_line", "macd_signal": "macd_signal",
        "macd_hist": "macd_hist",
        "atr_14": "atr_14",
        "rv_24h": "realized_vol_24", "rv_168h": "realized_vol_168",
        "donchian_pos_20": "donchian_pos_20",
        "bollinger_pctb_20": "bollinger_pctb_20",
        "rel_volume_168": "rel_volume_168",
    }

    def test_price_volume_parity(self):
        loader, bars, fund = make_loader(symbols=("BTCUSDT",), n=400)
        fs = FeatureStore("/tmp/x", data_loader=loader)  # placeholder root
        # Use in-memory compute via a temp dir
        import tempfile
        fs = FeatureStore(tempfile.mkdtemp(), data_loader=loader)
        fs.register_catalog()
        fs.register_feature_set(pv_set())
        iid_btc = iid("BTCUSDT")
        fs_df = fs.compute("pv", 1, [iid_btc], "1h")
        fs_df = fs_df.set_index("decision_time").sort_index()

        # ML-1 reference
        panel = {"BTCUSDT": bars["BTCUSDT"]}
        ml1_df = ML1.build_features("BTCUSDT", bars["BTCUSDT"],
                                    fund["BTCUSDT"], panel)
        ml1_df = ml1_df.sort_index()

        common = fs_df.index.intersection(ml1_df.index)
        assert len(common) > 100
        for ml_col, fs_col in self.MAP.items():
            a = fs_df.loc[common, fs_col].astype(float)
            b = ml1_df.loc[common, ml_col].astype(float)
            # Both NaN or both equal
            both_nan = a.isna() & b.isna()
            assert (both_nan | (a == b) | (np.isclose(a, b, equal_nan=True))
                    ).all(), f"parity mismatch in {ml_col} vs {fs_col}"

    def test_cross_asset_ml1_parity(self):
        """Cross-asset features match ML-1 _cross_asset_features exactly."""
        loader, bars, fund = make_loader(symbols=("BTCUSDT", "ETHUSDT",
                                                  "SOLUSDT"), n=400)
        import tempfile
        fs = FeatureStore(tempfile.mkdtemp(), data_loader=loader)
        fs.register_catalog()
        members = tuple(FeatureSetMember(feature_id=i, version=1) for i in [
            "log_return_diff_24", "ref_log_return_24", "return_corr_72"])
        fs.register_feature_set(FeatureSet(
            set_id="cross_parity", version=1, members=members,
            params={"reference_instrument_id": iid("BTCUSDT")}))
        df = fs.compute("cross_parity", 1, [iid("ETHUSDT")], "1h")
        df = df.set_index("decision_time").sort_index()
        panel = {a: bars[a] for a in ("BTCUSDT", "ETHUSDT", "SOLUSDT")}
        ml1 = ML1.build_features("ETHUSDT", bars["ETHUSDT"],
                                 fund["ETHUSDT"], panel).sort_index()
        common = df.index.intersection(ml1.index)
        for fs_col, ml_col in [("log_return_diff_24", "ret_diff_24h"),
                               ("ref_log_return_24", "btc_ret_24h"),
                               ("return_corr_72", "corr_72h")]:
            a = df.loc[common, fs_col].astype(float)
            b = ml1.loc[common, ml_col].astype(float)
            assert (a.isna() & b.isna() | np.isclose(a, b, equal_nan=True)
                    ).all(), f"cross-asset parity mismatch {fs_col}"

    def test_funding_parity(self):
        loader, bars, fund = make_loader(symbols=("BTCUSDT",), n=300)
        import tempfile
        fs = FeatureStore(tempfile.mkdtemp(), data_loader=loader)
        fs.register_catalog()
        members = tuple(FeatureSetMember(feature_id=i, version=1) for i in [
            "funding_latest", "funding_delta_1", "funding_delta_3",
            "funding_delta_7", "funding_mean_7d", "hours_since_funding"])
        fs.register_feature_set(FeatureSet(set_id="fund", version=1,
                                           members=members))
        fs_df = fs.compute("fund", 1, [iid("BTCUSDT")], "1h")
        fs_df = fs_df.set_index("decision_time").sort_index()

        # ML-1 funding features
        decision_times = bars["BTCUSDT"].index + BAR
        ml1_fund = ML1._funding_features(fund["BTCUSDT"], decision_times)
        ml1_fund = ml1_fund.sort_index()
        common = fs_df.index.intersection(ml1_fund.index)
        pairs = [("funding_latest", "funding_latest"),
                 ("funding_delta_1", "funding_delta_1"),
                 ("funding_delta_3", "funding_delta_3"),
                 ("funding_delta_7", "funding_delta_7"),
                 ("funding_mean_7d", "funding_mean_7d"),
                 ("hours_since_funding", "hours_since_funding")]
        for fs_col, ml_col in pairs:
            a = fs_df.loc[common, fs_col].astype(float)
            b = ml1_fund.loc[common, ml_col].astype(float)
            assert (a.isna() & b.isna() | np.isclose(a, b, equal_nan=True)
                    ).all(), f"funding parity mismatch {fs_col}"


# ---------------------------------------------------------------------------
# C. Causality / look-ahead
# ---------------------------------------------------------------------------

class TestCausality:
    def test_future_mutation_invariance(self, fs):
        iid_btc = iid("BTCUSDT")
        df1 = fs.compute("pv", 1, [iid_btc], "1h")
        d = df1["decision_time"].iloc[300]
        # Mutate all bars opening at/after d (future bars).
        loader = fs._data_loader
        bars = loader("BTCUSDT_perp_1h").copy()
        mask = bars.index >= d
        bars.loc[mask, "close"] = bars.loc[mask, "close"] * 5.0
        bars.loc[mask, "volume"] = bars.loc[mask, "volume"] * 9.0
        loader.bars["BTCUSDT"] = bars
        df2 = fs.compute("pv", 1, [iid_btc], "1h")
        # Rows with decision_time <= d must be identical.
        a = df1[df1["decision_time"] <= d].reset_index(drop=True)
        b = df2[df2["decision_time"] <= d].reset_index(drop=True)
        feat_cols = [c for c in df1.columns if c not in (
            "instrument_id", "exchange", "market_type", "native_symbol",
            "decision_time", "timeframe", "data_mode", "set_id",
            "set_version", "schema_hash", "is_warmup",
            "n_features_present")]
        pd.testing.assert_frame_equal(a[feat_cols], b[feat_cols])

    def test_closed_bar_enforcement(self, fs):
        """The bar opening AT decision_time D is not yet closed at D."""
        iid_btc = iid("BTCUSDT")
        df1 = fs.compute("pv", 1, [iid_btc], "1h")
        d = df1["decision_time"].iloc[250]
        loader = fs._data_loader
        bars = loader("BTCUSDT_perp_1h").copy()
        # The bar opening at d (open time == d) closes at d+1h -> future.
        if d in bars.index:
            bars.loc[d, "close"] = bars.loc[d, "close"] * 100
            loader.bars["BTCUSDT"] = bars
            df2 = fs.compute("pv", 1, [iid_btc], "1h")
            row1 = df1[df1["decision_time"] == d].iloc[0]
            row2 = df2[df2["decision_time"] == d].iloc[0]
            feat_cols = [c for c in df1.columns if c.startswith(
                ("log_return", "rsi", "atr", "close_vs", "ema_spread",
                 "macd", "realized", "donchian", "bollinger", "rel_volume"))]
            for c in feat_cols:
                assert row1[c] == row2[c] or (
                    pd.isna(row1[c]) and pd.isna(row2[c]))

    def test_funding_strictly_before_decision(self, fs):
        iid_btc = iid("BTCUSDT")
        members = tuple(FeatureSetMember(feature_id=i, version=1)
                        for i in ["funding_latest"])
        fs.register_feature_set(FeatureSet(set_id="f1", version=1,
                                           members=members))
        # Single settlement exactly at a decision time.
        bars = fs._data_loader("BTCUSDT_perp_1h")
        d = bars.index[200] + BAR
        fs._data_loader.funding["BTCUSDT"] = pd.DataFrame(
            {"fundingRate": [0.5]}, index=pd.DatetimeIndex([d], tz=UTC))
        df = fs.compute("f1", 1, [iid_btc], "1h")
        df = df.set_index("decision_time")
        # At decision d, settlement at d excluded -> NaN.
        assert pd.isna(df.loc[d, "funding_latest"])
        # At d+1h, settlement at d is strictly before -> used.
        assert df.loc[d + BAR, "funding_latest"] == pytest.approx(0.5)

    def test_funding_missing_yields_nan_not_zero(self, fs):
        """Instruments without funding history yield NaN funding features."""
        members = tuple(FeatureSetMember(feature_id=i, version=1) for i in [
            "funding_latest", "funding_mean_7d", "hours_since_funding"])
        fs.register_feature_set(FeatureSet(set_id="fund_nan", version=1,
                                           members=members))
        # Remove funding for BTC -> loader raises -> funding=None -> NaN.
        fs._data_loader.funding.pop("BTCUSDT", None)
        df = fs.compute("fund_nan", 1, [iid("BTCUSDT")], "1h")
        assert df["funding_latest"].isna().all()
        assert df["funding_mean_7d"].isna().all()
        assert df["hours_since_funding"].isna().all()
        # Not zero, not fabricated.
        assert (df["funding_latest"] != 0).all() or df["funding_latest"].isna().all()

    def test_warmup_nan_not_fabricated(self, fs):
        iid_btc = iid("BTCUSDT")
        df = fs.compute("pv", 1, [iid_btc], "1h")
        # ema200 needs 200 bars; early rows must be NaN, not zero.
        early = df.iloc[50]
        assert pd.isna(early["close_vs_ema200"])
        assert early["is_warmup"] is True or early["n_features_present"] < len(
            [c for c in df.columns if c not in (
                "instrument_id", "exchange", "market_type", "native_symbol",
                "decision_time", "timeframe", "data_mode", "set_id",
                "set_version", "schema_hash", "is_warmup",
                "n_features_present")])


# ---------------------------------------------------------------------------
# D. Multi-asset / multi-timeframe
# ---------------------------------------------------------------------------

class TestMultiAssetTimeframe:
    def test_multiple_instruments_no_hardcoding(self, fs):
        ids = [iid("BTCUSDT"), iid("ETHUSDT"), iid("SOLUSDT"),
               iid("DOGEUSDT")]
        # Add DOGE bars to loader.
        fs._data_loader.bars["DOGEUSDT"] = make_bars(seed=99, base=5.0)
        fs._data_loader.funding["DOGEUSDT"] = make_funding()
        df = fs.compute("pv", 1, ids, "1h")
        assert set(df["instrument_id"].unique()) == set(ids)
        # Each instrument has its own rows.
        for i in ids:
            assert (df["instrument_id"] == i).sum() > 0

    def test_spot_and_perp_distinct(self, fs):
        ids = [iid("BTCUSDT", "usdm_perp"), iid("BTCUSDT", "spot")]
        fs._data_loader.bars["BTCUSDT"] = make_bars(seed=1)
        df = fs.compute("pv", 1, ids, "1h")
        assert set(df["instrument_id"].unique()) == set(ids)
        # market_type column distinguishes them.
        assert set(df["market_type"].unique()) == {"usdm_perp", "spot"}

    def test_multiple_timeframes(self, fs):
        # 5m bars: resample 1h -> 5m is not trivial; instead use 1h and 4h
        # by providing 4h bars directly.
        bars_4h = make_bars(start="2024-01-01", n=100, seed=5)
        bars_4h.index = bars_4h.index.floor("4h")
        # Make contiguous 4h bars.
        idx4 = pd.date_range("2024-01-01", periods=100, freq="4h", tz=UTC)
        bars_4h.index = idx4
        fs._data_loader.bars["BTCUSDT_4h"] = bars_4h  # not used; loader keys by symbol
        # The loader returns same bars regardless of timeframe; for this
        # test we just verify timeframe is recorded and decision_times
        # use the 4h delta. Provide a dedicated loader.
        import tempfile
        loader = Loader({"BTCUSDT": bars_4h}, {"BTCUSDT": make_funding()})
        fs2 = FeatureStore(tempfile.mkdtemp(), data_loader=loader)
        fs2.register_catalog()
        fs2.register_feature_set(pv_set())
        df = fs2.compute("pv", 1, [iid("BTCUSDT")], "4h")
        assert (df["timeframe"] == "4h").all()
        # decision_time = bar_open + 4h
        assert df["decision_time"].iloc[0] == idx4[0] + pd.Timedelta(hours=4)

    def test_missing_reference_explicit(self, fs):
        members = tuple(FeatureSetMember(feature_id=i, version=1) for i in [
            "log_return_diff_24"])
        fs.register_feature_set(FeatureSet(
            set_id="cross", version=1, members=members,
            params={"reference_instrument_id": iid("BTCUSDT")}))
        # ETH with BTC reference present.
        df = fs.compute("cross", 1, [iid("ETHUSDT")], "1h")
        assert "log_return_diff_24" in df.columns
        assert df["log_return_diff_24"].notna().sum() > 0
        # Missing reference -> explicit error, not silent NaN fabrication.
        fs.register_feature_set(FeatureSet(
            set_id="cross_bad", version=1, members=members,
            params={"reference_instrument_id": iid("NONEXISTENT")}))
        with pytest.raises(ComputationError):
            fs.compute("cross_bad", 1, [iid("ETHUSDT")], "1h")

    def test_canonical_schema_consistent_across_assets(self, fs):
        ids = [iid("BTCUSDT"), iid("ETHUSDT")]
        df = fs.compute("pv", 1, ids, "1h")
        # Same feature columns for every instrument.
        for i in ids:
            sub = df[df["instrument_id"] == i]
            feat_cols = [c for c in df.columns if c not in (
                "instrument_id", "exchange", "market_type",
                "native_symbol", "decision_time", "timeframe",
                "data_mode", "set_id", "set_version", "schema_hash",
                "is_warmup", "n_features_present")]
            assert list(sub.columns) == list(df.columns)
            assert set(sub[feat_cols].columns) == set(feat_cols)


# ---------------------------------------------------------------------------
# E. Point-in-time and provenance
# ---------------------------------------------------------------------------

class TestPIT:
    def test_event_time_mode_labeled(self, fs):
        bid = fs.materialize("pv", 1, [iid("BTCUSDT")], "1h")
        res = fs.get_features("pv", 1, [iid("BTCUSDT")],
                              pd.Timestamp("2024-01-10", tz=UTC), "1h",
                              mode=DATA_MODE_EVENT_TIME)
        assert res.data_mode == DATA_MODE_EVENT_TIME
        assert "EVENT-TIME" in res.pit_label
        assert any("availability unknown" in l for l in res.limitations)

    def test_no_future_rows(self, fs):
        fs.materialize("pv", 1, [iid("BTCUSDT")], "1h")
        as_of = pd.Timestamp("2024-01-10", tz=UTC)
        res = fs.get_features("pv", 1, [iid("BTCUSDT")], as_of, "1h")
        assert (pd.to_datetime(res.data["decision_time"], utc=True)
                <= as_of).all()

    def test_availability_mode_fail_closed_on_event_time_batch(self, fs):
        fs.materialize("pv", 1, [iid("BTCUSDT")], "1h",
                       data_mode=DATA_MODE_EVENT_TIME)
        res = fs.get_features("pv", 1, [iid("BTCUSDT")],
                              pd.Timestamp("2024-01-10", tz=UTC), "1h",
                              mode=DATA_MODE_AVAILABILITY)
        # Event-time-only materialization cannot satisfy availability query.
        assert len(res.data) == 0
        assert any("fail closed" in l for l in res.limitations)

    def test_availability_mode_requires_as_of(self, fs):
        with pytest.raises(ComputationError):
            fs.compute("pv", 1, [iid("BTCUSDT")], "1h",
                       data_mode=DATA_MODE_AVAILABILITY, as_of=None)

    def test_no_fabricated_available_at(self, fs):
        bid = fs.materialize("pv", 1, [iid("BTCUSDT")], "1h")
        df = fs._backend.load_materialization(bid)
        # Materialized feature rows must NOT carry a canonical available_at.
        assert "available_at" not in df.columns
        # They carry materialized_at (computation time) instead.
        assert "materialized_at" not in df.columns  # in manifest, not rows
        rec = fs._backend.get_materialization(bid)
        assert rec.materialized_at is not None

    def test_lineage_survives_reload(self, fs):
        bid = fs.materialize("pv", 1, [iid("BTCUSDT"), iid("ETHUSDT")], "1h")
        rec = fs._backend.get_materialization(bid)
        assert set(rec.instruments) == {iid("BTCUSDT"), iid("ETHUSDT")}
        assert rec.lineage["set_id"] == "pv"
        assert rec.lineage["timeframe"] == "1h"
        assert rec.lineage["member_keys"]
        # Reload backend and re-read.
        fs._backend.reload()
        rec2 = fs._backend.get_materialization(bid)
        assert rec2.batch_id == bid
        assert rec2.sha256 == rec.sha256


# ---------------------------------------------------------------------------
# F. Persistence
# ---------------------------------------------------------------------------

class TestPersistence:
    def test_parquet_roundtrip_and_manifest(self, fs):
        bid = fs.materialize("pv", 1, [iid("BTCUSDT")], "1h")
        df = fs._backend.load_materialization(bid)
        assert len(df) > 0
        assert "rsi_14" in df.columns
        rec = fs._backend.get_materialization(bid)
        assert rec.rows == len(df)
        assert len(rec.sha256) == 64

    def test_append_only_multiple_materializations(self, fs):
        b1 = fs.materialize("pv", 1, [iid("BTCUSDT")], "1h",
                            start="2024-01-01", end="2024-01-05")
        b2 = fs.materialize("pv", 1, [iid("BTCUSDT")], "1h",
                            start="2024-01-06", end="2024-01-10")
        assert b1 != b2
        recs = fs._backend.list_materializations("pv")
        assert len(recs) == 2
        # Both files exist and are distinct.
        assert fs._backend.get_materialization(b1).path != \
            fs._backend.get_materialization(b2).path

    def test_idempotent_definition_registration(self, fs):
        fd = fs.get_definition("rsi_14", 1)
        n_before = len(fs._backend._manifest["definitions"])
        with fs._backend.transaction("t"):
            fs._backend.register_definition(fd)
            fs._backend.register_definition(fd)
        assert len(fs._backend._manifest["definitions"]) == n_before

    def test_crash_before_manifest_publish_leaves_orphan(self, fs,
                                                         monkeypatch):
        # Simulate crash after parquet write but before manifest commit.
        real_commit = fs._backend.commit_materialization
        def flaky(df, rec):
            # Write the file but do NOT register in manifest.
            import uuid as _uuid
            path = fs._backend._batch_path(rec.batch_id)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            df.to_parquet(path, index=False)
            raise RuntimeError("simulated crash before manifest")
        monkeypatch.setattr(fs._backend, "commit_materialization", flaky)
        with pytest.raises(RuntimeError):
            fs.materialize("pv", 1, [iid("BTCUSDT")], "1h")
        monkeypatch.undo()
        # The orphan file exists but is NOT in the manifest.
        orphans = fs._backend.orphaned_files()
        assert len(orphans) == 1
        # Cleanup removes it.
        fs._backend.cleanup_orphans()
        assert fs._backend.orphaned_files() == []

    def test_corrupt_file_rejected(self, fs):
        bid = fs.materialize("pv", 1, [iid("BTCUSDT")], "1h")
        path = os.path.join(fs.root, fs._backend.get_materialization(bid).path)
        # Corrupt the file.
        with open(path, "r+b") as f:
            f.seek(0)
            f.write(b"CORRUPT")
        with pytest.raises(MaterializationError):
            fs._backend.load_materialization(bid)

    def test_integrity_after_reopen(self, fs):
        fs.materialize("pv", 1, [iid("BTCUSDT")], "1h")
        assert fs.verify_integrity()["ok"] is True
        # Reopen.
        fs2 = FeatureStore(fs.root, data_loader=fs._data_loader)
        assert fs2.verify_integrity()["ok"] is True

    def test_no_sqlite_duckdb(self):
        import v4_system.feature_store as pkg
        import pathlib
        root = pathlib.Path(pkg.__file__).parent
        for py in root.glob("*.py"):
            src = py.read_text(encoding="utf-8")
            assert "import sqlite3" not in src
            assert "import duckdb" not in src
            assert "sqlite3.connect" not in src


# ---------------------------------------------------------------------------
# G. Online/offline parity foundation
# ---------------------------------------------------------------------------

class TestOnlineOfflineParity:
    def test_incremental_equals_batch(self):
        """Computing on truncated history then extending gives identical
        values for shared decision_times (same definition, same logic)."""
        loader, bars, fund = make_loader(symbols=("BTCUSDT",), n=400)
        import tempfile
        fs = FeatureStore(tempfile.mkdtemp(), data_loader=loader)
        fs.register_catalog()
        fs.register_feature_set(pv_set())
        iid_btc = iid("BTCUSDT")
        # Batch: full history.
        full = fs.compute("pv", 1, [iid_btc], "1h")
        # Incremental: only first 250 bars available.
        bars_trunc = bars["BTCUSDT"].iloc[:250].copy()
        loader_inc = Loader({"BTCUSDT": bars_trunc},
                            {"BTCUSDT": fund["BTCUSDT"]})
        fs_inc = FeatureStore(tempfile.mkdtemp(), data_loader=loader_inc)
        fs_inc.register_catalog()
        fs_inc.register_feature_set(pv_set())
        inc = fs_inc.compute("pv", 1, [iid_btc], "1h")
        # Shared decision_times must have identical feature values.
        feat_cols = [c for c in full.columns if c not in (
            "instrument_id", "exchange", "market_type", "native_symbol",
            "decision_time", "timeframe", "data_mode", "set_id",
            "set_version", "schema_hash", "is_warmup",
            "n_features_present")]
        merged = full.merge(inc, on="decision_time", suffixes=("_f", "_i"))
        assert len(merged) == len(inc)
        for c in feat_cols:
            a = merged[f"{c}_f"].astype(float)
            b = merged[f"{c}_i"].astype(float)
            assert (a.isna() & b.isna() | np.isclose(a, b, equal_nan=True)
                    ).all(), f"incremental/batch mismatch in {c}"

    def test_same_definition_both_paths(self, fs):
        """compute() and materialize()+get_features() use the same defs."""
        iid_btc = iid("BTCUSDT")
        direct = fs.compute("pv", 1, [iid_btc], "1h")
        fs.materialize("pv", 1, [iid_btc], "1h")
        res = fs.get_features("pv", 1, [iid_btc],
                              pd.Timestamp("2024-02-01", tz=UTC), "1h")
        # The materialized rows for a given decision_time match direct compute.
        d = direct["decision_time"].iloc[300]
        row_direct = direct[direct["decision_time"] == d].iloc[0]
        row_mat = res.data[res.data["decision_time"] == d]
        if len(row_mat):
            row_mat = row_mat.iloc[0]
            assert row_direct["rsi_14"] == row_mat["rsi_14"] or (
                pd.isna(row_direct["rsi_14"]) and pd.isna(row_mat["rsi_14"]))
