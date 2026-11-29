"""Tests for v4_system.ml_engine — ML-1 Milestone A pipeline.

All tests use SYNTHETIC data only. No real market data is loaded, no
model is trained, no experiment is run. These tests verify temporal
correctness (no look-ahead), label construction, fold purge/embargo,
and dataset contracts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from v4_system.ml_engine import features as F
from v4_system.ml_engine import labels as L
from v4_system.ml_engine import splits as S
from v4_system.ml_engine import dataset as D

UTC = "UTC"
BAR = pd.Timedelta(hours=1)


# --------------------------------------------------------------------------- #
# Synthetic data helpers
# --------------------------------------------------------------------------- #

def make_bars(start: str, n: int, base: float = 100.0,
              drift: float = 0.0, seed: int = 0) -> pd.DataFrame:
    """Deterministic synthetic 1h OHLCV bars indexed by open time (UTC)."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n, freq="1h", tz=UTC)
    rets = rng.normal(drift, 0.001, n)
    close = base * np.exp(np.cumsum(rets))
    openp = np.concatenate([[base], close[:-1]])
    high = np.maximum(openp, close) * (1 + np.abs(rng.normal(0, 0.0005, n)))
    low = np.minimum(openp, close) * (1 - np.abs(rng.normal(0, 0.0005, n)))
    vol = np.abs(rng.normal(1000, 100, n)) + 1.0
    return pd.DataFrame(
        {"open": openp, "high": high, "low": low, "close": close,
         "volume": vol}, index=idx)


def make_funding(start: str, end: str, rate: float = 0.0001,
                 step_hours: int = 8) -> pd.DataFrame:
    idx = pd.date_range(start, end, freq=f"{step_hours}h", tz=UTC)
    return pd.DataFrame({"fundingRate": rate}, index=idx)


def make_panel(n: int = 400, start: str = "2024-01-01") -> dict:
    return {a: make_bars(start, n, base=100 + i * 10, seed=i)
            for i, a in enumerate(F.ASSETS)}


# --------------------------------------------------------------------------- #
# Feature tests
# --------------------------------------------------------------------------- #

class TestFeatures:
    def test_output_index_is_decision_time(self):
        panel = make_panel(400)
        fund = make_funding("2024-01-01", "2024-01-20")
        out = F.build_features("BTCUSDT", panel["BTCUSDT"], fund, panel)
        # decision D = bar open + 1h
        assert out.index[0] == panel["BTCUSDT"].index[0] + BAR
        assert out.index.name == "decision_time"
        assert str(out.index.tz) in ("UTC", "datetime.timezone.utc")

    def test_feature_columns_deterministic(self):
        cols1 = F.feature_columns("BTCUSDT")
        cols2 = F.feature_columns("BTCUSDT")
        assert cols1 == cols2
        assert len(cols1) == len(set(cols1))
        # BTC has sentiment features; ETH has vs-BTC block
        assert "eth_ret_24h" in F.feature_columns("BTCUSDT")
        assert "ret_diff_24h" in F.feature_columns("ETHUSDT")
        assert "corr_72h" in F.feature_columns("SOLUSDT")
        # No OI features anywhere
        assert not any("oi" in c.lower() for c in cols1)

    def test_ret_1h_formula(self):
        # Simple deterministic bars: close = 100, 101, 102, ...
        n = 300
        idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz=UTC)
        close = 100.0 + np.arange(n)
        bars = pd.DataFrame(
            {"open": close - 0.5, "high": close + 1, "low": close - 1,
             "close": close, "volume": np.full(n, 100.0)}, index=idx)
        panel = {"BTCUSDT": bars}
        fund = make_funding("2024-01-01", "2024-02-01")
        out = F.build_features("BTCUSDT", bars, fund, panel)
        # ret_1h at decision D = log(close[D-1h bar] / close[D-2h bar])
        # bar opens: idx[k]; decision idx[k]+1h uses bars up to idx[k]
        k = 250
        d = idx[k] + BAR
        expected = np.log(close[k] / close[k - 1])
        assert out.loc[d, "ret_1h"] == pytest.approx(expected)

    def test_closed_bar_enforcement(self):
        """Feature at D must not see the bar opening at D (still open)."""
        panel = make_panel(400)
        fund = make_funding("2024-01-01", "2024-01-20")
        out1 = F.build_features("BTCUSDT", panel["BTCUSDT"], fund, panel)
        # Mutate ONLY the bar opening at decision time D (future bar)
        d = out1.index[300]
        bars2 = panel["BTCUSDT"].copy()
        bars2.loc[d, "close"] = bars2.loc[d, "close"] * 100  # huge spike
        out2 = F.build_features("BTCUSDT", bars2, fund, panel)
        # Feature row at D uses bars closed BEFORE D; the bar at open=D
        # is not yet closed -> row D must be identical
        pd.testing.assert_series_equal(out1.loc[d], out2.loc[d])

    def test_future_mutation_invariance(self):
        """Changing ALL data after D must not change features at D."""
        panel = make_panel(400)
        fund = make_funding("2024-01-01", "2024-01-20")
        out1 = F.build_features("ETHUSDT", panel["ETHUSDT"], fund, panel)
        d = out1.index[300]
        cutoff_open = d  # bar opening at D is the first 'future' bar
        # Mutate everything at/after cutoff_open in all panel assets
        panel2 = {}
        for a, b in panel.items():
            b2 = b.copy()
            mask = b2.index >= cutoff_open
            b2.loc[mask, "close"] = b2.loc[mask, "close"] * 3.0
            b2.loc[mask, "volume"] = b2.loc[mask, "volume"] * 7.0
            panel2[a] = b2
        out2 = F.build_features("ETHUSDT", panel2["ETHUSDT"], fund, panel2)
        # All rows <= d must be identical
        pd.testing.assert_frame_equal(out1.loc[:d], out2.loc[:d])

    def test_funding_strictly_before_decision(self):
        """A settlement exactly at D must NOT be used (spec: strictly before)."""
        n = 300
        bars = make_bars("2024-01-01", n)
        # Settlement exactly at a decision time
        d = bars.index[200] + BAR
        fund = pd.DataFrame(
            {"fundingRate": [0.5]},
            index=pd.DatetimeIndex([d], tz=UTC))
        panel = {"BTCUSDT": bars}
        out = F.build_features("BTCUSDT", bars, fund, panel)
        # At decision d, the settlement at d is excluded -> NaN (no earlier)
        assert pd.isna(out.loc[d, "funding_latest"])
        # At decision d+1h, settlement at d is strictly before -> used
        assert out.loc[d + BAR, "funding_latest"] == pytest.approx(0.5)

    def test_funding_missing_is_nan_not_zero(self):
        bars = make_bars("2024-01-01", 300)
        # Funding starts mid-series: decisions before first settlement
        # must be NaN (not zero); after it, asof carries the latest rate.
        fund = make_funding("2024-01-05", "2024-01-06")
        panel = {"BTCUSDT": bars}
        out = F.build_features("BTCUSDT", bars, fund, panel)
        early = out.index[10]   # 2024-01-01 ~11:00, before first settle
        assert pd.isna(out.loc[early, "funding_latest"])
        late = out.index[-1]
        # last settlement is carried forward (spec: 'latest settled')
        assert out.loc[late, "funding_latest"] == pytest.approx(0.0001)
        # staleness is explicit, not hidden
        assert out.loc[late, "hours_since_funding"] > 24 * 7

    def test_funding_delta_and_hours(self):
        bars = make_bars("2024-01-01", 300)
        idx = pd.date_range("2024-01-01", periods=10, freq="8h", tz=UTC)
        rates = [0.0001 * i for i in range(10)]
        fund = pd.DataFrame({"fundingRate": rates}, index=idx)
        panel = {"BTCUSDT": bars}
        out = F.build_features("BTCUSDT", bars, fund, panel)
        d = idx[9] + BAR  # decision just after last settlement
        # latest = rates[9]; lag1 = rates[8]
        assert out.loc[d, "funding_latest"] == pytest.approx(rates[9])
        assert out.loc[d, "funding_delta_1"] == pytest.approx(
            rates[9] - rates[8])
        assert out.loc[d, "hours_since_funding"] == pytest.approx(1.0)

    def test_cross_asset_alignment(self):
        """ETH features use BTC values at the same decision times."""
        panel = make_panel(400)
        fund = make_funding("2024-01-01", "2024-01-20")
        out_eth = F.build_features("ETHUSDT", panel["ETHUSDT"], fund, panel)
        out_btc = F.build_features("BTCUSDT", panel["BTCUSDT"], fund, panel)
        d = out_eth.index[350]
        # ret_diff_24h = eth_ret_24h - btc_ret_24h (log-return difference)
        # verify against direct computation on bar closes
        bars_e = panel["ETHUSDT"]["close"]
        bars_b = panel["BTCUSDT"]["close"]
        last_open = d - BAR
        e_ret = np.log(bars_e.loc[last_open] / bars_e.loc[last_open - 24 * BAR])
        b_ret = np.log(bars_b.loc[last_open] / bars_b.loc[last_open - 24 * BAR])
        assert out_eth.loc[d, "ret_diff_24h"] == pytest.approx(e_ret - b_ret)
        assert out_eth.loc[d, "btc_ret_24h"] == pytest.approx(b_ret)

    def test_cross_asset_missing_panel_gives_nan(self):
        """If BTC panel missing for ETH, vs-BTC features are NaN."""
        panel = make_panel(400)
        fund = make_funding("2024-01-01", "2024-01-20")
        panel_no_btc = {"ETHUSDT": panel["ETHUSDT"],
                        "SOLUSDT": panel["SOLUSDT"]}
        out = F.build_features("ETHUSDT", panel["ETHUSDT"], fund,
                               panel_no_btc)
        assert out["ret_diff_24h"].isna().all()
        assert out["btc_ret_24h"].isna().all()

    def test_reproducibility(self):
        panel = make_panel(400)
        fund = make_funding("2024-01-01", "2024-01-20")
        a = F.build_features("SOLUSDT", panel["SOLUSDT"], fund, panel)
        b = F.build_features("SOLUSDT", panel["SOLUSDT"], fund, panel)
        pd.testing.assert_frame_equal(a, b)

    def test_tz_naive_rejected(self):
        bars = make_bars("2024-01-01", 50)
        bars.index = bars.index.tz_localize(None)
        with pytest.raises(ValueError, match="timezone-naive"):
            F.build_features("BTCUSDT", bars, make_funding(
                "2024-01-01", "2024-01-03"), {"BTCUSDT": bars})

    def test_duplicate_timestamps_rejected(self):
        bars = make_bars("2024-01-01", 50)
        bars = pd.concat([bars, bars.iloc[[10]]])
        bars = bars[~bars.index.duplicated(keep=False)]
        # force a duplicate
        bars = pd.concat([bars, bars.iloc[[0]]]).sort_index()
        with pytest.raises(ValueError):
            F.build_features("BTCUSDT", bars, make_funding(
                "2024-01-01", "2024-01-03"), {"BTCUSDT": bars})


# --------------------------------------------------------------------------- #
# Label tests
# --------------------------------------------------------------------------- #

class TestLabels:
    def _simple_bars(self) -> pd.DataFrame:
        """10 bars, open=100+i, close=200+i (distinct values)."""
        n = 10
        idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz=UTC)
        return pd.DataFrame(
            {"open": 100.0 + np.arange(n),
             "high": 300.0 + np.arange(n),
             "low": 50.0 + np.arange(n),
             "close": 200.0 + np.arange(n),
             "volume": np.full(n, 10.0)}, index=idx)

    def test_label_formula_and_timestamps(self):
        bars = self._simple_bars()
        out = L.build_labels(bars)
        # Decision for bar i (open idx[i]) is idx[i]+1h.
        # Take i=0: D = idx[0]+1h = idx[1]
        d = bars.index[0] + BAR
        row = out.loc[d]
        # entry = open of bar t+1 = open[idx[1]] = 101
        # exit  = close of bar t+4 = close[idx[4]] = 204
        assert row["entry_open"] == pytest.approx(101.0)
        assert row["exit_close"] == pytest.approx(204.0)
        assert row["y"] == pytest.approx(np.log(204.0 / 101.0))
        assert row["entry_time"] == d
        assert row["exit_time"] == d + pd.Timedelta(hours=4)
        assert row["label_maturity"] == d + pd.Timedelta(hours=4)

    def test_label_maturity_is_d_plus_4h(self):
        bars = self._simple_bars()
        out = L.build_labels(bars)
        d = out.index[0]
        assert out.loc[d, "label_maturity"] - d == pd.Timedelta(hours=4)

    def test_incomplete_forward_window_nan(self):
        bars = self._simple_bars()  # 10 bars -> decisions for bars 0..5 valid
        out = L.build_labels(bars)
        # Last 4 decisions have no complete window
        assert out["y"].iloc[-4:].isna().all()
        # First 6 decisions valid (bars 0..5 -> need bars up to i+4 <= 9)
        assert out["y"].iloc[:6].notna().all()

    def test_missing_bar_in_window_nan(self):
        bars = self._simple_bars()
        # Remove bar index 5 -> decisions whose window includes it get NaN
        bars2 = bars.drop(bars.index[5])
        out = L.build_labels(bars2)
        # decision for bar 1 (D=idx[1]+1h=idx[2]) needs bars idx[2..5];
        # idx[5] missing -> NaN
        d = bars.index[1] + BAR
        assert pd.isna(out.loc[d, "y"])

    def test_no_label_for_future_bars(self):
        """Truncating the tail must not change labels whose full forward
        window still exists — labels never reach backward."""
        bars = self._simple_bars()          # 10 bars
        out1 = L.build_labels(bars)
        out2 = L.build_labels(bars.iloc[:-1])  # 9 bars
        # Decisions valid in BOTH: those whose window (i+1..i+4) fits in 9 bars
        # -> bar index i <= 4, i.e. first 5 decisions of out2 are non-NaN.
        valid2 = out2["y"].notna()
        common = out1.index.intersection(out2.index[valid2])
        pd.testing.assert_series_equal(out1.loc[common, "y"],
                                       out2.loc[common, "y"])

    def test_label_index_is_decision_time(self):
        bars = self._simple_bars()
        out = L.build_labels(bars)
        assert out.index.name == "decision_time"
        assert (out.index == bars.index + BAR).all()


# --------------------------------------------------------------------------- #
# Split tests
# --------------------------------------------------------------------------- #

class TestSplits:
    def _sample_df(self) -> pd.DataFrame:
        """Hourly decisions 2023-06-01 -> 2026-06-01 with maturity +4h."""
        idx = pd.date_range("2023-06-01", "2026-06-01", freq="1h", tz=UTC)
        return pd.DataFrame({
            "entry_time": idx,
            "label_maturity": idx + pd.Timedelta(hours=4),
            "y": 0.001,
        }, index=idx.rename("decision_time"))

    def test_five_folds(self):
        df = self._sample_df()
        folds = S.make_folds(df)
        assert len(folds) == 5
        assert [f.name for f in folds] == ["F1", "F2", "F3", "F4", "F5"]

    def test_chronological_no_shuffle(self):
        df = self._sample_df()
        folds = S.make_folds(df)
        f1 = folds[0]
        # train all before val_start
        assert f1.train_end < f1.val_start
        tr_idx = df.index[f1.train_mask]
        va_idx = df.index[f1.val_mask]
        assert tr_idx.max() < va_idx.min()
        # val within spec window
        assert va_idx.min() >= pd.Timestamp("2024-01-01", tz=UTC)
        assert va_idx.max() <= pd.Timestamp("2024-06-30 23:00", tz=UTC)

    def test_purge_removes_overlapping_labels(self):
        df = self._sample_df()
        folds = S.make_folds(df)
        f1 = folds[0]
        val_start = f1.val_start
        # Any train sample with maturity > val_start must be purged
        train_maturities = df.loc[f1.train_mask, "label_maturity"]
        assert (train_maturities <= val_start).all()
        # And there must be purged samples (boundary exists in data)
        assert f1.n_purged > 0

    def test_embargo_zone(self):
        df = self._sample_df()
        folds = S.make_folds(df)
        f1 = folds[0]
        # Train samples' maturity must be <= val_start - 4h
        train_mat = df.loc[f1.train_mask, "label_maturity"]
        assert (train_mat <= f1.val_start - S.EMBARGO).all()

    def test_no_immature_labels_in_train(self):
        """Every train label must mature before validation starts."""
        df = self._sample_df()
        folds = S.make_folds(df)
        for f in folds:
            mat = df.loc[f.train_mask, "label_maturity"]
            assert (mat <= f.val_start - S.EMBARGO).all()

    def test_fold_summary(self):
        df = self._sample_df()
        folds = S.make_folds(df)
        summ = S.fold_summary(folds)
        assert len(summ) == 5
        assert {"fold", "n_train", "n_val", "n_purged",
                "n_embargoed"} <= set(summ.columns)
        assert (summ["n_train"] > 0).all()
        assert (summ["n_val"] > 0).all()

    def test_deterministic(self):
        df = self._sample_df()
        a = S.make_folds(df)
        b = S.make_folds(df)
        for fa, fb in zip(a, b):
            pd.testing.assert_series_equal(fa.train_mask, fb.train_mask)
            pd.testing.assert_series_equal(fa.val_mask, fb.val_mask)

    def test_rejects_naive_index(self):
        df = self._sample_df()
        df.index = df.index.tz_localize(None)
        with pytest.raises(ValueError, match="timezone-aware"):
            S.make_folds(df)

    def test_rejects_missing_columns(self):
        df = self._sample_df().drop(columns=["label_maturity"])
        with pytest.raises(ValueError, match="label_maturity"):
            S.make_folds(df)


# --------------------------------------------------------------------------- #
# Dataset assembly tests
# --------------------------------------------------------------------------- #

class TestDataset:
    def _mock_store(self):
        panel = make_panel(400)
        fund = {a: make_funding("2024-01-01", "2024-01-20")
                for a in F.ASSETS}

        def loader(name):
            asset = name.split("_")[0]
            if name.endswith("_perp_1h"):
                return panel[asset]
            if name.endswith("_funding"):
                return fund[asset]
            raise KeyError(name)
        return loader

    def test_assemble_eth(self):
        ds = D.assemble_dataset("ETHUSDT", store_load=self._mock_store())
        assert ds.meta["data_mode"] == "event_time_only"
        assert ds.meta["pit_label"] == F.PIT_LABEL
        assert ds.meta["feature_version"] == F.FEATURE_VERSION
        assert ds.meta["n_samples"] > 0
        # features and labels aligned
        assert ds.features.index.equals(ds.labels.index)
        # no NaN in emitted samples
        assert ds.features.notna().all().all()
        assert ds.labels["y"].notna().all()
        # canonical column order
        assert list(ds.features.columns) == F.feature_columns("ETHUSDT")

    def test_assemble_btc(self):
        ds = D.assemble_dataset("BTCUSDT", store_load=self._mock_store())
        assert "eth_ret_24h" in ds.features.columns
        assert ds.meta["n_samples"] > 0

    def test_mature_label_filter(self):
        """require_mature_labels drops samples maturing after cutoff."""
        ds_all = D.assemble_dataset("BTCUSDT",
                                    store_load=self._mock_store())
        cutoff = ds_all.decision_times[100]
        ds_mat = D.assemble_dataset(
            "BTCUSDT", store_load=self._mock_store(),
            require_mature_labels=True, maturity_cutoff=cutoff)
        # all emitted labels mature by cutoff
        assert (ds_mat.labels["label_maturity"] <= cutoff).all()
        assert len(ds_mat.features) < len(ds_all.features)

    def test_feature_label_separation(self):
        """Feature frame must not contain target/future columns."""
        ds = D.assemble_dataset("SOLUSDT", store_load=self._mock_store())
        forbidden = {"y", "entry_time", "exit_time", "label_maturity",
                     "entry_open", "exit_close", "open", "high", "low",
                     "close", "volume"}
        assert not (set(ds.features.columns) & forbidden)

    def test_meta_contains_required_fields(self):
        ds = D.assemble_dataset("BTCUSDT", store_load=self._mock_store())
        for key in ("asset", "market", "timeframe", "feature_version",
                    "label_version", "data_mode", "pit_label",
                    "n_samples", "feature_columns", "input_range"):
            assert key in ds.meta


# --------------------------------------------------------------------------- #
# Integration: store interface usage
# --------------------------------------------------------------------------- #

class TestStoreIntegration:
    def test_load_market_data_calls_store(self):
        calls = []

        def fake_load(name):
            calls.append(name)
            return make_bars("2024-01-01", 10)

        D.load_market_data("BTCUSDT", fake_load)
        assert "BTCUSDT_perp_1h" in calls
        assert "BTCUSDT_funding" in calls

    def test_no_provenance_modification(self):
        """ml_engine must not import or modify provenance/pit internals."""
        import v4_system.ml_engine.dataset as ds_mod
        import inspect
        src = inspect.getsource(ds_mod)
        assert "provenance" not in src.replace("provenance.py", "")
        assert "apply_cutoff" not in src
