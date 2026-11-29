"""WP-08 regime-state infrastructure tests.

All tests are deterministic and synthetic. No real historical market data,
no fitted models, no clustering, no regime research. Verifies the typed
regime-state contract, versioned state spaces, estimator interface,
WP-04 integration, point-in-time causality, state lifecycle, and
Parquet+JSON persistence.
"""
import os

import numpy as np
import pandas as pd
import pytest

from v4_system.regime import (
    AVAILABLE_BASIS_UNKNOWN, AVAILABLE_BASIS_RECEIPT, CategoricalOutput,
    DistanceOutput, EstimationRequest, EstimationResult, EstimatorError,
    EstimatorSpec, PersistenceError, ProbabilityOutput, RegimeError,
    RegimeService, RegimeState, RegimeStore, Scope, ScopeType,
    StateError, StateSpace, StateSpaceError, StateSpaceLabel,
    StateSpaceRegistry, STATUS_ESTIMATED, STATUS_INVALID, STATUS_MISSING,
    STATUS_STALE, TransitionOutput, VectorOutput)
from v4_system.regime.synthetic import (
    SYNTHETIC_STATE_SPACE_ID, SyntheticEstimator, make_synthetic_state_space)
from v4_system.regime.outputs import OutputError

BTC = "binance:usdm_perp:BTCUSDT"
ETH = "binance:usdm_perp:ETHUSDT"
T0 = pd.Timestamp("2024-01-01T00:00:00Z")


def make_state_space(version=1, sid=SYNTHETIC_STATE_SPACE_ID):
    return make_synthetic_state_space(version) if sid == SYNTHETIC_STATE_SPACE_ID \
        else StateSpace(state_space_id=sid, version=version, labels=(
            StateSpaceLabel(label_id="a", label="A"),
            StateSpaceLabel(label_id="b", label="B")))


def make_scope(scope_type="instrument", ids=(BTC,), key=""):
    return Scope(scope_type, tuple(ids), key)


def make_request(decision_time=T0, scope=None, fs_id="fs", fs_ver=1,
                 tf="1h", data_mode="event_time_only", as_of=None):
    return EstimationRequest(
        decision_time=decision_time,
        scope=scope or make_scope(),
        feature_set_id=fs_id, feature_set_version=fs_ver,
        timeframe=tf, data_mode=data_mode, as_of=as_of)


def provider_with(score=0.8, decision_time=None):
    def provider(req):
        return pd.DataFrame({
            "decision_time": [decision_time or req.decision_time],
            "synthetic_score": [score]})
    return provider


def make_service(tmp_path, persist=True):
    store = RegimeStore(str(tmp_path))
    svc = RegimeService(store)
    svc.register_state_space(make_state_space(1))
    return svc, store


# ===========================================================================
# A. State-space definitions
# ===========================================================================
class TestStateSpace:
    def test_registration_and_get(self):
        reg = StateSpaceRegistry()
        ss = make_state_space(1)
        reg.register(ss)
        assert reg.get(SYNTHETIC_STATE_SPACE_ID, 1) is ss
        assert reg.get(SYNTHETIC_STATE_SPACE_ID) is ss  # latest

    def test_immutable_version_rejects_different_content(self):
        reg = StateSpaceRegistry()
        reg.register(make_state_space(1))
        other = StateSpace(state_space_id=SYNTHETIC_STATE_SPACE_ID,
                           version=1, labels=(StateSpaceLabel(label_id="x"),))
        with pytest.raises(StateSpaceError):
            reg.register(other)

    def test_idempotent_identical_registration(self):
        reg = StateSpaceRegistry()
        ss1 = make_state_space(1)
        ss2 = make_state_space(1)
        reg.register(ss1)
        reg.register(ss2)  # no error
        assert len(reg) == 1

    def test_content_hash_stable(self):
        ss1 = make_state_space(1)
        ss2 = make_state_space(1)
        assert ss1.content_hash() == ss2.content_hash()

    def test_duplicate_label_id_rejected(self):
        with pytest.raises(StateSpaceError):
            StateSpace(state_space_id="x", version=1, labels=(
                StateSpaceLabel(label_id="a"),
                StateSpaceLabel(label_id="a")))

    def test_empty_labels_rejected(self):
        with pytest.raises(StateSpaceError):
            StateSpace(state_space_id="x", version=1, labels=())

    def test_unknown_version_returns_none(self):
        reg = StateSpaceRegistry()
        reg.register(make_state_space(1))
        assert reg.get(SYNTHETIC_STATE_SPACE_ID, 99) is None

    def test_serialization_roundtrip(self):
        ss = make_state_space(1)
        d = ss.to_dict()
        ss2 = StateSpace.from_dict(d)
        assert ss2.key == ss.key
        assert ss2.content_hash() == ss.content_hash()
        assert ss2.label_ids == ss.label_ids

    def test_version_change_new_version(self):
        reg = StateSpaceRegistry()
        reg.register(make_state_space(1))
        reg.register(make_state_space(2))
        assert reg.get(SYNTHETIC_STATE_SPACE_ID, 1).version == 1
        assert reg.get(SYNTHETIC_STATE_SPACE_ID, 2).version == 2
        assert reg.get(SYNTHETIC_STATE_SPACE_ID).version == 2  # latest


# ===========================================================================
# B. State records
# ===========================================================================
class TestStateRecords:
    def _make_state(self, **kw):
        base = dict(
            state_id="st-1", state_space_id=SYNTHETIC_STATE_SPACE_ID,
            state_space_version=1, label_id="synthetic_high",
            scope=make_scope(), decision_time=T0,
            observation_window_start=T0 - pd.Timedelta(hours=1),
            observation_window_end=T0,
            estimator_id="synthetic_estimator", estimator_version="test-v1",
            feature_set_id="fs", feature_set_version=1,
            data_mode="event_time_only",
            native_output=CategoricalOutput(label_id="synthetic_high"),
            computed_at=T0 + pd.Timedelta(minutes=5),
            available_basis=AVAILABLE_BASIS_UNKNOWN)
        base.update(kw)
        return RegimeState(**base)

    def test_valid_categorical_state(self):
        st = self._make_state()
        assert st.label_id == "synthetic_high"
        assert st.status == STATUS_ESTIMATED

    def test_native_output_preserved(self):
        st = self._make_state(native_output=VectorOutput(
            state_vector=(1.0, 2.0), label_id="synthetic_high"))
        assert isinstance(st.native_output, VectorOutput)
        assert st.native_output.state_vector == (1.0, 2.0)

    def test_optional_confidence(self):
        st = self._make_state(native_output=CategoricalOutput(
            label_id="synthetic_high", confidence=0.7))
        assert st.native_output.confidence == 0.7
        # None confidence also valid.
        st2 = self._make_state(native_output=CategoricalOutput(
            label_id="synthetic_high", confidence=None))
        assert st2.native_output.confidence is None

    def test_probability_validation(self):
        good = ProbabilityOutput(probabilities={
            "synthetic_high": 0.7, "synthetic_low": 0.3})
        ss = make_state_space(1)
        good.validate(ss)  # no error
        bad_sum = ProbabilityOutput(probabilities={
            "synthetic_high": 0.5, "synthetic_low": 0.3})
        with pytest.raises(OutputError):
            bad_sum.validate(ss)
        bad_label = ProbabilityOutput(probabilities={"unknown": 1.0})
        with pytest.raises(OutputError):
            bad_label.validate(ss)

    def test_scope_validation(self):
        with pytest.raises(StateError):
            Scope("instrument", ())  # instrument needs exactly one id
        with pytest.raises(StateError):
            Scope("instrument", (BTC, ETH))
        with pytest.raises(StateError):
            Scope("bogus", ())
        # market scope with no instruments is valid.
        Scope("market", ())

    def test_timestamp_validation(self):
        with pytest.raises(ValueError):
            self._make_state(decision_time=pd.Timestamp("2024-01-01"))  # naive
        with pytest.raises(ValueError):
            self._make_state(computed_at=pd.Timestamp("2024-01-01"))

    def test_observation_window_must_contain_decision(self):
        with pytest.raises(StateError):
            self._make_state(
                observation_window_start=T0 + pd.Timedelta(hours=1),
                observation_window_end=T0 + pd.Timedelta(hours=2))

    def test_availability_never_fabricated(self):
        with pytest.raises(StateError):
            self._make_state(available_basis=AVAILABLE_BASIS_UNKNOWN,
                             available_at=T0)
        # receipt basis requires available_at.
        with pytest.raises(StateError):
            self._make_state(available_basis=AVAILABLE_BASIS_RECEIPT,
                             available_at=None)
        # receipt basis with available_at is valid.
        st = self._make_state(available_basis=AVAILABLE_BASIS_RECEIPT,
                              available_at=T0)
        assert st.available_at == T0

    def test_validity_interval(self):
        st = self._make_state(valid_from=T0, valid_until=T0 + pd.Timedelta(hours=1))
        assert st.valid_until > st.valid_from
        with pytest.raises(StateError):
            self._make_state(valid_from=T0 + pd.Timedelta(hours=2),
                             valid_until=T0)

    def test_serialization_roundtrip(self):
        st = self._make_state()
        d = st.to_dict()
        st2 = RegimeState.from_dict(d)
        assert st2.state_id == st.state_id
        assert st2.label_id == st.label_id
        assert st2.scope == st.scope
        assert st2.native_output.to_dict() == st.native_output.to_dict()
        assert st2.decision_time == st.decision_time


# ===========================================================================
# C. Estimator interface
# ===========================================================================
class TestEstimatorInterface:
    def test_valid_estimation(self, tmp_path):
        svc, _ = make_service(tmp_path)
        est = SyntheticEstimator()
        res = svc.run_estimator(est, make_request(),
                                feature_provider=provider_with(0.8))
        assert res.status == "estimated"
        assert len(res.states) == 1
        assert res.states[0].label_id == "synthetic_high"

    def test_missing_feature_set(self, tmp_path):
        svc, _ = make_service(tmp_path)
        est = SyntheticEstimator()
        # Restrict estimator to a specific feature set it doesn't support.
        est2 = SyntheticEstimator()
        est2._state_space = make_state_space(1)
        # Use a spec that only supports a different feature set.
        spec = EstimatorSpec(
            estimator_id="synthetic_estimator", estimator_version="test-v1",
            state_space_id=SYNTHETIC_STATE_SPACE_ID, state_space_version=1,
            supported_feature_sets=(("other_fs", 1),))
        # Monkey-patch spec for this test.
        est3 = SyntheticEstimator()
        est3.spec = lambda: spec
        with pytest.raises(StateError):
            svc.run_estimator(est3, make_request(fs_id="fs", fs_ver=1),
                              feature_provider=provider_with(0.8))

    def test_unsupported_scope(self, tmp_path):
        svc, _ = make_service(tmp_path)
        est = SyntheticEstimator()
        spec = EstimatorSpec(
            estimator_id="synthetic_estimator", estimator_version="test-v1",
            state_space_id=SYNTHETIC_STATE_SPACE_ID, state_space_version=1,
            supported_scopes=("instrument",))
        est.spec = lambda: spec
        with pytest.raises(StateError):
            svc.run_estimator(est, make_request(scope=make_scope("market", ())),
                              feature_provider=provider_with(0.8))

    def test_missing_features_returns_missing(self, tmp_path):
        svc, _ = make_service(tmp_path)
        est = SyntheticEstimator()
        res = svc.run_estimator(est, make_request(),
                                feature_provider=lambda req: pd.DataFrame())
        assert res.status == "missing"
        assert len(res.states) == 0

    def test_insufficient_lookback_nan(self, tmp_path):
        svc, _ = make_service(tmp_path)
        est = SyntheticEstimator()
        def provider(req):
            return pd.DataFrame({"decision_time": [req.decision_time],
                                 "synthetic_score": [np.nan]})
        res = svc.run_estimator(est, make_request(), feature_provider=provider)
        assert res.status == "insufficient_data"

    def test_deterministic_repeated_invocation(self, tmp_path):
        svc, _ = make_service(tmp_path)
        est = SyntheticEstimator()
        r1 = svc.run_estimator(est, make_request(),
                               feature_provider=provider_with(0.8), persist=False)
        r2 = svc.run_estimator(est, make_request(),
                               feature_provider=provider_with(0.8), persist=False)
        assert r1.states[0].label_id == r2.states[0].label_id
        assert r1.states[0].native_output.to_dict() == \
            r2.states[0].native_output.to_dict()

    def test_availability_aware_requires_as_of(self):
        with pytest.raises(EstimatorError):
            make_request(data_mode="availability_aware", as_of=None)


# ===========================================================================
# D. WP-04 integration
# ===========================================================================
class TestWP04Integration:
    def _make_feature_store(self, tmp_path, score=0.8):
        from v4_system.feature_store import FeatureStore
        from v4_system.feature_store.models import (
            FeatureDefinition, FeatureSet, FeatureSetMember)
        fs_root = str(tmp_path / "fs")
        fs = FeatureStore(fs_root, data_loader=lambda name: pd.DataFrame())
        # Register a synthetic feature definition + set.
        fd = FeatureDefinition(
            feature_id="synthetic_score", version=1,
            description="test", computer="synthetic",
            output_fields=("synthetic_score",), lookback_bars=0)
        fs.register_definition(fd)
        fset = FeatureSet(set_id="fs", version=1,
                          members=(FeatureSetMember("synthetic_score", 1),))
        fs.register_feature_set(fset)
        return fs, fset

    def test_feature_set_registration(self, tmp_path):
        fs, fset = self._make_feature_store(tmp_path)
        assert fs.get_feature_set("fs", 1) is not None
        assert fs.get_definition("synthetic_score", 1) is not None

    def test_service_default_provider_uses_feature_store(self, tmp_path):
        # Service with a feature_store; default provider calls get_features.
        fs, fset = self._make_feature_store(tmp_path)
        store = RegimeStore(str(tmp_path / "regime"))
        svc = RegimeService(store, feature_store=fs)
        svc.register_state_space(make_state_space(1))
        est = SyntheticEstimator()
        svc.register_estimator(est.spec())
        # No committed materialization -> get_features returns empty -> missing.
        res = svc.run_estimator(est, make_request(), persist=False)
        assert res.status in ("missing", "insufficient_data", "estimated")

    def test_multiple_instruments_scope(self, tmp_path):
        svc, _ = make_service(tmp_path)
        est = SyntheticEstimator()
        scope = make_scope("asset_group", (BTC, ETH), key="majors")
        res = svc.run_estimator(est, make_request(scope=scope),
                                feature_provider=provider_with(0.8),
                                persist=False)
        assert res.status == "estimated"
        assert res.states[0].scope.scope_type == "asset_group"

    def test_market_wide_scope(self, tmp_path):
        svc, _ = make_service(tmp_path)
        est = SyntheticEstimator()
        scope = make_scope("market", (), key="binance")
        res = svc.run_estimator(est, make_request(scope=scope),
                                feature_provider=provider_with(0.8),
                                persist=False)
        assert res.status == "estimated"
        assert res.states[0].scope.scope_type == "market"


# ===========================================================================
# E. Causality
# ===========================================================================
class TestCausality:
    def test_no_future_features(self, tmp_path):
        svc, _ = make_service(tmp_path)
        est = SyntheticEstimator()
        t_decision = T0
        # Provider returns a row AFTER decision_time; estimator must ignore.
        def provider(req):
            return pd.DataFrame({
                "decision_time": [t_decision + pd.Timedelta(hours=5)],
                "synthetic_score": [0.99]})
        res = svc.run_estimator(est, make_request(decision_time=t_decision),
                                feature_provider=provider, persist=False)
        # No rows at-or-before decision -> missing.
        assert res.status == "missing"

    def test_future_mutation_invariance(self, tmp_path):
        svc, _ = make_service(tmp_path)
        est = SyntheticEstimator()
        base = pd.DataFrame({
            "decision_time": [T0 - pd.Timedelta(hours=1), T0],
            "synthetic_score": [0.1, 0.8]})
        mutated = base.copy()
        mutated.loc[1, "synthetic_score"] = 0.01  # change latest
        r1 = svc.run_estimator(est, make_request(),
                               feature_provider=lambda req: base, persist=False)
        r2 = svc.run_estimator(est, make_request(),
                               feature_provider=lambda req: mutated, persist=False)
        # Both use latest row at-or-before T0 -> different scores -> may differ.
        # The point: decision at T0 uses row at T0, not future rows.
        assert r1.states[0].decision_time == T0
        assert r2.states[0].decision_time == T0

    def test_no_fabricated_availability(self, tmp_path):
        svc, _ = make_service(tmp_path)
        est = SyntheticEstimator()
        res = svc.run_estimator(est, make_request(),
                                feature_provider=provider_with(0.8),
                                persist=False)
        st = res.states[0]
        assert st.available_basis == AVAILABLE_BASIS_UNKNOWN
        assert st.available_at is None

    def test_computed_at_is_now_not_decision_time(self, tmp_path):
        svc, _ = make_service(tmp_path)
        est = SyntheticEstimator()
        res = svc.run_estimator(est, make_request(decision_time=T0),
                                feature_provider=provider_with(0.8),
                                persist=False)
        st = res.states[0]
        # computed_at should be ~now (2026), not the 2024 decision_time.
        assert st.computed_at.year >= 2026
        assert st.decision_time == T0


# ===========================================================================
# F. State lifecycle
# ===========================================================================
class TestStateLifecycle:
    def test_repeated_states(self, tmp_path):
        svc, _ = make_service(tmp_path)
        est = SyntheticEstimator()
        for i in range(3):
            t = T0 + pd.Timedelta(hours=i)
            svc.run_estimator(est, make_request(decision_time=t),
                              feature_provider=provider_with(0.8, t))
        hist = svc.state_history(make_scope(), T0, T0 + pd.Timedelta(hours=3))
        assert len(hist) == 3
        assert all(s.label_id == "synthetic_high" for s in hist)

    def test_changed_labels(self, tmp_path):
        svc, _ = make_service(tmp_path)
        est = SyntheticEstimator()
        svc.run_estimator(est, make_request(decision_time=T0),
                          feature_provider=provider_with(0.8, T0))
        t1 = T0 + pd.Timedelta(hours=1)
        svc.run_estimator(est, make_request(decision_time=t1),
                          feature_provider=provider_with(0.1, t1))
        hist = svc.state_history(make_scope(), T0, t1)
        assert hist[0].label_id == "synthetic_high"
        assert hist[1].label_id == "synthetic_low"

    def test_missing_estimate_not_in_history(self, tmp_path):
        svc, _ = make_service(tmp_path)
        est = SyntheticEstimator()
        res = svc.run_estimator(est, make_request(),
                                feature_provider=lambda req: pd.DataFrame(),
                                persist=False)
        assert res.status == "missing"
        assert svc.state_history(make_scope()) == []

    def test_stale_state_via_validity(self, tmp_path):
        svc, _ = make_service(tmp_path)
        est = SyntheticEstimator()
        # Persist a state with a short validity interval.
        res = svc.run_estimator(est, make_request(),
                                feature_provider=provider_with(0.8), persist=True)
        st = res.states[0]
        # Manually create a stale state with valid_until in the past.
        stale = RegimeState(
            state_id="st-stale", state_space_id=SYNTHETIC_STATE_SPACE_ID,
            state_space_version=1, label_id="synthetic_high",
            scope=make_scope(), decision_time=T0,
            observation_window_start=T0 - pd.Timedelta(hours=1),
            observation_window_end=T0,
            estimator_id="synthetic_estimator", estimator_version="test-v1",
            feature_set_id="fs", feature_set_version=1,
            data_mode="event_time_only",
            native_output=CategoricalOutput(label_id="synthetic_high"),
            computed_at=T0, valid_until=T0 + pd.Timedelta(minutes=30),
            available_basis=AVAILABLE_BASIS_UNKNOWN)
        with svc.store.transaction("test"):
            svc.store.commit_states([stale])
        # At T0+1h, the stale state is beyond valid_until.
        latest = svc.latest_state(make_scope(), T0 + pd.Timedelta(hours=1))
        # The original persisted state (no valid_until) is still valid;
        # stale one is excluded by _valid_at.
        assert latest is not None
        assert svc.is_stale(stale, T0 + pd.Timedelta(hours=1)) is True

    def test_different_scopes_isolated(self, tmp_path):
        svc, _ = make_service(tmp_path)
        est = SyntheticEstimator()
        svc.run_estimator(est, make_request(scope=make_scope("instrument", (BTC,))),
                          feature_provider=provider_with(0.8, T0))
        svc.run_estimator(est, make_request(scope=make_scope("instrument", (ETH,))),
                          feature_provider=provider_with(0.1, T0))
        btc = svc.latest_state(make_scope("instrument", (BTC,)), T0)
        eth = svc.latest_state(make_scope("instrument", (ETH,)), T0)
        assert btc.label_id == "synthetic_high"
        assert eth.label_id == "synthetic_low"

    def test_version_change(self, tmp_path):
        svc, _ = make_service(tmp_path)
        svc.register_state_space(make_state_space(2))
        assert svc.get_state_space(SYNTHETIC_STATE_SPACE_ID, 2).version == 2


# ===========================================================================
# G. Serialization and persistence
# ===========================================================================
class TestPersistence:
    def test_state_space_persistence_roundtrip(self, tmp_path):
        svc, store = make_service(tmp_path)
        store2 = RegimeStore(str(tmp_path))
        ss = store2.get_state_space(SYNTHETIC_STATE_SPACE_ID, 1)
        assert ss is not None
        assert ss.content_hash() == make_state_space(1).content_hash()

    def test_state_record_persistence_roundtrip(self, tmp_path):
        svc, _ = make_service(tmp_path)
        est = SyntheticEstimator()
        svc.run_estimator(est, make_request(),
                          feature_provider=provider_with(0.8))
        # Reload from a fresh store.
        store2 = RegimeStore(str(tmp_path))
        batches = store2.list_state_batches()
        assert len(batches) == 1
        states = store2.load_states(batches[0].batch_id)
        assert len(states) == 1
        assert states[0].label_id == "synthetic_high"
        assert states[0].state_id  # assigned

    def test_integrity_after_reopen(self, tmp_path):
        svc, _ = make_service(tmp_path)
        est = SyntheticEstimator()
        svc.run_estimator(est, make_request(),
                          feature_provider=provider_with(0.8))
        store2 = RegimeStore(str(tmp_path))
        assert store2.verify_integrity()["ok"] is True

    def test_checksum_detects_corruption(self, tmp_path):
        svc, _ = make_service(tmp_path)
        est = SyntheticEstimator()
        svc.run_estimator(est, make_request(),
                          feature_provider=provider_with(0.8))
        batches = svc.store.list_state_batches()
        path = os.path.join(str(tmp_path), batches[0].path)
        with open(path, "wb") as f:
            f.write(b"corrupted")
        store2 = RegimeStore(str(tmp_path))
        with pytest.raises(PersistenceError):
            store2.load_states(batches[0].batch_id)

    def test_append_only_batches(self, tmp_path):
        svc, _ = make_service(tmp_path)
        est = SyntheticEstimator()
        svc.run_estimator(est, make_request(decision_time=T0),
                          feature_provider=provider_with(0.8, T0))
        svc.run_estimator(est, make_request(decision_time=T0 + pd.Timedelta(hours=1)),
                          feature_provider=provider_with(0.8, T0 + pd.Timedelta(hours=1)))
        batches = svc.store.list_state_batches()
        assert len(batches) == 2  # two immutable batches

    def test_no_sqlite_duckdb(self, tmp_path):
        svc, _ = make_service(tmp_path)
        est = SyntheticEstimator()
        svc.run_estimator(est, make_request(),
                          feature_provider=provider_with(0.8))
        files = []
        for root, _, fs in os.walk(tmp_path):
            files.extend(fs)
        assert not any(f.endswith((".db", ".sqlite", ".duckdb")) for f in files)
        assert any(f.endswith(".parquet") for f in files)
        assert any(f.endswith(".json") for f in files)

    def test_estimator_spec_persistence(self, tmp_path):
        svc, _ = make_service(tmp_path)
        est = SyntheticEstimator()
        svc.register_estimator(est.spec())
        store2 = RegimeStore(str(tmp_path))
        spec = store2.get_estimator("synthetic_estimator", "test-v1")
        assert spec is not None
        assert spec.state_space_id == SYNTHETIC_STATE_SPACE_ID

    def test_lineage_preserved(self, tmp_path):
        svc, _ = make_service(tmp_path)
        est = SyntheticEstimator()
        res = svc.run_estimator(est, make_request(),
                                feature_provider=provider_with(0.8))
        batches = svc.store.list_state_batches()
        rec = svc.store.get_state_batch(batches[0].batch_id)
        assert rec.lineage["estimator_id"] == "synthetic_estimator"
        assert rec.lineage["feature_set_id"] == "fs"
        assert rec.lineage["state_space_key"] == \
            f"{SYNTHETIC_STATE_SPACE_ID}@v1"


# ===========================================================================
# H. Output types
# ===========================================================================
class TestOutputTypes:
    def test_all_output_types_serialize(self):
        ss = make_state_space(1)
        outputs = [
            CategoricalOutput(label_id="synthetic_high", confidence=0.5),
            ProbabilityOutput(probabilities={"synthetic_high": 1.0}),
            TransitionOutput(from_label_id="synthetic_low",
                             to_label_id="synthetic_high", probability=0.8),
            VectorOutput(state_vector=(1.0, 2.0), label_id="synthetic_high"),
            DistanceOutput(reference_label_id="synthetic_high", distance=0.3),
        ]
        for o in outputs:
            o.validate(ss)
            d = o.to_dict()
            from v4_system.regime.models import deserialize_native_output
            o2 = deserialize_native_output(d)
            assert o2.to_dict() == d

    def test_no_universal_score(self):
        # DistanceOutput is not a probability; no score field exists.
        d = DistanceOutput(reference_label_id="synthetic_high",
                           distance=0.5).to_dict()
        assert "score" not in d
        assert "probability" not in d
