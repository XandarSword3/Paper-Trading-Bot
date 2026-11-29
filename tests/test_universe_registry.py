"""Tests for the universe registry (WP-02).

All fixtures are deterministic — no live exchange API calls. Covers
instrument identity, discovery idempotency, eligibility policies
(general vs family-specific), historical reconstruction, and WP-A
provenance semantics.
"""
from __future__ import annotations

import json

import pandas as pd
import pytest

from v4_system.universe import (
    BinanceUniverseAdapter, DiscoveryRun, EligibilityPolicy,
    InstrumentObservation, UniverseRegistry, UniverseStore,
)
from v4_system.universe.identity import build_instrument
from v4_system.universe import policies as pol
from v4_system.universe.models import (
    DECISION_ELIGIBLE, DECISION_INELIGIBLE, DECISION_POLICY_ERROR,
    DECISION_UNASSESSED, SCOPE_GENERAL,
)

T0 = pd.Timestamp("2026-01-01 00:00:00", tz="UTC")
T1 = pd.Timestamp("2026-01-02 00:00:00", tz="UTC")
T2 = pd.Timestamp("2026-01-03 00:00:00", tz="UTC")
T3 = pd.Timestamp("2026-01-04 00:00:00", tz="UTC")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def registry(tmp_path):
    store = UniverseStore(str(tmp_path / "universe_registry"))
    reg = UniverseRegistry(store)
    yield reg
    store.close()


def _spot_symbol(symbol="BTCUSDT", base="BTC", quote="USDT",
                 status="TRADING", **kw):
    s = {
        "symbol": symbol, "status": status, "baseAsset": base,
        "quoteAsset": quote, "isSpotTradingAllowed": True,
        "permissions": ["SPOT"],
        "filters": [
            {"filterType": "PRICE_FILTER", "tickSize": "0.01"},
            {"filterType": "LOT_SIZE", "stepSize": "0.00001",
             "minQty": "0.00001", "maxQty": "9000"},
            {"filterType": "NOTIONAL", "minNotional": "5"},
        ],
        "baseAssetPrecision": 8, "quoteAssetPrecision": 8,
    }
    s.update(kw)
    return s


def _perp_symbol(symbol="BTCUSDT", base="BTC", quote="USDT",
                 status="TRADING", contract="PERPETUAL", **kw):
    s = {
        "symbol": symbol, "status": status, "baseAsset": base,
        "quoteAsset": quote, "contractType": contract,
        "marginAsset": "USDT",
        "maintMarginPercent": "2.5", "requiredMarginPercent": "5",
        "liquidationFee": "0.015", "onboardDate": 1569398400000,
        "filters": [
            {"filterType": "PRICE_FILTER", "tickSize": "0.10"},
            {"filterType": "LOT_SIZE", "stepSize": "0.001",
             "minQty": "0.001", "maxQty": "1000"},
            {"filterType": "MIN_NOTIONAL", "notional": "20"},
        ],
        "baseAssetPrecision": 8, "quoteAssetPrecision": 8,
    }
    s.update(kw)
    return s


class _FakeClient:
    """Fixture client: .get(path) returns canned exchangeInfo JSON."""

    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def get(self, path, params=None):
        self.calls.append(path)
        if path in self.payload:
            return self.payload[path]
        raise AssertionError(f"unexpected path {path}")


def _adapter(spot_symbols=None, perp_symbols=None, now=T0):
    clients = {}
    if spot_symbols is not None:
        clients["spot"] = _FakeClient(
            {"/api/v3/exchangeInfo": {"symbols": spot_symbols}})
    if perp_symbols is not None:
        clients["usdm_perp"] = _FakeClient(
            {"/fapi/v1/exchangeInfo": {"symbols": perp_symbols}})
    clock = iter([now, now, now, now, now, now, now, now])
    return BinanceUniverseAdapter(
        clients=clients, now=lambda: next(clock, now))


def _discover(registry, spot=None, perp=None, now=T0):
    adapter = _adapter(spot_symbols=spot if spot is not None else [],
                       perp_symbols=perp if perp is not None else [], now=now)
    run, records, obs = adapter.discover()
    stats = registry.record_discovery(run, records, obs)
    return run, records, obs, stats


def _policy(scope=SCOPE_GENERAL, requirements=None, pid="test-policy",
            version=1, created=T0):
    return EligibilityPolicy(
        policy_id=pid, version=version, scope=scope,
        spec={"requirements": requirements or []},
        created_at=created)


# ---------------------------------------------------------------------------
# Instrument identity
# ---------------------------------------------------------------------------

def test_spot_and_perp_same_symbol_are_distinct():
    spot = build_instrument("binance", "spot", "BTCUSDT", "BTC", "USDT")
    perp = build_instrument("binance", "usdm_perp", "BTCUSDT",
                            "BTC", "USDT", settlement_asset="USDT",
                            contract_type="PERPETUAL")
    assert spot.instrument_id == "binance:spot:BTCUSDT"
    assert perp.instrument_id == "binance:usdm_perp:BTCUSDT"
    assert spot.instrument_id != perp.instrument_id


def test_same_symbol_different_exchange_distinct():
    a = build_instrument("binance", "spot", "BTCUSDT", "BTC", "USDT")
    b = build_instrument("bybit", "spot", "BTCUSDT", "BTC", "USDT")
    assert a.instrument_id != b.instrument_id


def test_invalid_identity_rejected():
    with pytest.raises(ValueError):
        build_instrument("binance", "spot", "", "BTC", "USDT")
    with pytest.raises(ValueError):
        build_instrument("binance", "spot", "BTC USDT!", "BTC", "USDT")
    with pytest.raises(ValueError):
        build_instrument("binance", "spot", "BTCUSDT", "", "USDT")


def test_instrument_id_roundtrip():
    from v4_system.universe.identity import parse_instrument_id
    rec = build_instrument("binance", "usdm_perp", "1000PEPEUSDT",
                           "1000PEPE", "USDT")
    assert parse_instrument_id(rec.instrument_id) == (
        "binance", "usdm_perp", "1000PEPEUSDT")


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------

def test_discovery_normalizes_spot_and_perp(registry):
    run, records, obs, stats = _discover(
        registry,
        spot=[_spot_symbol("BTCUSDT"), _spot_symbol("ETHUSDT")],
        perp=[_perp_symbol("BTCUSDT"), _perp_symbol("SOLUSDT")])
    assert run.status == "complete"
    assert stats["instruments_new"] == 4
    assert stats["observations_new"] == 4
    ids = {r.instrument_id for r in records}
    assert "binance:spot:BTCUSDT" in ids
    assert "binance:usdm_perp:BTCUSDT" in ids
    assert "binance:spot:ETHUSDT" in ids
    assert "binance:usdm_perp:SOLUSDT" in ids
    # Provenance: receipt basis, batch id, UTC timestamps.
    for o in obs:
        assert o.available_basis == "receipt"
        assert o.available_at == o.observed_at
        assert o.batch_id == run.batch_id
        assert o.observed_at.tzinfo is not None


def test_discovery_idempotent(registry):
    spot = [_spot_symbol("BTCUSDT")]
    perp = [_perp_symbol("BTCUSDT")]
    _discover(registry, spot=spot, perp=perp, now=T0)
    # Second identical discovery at a later time: same metadata ->
    # no new observations, no duplicate instruments.
    run2, records2, obs2, stats2 = _discover(
        registry, spot=spot, perp=perp, now=T1)
    assert stats2["instruments_new"] == 0
    assert stats2["observations_new"] == 0
    assert stats2["observations_unchanged"] == 2  # 1 spot + 1 perp
    assert len(registry.store.list_instruments()) == 2


def test_discovery_changed_metadata_new_observation(registry):
    _discover(registry, spot=[_spot_symbol("BTCUSDT")], perp=[], now=T0)
    # Change min_notional -> new observation.
    changed = _spot_symbol("BTCUSDT")
    changed["filters"][2]["minNotional"] = "10"
    _, _, _, stats = _discover(registry, spot=[changed], perp=[], now=T1)
    assert stats["observations_new"] == 1
    obs_rows = registry.store.observations_for_instrument(
        "binance:spot:BTCUSDT")
    assert len(obs_rows) == 2
    assert obs_rows[0]["observed_at"] < obs_rows[1]["observed_at"]


def test_discovery_status_change_recorded(registry):
    _discover(registry, spot=[_spot_symbol("BTCUSDT", status="TRADING")],
              perp=[], now=T0)
    _discover(registry, spot=[_spot_symbol("BTCUSDT", status="BREAK")],
              perp=[], now=T1)
    state = registry.get_instrument_state(
        "binance:spot:BTCUSDT", T2)
    assert state["observation"]["exchange_status"] == "BREAK"
    transitions = registry.list_transitions(
        "binance:spot:BTCUSDT", kind="exchange_status")
    # First discovery records UNKNOWN->TRADING baseline; second records
    # the TRADING->BREAK change.
    assert any(t["from_state"] == "TRADING" and t["to_state"] == "BREAK"
               for t in transitions)
    brk = [t for t in transitions if t["to_state"] == "BREAK"]
    assert len(brk) == 1


def test_discovery_malformed_symbol_quarantined(registry):
    bad = {"symbol": "", "status": "TRADING", "baseAsset": "",
           "quoteAsset": "USDT"}
    run, records, obs, stats = _discover(
        registry, spot=[_spot_symbol("BTCUSDT"), bad], perp=[], now=T0)
    assert run.status == "complete"
    assert stats["instruments_new"] == 1
    # The malformed entry was quarantined with an observable error.
    assert "missing identity fields" in run.notes
    assert len(registry.store.list_instruments()) == 1


def test_discovery_partial_failure_explicit(registry):
    class _FailClient:
        def get(self, path, params=None):
            raise RuntimeError("connection refused")

    adapter = BinanceUniverseAdapter(
        clients={"spot": _FakeClient(
            {"/api/v3/exchangeInfo": {"symbols": [_spot_symbol()]}}),
            "usdm_perp": _FailClient()},
        now=lambda: T0)
    run, records, obs = adapter.discover()
    assert run.status == "partial"
    assert run.markets["spot"]["status"] == "ok"
    assert run.markets["usdm_perp"]["status"] == "error"
    assert "connection refused" in run.markets["usdm_perp"]["error"]
    registry.record_discovery(run, records, obs)
    # Spot instruments still recorded; failure is visible in run record.
    assert len(registry.store.list_instruments()) == 1
    stored = registry.store.get_run(run.run_id)
    assert stored["status"] == "partial"


def test_discovery_non_perpetual_skipped():
    adapter = _adapter(
        spot_symbols=[], perp_symbols=[_perp_symbol("BTCUSDT"),
                                       _perp_symbol("BTCUSDT_240329",
                                                    contract="CURRENT_QUARTER")])
    run, records, obs = adapter.discover(markets=["usdm_perp"])
    assert run.status == "complete"
    assert len(records) == 1
    assert records[0].contract_type == "PERPETUAL"


def test_discovery_source_effective_not_availability():
    # onboardDate is exchange-claimed; available_at must be receipt time.
    adapter = _adapter(spot_symbols=[], perp_symbols=[_perp_symbol("BTCUSDT")],
                       now=T0)
    run, records, obs = adapter.discover(markets=["usdm_perp"])
    o = obs[0]
    assert o.source_effective_at == pd.Timestamp(
        1569398400000, unit="ms", tz="UTC")  # 2019-09-25
    assert o.available_at == T0            # receipt, not onboard date
    assert o.available_basis == "receipt"


# ---------------------------------------------------------------------------
# Eligibility policies
# ---------------------------------------------------------------------------

def test_no_policy_means_unassessed_not_eligible(registry):
    _discover(registry, spot=[_spot_symbol("BTCUSDT")], perp=[], now=T0)
    # No policy registered -> nothing evaluated -> no eligible universe.
    assert registry.get_eligible_instruments(T1) == []
    state = registry.get_instrument_state("binance:spot:BTCUSDT", T1)
    assert state["eligibility"] is None


def test_policy_thresholds_applied(registry):
    _discover(registry, spot=[_spot_symbol("BTCUSDT")], perp=[], now=T0)
    policy = _policy(requirements=[
        {"field": "exchange_status", "op": "eq", "value": "TRADING"},
        {"field": "quote_volume_24h", "op": "ge", "value": 1_000_000},
    ])
    registry.register_policy(policy)
    ev = registry.evaluate(
        "binance:spot:BTCUSDT", SCOPE_GENERAL, policy,
        inputs={"quote_volume_24h": 2_000_000}, evaluated_at=T1)
    assert ev.decision == DECISION_ELIGIBLE
    uni = registry.get_eligible_instruments(T1)
    assert len(uni) == 1
    assert uni[0]["instrument_id"] == "binance:spot:BTCUSDT"
    assert uni[0]["policy_version"] == 1


def test_policy_boundary_values(registry):
    _discover(registry, spot=[_spot_symbol("BTCUSDT")], perp=[], now=T0)
    policy = _policy(requirements=[
        {"field": "quote_volume_24h", "op": "ge", "value": 1_000_000}])
    registry.register_policy(policy)
    ev = registry.evaluate("binance:spot:BTCUSDT", SCOPE_GENERAL, policy,
                           inputs={"quote_volume_24h": 1_000_000},
                           evaluated_at=T1)
    assert ev.decision == DECISION_ELIGIBLE  # boundary inclusive
    ev2 = registry.evaluate("binance:spot:BTCUSDT", SCOPE_GENERAL, policy,
                            inputs={"quote_volume_24h": 999_999},
                            evaluated_at=T2)
    assert ev2.decision == DECISION_INELIGIBLE


def test_missing_input_not_favorable(registry):
    _discover(registry, spot=[_spot_symbol("BTCUSDT")], perp=[], now=T0)
    policy = _policy(requirements=[
        {"field": "quote_volume_24h", "op": "ge", "value": 1}])
    registry.register_policy(policy)
    # No inputs supplied -> cannot evaluate -> UNASSESSED, not eligible.
    ev = registry.evaluate("binance:spot:BTCUSDT", SCOPE_GENERAL, policy,
                           inputs={}, evaluated_at=T1)
    assert ev.decision == DECISION_UNASSESSED
    assert "quote_volume_24h" in ev.reason
    assert registry.get_eligible_instruments(T1) == []


def test_malformed_policy_rejected(registry):
    _discover(registry, spot=[_spot_symbol()], perp=[], now=T0)
    with pytest.raises(pol.PolicyError):
        registry.register_policy(_policy(requirements=[
            {"field": "x", "op": "bogus", "value": 1}]))
    with pytest.raises(pol.PolicyError):
        registry.register_policy(_policy(requirements=[
            {"field": "x", "op": "gt"}]))  # missing value
    with pytest.raises(ValueError):
        registry.register_policy(_policy(scope="bad scope!"))


def test_policy_versions_distinguishable(registry):
    _discover(registry, spot=[_spot_symbol("BTCUSDT")], perp=[], now=T0)
    p1 = _policy(requirements=[
        {"field": "quote_volume_24h", "op": "ge", "value": 1}],
        pid="vol", version=1)
    p2 = _policy(requirements=[
        {"field": "quote_volume_24h", "op": "ge", "value": 10_000_000}],
        pid="vol", version=2)
    registry.register_policy(p1)
    registry.register_policy(p2)
    registry.evaluate("binance:spot:BTCUSDT", SCOPE_GENERAL, p1,
                      inputs={"quote_volume_24h": 5_000_000},
                      evaluated_at=T1)
    registry.evaluate("binance:spot:BTCUSDT", SCOPE_GENERAL, p2,
                      inputs={"quote_volume_24h": 5_000_000},
                      evaluated_at=T2)
    # Latest evaluation (v2) -> ineligible.
    assert registry.get_eligible_instruments(T3) == []
    # Explicit version filter reconstructs v1 universe.
    uni_v1 = registry.get_eligible_instruments(
        T3, policy_id="vol", policy_version=1)
    assert len(uni_v1) == 1
    assert uni_v1[0]["policy_version"] == 1


def test_reevaluation_preserves_history(registry):
    _discover(registry, spot=[_spot_symbol("BTCUSDT")], perp=[], now=T0)
    policy = _policy(requirements=[
        {"field": "quote_volume_24h", "op": "ge", "value": 1}])
    registry.register_policy(policy)
    registry.evaluate("binance:spot:BTCUSDT", SCOPE_GENERAL, policy,
                      inputs={"quote_volume_24h": 5}, evaluated_at=T1)
    assert len(registry.get_eligible_instruments(T1)) == 1
    # Later evaluation -> ineligible.
    registry.evaluate("binance:spot:BTCUSDT", SCOPE_GENERAL, policy,
                      inputs={"quote_volume_24h": 0}, evaluated_at=T2)
    # History: at T1 still eligible; at T2 not.
    assert len(registry.get_eligible_instruments(T1)) == 1
    assert registry.get_eligible_instruments(T2) == []
    # Both evaluations preserved.
    evals = registry.store.evaluations_for_instrument(
        "binance:spot:BTCUSDT")
    assert len(evals) == 2


def test_policy_error_on_malformed_spec_at_eval(registry):
    _discover(registry, spot=[_spot_symbol()], perp=[], now=T0)
    # Bypass registration validation by inserting directly.
    bad = EligibilityPolicy(
        policy_id="bad", version=1, scope=SCOPE_GENERAL,
        spec={"requirements": [{"field": "x", "op": "bogus"}]},
        created_at=T0)
    with registry.store.transaction():
        registry.store.insert_policy(bad)
    ev = registry.evaluate("binance:spot:BTCUSDT", SCOPE_GENERAL, bad,
                           evaluated_at=T1)
    assert ev.decision == DECISION_POLICY_ERROR


# ---------------------------------------------------------------------------
# General vs family-specific eligibility
# ---------------------------------------------------------------------------

def test_family_specific_does_not_affect_general(registry):
    _discover(registry, spot=[_spot_symbol("BTCUSDT")], perp=[], now=T0)
    general = _policy(requirements=[
        {"field": "exchange_status", "op": "eq", "value": "TRADING"}],
        pid="gen", version=1)
    carry = _policy(scope="carry", requirements=[
        {"field": "has_funding_history", "op": "eq", "value": True}],
        pid="carry-pol", version=1)
    registry.register_policy(general)
    registry.register_policy(carry)
    # General eligible; carry ineligible (no funding history input).
    registry.evaluate("binance:spot:BTCUSDT", SCOPE_GENERAL, general,
                      inputs={}, evaluated_at=T1)
    registry.evaluate("binance:spot:BTCUSDT", "carry", carry,
                      inputs={"has_funding_history": False},
                      evaluated_at=T1)
    assert len(registry.get_eligible_instruments(T1)) == 1
    assert registry.get_eligible_instruments(T1, scope="carry") == []
    # Family state shows ineligible for carry only.
    carry_state = registry.get_universe_state(T1, scope="carry")
    assert carry_state[0]["eligibility"] == DECISION_INELIGIBLE


def test_missing_oi_does_not_exclude_general(registry):
    _discover(registry, spot=[_spot_symbol("BTCUSDT")], perp=[], now=T0)
    general = _policy(requirements=[
        {"field": "exchange_status", "op": "eq", "value": "TRADING"}],
        pid="gen2")
    oi_pol = _policy(scope="oi_positioning", requirements=[
        {"field": "has_oi_history", "op": "eq", "value": True}],
        pid="oi-pol")
    registry.register_policy(general)
    registry.register_policy(oi_pol)
    registry.evaluate("binance:spot:BTCUSDT", SCOPE_GENERAL, general,
                      inputs={}, evaluated_at=T1)
    registry.evaluate("binance:spot:BTCUSDT", "oi_positioning", oi_pol,
                      inputs={"has_oi_history": False}, evaluated_at=T1)
    # General universe unaffected by missing OI.
    assert len(registry.get_eligible_instruments(T1)) == 1
    assert registry.get_eligible_instruments(
        T1, scope="oi_positioning") == []


def test_spot_not_rejected_for_missing_funding(registry):
    # A spot instrument has no funding data — a general policy must not
    # require it; only the carry family does.
    _discover(registry, spot=[_spot_symbol("BTCUSDT")], perp=[], now=T0)
    general = _policy(requirements=[
        {"field": "market_type", "op": "eq", "value": "spot"}],
        pid="gen3")
    registry.register_policy(general)
    registry.evaluate("binance:spot:BTCUSDT", SCOPE_GENERAL, general,
                      inputs={}, evaluated_at=T1)
    assert len(registry.get_eligible_instruments(T1)) == 1


# ---------------------------------------------------------------------------
# Historical reconstruction / survivorship
# ---------------------------------------------------------------------------

def test_promotion_and_demotion_recorded(registry):
    _discover(registry, spot=[_spot_symbol("BTCUSDT")], perp=[], now=T0)
    policy = _policy(requirements=[
        {"field": "quote_volume_24h", "op": "ge", "value": 1}])
    registry.register_policy(policy)
    registry.evaluate("binance:spot:BTCUSDT", SCOPE_GENERAL, policy,
                      inputs={"quote_volume_24h": 5}, evaluated_at=T1)
    registry.evaluate("binance:spot:BTCUSDT", SCOPE_GENERAL, policy,
                      inputs={"quote_volume_24h": 0}, evaluated_at=T2)
    registry.evaluate("binance:spot:BTCUSDT", SCOPE_GENERAL, policy,
                      inputs={"quote_volume_24h": 9}, evaluated_at=T3)
    trans = registry.list_transitions(
        "binance:spot:BTCUSDT", kind="eligibility", scope=SCOPE_GENERAL)
    kinds = [(t["from_state"], t["to_state"]) for t in trans]
    assert kinds == [("unassessed", "eligible"),
                     ("eligible", "ineligible"),
                     ("ineligible", "eligible")]


def test_observation_after_asof_cannot_affect(registry):
    _discover(registry, spot=[_spot_symbol("BTCUSDT")], perp=[], now=T0)
    policy = _policy(requirements=[
        {"field": "exchange_status", "op": "eq", "value": "TRADING"}])
    registry.register_policy(policy)
    registry.evaluate("binance:spot:BTCUSDT", SCOPE_GENERAL, policy,
                      inputs={}, evaluated_at=T1)
    # Later: instrument goes BREAK and is re-evaluated.
    _discover(registry, spot=[_spot_symbol("BTCUSDT", status="BREAK")],
              perp=[], now=T2)
    registry.evaluate("binance:spot:BTCUSDT", SCOPE_GENERAL, policy,
                      inputs={}, evaluated_at=T2)
    # At T1 the instrument was TRADING+eligible; at T2 BREAK.
    s1 = registry.get_instrument_state("binance:spot:BTCUSDT", T1)
    assert s1["observation"]["exchange_status"] == "TRADING"
    assert s1["eligibility"]["decision"] == "eligible"
    s2 = registry.get_instrument_state("binance:spot:BTCUSDT", T2)
    assert s2["observation"]["exchange_status"] == "BREAK"


def test_relisting_handled(registry):
    # Instrument closed, then relisted under same symbol -> same
    # instrument_id, new observation, status transition recorded.
    _discover(registry, spot=[_spot_symbol("BTCUSDT", status="TRADING")],
              perp=[], now=T0)
    _discover(registry, spot=[_spot_symbol("BTCUSDT", status="CLOSED")],
              perp=[], now=T1)
    _discover(registry, spot=[_spot_symbol("BTCUSDT", status="TRADING")],
              perp=[], now=T2)
    state = registry.get_instrument_state("binance:spot:BTCUSDT", T2)
    assert state["observation"]["exchange_status"] == "TRADING"
    trans = registry.list_transitions(
        "binance:spot:BTCUSDT", kind="exchange_status")
    statuses = [(t["from_state"], t["to_state"]) for t in trans]
    assert ("TRADING", "CLOSED") in statuses
    assert ("CLOSED", "TRADING") in statuses
    # Still ONE instrument — relisting did not create a duplicate.
    assert len(registry.store.list_instruments()) == 1


def test_unknown_historical_membership_stays_unknown(registry):
    # Registry starts empty; an as_of before any discovery returns
    # nothing — we do not fabricate 2019 membership.
    assert registry.get_eligible_instruments(T0) == []
    assert registry.get_universe_state(T0) == []
    # After discovery at T1, as_of T0 still knows nothing.
    _discover(registry, spot=[_spot_symbol("BTCUSDT")], perp=[], now=T1)
    assert registry.get_eligible_instruments(T0) == []
    assert registry.get_universe_state(T0) == []


def test_pit_query_excludes_future_evaluations(registry):
    _discover(registry, spot=[_spot_symbol("BTCUSDT")], perp=[], now=T0)
    policy = _policy(requirements=[
        {"field": "quote_volume_24h", "op": "ge", "value": 1}])
    registry.register_policy(policy)
    registry.evaluate("binance:spot:BTCUSDT", SCOPE_GENERAL, policy,
                      inputs={"quote_volume_24h": 5}, evaluated_at=T2)
    # At T1 (before evaluation) -> not eligible; at T2 -> eligible.
    assert registry.get_eligible_instruments(T1) == []
    assert len(registry.get_eligible_instruments(T2)) == 1


def test_evaluation_uses_observation_at_eval_time(registry):
    # Evaluation at T1 must use the observation known at T1, not a
    # later BREAK status.
    _discover(registry, spot=[_spot_symbol("BTCUSDT", status="TRADING")],
              perp=[], now=T0)
    policy = _policy(requirements=[
        {"field": "exchange_status", "op": "eq", "value": "TRADING"}])
    registry.register_policy(policy)
    _discover(registry, spot=[_spot_symbol("BTCUSDT", status="BREAK")],
              perp=[], now=T2)
    ev = registry.evaluate("binance:spot:BTCUSDT", SCOPE_GENERAL, policy,
                           inputs={}, evaluated_at=T1)
    assert ev.decision == DECISION_ELIGIBLE  # saw TRADING at T1
    ev2 = registry.evaluate("binance:spot:BTCUSDT", SCOPE_GENERAL, policy,
                            inputs={}, evaluated_at=T2)
    assert ev2.decision == DECISION_INELIGIBLE  # saw BREAK at T2


# ---------------------------------------------------------------------------
# Provenance / WP-A semantics
# ---------------------------------------------------------------------------

def test_receipt_provenance_retained(registry):
    run, records, obs, stats = _discover(
        registry, spot=[_spot_symbol("BTCUSDT")], perp=[], now=T0)
    row = registry.store.latest_observation("binance:spot:BTCUSDT")
    assert row["available_basis"] == "receipt"
    assert row["available_at"] == row["observed_at"]
    assert row["batch_id"] == run.batch_id
    assert row["available_ref"].endswith("receipt")
    # ingested_at present and UTC.
    assert row["ingested_at"] is not None
    assert pd.Timestamp(row["ingested_at"]).tzinfo is not None


def test_no_fabricated_availability(registry):
    # An observation with unknown basis must not get a timestamp.
    obs = InstrumentObservation(
        instrument_id="binance:spot:BTCUSDT", observed_at=T0,
        exchange_status_raw="TRADING", exchange_status="TRADING",
        metadata={"x": 1}, metadata_hash="h",
        available_basis="unknown", available_at=None)
    assert obs.available_at is None
    with pytest.raises(ValueError):
        InstrumentObservation(
            instrument_id="binance:spot:BTCUSDT", observed_at=T0,
            exchange_status_raw="TRADING", exchange_status="TRADING",
            metadata={"x": 1}, metadata_hash="h",
            available_basis="unknown", available_at=T0)


def test_evaluation_provenance_reproducible(registry):
    _discover(registry, spot=[_spot_symbol("BTCUSDT")], perp=[], now=T0)
    policy = _policy(requirements=[
        {"field": "quote_volume_24h", "op": "ge", "value": 1}])
    registry.register_policy(policy)
    inputs = {"quote_volume_24h": 5, "spread_bps": 1.5}
    ev = registry.evaluate("binance:spot:BTCUSDT", SCOPE_GENERAL, policy,
                           inputs=inputs, evaluated_at=T1)
    assert ev.inputs_hash == pol.inputs_hash(inputs)
    assert ev.policy_version == 1
    assert ev.available_basis == "receipt"
    assert ev.available_at == ev.evaluated_at
    # Re-evaluating identical inputs reproduces the same hash
    # (dict order irrelevant via sort_keys).
    assert pol.inputs_hash({"spread_bps": 1.5, "quote_volume_24h": 5}) \
        == ev.inputs_hash


def test_naive_timestamps_rejected(registry):
    _discover(registry, spot=[_spot_symbol()], perp=[], now=T0)
    policy = _policy(requirements=[])
    registry.register_policy(policy)
    with pytest.raises(ValueError):
        registry.evaluate("binance:spot:BTCUSDT", SCOPE_GENERAL, policy,
                          evaluated_at=pd.Timestamp("2026-01-01"))
    with pytest.raises(ValueError):
        registry.get_eligible_instruments(pd.Timestamp("2026-01-01"))


# ---------------------------------------------------------------------------
# Integration / misc
# ---------------------------------------------------------------------------

def test_evaluate_universe_batch(registry):
    _discover(registry,
              spot=[_spot_symbol("BTCUSDT"), _spot_symbol("ETHUSDT")],
              perp=[_perp_symbol("BTCUSDT")], now=T0)
    policy = _policy(requirements=[
        {"field": "exchange_status", "op": "eq", "value": "TRADING"}])
    registry.register_policy(policy)
    evs = registry.evaluate_universe(
        SCOPE_GENERAL, policy, {}, evaluated_at=T1)
    assert len(evs) == 3
    assert all(e.decision == DECISION_ELIGIBLE for e in evs)
    assert len(registry.get_eligible_instruments(T1)) == 3


def test_universe_state_shows_all_decisions(registry):
    _discover(registry, spot=[_spot_symbol("BTCUSDT")], perp=[], now=T0)
    policy = _policy(requirements=[
        {"field": "quote_volume_24h", "op": "ge", "value": 1}])
    registry.register_policy(policy)
    registry.evaluate("binance:spot:BTCUSDT", SCOPE_GENERAL, policy,
                      inputs={"quote_volume_24h": 0}, evaluated_at=T1)
    state = registry.get_universe_state(T1)
    assert len(state) == 1
    assert state[0]["eligibility"] == DECISION_INELIGIBLE
    assert state[0]["reason"]


def test_discovery_run_recorded(registry):
    run, records, obs, stats = _discover(
        registry, spot=[_spot_symbol()], perp=[_perp_symbol()], now=T0)
    stored = registry.store.get_run(run.run_id)
    assert stored is not None
    markets = json.loads(stored["markets_json"])
    assert markets["spot"]["status"] == "ok"
    assert markets["usdm_perp"]["status"] == "ok"
    assert markets["spot"]["count"] == 1
