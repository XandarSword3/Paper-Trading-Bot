"""UniverseRegistry — WP-02 facade.

Ties together identity, observations, policies, evaluations,
transitions and point-in-time queries. All writes are transactional
per operation; history is append-only and never overwritten.

Point-in-time semantics
-----------------------
- ``observed_at``/``evaluated_at`` are receipt times (canonical
  availability, ``available_basis="receipt"``).
- ``source_effective_at`` is exchange-claimed metadata only — never
  used for PIT.
- Every PIT query filters ``<= as_of``; records received after
  ``as_of`` cannot affect the result.
- Unknown historical membership stays unknown: the registry only knows
  what it observed; it does not reconstruct pre-registry history.
"""
from __future__ import annotations

import json
import uuid
from typing import Iterable, Optional

import pandas as pd

from v4_system.universe import policies as pol
from v4_system.universe.models import (
    DECISION_ELIGIBLE, DiscoveryRun, EligibilityEvaluation,
    EligibilityPolicy, EligibilityTransition, InstrumentObservation,
    InstrumentRecord, SCOPE_GENERAL,
)
from v4_system.universe.store import UniverseStore, _parse


def _new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


class UniverseRegistry:
    """Instrument universe registry with eligibility intervals."""

    def __init__(self, store: UniverseStore):
        self.store = store

    # ------------------------------------------------------------------
    # Discovery ingestion
    # ------------------------------------------------------------------
    def record_discovery(self, run: DiscoveryRun,
                         records: Iterable[InstrumentRecord],
                         observations: Iterable[InstrumentObservation]
                         ) -> dict:
        """Ingest one discovery run idempotently.

        ``records`` and ``observations`` must be aligned (one observation
        per record, same order). For each instrument:
        - first sighting -> instrument row + observation + 'discovered'
          exchange-status transition baseline;
        - unchanged metadata -> no new observation (idempotent);
        - changed metadata -> new observation + exchange-status
          transition if the normalized status changed.

        Returns counts for audit. The whole run is one transaction.
        """
        records = list(records)
        observations = list(observations)
        if len(records) != len(observations):
            raise ValueError("records and observations must align 1:1")

        stats = {"instruments_new": 0, "observations_new": 0,
                 "observations_unchanged": 0, "status_transitions": 0}
        with self.store.transaction("record_discovery",
                                    note=f"run={run.run_id} "
                                         f"status={run.status}"):
            self.store.insert_run(run)
            for rec, obs in zip(records, observations):
                rec.validate()
                if obs.instrument_id != rec.instrument_id:
                    raise ValueError(
                        f"observation instrument_id {obs.instrument_id!r} "
                        f"does not match record {rec.instrument_id!r}")
                is_new = self.store.upsert_instrument(rec, obs.observed_at)
                if is_new:
                    stats["instruments_new"] += 1

                latest = self.store.latest_observation(rec.instrument_id)
                if latest is not None \
                        and latest["metadata_hash"] == obs.metadata_hash:
                    # Identical content re-observed: not a new
                    # observation — history already holds this state.
                    stats["observations_unchanged"] += 1
                    continue

                obs_id = self.store.insert_observation(obs)
                stats["observations_new"] += 1

                # Exchange-status transition (kind='exchange_status').
                prev_status = latest["exchange_status"] if latest else ""
                if prev_status != obs.exchange_status:
                    self.store.insert_transition(EligibilityTransition(
                        transition_id=_new_id("tr"),
                        instrument_id=rec.instrument_id,
                        kind="exchange_status", scope="",
                        from_state=prev_status or "UNKNOWN",
                        to_state=obs.exchange_status,
                        reason="exchange status change observed",
                        effective_at=obs.observed_at,
                        observation_id=obs_id))
                    stats["status_transitions"] += 1
        return stats

    # ------------------------------------------------------------------
    # Policies
    # ------------------------------------------------------------------
    def register_policy(self, policy: EligibilityPolicy) -> None:
        """Register a new immutable policy version."""
        pol.validate_policy_spec(policy.spec)
        pol.validate_scope(policy.scope)
        if self.store.get_policy(policy.policy_id, policy.version) is not None:
            raise ValueError(
                f"policy {policy.policy_id} v{policy.version} already exists; "
                f"policies are immutable — register a new version")
        with self.store.transaction("register_policy",
                                    note=f"{policy.policy_id} v{policy.version}"):
            self.store.insert_policy(policy)

    def get_policy(self, policy_id: str, version: Optional[int] = None
                   ) -> Optional[EligibilityPolicy]:
        if version is None:
            version = self.store.latest_policy_version(policy_id)
            if version is None:
                return None
        row = self.store.get_policy(policy_id, version)
        if row is None:
            return None
        return EligibilityPolicy(
            policy_id=row["policy_id"], version=row["version"],
            scope=row["scope"], spec=json.loads(row["spec_json"]),
            created_at=_parse(row["created_at"]),
            created_by=row["created_by"], notes=row["notes"])

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------
    def evaluate(self, instrument_id: str, scope: str,
                 policy: EligibilityPolicy, inputs: Optional[dict] = None,
                 evaluated_at=None, batch_id: str = "",
                 available_ref: str = "") -> EligibilityEvaluation:
        """Evaluate one instrument under one policy; record result.

        ``inputs`` is the caller-supplied metrics snapshot (e.g.
        quote_volume_24h, spread_bps, history_days, has_funding_history).
        The instrument's latest observation at ``evaluated_at`` is used
        — never future information.
        """
        evaluated_at = pd.Timestamp(evaluated_at) if evaluated_at is not None \
            else pd.Timestamp.now(tz="UTC")
        if evaluated_at.tzinfo is None:
            raise ValueError("evaluated_at must be timezone-aware")
        evaluated_at = evaluated_at.tz_convert("UTC")
        inputs = dict(inputs or {})

        inst = self.store.get_instrument(instrument_id)
        if inst is None:
            raise KeyError(f"unknown instrument {instrument_id!r}")
        obs = self.store.observation_at_or_before(instrument_id, evaluated_at)

        decision, reason, details = pol.evaluate_policy(
            policy, inst, obs, inputs)

        ev = EligibilityEvaluation(
            evaluation_id=_new_id("ev"),
            instrument_id=instrument_id, scope=scope,
            policy_id=policy.policy_id, policy_version=policy.version,
            decision=decision, reason=reason, evaluated_at=evaluated_at,
            inputs_hash=pol.inputs_hash(inputs), inputs=inputs,
            observation_id=obs["observation_id"] if obs else None,
            batch_id=batch_id, available_ref=available_ref)
        with self.store.transaction("evaluate",
                                    note=f"{instrument_id} {scope} "
                                         f"{policy.policy_id} v{policy.version}"):
            self.store.insert_evaluation(ev)
            self._maybe_record_transition(ev, details)
        return ev

    def evaluate_universe(self, scope: str, policy: EligibilityPolicy,
                          inputs_by_instrument: dict,
                          evaluated_at=None, batch_id: str = ""
                          ) -> list[EligibilityEvaluation]:
        """Evaluate every known instrument under one policy.

        ``inputs_by_instrument`` maps instrument_id -> inputs dict;
        instruments absent from the mapping are evaluated with empty
        inputs (their input-requiring requirements become UNASSESSED).
        """
        evaluated_at = pd.Timestamp(evaluated_at) if evaluated_at is not None \
            else pd.Timestamp.now(tz="UTC")
        if evaluated_at.tzinfo is None:
            raise ValueError("evaluated_at must be timezone-aware")
        evaluated_at = evaluated_at.tz_convert("UTC")

        results = []
        with self.store.transaction("evaluate_universe",
                                    note=f"{scope} {policy.policy_id} "
                                         f"v{policy.version}"):
            for inst in self.store.list_instruments():
                iid = inst["instrument_id"]
                inputs = inputs_by_instrument.get(iid, {})
                obs = self.store.observation_at_or_before(iid, evaluated_at)
                decision, reason, details = pol.evaluate_policy(
                    policy, inst, obs, inputs)
                ev = EligibilityEvaluation(
                    evaluation_id=_new_id("ev"), instrument_id=iid,
                    scope=scope, policy_id=policy.policy_id,
                    policy_version=policy.version, decision=decision,
                    reason=reason, evaluated_at=evaluated_at,
                    inputs_hash=pol.inputs_hash(inputs), inputs=inputs,
                    observation_id=obs["observation_id"] if obs else None,
                    batch_id=batch_id)
                self.store.insert_evaluation(ev)
                self._maybe_record_transition(ev, details)
                results.append(ev)
        return results

    def _maybe_record_transition(self, ev: EligibilityEvaluation,
                                 details: list) -> None:
        """Record an eligibility transition if the decision changed."""
        # Prior evaluation = latest row other than the one just inserted.
        prev = self.store.latest_evaluation(
            ev.instrument_id, ev.scope, as_of=ev.evaluated_at,
            exclude_evaluation_id=ev.evaluation_id)
        from_state = prev["decision"] if prev else "unassessed"
        if from_state == ev.decision:
            return
        self.store.insert_transition(EligibilityTransition(
            transition_id=_new_id("tr"), instrument_id=ev.instrument_id,
            kind="eligibility", scope=ev.scope,
            from_state=from_state, to_state=ev.decision,
            reason=ev.reason, effective_at=ev.evaluated_at,
            policy_id=ev.policy_id, policy_version=ev.policy_version,
            evaluation_id=ev.evaluation_id))

    # ------------------------------------------------------------------
    # Point-in-time queries
    # ------------------------------------------------------------------
    def get_eligible_instruments(self, as_of, scope: str = SCOPE_GENERAL,
                                 policy_id: Optional[str] = None,
                                 policy_version: Optional[int] = None
                                 ) -> list[dict]:
        """Universe eligible at ``as_of`` under recorded history.

        Returns one row per instrument whose LATEST evaluation at/before
        ``as_of`` (optionally restricted to a policy version) is
        ``eligible``. Each row includes the instrument identity, the
        evaluation provenance (policy id/version, evaluated_at) and the
        exchange trading status observed at ``as_of`` — exchange status
        is reported separately and is NOT conflated with eligibility.

        Instruments with no evaluation at/before ``as_of`` are absent
        (unknown membership stays unknown).
        """
        as_of = pd.Timestamp(as_of)
        if as_of.tzinfo is None:
            raise ValueError("as_of must be timezone-aware")
        as_of = as_of.tz_convert("UTC")

        rows = []
        for ev in self.store.evaluations_for_universe(
                scope, as_of=as_of, policy_id=policy_id,
                policy_version=policy_version):
            if ev["decision"] != DECISION_ELIGIBLE:
                continue
            inst = self.store.get_instrument(ev["instrument_id"])
            obs = self.store.observation_at_or_before(
                ev["instrument_id"], as_of)
            rows.append({
                "instrument_id": ev["instrument_id"],
                "exchange": inst["exchange"],
                "market_type": inst["market_type"],
                "native_symbol": inst["native_symbol"],
                "base_asset": inst["base_asset"],
                "quote_asset": inst["quote_asset"],
                "settlement_asset": inst["settlement_asset"],
                "contract_type": inst["contract_type"],
                "eligibility": ev["decision"],
                "scope": ev["scope"],
                "policy_id": ev["policy_id"],
                "policy_version": ev["policy_version"],
                "evaluated_at": _parse(ev["evaluated_at"]),
                "exchange_status": obs["exchange_status"] if obs else "",
                "exchange_status_raw":
                    obs["exchange_status_raw"] if obs else "",
                "observed_at": _parse(obs["observed_at"]) if obs else None,
            })
        return rows

    def get_universe_state(self, as_of, scope: str = SCOPE_GENERAL,
                           policy_id: Optional[str] = None,
                           policy_version: Optional[int] = None
                           ) -> list[dict]:
        """Full per-instrument state at ``as_of`` (all decisions)."""
        as_of = pd.Timestamp(as_of)
        if as_of.tzinfo is None:
            raise ValueError("as_of must be timezone-aware")
        as_of = as_of.tz_convert("UTC")

        rows = []
        for ev in self.store.evaluations_for_universe(
                scope, as_of=as_of, policy_id=policy_id,
                policy_version=policy_version):
            inst = self.store.get_instrument(ev["instrument_id"])
            obs = self.store.observation_at_or_before(
                ev["instrument_id"], as_of)
            rows.append({
                "instrument_id": ev["instrument_id"],
                "exchange": inst["exchange"],
                "market_type": inst["market_type"],
                "native_symbol": inst["native_symbol"],
                "eligibility": ev["decision"],
                "reason": ev["reason"],
                "scope": ev["scope"],
                "policy_id": ev["policy_id"],
                "policy_version": ev["policy_version"],
                "evaluated_at": _parse(ev["evaluated_at"]),
                "exchange_status": obs["exchange_status"] if obs else "",
            })
        return rows

    def get_instrument_state(self, instrument_id: str, as_of,
                             scope: str = SCOPE_GENERAL) -> Optional[dict]:
        """Point-in-time state of one instrument (identity + latest
        observation + latest eligibility evaluation + transitions)."""
        as_of = pd.Timestamp(as_of)
        if as_of.tzinfo is None:
            raise ValueError("as_of must be timezone-aware")
        as_of = as_of.tz_convert("UTC")

        inst = self.store.get_instrument(instrument_id)
        if inst is None:
            return None
        obs = self.store.observation_at_or_before(instrument_id, as_of)
        ev = self.store.latest_evaluation(instrument_id, scope, as_of=as_of)
        transitions = self.store.transitions_for(
            instrument_id, as_of=as_of)
        return {
            "instrument": inst,
            "observation": obs,
            "eligibility": ev,
            "transitions": transitions,
        }

    def list_transitions(self, instrument_id: str, kind: Optional[str] = None,
                         scope: Optional[str] = None, as_of=None) -> list[dict]:
        return self.store.transitions_for(instrument_id, kind=kind,
                                          scope=scope, as_of=as_of)

    def list_discovery_runs(self) -> list[dict]:
        return self.store.list_runs()

    def close(self) -> None:
        self.store.close()
