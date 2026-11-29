"""Regime service facade for WP-08.

Ties together the state-space registry, estimator specs, WP-04 feature
integration, estimation, output validation, persistence and consumer
queries.

A regime label is CONTEXT, not a trade instruction. This service does
not make trading decisions, does not gate strategies, and does not
allocate capital.
"""
from __future__ import annotations

import uuid
from typing import Callable, List, Optional

import pandas as pd

from v4_system.regime.estimator import (
    DATA_MODE_AVAILABILITY, DATA_MODE_EVENT_TIME, EstimationRequest,
    EstimationResult, EstimatorSpec, RegimeEstimator, _norm_ts)
from v4_system.regime.models import (
    AVAILABLE_BASIS_UNKNOWN, STATUS_ESTIMATED, StateError, StateSpace,
    RegimeState, Scope)
from v4_system.regime.state_space import StateSpaceRegistry
from v4_system.regime.store import RegimeStore


class RegimeService:
    """High-level facade for regime-state estimation and consumption."""

    def __init__(self, store: RegimeStore,
                 feature_store=None):
        self.store = store
        self._feature_store = feature_store
        self._spaces = StateSpaceRegistry()
        self._load_persisted_spaces()

    # ------------------------------------------------------------------
    # State spaces
    # ------------------------------------------------------------------
    def _load_persisted_spaces(self) -> None:
        for ss in self.store.list_state_spaces():
            self._spaces.register(ss)

    def register_state_space(self, ss: StateSpace) -> StateSpace:
        with self.store.transaction("register_state_space", note=ss.key):
            self.store.register_state_space(ss)
        self._spaces.register(ss)
        return ss

    def get_state_space(self, state_space_id: str,
                        version: Optional[int] = None) -> Optional[StateSpace]:
        return self._spaces.get(state_space_id, version)

    def require_state_space(self, state_space_id: str,
                            version: Optional[int] = None) -> StateSpace:
        return self._spaces.require(state_space_id, version)

    # ------------------------------------------------------------------
    # Estimator specs
    # ------------------------------------------------------------------
    def register_estimator(self, spec: EstimatorSpec) -> EstimatorSpec:
        with self.store.transaction("register_estimator",
                                    note=f"{spec.estimator_id}@"
                                         f"{spec.estimator_version}"):
            self.store.register_estimator(spec)
        return spec

    def get_estimator(self, estimator_id: str,
                      estimator_version: Optional[str] = None
                      ) -> Optional[EstimatorSpec]:
        return self.store.get_estimator(estimator_id, estimator_version)

    # ------------------------------------------------------------------
    # Feature provider (WP-04 integration)
    # ------------------------------------------------------------------
    def _default_feature_provider(self, request: EstimationRequest
                                  ) -> Callable:
        """Build a WP-04-backed feature provider for ``request``."""
        if self._feature_store is None:
            raise StateError(
                "no feature_store configured; inject a feature_provider")
        fs = self._feature_store

        def provider(req: EstimationRequest) -> pd.DataFrame:
            instruments = list(req.instrument_ids) or list(req.scope.instrument_ids)
            if not instruments:
                return pd.DataFrame()
            res = fs.get_features(
                req.feature_set_id, req.feature_set_version, instruments,
                as_of=req.decision_time, timeframe=req.timeframe,
                mode=req.data_mode)
            return res.data

        return provider

    # ------------------------------------------------------------------
    # Estimation
    # ------------------------------------------------------------------
    def run_estimator(self, estimator: RegimeEstimator,
                      request: EstimationRequest,
                      feature_provider: Optional[Callable] = None,
                      persist: bool = True) -> EstimationResult:
        """Run an estimator and (optionally) persist resulting states.

        Validates the request against the estimator spec, obtains features
        via the provider, runs estimation, validates outputs against the
        state space, assigns state_ids, and persists states.
        """
        spec = estimator.spec()
        self._validate_request(spec, request)
        state_space = self.require_state_space(
            spec.state_space_id, spec.state_space_version)

        provider = feature_provider or self._default_feature_provider(request)
        result = estimator.estimate(request, provider)

        # Validate and finalize states.
        finalized = []
        for st in result.states:
            finalized.append(self._finalize_state(st, spec, state_space,
                                                  request))
        result.states = finalized

        if persist and finalized:
            batch_id = self._persist_states(finalized, spec, request)
            # Tag states with batch_id (immutable records; store returns id).
            result.lineage["batch_id"] = batch_id
        return result

    def _validate_request(self, spec: EstimatorSpec,
                          request: EstimationRequest) -> None:
        if not spec.supports_feature_set(request.feature_set_id,
                                         request.feature_set_version):
            raise StateError(
                f"estimator {spec.estimator_id} does not support feature set "
                f"{request.feature_set_id}@v{request.feature_set_version}")
        if not spec.supports_timeframe(request.timeframe):
            raise StateError(
                f"estimator {spec.estimator_id} does not support timeframe "
                f"{request.timeframe}")
        if not spec.supports_scope(request.scope.scope_type):
            raise StateError(
                f"estimator {spec.estimator_id} does not support scope "
                f"{request.scope.scope_type}")

    def _finalize_state(self, st: RegimeState, spec: EstimatorSpec,
                        state_space: StateSpace,
                        request: EstimationRequest) -> RegimeState:
        """Validate a produced state against spec/state-space/request."""
        if st.state_space_id != spec.state_space_id or \
                st.state_space_version != spec.state_space_version:
            raise StateError(
                f"state {st.state_id} state_space "
                f"{st.state_space_key} != estimator spec "
                f"{spec.state_space_id}@v{spec.state_space_version}")
        if not state_space.has_label(st.label_id):
            raise StateError(
                f"state {st.state_id} label_id {st.label_id!r} not in "
                f"state space {state_space.key}")
        # Validate native output against the state space.
        st.native_output.validate(state_space)
        # Resolve display label.
        lbl = state_space.label(st.label_id)
        label_display = lbl.label if lbl else ""
        # Ensure state_id present.
        state_id = st.state_id or f"st-{uuid.uuid4().hex[:12]}"
        # Rebuild with resolved label + ensured id (frozen dataclass).
        return RegimeState(
            state_id=state_id,
            state_space_id=st.state_space_id,
            state_space_version=st.state_space_version,
            label_id=st.label_id, label=label_display or st.label,
            scope=st.scope,
            decision_time=st.decision_time,
            observation_window_start=st.observation_window_start,
            observation_window_end=st.observation_window_end,
            estimator_id=st.estimator_id,
            estimator_version=st.estimator_version,
            feature_set_id=st.feature_set_id,
            feature_set_version=st.feature_set_version,
            data_mode=st.data_mode,
            native_output=st.native_output,
            computed_at=st.computed_at,
            provenance=st.provenance,
            status=st.status,
            valid_from=st.valid_from,
            valid_until=st.valid_until,
            available_at=st.available_at,
            available_basis=st.available_basis,
            batch_id=st.batch_id,
        )

    def _persist_states(self, states: List[RegimeState],
                        spec: EstimatorSpec,
                        request: EstimationRequest) -> str:
        lineage = {
            "estimator_id": spec.estimator_id,
            "estimator_version": spec.estimator_version,
            "state_space_key": f"{spec.state_space_id}@v"
                               f"{spec.state_space_version}",
            "feature_set_id": request.feature_set_id,
            "feature_set_version": request.feature_set_version,
            "timeframe": request.timeframe,
            "data_mode": request.data_mode,
            "scope": request.scope.to_dict(),
            "decision_time": request.decision_time.isoformat(),
        }
        with self.store.transaction("commit_states",
                                    note=f"{spec.estimator_id} "
                                         f"{request.decision_time}"):
            batch_id = self.store.commit_states(
                states, lineage=lineage, operation="estimate",
                note=f"{spec.estimator_id}@{spec.estimator_version}")
        return batch_id

    # ------------------------------------------------------------------
    # Consumer queries
    # ------------------------------------------------------------------
    def _iter_states(self, state_space_key: Optional[str] = None
                     ) -> List[RegimeState]:
        """Load all persisted states (optionally filtered by state space)."""
        out: List[RegimeState] = []
        for rec in self.store.list_state_batches(state_space_key):
            out.extend(self.store.load_states(rec.batch_id))
        return out

    def _scope_matches(self, st: RegimeState, scope: Scope) -> bool:
        if st.scope.scope_type != scope.scope_type:
            return False
        if scope.scope_key and st.scope.scope_key != scope.scope_key:
            return False
        # Instrument overlap: if query specifies instruments, state must
        # cover them (state instrument_ids superset or equal).
        if scope.instrument_ids:
            st_ids = set(st.scope.instrument_ids)
            q_ids = set(scope.instrument_ids)
            if st.scope.scope_type == "instrument":
                return st_ids == q_ids
            # For broader scopes, require the state's instruments to
            # include all queried instruments (or state has none = all).
            if st_ids and not q_ids.issubset(st_ids):
                return False
        return True

    def _valid_at(self, st: RegimeState, as_of: pd.Timestamp) -> bool:
        """A state is valid at as_of if decision_time <= as_of and the
        validity interval (if any) covers as_of."""
        if st.decision_time > as_of:
            return False
        if st.valid_from is not None and as_of < st.valid_from:
            return False
        if st.valid_until is not None and as_of > st.valid_until:
            return False
        return True

    def latest_state(self, scope: Scope, as_of,
                     state_space_key: Optional[str] = None,
                     estimator_key: Optional[str] = None
                     ) -> Optional[RegimeState]:
        """Latest valid state for ``scope`` at ``as_of``.

        Returns the state with the greatest ``decision_time <= as_of``
        whose validity interval covers ``as_of``. Returns None if no
        valid state exists (missing/stale handled by caller via status).
        """
        as_of = _norm_ts(as_of)
        candidates = [st for st in self._iter_states(state_space_key)
                      if self._scope_matches(st, scope)
                      and self._valid_at(st, as_of)
                      and st.status == STATUS_ESTIMATED]
        if estimator_key:
            candidates = [st for st in candidates
                          if f"{st.estimator_id}@{st.estimator_version}"
                          == estimator_key]
        if not candidates:
            return None
        return max(candidates, key=lambda s: s.decision_time)

    def state_history(self, scope: Scope, start=None, end=None,
                      state_space_key: Optional[str] = None
                      ) -> List[RegimeState]:
        """All states for ``scope`` within [start, end] by decision_time."""
        start = _norm_ts(start) if start is not None else None
        end = _norm_ts(end) if end is not None else None
        out = []
        for st in self._iter_states(state_space_key):
            if not self._scope_matches(st, scope):
                continue
            if start is not None and st.decision_time < start:
                continue
            if end is not None and st.decision_time > end:
                continue
            out.append(st)
        return sorted(out, key=lambda s: s.decision_time)

    def is_stale(self, st: RegimeState, as_of,
                 max_age_seconds: Optional[float] = None) -> bool:
        """Whether a state is stale relative to ``as_of``.

        A state is stale if ``as_of`` is beyond its ``valid_until`` (when
        set) or, if ``max_age_seconds`` is provided, if
        ``as_of - decision_time`` exceeds it. No arbitrary stability rules
        are invented; staleness is explicit via validity intervals or an
        explicit max-age supplied by the caller.
        """
        as_of = _norm_ts(as_of)
        if st.valid_until is not None and as_of > st.valid_until:
            return True
        if max_age_seconds is not None:
            age = (as_of - st.decision_time).total_seconds()
            if age > max_age_seconds:
                return True
        return False

    # ------------------------------------------------------------------
    # Integrity
    # ------------------------------------------------------------------
    def verify_integrity(self) -> dict:
        return self.store.verify_integrity()

    def cleanup_orphans(self) -> list:
        return self.store.cleanup_orphans()

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> "RegimeService":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
