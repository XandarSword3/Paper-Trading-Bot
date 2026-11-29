"""Regime estimator interface for WP-08.

A ``RegimeEstimator`` consumes WP-04 features and produces typed
``RegimeState`` records. The interface is generic: future implementations
(GMM, HMM, k-means, classifiers, ...) are replaceable without changing
downstream consumers.

This module defines the CONTRACT only. It does NOT implement any real
regime algorithm. The production estimator implementation remains an
explicit interface with no approved algorithm yet (real-data fitting is
prohibited by research governance §6.6).

A test-only deterministic synthetic estimator lives in ``synthetic.py``
and is explicitly a fixture, never a production regime model.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import pandas as pd

from v4_system.feature_store.models import (
    DATA_MODE_AVAILABILITY, DATA_MODE_EVENT_TIME)
from v4_system.regime.models import (
    EstimatorError, RegimeState, Scope, ScopeType)

# Reuse WP-04 data-mode constants for consistency.
DATA_MODES = (DATA_MODE_EVENT_TIME, DATA_MODE_AVAILABILITY)


@dataclass(frozen=True)
class EstimatorSpec:
    """Static description of an estimator's capabilities.

    Used for request validation before estimation. ``estimator_version``
    is a string (semver or content hash) identifying the exact
    implementation.
    """
    estimator_id: str
    estimator_version: str
    state_space_id: str
    state_space_version: int
    supported_feature_sets: tuple = ()   # tuple[(set_id, version), ...]
    supported_timeframes: tuple = ()     # e.g. ("1h", "4h")
    supported_scopes: tuple = ()         # tuple[ScopeType.value, ...]
    required_lookback_bars: int = 0      # min bars per timeframe
    required_lookback_seconds: float = 0.0
    description: str = ""

    def __post_init__(self):
        if not self.estimator_id or not self.estimator_version:
            raise EstimatorError("estimator_id and estimator_version required")
        if not self.state_space_id:
            raise EstimatorError("state_space_id required")
        if not isinstance(self.state_space_version, int) or \
                self.state_space_version < 1:
            raise EstimatorError("state_space_version must be positive int")

    def supports_feature_set(self, set_id: str, version: int) -> bool:
        if not self.supported_feature_sets:
            return True   # empty => any feature set
        return (set_id, version) in self.supported_feature_sets

    def supports_timeframe(self, timeframe: str) -> bool:
        if not self.supported_timeframes:
            return True
        return timeframe in self.supported_timeframes

    def supports_scope(self, scope_type: str) -> bool:
        if not self.supported_scopes:
            return True
        return scope_type in self.supported_scopes

    def to_dict(self) -> dict:
        return {
            "estimator_id": self.estimator_id,
            "estimator_version": self.estimator_version,
            "state_space_id": self.state_space_id,
            "state_space_version": self.state_space_version,
            "supported_feature_sets": [list(x) for x in
                                       self.supported_feature_sets],
            "supported_timeframes": list(self.supported_timeframes),
            "supported_scopes": list(self.supported_scopes),
            "required_lookback_bars": self.required_lookback_bars,
            "required_lookback_seconds": self.required_lookback_seconds,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "EstimatorSpec":
        return cls(
            estimator_id=d["estimator_id"],
            estimator_version=d["estimator_version"],
            state_space_id=d["state_space_id"],
            state_space_version=int(d["state_space_version"]),
            supported_feature_sets=tuple(
                (x[0], int(x[1])) for x in d.get("supported_feature_sets", [])),
            supported_timeframes=tuple(d.get("supported_timeframes", [])),
            supported_scopes=tuple(d.get("supported_scopes", [])),
            required_lookback_bars=int(d.get("required_lookback_bars", 0)),
            required_lookback_seconds=float(
                d.get("required_lookback_seconds", 0.0)),
            description=d.get("description", ""),
        )


@dataclass(frozen=True)
class EstimationRequest:
    """A request to estimate regime state at a decision timestamp.

    ``decision_time`` is the instant the state is needed. ``scope``
    declares the scope. ``feature_set_id``/``feature_set_version`` pin the
    WP-04 feature set. ``timeframe`` is the observation timeframe.
    ``data_mode`` selects event-time vs availability-aware input handling.
    ``as_of`` is the availability cutoff (required for availability-aware).
    ``lookback_bars`` overrides the estimator's default lookback.
    """
    decision_time: pd.Timestamp
    scope: Scope
    feature_set_id: str
    feature_set_version: int
    timeframe: str
    data_mode: str = DATA_MODE_EVENT_TIME
    as_of: Optional[pd.Timestamp] = None
    lookback_bars: Optional[int] = None
    instrument_ids: tuple = ()       # explicit instruments (scope may add)
    param_overrides: dict = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "decision_time",
                           _norm_ts(self.decision_time))
        object.__setattr__(self, "as_of",
                           _norm_ts(self.as_of) if self.as_of is not None
                           else None)
        if self.data_mode not in DATA_MODES:
            raise EstimatorError(f"unknown data_mode {self.data_mode!r}")
        if self.data_mode == DATA_MODE_AVAILABILITY and self.as_of is None:
            raise EstimatorError(
                "availability_aware mode requires as_of cutoff")
        if not self.feature_set_id:
            raise EstimatorError("feature_set_id required")
        if not isinstance(self.feature_set_version, int) or \
                self.feature_set_version < 1:
            raise EstimatorError("feature_set_version must be positive int")
        if not self.timeframe:
            raise EstimatorError("timeframe required")
        object.__setattr__(self, "instrument_ids",
                           tuple(sorted(set(self.instrument_ids))))


def _norm_ts(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


@dataclass
class EstimationResult:
    """Result of one estimation run.

    ``status`` is one of estimated/missing/insufficient_data/invalid.
    ``states`` are the produced RegimeState records (empty unless
    estimated). ``limitations`` carry human-readable caveats.
    ``lineage`` captures input provenance for the states.
    """
    status: str
    states: List[RegimeState] = field(default_factory=list)
    limitations: List[str] = field(default_factory=list)
    lineage: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == "estimated"


class RegimeEstimator(ABC):
    """Abstract regime estimator.

    Implementations MUST:
    - declare an ``EstimatorSpec`` via ``spec()``;
    - consume WP-04 features through the provided feature provider;
    - return typed ``RegimeState`` records with correct provenance;
    - never fabricate availability timestamps;
    - fail closed (missing/insufficient_data) when required inputs are
      unavailable.
    """

    @abstractmethod
    def spec(self) -> EstimatorSpec:
        """Return the estimator's static capability spec."""

    @abstractmethod
    def estimate(self, request: EstimationRequest,
                 feature_provider) -> EstimationResult:
        """Estimate regime state for ``request``.

        ``feature_provider`` is a callable
        ``(request) -> pd.DataFrame`` returning WP-04 feature rows for the
        requested scope/timeframe/decision_time, already PIT-filtered by
        the caller. The estimator must NOT fetch features itself; it
        consumes what the provider returns.
        """
