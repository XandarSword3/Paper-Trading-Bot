"""V4 regime-state infrastructure (WP-08).

Engineering prototype: typed regime-state contract, versioned state
spaces, estimator interface, WP-04 feature integration, point-in-time
handling, Parquet+JSON persistence and consumer queries.

This is NOT a validated regime model. No real-data fitting is implemented
or authorized. See ``v4_system/REGIME.md``.
"""
from v4_system.regime.models import (
    AVAILABLE_BASIS_RECEIPT, AVAILABLE_BASIS_UNKNOWN, AVAILABLE_BASES,
    STATE_STATUSES, STATUS_ESTIMATED, STATUS_INVALID, STATUS_MISSING,
    STATUS_STALE, SCOPE_TYPES, Scope, ScopeType, StateError, StateSpace,
    StateSpaceError, StateSpaceLabel, OutputError, EstimatorError,
    PersistenceError, RegimeError, RegimeState, NativeOutput)
from v4_system.regime.outputs import (
    CategoricalOutput, ProbabilityOutput, TransitionOutput, VectorOutput,
    DistanceOutput)
from v4_system.regime.state_space import StateSpaceRegistry
from v4_system.regime.estimator import (
    DATA_MODES, EstimationRequest, EstimationResult, EstimatorSpec,
    RegimeEstimator)
from v4_system.regime.store import RegimeStore, StateBatchRecord
from v4_system.regime.service import RegimeService

__all__ = [
    # models
    "RegimeError", "StateSpaceError", "StateError", "OutputError",
    "EstimatorError", "PersistenceError",
    "Scope", "ScopeType", "SCOPE_TYPES",
    "StateSpace", "StateSpaceLabel", "RegimeState", "NativeOutput",
    "STATUS_ESTIMATED", "STATUS_MISSING", "STATUS_STALE", "STATUS_INVALID",
    "STATE_STATUSES",
    "AVAILABLE_BASIS_UNKNOWN", "AVAILABLE_BASIS_RECEIPT", "AVAILABLE_BASES",
    # outputs
    "CategoricalOutput", "ProbabilityOutput", "TransitionOutput",
    "VectorOutput", "DistanceOutput",
    # state space registry
    "StateSpaceRegistry",
    # estimator interface
    "EstimatorSpec", "EstimationRequest", "EstimationResult",
    "RegimeEstimator", "DATA_MODES",
    # persistence + service
    "RegimeStore", "StateBatchRecord", "RegimeService",
]
