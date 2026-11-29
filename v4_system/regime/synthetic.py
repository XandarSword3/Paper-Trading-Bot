"""Test-only synthetic regime fixtures for WP-08.

These are ENGINEERING FIXTURES, not production regime models. They exist
to demonstrate the estimator interface, typed outputs, scope handling,
PIT behavior and persistence using deterministic synthetic data.

The illustrative state space uses synthetic labels (``synthetic_low`` /
``synthetic_high``) deliberately NOT named trend/range/vol to avoid
implying a canonical regime taxonomy. No real-data fitting occurs.
"""
from __future__ import annotations

from typing import Optional

import pandas as pd

from v4_system.regime.estimator import (
    EstimationRequest, EstimationResult, EstimatorSpec, RegimeEstimator)
from v4_system.regime.models import (
    RegimeState, Scope, StateSpace, StateSpaceLabel)
from v4_system.regime.outputs import CategoricalOutput

# Illustrative, NON-AUTHORITATIVE state space for tests only.
SYNTHETIC_STATE_SPACE_ID = "synthetic_regime_space"
SYNTHETIC_STATE_SPACE_V1 = StateSpace(
    state_space_id=SYNTHETIC_STATE_SPACE_ID,
    version=1,
    labels=(
        StateSpaceLabel(label_id="synthetic_low",
                        label="Synthetic Low",
                        description="TEST FIXTURE: low synthetic feature value"),
        StateSpaceLabel(label_id="synthetic_high",
                        label="Synthetic High",
                        description="TEST FIXTURE: high synthetic feature value"),
    ),
    description="ILLUSTRATIVE TEST-ONLY state space; not a canonical "
                "regime taxonomy; no real-data semantics.",
    authoritative=False,
)


def make_synthetic_state_space(version: int = 1) -> StateSpace:
    """Return the illustrative synthetic state space (test fixture)."""
    if version == 1:
        return SYNTHETIC_STATE_SPACE_V1
    # A second version with an added label, for version-change tests.
    return StateSpace(
        state_space_id=SYNTHETIC_STATE_SPACE_ID,
        version=version,
        labels=(
            StateSpaceLabel(label_id="synthetic_low", label="Synthetic Low"),
            StateSpaceLabel(label_id="synthetic_high", label="Synthetic High"),
            StateSpaceLabel(label_id="synthetic_mid",
                            label="Synthetic Mid",
                            description="TEST FIXTURE v2+ label"),
        ),
        description="ILLUSTRATIVE TEST-ONLY state space v" + str(version),
        authoritative=False,
    )


class SyntheticEstimator(RegimeEstimator):
    """Deterministic test-only estimator.

    Maps a single synthetic feature column ``synthetic_score`` to a label
    via a threshold. NOT a regime model; used only to exercise the
    interface end-to-end.
    """

    def __init__(self, threshold: float = 0.5,
                 state_space: StateSpace = SYNTHETIC_STATE_SPACE_V1,
                 feature_column: str = "synthetic_score"):
        self._threshold = threshold
        self._state_space = state_space
        self._feature_column = feature_column

    def spec(self) -> EstimatorSpec:
        return EstimatorSpec(
            estimator_id="synthetic_estimator",
            estimator_version="test-v1",
            state_space_id=self._state_space.state_space_id,
            state_space_version=self._state_space.version,
            supported_feature_sets=(),      # any
            supported_timeframes=("1h", "4h", "1d"),
            supported_scopes=("instrument", "market", "universe",
                              "asset_group"),
            required_lookback_bars=1,
            description="TEST FIXTURE deterministic estimator; not a regime model",
        )

    def estimate(self, request: EstimationRequest,
                 feature_provider) -> EstimationResult:
        df = feature_provider(request)
        if df is None or len(df) == 0:
            return EstimationResult(
                status="missing",
                limitations=["no feature rows returned by provider"])
        col = self._feature_column
        if col not in df.columns:
            return EstimationResult(
                status="insufficient_data",
                limitations=[f"required feature column {col!r} absent"])
        # Use the latest row at-or-before decision_time (provider should
        # already PIT-filter, but enforce causality defensively).
        if "decision_time" in df.columns:
            dt = pd.to_datetime(df["decision_time"], utc=True)
            df = df[dt <= request.decision_time]
        if len(df) == 0:
            return EstimationResult(
                status="missing",
                limitations=["no feature rows at-or-before decision_time"])
        row = df.iloc[-1]
        score = row[col]
        if pd.isna(score):
            return EstimationResult(
                status="insufficient_data",
                limitations=[f"feature {col!r} is NaN at decision_time"])
        label_id = ("synthetic_high" if float(score) >= self._threshold
                    else "synthetic_low")
        # Observation window: from earliest to latest feature decision_time.
        if "decision_time" in df.columns:
            dts = pd.to_datetime(df["decision_time"], utc=True)
            win_start = dts.min()
            win_end = dts.max()
        else:
            win_start = request.decision_time
            win_end = request.decision_time
        state = RegimeState(
            state_id="",   # assigned by service
            state_space_id=self._state_space.state_space_id,
            state_space_version=self._state_space.version,
            label_id=label_id,
            scope=request.scope,
            decision_time=request.decision_time,
            observation_window_start=win_start,
            observation_window_end=win_end,
            estimator_id="synthetic_estimator",
            estimator_version="test-v1",
            feature_set_id=request.feature_set_id,
            feature_set_version=request.feature_set_version,
            data_mode=request.data_mode,
            native_output=CategoricalOutput(label_id=label_id,
                                            confidence=None),
            computed_at=pd.Timestamp.now(tz="UTC"),
            provenance={
                "feature_column": col,
                "score": float(score),
                "threshold": self._threshold,
                "synthetic": True,
            },
            status="estimated",
            available_basis="unknown",
        )
        return EstimationResult(
            status="estimated", states=[state],
            lineage={"feature_rows": int(len(df)),
                     "synthetic": True})
