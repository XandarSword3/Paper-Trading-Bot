"""Typed native estimator outputs for WP-08 regime states.

Each output type preserves DISTINCT native semantics. There is no
universal regime score and no silent conversion between types.

- ``CategoricalOutput`` — a single state label, optionally with a
  ``confidence`` float. Confidence is NOT claimed calibrated; it is
  estimator-reported metadata only.
- ``ProbabilityOutput`` — a distribution over state-space labels.
  Validated: keys must be known labels, values in [0,1], sum ~ 1.
- ``TransitionOutput`` — a from->to transition with optional probability.
- ``VectorOutput`` — a raw state vector (list of floats), optionally
  with an associated label_id.
- ``DistanceOutput`` — a distance/similarity measure to a reference
  label or centroid. NOT a probability.

Validation against a ``StateSpace`` ensures referenced label_ids exist.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from v4_system.regime.models import (
    NativeOutput, OutputError, StateSpace, register_native_output)

_PROB_TOL = 1e-6


def _check_label(state_space: StateSpace, label_id: str, ctx: str) -> None:
    if not state_space.has_label(label_id):
        raise OutputError(
            f"{ctx}: label_id {label_id!r} not in state space "
            f"{state_space.key}")


@dataclass(frozen=True)
class CategoricalOutput(NativeOutput):
    """A single categorical state label.

    ``confidence`` is optional estimator-reported metadata. It is NOT
    claimed to be a calibrated probability.
    """
    output_type: str = "categorical"
    label_id: str = ""
    confidence: Optional[float] = None

    def validate(self, state_space: StateSpace) -> None:
        _check_label(state_space, self.label_id, "categorical")
        if self.confidence is not None:
            if not (0.0 <= self.confidence <= 1.0):
                raise OutputError(
                    f"categorical confidence {self.confidence} out of [0,1]")

    def to_dict(self) -> dict:
        return {"output_type": self.output_type, "label_id": self.label_id,
                "confidence": self.confidence}

    @classmethod
    def from_dict(cls, d: dict) -> "CategoricalOutput":
        return cls(label_id=d.get("label_id", ""),
                   confidence=d.get("confidence"))


@dataclass(frozen=True)
class ProbabilityOutput(NativeOutput):
    """A probability distribution over state-space labels.

    ``probabilities`` maps label_id -> probability. Validated to be a
    proper distribution over known labels.
    """
    output_type: str = "probability"
    probabilities: dict = field(default_factory=dict)
    label_id: Optional[str] = None   # optional argmax/primary label

    def validate(self, state_space: StateSpace) -> None:
        if not self.probabilities:
            raise OutputError("probability output requires probabilities")
        total = 0.0
        for lid, p in self.probabilities.items():
            _check_label(state_space, lid, "probability")
            if not (0.0 <= p <= 1.0):
                raise OutputError(f"probability for {lid!r} out of [0,1]: {p}")
            total += p
        if abs(total - 1.0) > _PROB_TOL:
            raise OutputError(
                f"probabilities sum to {total}, expected ~1.0")
        if self.label_id is not None:
            _check_label(state_space, self.label_id, "probability.label_id")

    def to_dict(self) -> dict:
        return {"output_type": self.output_type,
                "probabilities": dict(self.probabilities),
                "label_id": self.label_id}

    @classmethod
    def from_dict(cls, d: dict) -> "ProbabilityOutput":
        return cls(probabilities=dict(d.get("probabilities") or {}),
                   label_id=d.get("label_id"))


@dataclass(frozen=True)
class TransitionOutput(NativeOutput):
    """A from->to state transition, optionally with probability."""
    output_type: str = "transition"
    from_label_id: str = ""
    to_label_id: str = ""
    probability: Optional[float] = None

    def validate(self, state_space: StateSpace) -> None:
        _check_label(state_space, self.from_label_id, "transition.from")
        _check_label(state_space, self.to_label_id, "transition.to")
        if self.probability is not None and not (0.0 <= self.probability <= 1.0):
            raise OutputError(
                f"transition probability {self.probability} out of [0,1]")

    def to_dict(self) -> dict:
        return {"output_type": self.output_type,
                "from_label_id": self.from_label_id,
                "to_label_id": self.to_label_id,
                "probability": self.probability}

    @classmethod
    def from_dict(cls, d: dict) -> "TransitionOutput":
        return cls(from_label_id=d.get("from_label_id", ""),
                   to_label_id=d.get("to_label_id", ""),
                   probability=d.get("probability"))


@dataclass(frozen=True)
class VectorOutput(NativeOutput):
    """A raw state vector (list of floats), optionally with a label."""
    output_type: str = "vector"
    state_vector: tuple = ()
    label_id: Optional[str] = None

    def validate(self, state_space: StateSpace) -> None:
        if not self.state_vector:
            raise OutputError("vector output requires state_vector")
        for v in self.state_vector:
            if not isinstance(v, (int, float)):
                raise OutputError(f"state_vector contains non-numeric {v!r}")
        if self.label_id is not None:
            _check_label(state_space, self.label_id, "vector.label_id")

    def to_dict(self) -> dict:
        return {"output_type": self.output_type,
                "state_vector": list(self.state_vector),
                "label_id": self.label_id}

    @classmethod
    def from_dict(cls, d: dict) -> "VectorOutput":
        return cls(state_vector=tuple(d.get("state_vector") or ()),
                   label_id=d.get("label_id"))


@dataclass(frozen=True)
class DistanceOutput(NativeOutput):
    """A distance/similarity measure to a reference label/centroid.

    This is NOT a probability and is NOT calibrated.
    """
    output_type: str = "distance"
    reference_label_id: str = ""
    distance: float = 0.0
    similarity: Optional[float] = None

    def validate(self, state_space: StateSpace) -> None:
        _check_label(state_space, self.reference_label_id,
                     "distance.reference_label_id")
        if self.similarity is not None and not (-1.0 <= self.similarity <= 1.0):
            raise OutputError(
                f"similarity {self.similarity} out of [-1,1]")

    def to_dict(self) -> dict:
        return {"output_type": self.output_type,
                "reference_label_id": self.reference_label_id,
                "distance": self.distance,
                "similarity": self.similarity}

    @classmethod
    def from_dict(cls, d: dict) -> "DistanceOutput":
        return cls(reference_label_id=d.get("reference_label_id", ""),
                   distance=float(d.get("distance", 0.0)),
                   similarity=d.get("similarity"))


# Register concrete types.
register_native_output("categorical", CategoricalOutput)
register_native_output("probability", ProbabilityOutput)
register_native_output("transition", TransitionOutput)
register_native_output("vector", VectorOutput)
register_native_output("distance", DistanceOutput)
