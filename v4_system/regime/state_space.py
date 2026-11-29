"""Versioned state-space registry for WP-08.

State spaces are immutable once registered. A version is identified by
``(state_space_id, version)``. Re-registering identical content is
idempotent; registering different content under the same key is an
error. Changing labels or semantics requires a new version.
"""
from __future__ import annotations

from typing import Optional

from v4_system.regime.models import StateSpace, StateSpaceError


class StateSpaceRegistry:
    """In-memory + optional persisted registry of state spaces.

    The registry itself is a thin validation/idempotency layer; durable
    persistence is handled by ``RegimeStore`` (Parquet + JSON manifest).
    """

    def __init__(self):
        self._spaces: dict = {}   # key -> StateSpace

    def register(self, state_space: StateSpace) -> StateSpace:
        """Register a state space. Idempotent for identical content."""
        key = state_space.key
        existing = self._spaces.get(key)
        if existing is not None:
            if existing.to_dict() == state_space.to_dict():
                return existing
            raise StateSpaceError(
                f"state space {key} already registered with different "
                f"content; versions are immutable")
        self._spaces[key] = state_space
        return state_space

    def get(self, state_space_id: str,
            version: Optional[int] = None) -> Optional[StateSpace]:
        if version is None:
            versions = [int(k.rsplit("@v", 1)[1])
                        for k in self._spaces
                        if k.startswith(f"{state_space_id}@v")]
            if not versions:
                return None
            version = max(versions)
        return self._spaces.get(f"{state_space_id}@v{version}")

    def require(self, state_space_id: str,
                version: Optional[int] = None) -> StateSpace:
        ss = self.get(state_space_id, version)
        if ss is None:
            raise StateSpaceError(
                f"unknown state space {state_space_id!r}"
                + (f"@v{version}" if version is not None else ""))
        return ss

    def list(self) -> list:
        return list(self._spaces.values())

    def __contains__(self, key: str) -> bool:
        return key in self._spaces

    def __len__(self) -> int:
        return len(self._spaces)
