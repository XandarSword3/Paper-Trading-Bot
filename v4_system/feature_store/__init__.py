"""V4 shared feature store (WP-04).

Reusable, versioned, point-in-time-aware feature infrastructure for the
whole V4 system. See ``v4_system/FEATURE_STORE.md``.
"""
from v4_system.feature_store.models import (
    DATA_MODE_AVAILABILITY, DATA_MODE_EVENT_TIME, DATA_MODES,
    FeatureDefinition, FeatureSet, FeatureSetMember, FeatureStoreError,
    DefinitionError, ComputationError, MaterializationError,
    MaterializationRecord, KIND_OHLCV, KIND_FUNDING, KIND_CROSS_ASSET,
    SOURCE_KINDS, PIT_LABEL_EVENT_TIME, PIT_LABEL_AVAILABILITY)
from v4_system.feature_store.registry import FeatureResult, FeatureStore
from v4_system.feature_store.catalog import build_catalog

__all__ = [
    "FeatureStore", "FeatureResult", "FeatureDefinition", "FeatureSet",
    "FeatureSetMember", "MaterializationRecord",
    "FeatureStoreError", "DefinitionError", "ComputationError",
    "MaterializationError",
    "DATA_MODE_EVENT_TIME", "DATA_MODE_AVAILABILITY", "DATA_MODES",
    "KIND_OHLCV", "KIND_FUNDING", "KIND_CROSS_ASSET", "SOURCE_KINDS",
    "PIT_LABEL_EVENT_TIME", "PIT_LABEL_AVAILABILITY",
    "build_catalog",
]
