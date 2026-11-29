"""Universe registry (WP-02): dynamic instrument universe with
eligibility intervals and survivorship-bias control.

Public surface:
- ``UniverseRegistry`` — facade (discovery ingest, policies,
  evaluation, PIT queries)
- ``UniverseStore`` — Parquet + JSON-manifest persistence
- ``BinanceUniverseAdapter`` — Binance spot + USDⓈ-M perp discovery
- models: InstrumentRecord, InstrumentObservation, DiscoveryRun,
  EligibilityPolicy, EligibilityEvaluation, EligibilityTransition
"""
from v4_system.universe.binance import BinanceUniverseAdapter
from v4_system.universe.models import (
    DECISIONS, SCOPE_GENERAL, DiscoveryRun, EligibilityEvaluation,
    EligibilityPolicy, EligibilityTransition, InstrumentObservation,
    InstrumentRecord,
)
from v4_system.universe.registry import UniverseRegistry
from v4_system.universe.store import UniverseStore

__all__ = [
    "BinanceUniverseAdapter",
    "DECISIONS",
    "DiscoveryRun",
    "EligibilityEvaluation",
    "EligibilityPolicy",
    "EligibilityTransition",
    "InstrumentObservation",
    "InstrumentRecord",
    "SCOPE_GENERAL",
    "UniverseRegistry",
    "UniverseStore",
]
