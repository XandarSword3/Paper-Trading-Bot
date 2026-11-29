"""Explicit instrument selection for WP-06 backfill.

Instrument selection is ALWAYS explicit: one or more canonical instrument
ids, explicit timeframes, explicit start/end. There is NO automatic
all-exchange expansion and NO automatic trading eligibility.

Selection sources:
- CLI arguments (single or repeated).
- A JSON manifest file listing selections (reusable, versionable).

Each instrument id is parsed via WP-02 ``identity.parse_instrument_id``
and validated against the supported exchange/market types. The native
symbol is the third component of the id — it is NEVER independently
supplied, so identity cannot disagree with itself.

Registry resolution (MANDATORY): every instrument id is resolved through
the WP-02 Universe Registry before any exchange request can occur. A
syntactically valid but unregistered id is rejected. Registry membership
establishes canonical instrument IDENTITY only — it does NOT establish
trading eligibility or historical universe membership.
"""
from __future__ import annotations

import json
from typing import Iterable, Optional

import pandas as pd

from v4_system.data_engine import pit
from v4_system.backfill.models import (
    BackfillRequest, InstrumentSelection, SelectionError,
    SUPPORTED_EXCHANGES, SUPPORTED_MARKET_TYPES)
from v4_system.backfill.registry_resolver import resolve_instrument

# Supported candle timeframes = the WP-04/PIT candle-closure set. Extended
# Binance intervals (3m, 30m, 2h, ...) are NOT supported because they lack
# PIT candle-closure semantics in the existing architecture.
SUPPORTED_TIMEFRAMES = tuple(pit.CANDLE_DELTA.keys())


def validate_timeframe(timeframe: str) -> str:
    if timeframe not in SUPPORTED_TIMEFRAMES:
        raise SelectionError(
            f"unsupported timeframe {timeframe!r}; supported: "
            f"{list(SUPPORTED_TIMEFRAMES)} (PIT candle-closure set)")
    return timeframe


def parse_instrument(instrument_id: str,
                     registry=None,
                     registry_root: Optional[str] = None
                     ) -> InstrumentSelection:
    """Resolve and validate a canonical instrument id via the WP-02 registry.

    Registry resolution is MANDATORY: the instrument must be registered.
    ``registry`` (optional) is a WP-02 UniverseRegistry/UniverseStore
    override; ``registry_root`` is an explicit registry path override.
    Neither is a bypass — both are validated the same way. When neither
    is supplied, the canonical ``config.UNIVERSE_REGISTRY_DIR`` is used.
    """
    sel = resolve_instrument(instrument_id, registry=registry,
                             registry_root=registry_root)
    if sel.exchange not in SUPPORTED_EXCHANGES:
        raise SelectionError(
            f"unsupported exchange {sel.exchange!r}; supported: "
            f"{list(SUPPORTED_EXCHANGES)}")
    if sel.market_type not in SUPPORTED_MARKET_TYPES:
        raise SelectionError(
            f"unsupported market_type {sel.market_type!r} for "
            f"{sel.instrument_id!r}; supported: "
            f"{list(SUPPORTED_MARKET_TYPES)}. Inverse/coin-margined "
            f"perpetuals are not supported by this backfill.")
    return sel


def make_request(instrument_id: str, timeframe: str,
                 start, end=None, dry_run: bool = False,
                 chunk_bars: int = 50000,
                 registry=None,
                 registry_root: Optional[str] = None) -> BackfillRequest:
    """Build a validated BackfillRequest from explicit arguments."""
    instrument = parse_instrument(instrument_id, registry=registry,
                                  registry_root=registry_root)
    tf = validate_timeframe(timeframe)
    start_ts = pd.Timestamp(start)
    if start_ts.tzinfo is None:
        raise SelectionError("start must be timezone-aware UTC")
    start_ts = start_ts.tz_convert("UTC")
    end_ts = None
    if end is not None:
        end_ts = pd.Timestamp(end)
        if end_ts.tzinfo is None:
            raise SelectionError("end must be timezone-aware UTC")
        end_ts = end_ts.tz_convert("UTC")
    return BackfillRequest(
        instrument=instrument, timeframe=tf, start=start_ts, end=end_ts,
        dry_run=dry_run, chunk_bars=chunk_bars)


def load_manifest(path: str, registry=None,
                  registry_root: Optional[str] = None) -> list:
    """Load a JSON selection manifest into BackfillRequests.

    Manifest format::

        {
          "selections": [
            {"instrument_id": "binance:usdm_perp:BTCUSDT",
             "timeframe": "1h", "start": "2023-01-01T00:00:00Z",
             "end": "2024-01-01T00:00:00Z", "dry_run": false}
          ]
        }

    Each entry may also specify ``timeframes`` (list) to expand into one
    request per timeframe. ``chunk_bars`` is optional per entry.
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    entries = data.get("selections", data if isinstance(data, list) else [])
    if not isinstance(entries, list) or not entries:
        raise SelectionError(f"manifest {path!r} has no selections")
    requests = []
    for i, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise SelectionError(f"manifest entry {i} is not an object")
        iid = entry.get("instrument_id")
        if not iid:
            raise SelectionError(f"manifest entry {i} missing instrument_id")
        tfs = entry.get("timeframes") or [entry.get("timeframe")]
        if not tfs or not all(isinstance(t, str) for t in tfs):
            raise SelectionError(f"manifest entry {i} missing timeframe(s)")
        start = entry.get("start")
        if not start:
            raise SelectionError(f"manifest entry {i} missing start")
        end = entry.get("end")
        dry_run = bool(entry.get("dry_run", False))
        chunk_bars = int(entry.get("chunk_bars", 50000))
        for tf in tfs:
            requests.append(make_request(
                iid, tf, start, end, dry_run=dry_run, chunk_bars=chunk_bars,
                registry=registry, registry_root=registry_root))
    return requests


def expand_requests(instrument_ids: Iterable[str],
                    timeframes: Iterable[str],
                    start, end=None, dry_run: bool = False,
                    chunk_bars: int = 50000,
                    registry=None,
                    registry_root: Optional[str] = None) -> list:
    """Build the cross-product of explicit instruments × timeframes.

    This is the ONLY way multiple instruments are selected: the caller
    must enumerate them explicitly. There is no "all instruments" mode.
    """
    iids = list(instrument_ids)
    tfs = list(timeframes)
    if not iids:
        raise SelectionError("at least one instrument_id is required")
    if not tfs:
        raise SelectionError("at least one timeframe is required")
    requests = []
    for iid in iids:
        for tf in tfs:
            requests.append(make_request(
                iid, tf, start, end, dry_run=dry_run, chunk_bars=chunk_bars,
                registry=registry, registry_root=registry_root))
    return requests
