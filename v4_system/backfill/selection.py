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

Registry resolution (optional): when a WP-02 ``UniverseRegistry`` is
provided, the instrument is looked up to enrich metadata (base/quote
assets) and to record whether it is registered. A missing registry entry
is NOT a download blocker (the instrument id is self-contained), but it
is recorded explicitly; production backfills should use registered
instruments.
"""
from __future__ import annotations

import json
from typing import Iterable, Optional

import pandas as pd

from v4_system.data_engine import pit
from v4_system.universe.identity import parse_instrument_id
from v4_system.backfill.models import (
    BackfillRequest, InstrumentSelection, SelectionError,
    SUPPORTED_EXCHANGES, SUPPORTED_MARKET_TYPES)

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
                     registry=None) -> InstrumentSelection:
    """Parse and validate a canonical instrument id.

    ``registry`` (optional) is a WP-02 UniverseRegistry used to enrich
    metadata and record registration status. Never required for the
    download itself.
    """
    if not instrument_id or not isinstance(instrument_id, str):
        raise SelectionError("instrument_id must be a non-empty string")
    try:
        exchange, market_type, native_symbol = parse_instrument_id(
            instrument_id.strip())
    except ValueError as exc:
        raise SelectionError(f"invalid instrument_id {instrument_id!r}: {exc}") from exc

    exchange = exchange.strip().lower()
    market_type = market_type.strip().lower()
    native_symbol = native_symbol.strip().upper()

    if exchange not in SUPPORTED_EXCHANGES:
        raise SelectionError(
            f"unsupported exchange {exchange!r}; supported: "
            f"{list(SUPPORTED_EXCHANGES)}")
    if market_type not in SUPPORTED_MARKET_TYPES:
        raise SelectionError(
            f"unsupported market_type {market_type!r} for {instrument_id!r}; "
            f"supported: {list(SUPPORTED_MARKET_TYPES)}. Inverse/coin-margined "
            f"perpetuals are not supported by this backfill.")

    base_asset = ""
    quote_asset = ""
    registered = False
    if registry is not None:
        try:
            rec = registry.store.get_instrument(instrument_id.strip())
        except Exception:
            rec = None
        if rec is not None:
            registered = True
            base_asset = rec.get("base_asset", "") or ""
            quote_asset = rec.get("quote_asset", "") or ""

    return InstrumentSelection(
        instrument_id=f"{exchange}:{market_type}:{native_symbol}",
        exchange=exchange, market_type=market_type,
        native_symbol=native_symbol,
        base_asset=base_asset, quote_asset=quote_asset,
        registered_in_universe=registered)


def make_request(instrument_id: str, timeframe: str,
                 start, end=None, dry_run: bool = False,
                 chunk_bars: int = 50000,
                 registry=None) -> BackfillRequest:
    """Build a validated BackfillRequest from explicit arguments."""
    instrument = parse_instrument(instrument_id, registry=registry)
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


def load_manifest(path: str, registry=None) -> list:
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
                registry=registry))
    return requests


def expand_requests(instrument_ids: Iterable[str],
                    timeframes: Iterable[str],
                    start, end=None, dry_run: bool = False,
                    chunk_bars: int = 50000,
                    registry=None) -> list:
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
                registry=registry))
    return requests
