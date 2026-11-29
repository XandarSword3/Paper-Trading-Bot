"""WP-06 historical Kline backfill engine.

Downloads, validates and persists historical OHLCV Kline data for
explicitly selected instruments over explicit time ranges. Reuses the
existing data-engine infrastructure:

- ``klines._parse_klines`` / ``_INTERVAL_MS`` for parsing + interval math.
- ``BinanceClient`` for rate-limited, retry-backed REST access.
- ``pit.drop_unfinished_candles`` / ``pit.CANDLE_DELTA`` for candle closure.
- ``provenance.new_batch`` / ``stamp_rows`` / ``merge_observations`` for
  per-row acquisition provenance and idempotent merge.
- ``store.save`` / ``store.load`` for atomic Parquet persistence + manifest.

Guarantees:
- Explicit instrument selection only (no all-exchange expansion).
- Holdout/protected-window guard (PREREG IV.2) splits or rejects ranges.
- Chunked, resumable fetch: covered chunks are skipped on re-run; merge is
  idempotent (no duplicate committed data).
- Validation before commit; missing data reported, never filled.
- Historical bulk downloads never fabricate ``available_at``.
- No trading eligibility or historical universe membership is inferred.
"""
from __future__ import annotations

import time
from typing import List, Optional, Tuple

import pandas as pd

from v4_system.data_engine import pit, provenance, store
from v4_system.data_engine.binance_client import BinanceClient
from v4_system.data_engine.klines import _INTERVAL_MS, _parse_klines
from v4_system.backfill import guard, validate
from v4_system.backfill.models import (
    BackfillError, BackfillRequest, BackfillResult, CoverageReport,
    FetchError, MARKET_TYPE_TO_ENDPOINT, MARKET_TYPE_TO_FETCH_KIND,
    ValidationReport)
from v4_system.backfill.registry_resolver import resolve_instrument

# Binance kline page limits.
FAPI_LIMIT = 1500
SPOT_LIMIT = 1000


def _client_for(market_type: str) -> BinanceClient:
    kind = MARKET_TYPE_TO_FETCH_KIND[market_type]
    return BinanceClient.futures() if kind == "perp" else BinanceClient.spot()


def _endpoint_for(market_type: str) -> str:
    return MARKET_TYPE_TO_ENDPOINT[market_type]


def _limit_for(market_type: str) -> int:
    return FAPI_LIMIT if MARKET_TYPE_TO_FETCH_KIND[market_type] == "perp" \
        else SPOT_LIMIT


def _ms(ts: pd.Timestamp) -> int:
    return int(ts.timestamp() * 1000)


def _ts(ms: int) -> pd.Timestamp:
    return pd.Timestamp(ms, unit="ms", tz="UTC")


# ---------------------------------------------------------------------------
# Low-level paginated fetch (page-by-page, empty-tolerant, resumable cursor)
# ---------------------------------------------------------------------------

def _fetch_pages(client: BinanceClient, path: str, symbol: str,
                 interval: str, start: pd.Timestamp, end: pd.Timestamp,
                 limit: int, key_param: str = "symbol",
                 max_pages: int = 100000) -> pd.DataFrame:
    """Page forward through a kline endpoint for [start, end] inclusive.

    Returns a parsed DataFrame (may be empty). Never raises on empty
    response; raises FetchError only on transport failure (BinanceClient
    already retries). ``end`` is inclusive on candle open time.
    """
    interval_ms = _INTERVAL_MS[interval]
    cursor = _ms(start)
    end_ms = _ms(end)
    frames = []
    pages = 0
    while cursor <= end_ms and pages < max_pages:
        batch = client.get(path, params={
            key_param: symbol, "interval": interval,
            "startTime": cursor, "endTime": end_ms, "limit": limit,
        })
        pages += 1
        if not batch:
            break
        frames.append(_parse_klines(batch))
        last_open = int(batch[-1][0])
        next_cursor = last_open + interval_ms
        if next_cursor <= cursor:  # no-progress guard
            break
        cursor = next_cursor
        if len(batch) < limit:
            break
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


# ---------------------------------------------------------------------------
# Chunking + coverage
# ---------------------------------------------------------------------------

def _chunk_ranges(start: pd.Timestamp, end: pd.Timestamp,
                  timeframe: str, chunk_bars: int
                  ) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    """Split [start, end] inclusive into chunks of <= chunk_bars bars."""
    delta = pit.CANDLE_DELTA[timeframe]
    chunks = []
    cursor = start
    while cursor <= end:
        # chunk covers chunk_bars bars: [cursor, cursor + (chunk_bars-1)*delta]
        cend = cursor + (chunk_bars - 1) * delta
        if cend > end:
            cend = end
        chunks.append((cursor, cend))
        cursor = cend + delta
    return chunks


def _coverage_in_range(df: pd.DataFrame, start: pd.Timestamp,
                       end: pd.Timestamp, timeframe: str
                       ) -> Tuple[int, int, int]:
    """Return (present, expected, missing) candle open-times in [start,end]."""
    delta = pit.CANDLE_DELTA[timeframe]
    expected_idx = pd.date_range(start, end, freq=delta, tz="UTC")
    expected = len(expected_idx)
    if df is None or len(df) == 0:
        return 0, expected, expected
    idx = df.index.tz_convert("UTC")
    present = int(((idx >= start) & (idx <= end)).sum())
    # Count distinct expected open-times present.
    present_set = set(idx[(idx >= start) & (idx <= end)])
    missing = sum(1 for t in expected_idx if t not in present_set)
    return present, expected, missing


# ---------------------------------------------------------------------------
# Provenance stamping helper (mirrors refresh._stamp_new_rows)
# ---------------------------------------------------------------------------

def _stamp_new_rows(new: pd.DataFrame, *, source: str, endpoint: str,
                    method: str) -> Tuple[pd.DataFrame, Optional[dict]]:
    if new is None or len(new) == 0:
        return new, None
    batch = provenance.new_batch(source=source, source_type="rest_api",
                                 endpoint=endpoint, method=method)
    stamped = provenance.stamp_rows(new, batch)
    return stamped, {batch.batch_id: batch.to_dict()}


# ---------------------------------------------------------------------------
# Mandatory registry identity verification (before any exchange access)
# ---------------------------------------------------------------------------

def _verify_request_instrument(request: BackfillRequest, registry=None,
                               registry_root=None) -> None:
    """Verify the request's instrument is registered and consistent.

    Resolves the canonical instrument id through the WP-02 registry and
    confirms the request's InstrumentSelection matches the registered
    identity field-by-field. Raises BackfillError on any failure. This
    runs BEFORE any exchange client is constructed or any network request
    is made, so an invalid identity results in zero exchange requests.
    """
    inst = request.instrument
    resolved = resolve_instrument(inst.instrument_id, registry=registry,
                                  registry_root=registry_root)
    mismatches = []
    if resolved.exchange != inst.exchange:
        mismatches.append(f"exchange {inst.exchange!r} != {resolved.exchange!r}")
    if resolved.market_type != inst.market_type:
        mismatches.append(
            f"market_type {inst.market_type!r} != {resolved.market_type!r}")
    if resolved.native_symbol != inst.native_symbol:
        mismatches.append(
            f"native_symbol {inst.native_symbol!r} != {resolved.native_symbol!r}")
    if mismatches:
        raise BackfillError(
            f"instrument identity mismatch for {inst.instrument_id!r}: "
            + "; ".join(mismatches))


# ---------------------------------------------------------------------------
# Main backfill entry point
# ---------------------------------------------------------------------------

def backfill_request(request: BackfillRequest,
                     client: Optional[BinanceClient] = None,
                     spot_client: Optional[BinanceClient] = None,
                     registry=None,
                     registry_root=None) -> BackfillResult:
    """Execute one BackfillRequest.

    ``client``/``spot_client`` are injectable for testing (mock transport).
    ``registry``/``registry_root`` select the WP-02 Universe Registry used
    for MANDATORY identity resolution before any exchange access. When
    neither is supplied, the canonical ``config.UNIVERSE_REGISTRY_DIR``
    is used. Registry membership establishes canonical instrument identity
    only — NOT trading eligibility or historical universe membership.
    """
    inst = request.instrument
    result = BackfillResult(request=request, status="failed")

    # --- mandatory registry identity resolution (before any exchange access) ---
    try:
        _verify_request_instrument(request, registry=registry,
                                   registry_root=registry_root)
    except BackfillError as exc:
        result.status = "failed"
        result.error = str(exc)
        return result

    # --- holdout guard ---
    end_effective = request.end
    if end_effective is None:
        # Clamp to last closed candle now.
        now = pd.Timestamp.now(tz="UTC")
        end_effective = pit.last_closed_open(now, request.timeframe)
    try:
        allowed = guard.guard_range(request.start, end_effective,
                                    instrument_id=inst.instrument_id)
    except BackfillError as exc:
        result.status = "failed"
        result.error = str(exc)
        return result
    excluded = guard.excluded_windows(request.start, end_effective)
    if excluded:
        result.notes.append(
            f"excluded {len(excluded)} protected window(s): "
            + ", ".join(f"[{a},{b})" for a, b in excluded))

    if request.dry_run:
        # Report what WOULD be downloaded without fetching.
        total_expected = 0
        total_present = 0
        for a, b in allowed:
            for cs, ce in _chunk_ranges(a, b, request.timeframe,
                                        request.chunk_bars):
                _, exp, _ = _coverage_in_range(None, cs, ce,
                                               request.timeframe)
                total_expected += exp
        result.status = "dry_run"
        result.coverage = CoverageReport(
            dataset_name=request.dataset_name,
            instrument_id=inst.instrument_id,
            timeframe=request.timeframe,
            requested_start=request.start, requested_end=end_effective,
            expected_rows=total_expected,
            excluded_windows=[(a.isoformat(), b.isoformat())
                              for a, b in excluded])
        result.notes.append("dry_run: no data fetched or persisted")
        return result

    # --- clients ---
    market_type = inst.market_type
    if market_type == "usdm_perp":
        client = client or _client_for(market_type)
        spot_client = None
    else:
        spot_client = spot_client or _client_for(market_type)
        client = None
    active_client = client if market_type == "usdm_perp" else spot_client
    path = _endpoint_for(market_type)
    limit = _limit_for(market_type)
    symbol = inst.native_symbol
    interval = request.timeframe

    dataset_name = request.dataset_name

    # Track whether any chunk was fetched (for no_data status).
    any_fetched = False
    last_validation: Optional[ValidationReport] = None

    # Process each allowed sub-range, chunk by chunk.
    for a, b in allowed:
        for cstart, cend in _chunk_ranges(a, b, interval, request.chunk_bars):
            # Load existing dataset (cached per chunk; reload after save).
            existing = _load_existing(dataset_name)
            present, expected, missing = _coverage_in_range(
                existing, cstart, cend, interval)
            if missing == 0 and expected > 0:
                # Chunk already fully covered -> skip (resume).
                continue

            # Fetch the chunk range.
            try:
                new = _fetch_pages(active_client, path, symbol, interval,
                                   cstart, cend, limit)
            except Exception as exc:
                result.status = "failed"
                result.error = f"fetch failed for {dataset_name} " \
                               f"[{cstart},{cend}]: {type(exc).__name__}: {exc}"
                return result

            if new is None or len(new) == 0:
                # No data for this chunk (e.g. before listing). Skip.
                continue

            any_fetched = True

            # Drop unfinished candles (never persist an in-progress bar).
            now = pd.Timestamp.now(tz="UTC")
            new = pit.drop_unfinished_candles(new, interval, now)
            if len(new) == 0:
                continue

            # Validate the fetched chunk.
            vrep = validate.validate_klines(
                new, timeframe=interval, start=cstart, end=cend,
                instrument_id=inst.instrument_id)
            last_validation = vrep
            if not vrep.ok:
                result.status = "failed"
                result.error = (f"validation failed for {dataset_name} "
                                f"[{cstart},{cend}]: " + "; ".join(vrep.issues))
                result.validation = vrep
                return result

            # Dedupe + stamp provenance + merge + save.
            new = validate.dedupe_klines(new)
            source = (f"binance {'fapi' if market_type == 'usdm_perp' else 'api'} "
                      f"{path} {symbol} {interval} backfill")
            stamped, batches = _stamp_new_rows(
                new, source=source, endpoint=path, method="backfill")
            merged, conflicts, evidence = provenance.merge_observations(
                existing if existing is not None else pd.DataFrame(),
                stamped, dataset=dataset_name)
            # Re-apply candle closure on merged (safety).
            merged = pit.drop_unfinished_candles(merged, interval, now)
            store.save(
                merged, dataset_name,
                source=f"backfill {dataset_name}", symbol=symbol,
                timeframe=interval,
                extra={"backfill": {
                    "instrument_id": inst.instrument_id,
                    "market_type": market_type,
                    "chunk_start": str(cstart), "chunk_end": str(cend),
                    "validation": vrep.to_dict(),
                }},
                batches=batches, conflicts=conflicts, evidence=evidence)

    # --- final coverage ---
    final_df = _load_existing(dataset_name)
    cov = _final_coverage(final_df, request, end_effective, excluded,
                          resumed=any_fetched)
    result.coverage = cov
    result.validation = last_validation
    result.status = "completed" if any_fetched else "no_data"
    if not any_fetched:
        result.notes.append("no new data fetched (all chunks covered or empty)")
    return result


def _load_existing(dataset_name: str) -> Optional[pd.DataFrame]:
    try:
        return store.load(dataset_name)
    except FileNotFoundError:
        return None


def _final_coverage(df: Optional[pd.DataFrame], request: BackfillRequest,
                    end_effective: pd.Timestamp,
                    excluded, resumed: bool) -> CoverageReport:
    cov = CoverageReport(
        dataset_name=request.dataset_name,
        instrument_id=request.instrument.instrument_id,
        timeframe=request.timeframe,
        requested_start=request.start, requested_end=end_effective,
        excluded_windows=[(a.isoformat(), b.isoformat()) for a, b in excluded],
        resumed=resumed)
    if df is None or len(df) == 0:
        cov.expected_rows = 0
        cov.missing_intervals = 0
        cov.full_coverage = False
        return cov
    cov.rows = int(len(df))
    cov.first_open = df.index.min()
    cov.last_open = df.index.max()
    # Coverage over the FULL requested range (across allowed sub-ranges).
    total_expected = 0
    total_missing = 0
    for a, b in guard.subtract_protected(request.start, end_effective):
        for cs, ce in _chunk_ranges(a, b, request.timeframe,
                                    request.chunk_bars):
            _, exp, miss = _coverage_in_range(df, cs, ce, request.timeframe)
            total_expected += exp
            total_missing += miss
    cov.expected_rows = total_expected
    cov.missing_intervals = total_missing
    cov.full_coverage = (total_missing == 0 and total_expected > 0)
    return cov


def backfill_requests(requests: List[BackfillRequest],
                      client: Optional[BinanceClient] = None,
                      spot_client: Optional[BinanceClient] = None,
                      registry=None,
                      registry_root=None) -> List[BackfillResult]:
    """Execute multiple backfill requests.

    ALL selected instrument identities are validated through the WP-02
    registry BEFORE any network retrieval begins. An invalid instrument
    in the batch is rejected up front; valid instruments in the same
    batch still proceed (the error was already discovered before any
    exchange request). Invalid requests produce a failed result with
    zero exchange requests.
    """
    # Phase 1: validate every instrument identity before any download.
    pre_results: dict[int, BackfillResult] = {}
    valid_indices = []
    for i, req in enumerate(requests):
        try:
            _verify_request_instrument(req, registry=registry,
                                       registry_root=registry_root)
            valid_indices.append(i)
        except BackfillError as exc:
            pre_results[i] = BackfillResult(request=req, status="failed",
                                            error=str(exc))

    # Phase 2: execute only the validated requests.
    results: List[Optional[BackfillResult]] = [None] * len(requests)
    for i, res in pre_results.items():
        results[i] = res
    for i in valid_indices:
        results[i] = backfill_request(requests[i], client=client,
                                      spot_client=spot_client,
                                      registry=registry,
                                      registry_root=registry_root)
    return results  # type: ignore[return-value]
