# WP-06 — Historical Kline Backfill and Expanded Instrument Coverage

Data-engineering package for downloading, validating and persisting
historical OHLCV Kline data for **explicitly selected** instruments over
**explicit** time ranges. It is NOT a strategy-research package and does
NOT establish trading eligibility or historical universe membership.

## Package layout

```
v4_system/backfill/
  models.py      BackfillRequest, InstrumentSelection, CoverageReport,
                 ValidationReport, BackfillResult, errors
  selection.py   Explicit instrument/timeframe/range selection, manifest
                 loading
  registry_resolver.py  Mandatory WP-02 registry identity resolution
  guard.py       Holdout/protected-window guard (PREREG IV.2)
  validate.py    Kline validation (identity, timestamps, OHLCV, coverage)
  engine.py      Chunked fetch + validate + merge + save, resume, provenance
  cli.py         Command-line entry point
```

## Supported coverage

- **Exchange**: Binance only (`binance`).
- **Market types**: `usdm_perp` (USDⓈ-M perpetual) and `spot`. Inverse /
  coin-margined perpetuals (`coin_perp`) are NOT supported.
- **Instrument identity**: canonical WP-02 composite id
  `{exchange}:{market_type}:{native_symbol}` (e.g.
  `binance:usdm_perp:BTCUSDT`). The native symbol is the third component;
  it is never independently supplied.
- **Timeframes**: the PIT candle-closure set `1m, 5m, 15m, 1h, 4h, 1d`
  (`pit.CANDLE_DELTA`). Extended Binance intervals (3m, 30m, 2h, 6h, 8h,
  12h) are NOT supported because they lack PIT candle-closure semantics
  in the existing architecture.
- **Endpoints**: `fapi/v1/klines` (perp), `api/v3/klines` (spot).
- **Page limits**: 1500 (fapi), 1000 (spot).

## Explicit instrument selection

Selection is ALWAYS explicit. There is NO automatic all-exchange
expansion and NO automatic trading eligibility.

Sources:
- CLI: `--instrument` (repeatable), `--timeframe` (repeatable),
  `--start`, `--end`.
- JSON manifest: `{"selections": [{"instrument_id": ..., "timeframe": ...,
  "start": ..., "end": ...}]}` (or `timeframes` list per entry).

`expand_requests` builds the explicit cross-product of instruments ×
timeframes. Empty instrument or timeframe lists are rejected.

Unknown/ambiguous ids, unsupported exchanges, unsupported market types
and unsupported timeframes are rejected with clear errors.

## WP-02 integration (mandatory registry resolution)

Every backfill request MUST resolve its selected instrument through the
WP-02 Universe Registry BEFORE any exchange request can occur. This
applies to every entry point: CLI args, JSON manifests, direct
programmatic `backfill_request`, and batch `backfill_requests`.

`registry_resolver.resolve_instrument`:
- Parses the canonical id via WP-02 `identity.parse_instrument_id`.
- Resolves it via `UniverseStore.get_instrument` (never symbol-only).
- Verifies the registered exchange, market_type and native_symbol match
  the requested canonical id exactly.
- Rejects missing, ambiguous or inconsistent identities with a clear
  `SelectionError`.

Registry location: the canonical `config.UNIVERSE_REGISTRY_DIR`. An
explicit `--registry-root` (or `registry`/`registry_root` argument) is an
override, NOT a bypass — it is validated the same way. If no committed
registry manifest exists, resolution fails clearly before any exchange
access; a backfill never silently creates or uses an uninitialized
registry.

For batch requests, ALL selected identities are validated before any
network retrieval begins; an invalid instrument is rejected up front.

**Registry membership establishes canonical instrument IDENTITY only. It
does NOT establish trading eligibility or historical universe membership.**
Downloading candles for a registered instrument does not make it
historically eligible, does not fabricate listing dates, and does not
register it as a side effect. No eligibility policy or threshold is
introduced or modified.

## Holdout protection

`guard.py` mirrors PREREG IV.2: the 2026-11-01 → 2026-11-28 UTC window is
EXPOSED/CONTAMINATED. `guard_range` splits or rejects any requested range
overlapping a protected window; `excluded_windows` reports the excluded
portions. The future-only holdout (PREREG IV.3) is not yet defined (no
freeze timestamp), so the contaminated November 2026 window is the only
protected interval.

## Ingestion engine

`engine.backfill_request`:
1. Applies the holdout guard → allowed sub-ranges.
2. Clamps `end` to the last closed candle when `end` is None.
3. Splits each sub-range into chunks of `chunk_bars` (default 50000).
4. For each chunk: loads existing dataset, computes coverage, skips fully
   covered chunks (resume), fetches missing chunks page-by-page, drops
   unfinished candles, validates, dedupes, stamps provenance, merges via
   `provenance.merge_observations`, and saves atomically via `store.save`.
5. Produces a `CoverageReport` (rows, expected, missing, full_coverage,
   excluded windows, resumed flag).

Pagination uses `BinanceClient` (rate-limited, retry with bounded
exponential backoff, 429/5xx handling). Empty responses are tolerated
(e.g. before listing). Network interruptions surface as `FetchError`;
re-running resumes from committed coverage (idempotent, no duplicate
committed data).

## Validation

`validate.validate_klines` checks before commit:
- **Identity**: DatetimeIndex UTC, monotonic, boundary enforcement.
- **Timestamps**: duplicates and out-of-order are hard failures;
  close_time consistent with timeframe.
- **OHLCV**: open/high/low/close finite; high ≥ low; high ≥ open/close;
  low ≤ open/close; volume finite and non-negative (zero-volume bars
  allowed).
- **Coverage**: expected vs actual count, missing intervals, first/last,
  full_coverage. Missing data is reported, never filled.

## Persistence and provenance

Reuses the existing Parquet + JSON-manifest store (`store.save`/`load`).
Dataset naming matches WP-04: `{native_symbol}_{market}_{timeframe}`
(e.g. `BTCUSDT_perp_1h`, `ETHUSDT_spot_4h`).

- Atomic writes (temp file + validation + `os.replace`).
- Per-row acquisition provenance via `provenance.new_batch` /
  `stamp_rows` / `merge_observations` (batch_id, ingested_at,
  event_time_quality).
- **Historical bulk downloads never fabricate `available_at`** — it is
  left unknown (NaT). Event time (candle open) is distinct from retrieval
  time (`ingested_at`) and from availability time.
- Idempotent: repeated ingestion of identical data merges without
  duplication; conflicting payloads keep existing and are audited.

## WP-04 compatibility

Backfilled datasets use the same naming convention as WP-04
`dataset_name_for` and are loadable via `store.load` with PIT cutoffs.
Feature computation can resolve canonical instrument ids and consume the
resulting candles without modification. Missing candle windows remain
detectable (coverage report + `detect_gaps`).

## CLI

```
python -m v4_system.backfill.cli \
    --instrument binance:usdm_perp:BTCUSDT --timeframe 1h \
    --start 2023-01-01T00:00:00Z --end 2024-01-01T00:00:00Z

python -m v4_system.backfill.cli --manifest selection.json --dry-run
```

## Limitations

- Binance only; `usdm_perp` and `spot` only (no inverse/coin-margined).
- 6 PIT candle timeframes only (no 3m/30m/2h/6h/8h/12h).
- REST klines only (no archive/bulk download in this package).
- Mark-price and index-price klines are separate dataset kinds, not part
  of WP-06 OHLCV scope.
- No automatic instrument discovery or eligibility.
- Real bulk backfills require an explicit owner-supplied selection; this
  package implements and tests the generic mechanism but does not launch
  unbounded downloads.
