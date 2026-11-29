# Prospective Microstructure Data Collection (WP-E)

This document describes the hardened live microstructure recording
pipeline implemented under WP-E of `PIT_DATA_PROVENANCE_AUDIT.md`. It
covers what is recorded, how timestamps and provenance are captured,
how gaps and failures are accounted for, and how the data is ingested
into the provenance-stamped V4 store.

## Scope

Three live WebSocket streams are recorded continuously:

| Stream | Source | Content |
|---|---|---|
| `binance_bookticker` | Binance USDⓈ-M `bookTicker` | Best bid/ask, sampled: first message per symbol per 1-second bucket |
| `binance_liquidations` | Binance USDⓈ-M `!forceOrder@arr` | Liquidation events (all symbols) |
| `bybit_liquidations` | Bybit v5 `allLiquidation.{BTC,ETH,SOL}USDT` | Liquidation events |

Raw JSONL files under `v4_system/data/live/<stream>/` are the source of
truth. They are append-only, never rewritten, and are the only input to
the provenance ingestion path (`live_ingest.py`).

## Receipt timestamps (`_recv_ts`)

`_recv_ts` is the canonical availability evidence for every observation.
It is captured in `_receive_loop_inner` (`live_recorder.py`) at the
moment the WebSocket message reaches the application — **before**
UTF-8 decode, JSON parse, and sampling. It is a timezone-aware UTC ISO
string with millisecond precision.

Exchange event timestamps (`event_time`, `transaction_time`, Bybit `ts`)
are preserved unchanged in the payload; they describe when the exchange
produced the event, not when we received it. The difference
(`_recv_ts - event_time`) is the end-to-end latency observable.

Elapsed-time logic (flush intervals, staleness, backoff, ping/pong
timeouts, sampling buckets' monotonic parts) uses `time.monotonic()` so
wall-clock adjustments cannot corrupt durations. `_recv_ts` remains
wall-clock because it is evidence, not a duration.

## Session identity and record schema

Every recorder process generates a `SESSION_ID` (uuid4 hex, 12 chars)
at startup. Every emitted record carries:

- `stream` — the stream name (also the output subdirectory).
- `session_id` — groups all records of one recorder run.
- `recorder_schema` — integer schema version (currently `1`).
- `_recv_ts` — receipt timestamp (above).

At startup the recorder writes `_state/session.json` containing the
session id, pid, start time, schema version, stream list, and a clock
health snapshot. `_state/clock.json` records the result of
`w32tm /query /status` (source, last successful sync, stratum, poll
interval) and is a **live health record**: a daemon thread refreshes it
every 15 minutes (`CLOCK_REFRESH_SECONDS`) while the recorder runs, so
the watchdog's 2-hour staleness check measures recorder liveness, not
startup age. When the sync status cannot be established the record says
`"status": "unavailable"` — no confidence is fabricated. The recorder
never modifies system time configuration.

## Singleton writer

`InstanceLock` holds an OS-level byte-range lock on
`_state/recorder.lock` for the process lifetime (msvcrt on Windows,
flock elsewhere). The OS releases it automatically on process death, so
no stale-lock cleanup exists. A second recorder started against the same
data directory exits with code 2 instead of becoming a duplicate writer
that would interleave/corrupt the append-only JSONL stream.

## Sampling policy (unchanged)

`binance_bookticker` emits at most one record per symbol per
one-second wall-clock bucket (`first_per_symbol_per_1s_bucket`). The
bucket uses wall-clock seconds intentionally: the policy is defined in
exchange-clock terms. Liquidation streams are unsampled
(`sampled: false`). Sampling decisions are recorded per record via
`sampled` and `sample_rule` fields.

## Durability and flush

Records are buffered in memory and flushed every `flush_seconds`
(default 60 s) and on every connection exit (close frame, error, stale
timeout, deadline, forced disconnect). Each flush:

1. Checks free disk space; below 256 MiB the flush is deferred, records
   are retained, the stream is marked unhealthy (`disk space low`), and
   the error is persisted to `_state/<stream>.json`.
2. Writes all buffered records to `<stream>/<UTC-date>/<flush-key>.jsonl.tmp`,
   `fsync`s, then `os.replace`s onto the final name — atomic, so readers
   never see a partial file.
3. On any write/replace failure the records are restored to the **front**
   of the buffer (never lost), `_last_error` is set, the stream is marked
   unhealthy (`persist error`), and the failure is persisted to the state
   file so the watchdog sees it. The next flush retries them.

Malformed trailing lines (e.g. after a crash mid-write — which atomic
replace makes unlikely) are tolerated by the reader: `live_ingest.iter_jsonl`
skips and counts them.

## Connection health, gaps, and backoff

- Exponential backoff with jitter is per-stream; a connection stable for
  `backoff_reset_seconds` (and, where configured, having received data)
  resets the failure counter. Parameters are unchanged from the audited
  baseline.
- Every disconnect writes a gap record to `_gaps/<date>/<stream>-<seq>.json`
  with `gap_start`, `gap_end`, `seconds`, `reason`
  (`disconnect` / `restart_or_crash` / `startup`), close code/reason when
  available, and last-message timestamp. Restart gaps of any length are
  logged by comparing `_state/<stream>.json` `last_msg_ts` at startup.
- `_state/<stream>.json` is persisted after every successful flush and on
  failures; it carries `last_msg_ts`, `updated`, `healthy`,
  `unhealthy_since`, and `error`. Health clears only after
  `healthy_reset_seconds` of continuous ingestion.

## Watchdog (`live_watchdog.py`)

The watchdog reads `_state/*.json` and data-file mtimes each cycle:

- `stale` — no state flush within the stream threshold (disconnect or
  dead recorder).
- `no_rows` — stream connected/fresh state but no new JSONL rows within
  `NO_ROWS_THRESHOLDS` (missing data, not just disconnects).
- `error` — recorder-reported error or `unhealthy_since` marker.
- `clock` — `_state/clock.json` missing (only when `session.json` exists,
  i.e. a WP-E recorder), older than 2 h, unreadable, or reporting a
  non-ok sync status.

Alert routing (Telegram/webhook/`_alerts.jsonl`) is unchanged.

## Provenance ingestion (`live_ingest.py`)

`python -m v4_system.data_engine.live_ingest --data-dir <live_dir>
--stream <stream> [--dry-run]` reads the JSONL files **without modifying
them** and writes provenance-stamped parquet datasets via the WP-A
`provenance`/`store` interfaces:

- **Batch**: one `AcquisitionBatch` per (`session_id`, stream),
  `batch_id = live-<stream>-<session_id>`, `source_type="live_ws"`,
  `ingested_at` = earliest `_recv_ts` of the session. Records without a
  `session_id` (pre-WP-E files) group under `legacy`.
- **Availability**: `available_at = _recv_ts`,
  `available_basis="receipt"`, `available_ref=live:<stream>:<session_id>`.
  Receipt is the only canonical-eligible basis; exchange timestamps remain
  payload columns.
- **Datasets**: `live_<stream>_<SYMBOL>` (e.g.
  `live_binance_bookticker_BTCUSDT`), indexed by exchange event time.
- **Dedup**: same (symbol, event_time) keeps the record with the latest
  `_recv_ts`. Re-ingestion is idempotent — identical payloads merge as
  exact duplicates and identical evidence maps to the same
  `availability_evidence_id`.
- Rows lacking `_recv_ts` or a valid event time are skipped and counted
  in the report; availability is never fabricated.

`payload_hash` normalizes numpy scalars and integral floats so hashes are
stable across parquet round-trips (required for idempotent re-ingestion).

## Operational notes

- The PowerShell wrapper `scripts/run_live_recorder.ps1` restarts the
  recorder on exit; each restart is a new `session_id` and therefore a new
  acquisition batch — session boundaries are the natural provenance unit.
- Deploy order: stop recorder → deploy code → start recorder. The new
  code writes `session.json`/`clock.json` at startup; the watchdog's
  clock check activates only after that marker exists.
- Disk-space guard threshold: 256 MiB free (`MIN_FREE_BYTES`).
