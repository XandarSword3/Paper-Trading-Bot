# Universe Registry (WP-02)

Dynamic instrument universe with eligibility intervals and
survivorship-bias control. Implemented in `v4_system/universe/`;
persistence is Parquet files plus a JSON manifest under
`v4_system/data/universe_registry/` (`config.UNIVERSE_REGISTRY_DIR`).
No SQLite, DuckDB or other database is used.

This document describes what exists. It does not authorize any
thresholds, policies, or trading behavior — those require owner approval.

## Implementation provenance (limitations)

- `universe/policies.py` was **reconstructed from compiled bytecode**
  (`.pyc`) after the original source was lost; it is NOT a recovery of
  the original source file. Behavioral equivalence was verified by
  comparing the reconstructed module's bytecode against the captured
  original disassembly (instruction sequences for `validate_scope`,
  `_compare`, `evaluate_policy` and helpers match). This is strong but
  not absolute evidence; source-level provenance differs from the
  original.
- During an earlier external file-reversion incident, three unrelated
  tracked files (`data_engine/manifest.py`, `data_engine/coverage_report.py`,
  `ml_engine/dataset.py`) were restored via `git checkout`. Whether any
  uncommitted user edits to those files existed before restoration
  cannot be ruled out from available evidence.
- Historical universe coverage begins only when actual observations
  were recorded; pre-registry membership is unknown.
- No owner-approved eligibility thresholds are supplied; zero registered
  policies means every instrument stays `unassessed`.

## What the registry stores

Six logical datasets, persisted as Parquet + a JSON manifest
(`universe/store.py`):

| Dataset | Contents | Parquet layout |
|---|---|---|
| `instruments` | Stable identity per instrument (current descriptive fields) | immutable per-commit snapshot files under `instruments/` (superseded snapshots retained via the manifest commits history) |
| `observations` | Append-only metadata observations (exchangeInfo snapshots) | one batch file per commit |
| `discovery_runs` | One record per discovery operation, incl. per-market status | one batch file per commit |
| `policies` | Immutable, versioned eligibility policy specs | one batch file per commit |
| `evaluations` | Append-only eligibility evaluation results | one batch file per commit |
| `transitions` | Recorded state changes (eligibility + exchange status) | one batch file per commit |

History is append-only: observations, evaluations, transitions, runs and
policies are never overwritten — each commit adds a new batch file.
Only `instruments` holds current-state fields (a snapshot rewritten
atomically); everything historical lives in the append-only batches.

### Persistence and commit protocol

- `MANIFEST.json` is the single commit point. It records, per dataset,
  the committed Parquet paths, SHA-256 checksums, row counts, batch ids
  and commit timestamps, plus a `commits` log.
- A commit writes changed datasets to `*.tmp-*` files, validates them by
  reading back, moves them into place (`os.replace`), then atomically
  replaces the manifest (fsync + `os.replace`). Readers only ever see
  the previous or the complete new manifest — never a partial state.
- A Parquet file on disk that is not referenced by the committed
  manifest is an **orphan** (left by a crash between file move and
  manifest publish). Orphans are never loaded as committed data;
  `store.orphaned_files()` detects them and `store.cleanup_orphans()`
  removes them explicitly.
- `store.verify_integrity()` re-checks every referenced file's
  existence, checksum, schema and row count. A malformed manifest,
  missing file, checksum mismatch, schema mismatch or unreadable
  Parquet raises `RegistryIntegrityError` — the store never silently
  reconstructs a registry from incomplete evidence.
- Writes are serialized by an OS-level lock
  (`_state/registry.lock`, `msvcrt`/`fcntl`, released on process death).
  Each `store.transaction()` reloads the committed manifest under the
  lock before mutating, so concurrent writers cannot silently drop each
  other's committed batches.
- Schema versioning: `manifest.schema_version` is checked on load; a
  newer-than-supported version is rejected explicitly.

## Instrument identity

`instrument_id = "{exchange}:{market_type}:{native_symbol}"`, e.g.
`binance:spot:BTCUSDT` vs `binance:usdm_perp:BTCUSDT` — spot and
perpetual are always distinct instruments; the same ticker on different
exchanges is never conflated. Binance has no permanent numeric
instrument id, so this composite is the documented stable key
(`universe/identity.py`). Symbols are not assumed globally unique.

## Discovery

`BinanceUniverseAdapter` fetches `/api/v3/exchangeInfo` (spot) and
`/fapi/v1/exchangeInfo` (USDⓈ-M, `contractType == "PERPETUAL"` only)
via the existing `BinanceClient`. Each run produces a `DiscoveryRun`
(complete / partial / failed, per-market counts and errors) plus
aligned `InstrumentRecord` + `InstrumentObservation` lists, ingested
via `UniverseRegistry.record_discovery`.

- **Idempotent**: identical metadata re-observed produces no new
  observation and no duplicate instrument.
- **Changed metadata** produces a new observation; exchange-status
  changes produce `exchange_status` transitions.
- **Partial failure is explicit**: a failed market is recorded with
  status `error`; the run is `partial` — never a silently
  complete-looking universe.
- Malformed individual symbols are quarantined (counted + noted in the
  run), not silently dropped or fatal.

Tests use fixture clients; no live API calls.

## Eligibility policies

Policies are explicit, versioned, immutable requirement documents:

```python
EligibilityPolicy(
    policy_id="vol-screen", version=1, scope="general",
    spec={"requirements": [
        {"field": "exchange_status", "op": "eq", "value": "TRADING"},
        {"field": "quote_volume_24h", "op": "ge", "value": 1_000_000},
    ]})
```

- `scope="general"` → universe membership; any other scope string →
  family-specific eligibility (e.g. `"carry"`, `"oi_positioning"`).
- Fields resolve first against instrument attributes
  (`exchange_status`, `market_type`, `base_asset`, …), then against
  caller-supplied `inputs` (e.g. `quote_volume_24h`, `spread_bps`,
  `history_days`, `has_funding_history`, `has_oi_history`,
  `has_trade_book_history`, `has_spot_perp_pair`).
- Ops: `eq ne in not_in gt ge lt le exists not_exists`.
- **No thresholds ship with the registry.** Zero registered policies →
  every instrument stays `unassessed`. Values in architecture documents
  are proposals, not approved constants.
- **Fail-closed**: missing required field/input → `unassessed`;
  malformed spec → `policy_error`; failed requirement → `ineligible`.
  Missing values are never treated as favorable.

Decisions: `eligible`, `ineligible`, `unassessed`, `policy_error`.
Exchange trading status (`TRADING`, `BREAK`, `HALT`, `SETTLING`,
`PENDING_TRADING`, `CLOSED`, `OTHER`) is tracked separately and is NOT
conflated with eligibility.

## General vs family-specific eligibility

General eligibility decides universe membership. Family-specific
eligibility (any non-`general` scope) decides suitability for one
opportunity family. A family-specific failure never removes an
instrument from the general universe; a spot instrument is not rejected
for lacking funding/OI data — those requirements belong to the
relevant family scopes only. Family policies are registered only when
properly specified and approved.

## Historical queries (survivorship control)

```python
registry.get_eligible_instruments(as_of, scope="general",
                                  policy_id=None, policy_version=None)
registry.get_universe_state(as_of, scope=...)
registry.get_instrument_state(instrument_id, as_of)
registry.list_transitions(instrument_id, kind=..., scope=..., as_of=...)
```

- `as_of` must be timezone-aware UTC; all records with
  `observed_at`/`evaluated_at <= as_of` are eligible for the result —
  later records cannot affect it.
- `policy_id`/`policy_version` filters reconstruct the universe under a
  specific policy version; without them, the latest evaluation at
  `as_of` (whatever version was then recorded) is used.
- Each result row carries eligibility + policy provenance
  (`policy_id`, `policy_version`, `evaluated_at`) + exchange status at
  `as_of`.

## Timestamps and provenance (WP-A semantics)

- `observed_at` / `evaluated_at` = receipt time → canonical
  availability (`available_basis="receipt"`, `available_at` = same).
- `source_effective_at` = exchange-claimed effective date (e.g. fapi
  `onboardDate`) — metadata only, never availability.
- `ingested_at` = registry write time; `batch_id` links to a WP-A
  `AcquisitionBatch` recorded in the discovery run.
- No `available_at` is ever fabricated; unknown stays null.

## Historical coverage limitation

The registry only knows what it observed. It does **not** reconstruct
the universe before its first discovery run — pre-registry membership
is unknown and stays unknown. Survivorship control applies to the
period covered by recorded observations; earlier history requires
separately sourced evidence (e.g. delisting archives), which is out of
scope.

## Consuming from future packages

WP-04 (feature store), WP-06 (kline backfill), WP-07 (portfolio
backtester), WP-08 (regime engineering) and ML families should request
universes via `get_eligible_instruments(as_of, ...)` rather than
hardcoding symbol lists. The registry is exchange/market-agnostic at
the identity level; additional exchanges/markets plug in through new
discovery adapters producing the same record/observation types.
