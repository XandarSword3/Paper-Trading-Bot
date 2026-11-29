# Shared Feature Store (WP-04)

Reusable, versioned, point-in-time-aware feature infrastructure for the
whole V4 system. Implemented in `v4_system/feature_store/`; persistence
is Parquet batches plus a JSON manifest under
`v4_system/data/feature_store/` (`config.FEATURE_STORE_DIR`). No SQLite,
DuckDB or other database is used.

This document describes what exists. It does not authorize any feature
selection, thresholds, models or trading behavior.

## Responsibilities

The Feature Store owns the shared representation, registration,
computation, persistence, lineage and retrieval of features. It does NOT
own exchange data acquisition, instrument discovery/eligibility policy,
strategy logic, label/target construction for a research family, model
training/selection, portfolio allocation or trading decisions.

```
WP-01 / data sources -> L1 market data -> L2 provenance/PIT
   -> WP-02 universe -> WP-04 feature store -> ML capabilities / strategies
```

## Feature definitions and versioning

A `FeatureDefinition` (`models.py`) describes one reusable calculation:
stable `feature_id`, positive `version`, `description`, `computer`
(registered computation function), `params`, `source_kinds`,
`timeframe`, `output_fields`, `lookback_bars`, `scope`, `missing_data`
and `causality`. Definitions are immutable: re-registering identical
content is idempotent; registering different content under the same
`feature_id@version` is rejected. Changing calculation semantics requires
a new version.

`missing_data` is always `"nan"` — missing values are never fabricated or
forward-filled. `causality` is always `"event_time"` — every WP-04
feature is causal (trailing windows / strict as-of only).

## Feature sets

A `FeatureSet` groups exact `(feature_id, version)` members into an
immutable, versioned collection with a deterministic `schema_hash`
(ordered member keys + output fields). Sets are immutable; a modified set
requires a new version. `register_feature_set` validates that every
member resolves to a registered definition.

## Initial catalog

`catalog.py` provides the built-in catalog, reusing the deterministic,
causal calculations verified in ML-1 (`ml_engine/features.py`) via the
shared primitives in `indicators.py` (which import the tested ML-1
`_ema`/`_rsi`/`_atr`/`_log_returns`). Categories:

- **Price/volume** (OHLCV): `log_return_w{1,4,24,72,168}`,
  `close_vs_ema{20,50,200}`, `ema_spread_{20_50,50_200}`, `rsi_14`,
  `macd_12_26_9`, `atr_14`, `realized_vol_{24,168}`, `donchian_pos_20`,
  `bollinger_pctb_20`, `rel_volume_168`.
- **Funding**: `funding_latest`, `funding_delta_{1,3,7}`,
  `funding_mean_7d`, `hours_since_funding` (strict as-of: settlement
  strictly before decision).
- **Cross-asset**: `ref_log_return_24`, `log_return_diff_24`,
  `return_corr_72` — these take an explicit `reference_instrument_id`
  supplied at compute/materialization time. There is NO hardcoded BTC
  dependency.

No indicator was selected for predictive value; this is an engineering
catalog, not a research choice. OI is not a universal dependency.

## Canonical schema

Every materialized row carries: `instrument_id`, `exchange`,
`market_type`, `native_symbol`, `decision_time` (UTC), `timeframe`,
`data_mode`, `set_id`, `set_version`, `schema_hash`, the feature output
columns, plus quality indicators `n_features_present` and `is_warmup`.
A feature set has a deterministic, versioned schema across its applicable
universe; unavailable features are explicit `NaN`, never omitted columns
or fabricated zeros. Instrument eligibility and feature availability are
separate concepts.

## Timestamp semantics

- `decision_time` = candle open time + timeframe interval = the close of
  the last fully-closed source bar. It is an EVENT time.
- `materialized_at` = when the batch was computed/committed (recorded in
  the manifest, not per-row).
- Derived features do NOT receive a canonical `available_at` (see
  limitations).

## Causality and multi-timeframe

Indicators use trailing windows only. The engine aligns bar-open-time
series to decision times via `decision_time = bar_open + delta`, so only
closed bars contribute. Funding uses strict backward as-of
(`merge_asof`, `allow_exact_matches=False`). Cross-asset references use
the last closed reference bar at each decision time. Multiple observation
timeframes are supported via `pit.CANDLE_DELTA`; observation timeframe,
calculation window, prediction horizon and execution timeframe are never
conflated. A slower context feature and a faster decision feature can be
combined at a decision timestamp without future information.

## Data modes

- `event_time_only` — historical/event-time processing; retains the
  event-time-only limitation; does NOT claim strict-PIT validity.
- `availability_aware` — applies WP-A canonical receipt rules
  (`pit.apply_cutoff(strict=True)`) to inputs at an `as_of` cutoff;
  excludes inputs unavailable at the cutoff; does NOT infer historical
  availability; does NOT claim WP-G research admission.

A row passing WP-A availability filtering is not automatically WP-G
research-admitted. WP-04 does not implement WP-G.

## Provenance and lineage

Each materialization records (in the manifest): `batch_id`, `set_id`,
`set_version`, `schema_hash`, `data_mode`, `timeframe`, `instruments`,
`materialized_at`, `path`, `rows`, `sha256`, and `lineage` (member keys,
input range, universe/scope reference, param overrides). Source dataset
references follow the data-engine naming convention
(`{native_symbol}_{market}_{timeframe}`, `{native_symbol}_funding`).

## Persistence

Parquet batches under `batches/<batch_id>.parquet` are immutable and
never overwritten in place. The JSON `MANIFEST.json` is the authoritative
index and the atomic commit/visibility point. OS-level locking
(`msvcrt`/`fcntl`) serializes writers; `transaction()` reloads committed
state under the lock. Integrity checks validate SHA-256 checksums and row
counts; `orphaned_files()`/`cleanup_orphans()` handle never-committed
files. A crash before manifest publication leaves an orphan file, never
a partially-visible materialization.

## Universe Registry integration

`FeatureStore` accepts explicit `instrument_ids` (engineering/testing)
or `instrument_ids="universe"` with `universe_as_of`/`scope`/`policy_*`
to select via `UniverseRegistry.get_eligible_instruments(...)`. Explicit
instrument lists are NOT treated as production-eligible membership. The
universe snapshot reference is recorded in lineage. WP-02 has no
owner-approved eligibility thresholds, so the registry may return an
empty eligible universe; the feature store does not bypass eligibility.

## Offline / incremental interface

The same `compute()` engine and feature definitions serve batch and
incremental callers. Incremental computation = compute over
(history + new bars) and read only the new decision_times; state is the
explicit input frames (no hidden process-global state). Parity between
shorter-history and full-history computation is tested. True O(1)
streaming state is deferred to future streaming integration.

## Public API

```python
from v4_system.feature_store import FeatureStore, FeatureSet, FeatureSetMember

fs = FeatureStore(config.FEATURE_STORE_DIR, data_loader=store.load,
                  universe_registry=registry)
fs.register_catalog()                 # built-in definitions
fs.register_feature_set(fset)         # versioned set
batch_id = fs.materialize("pv", 1, [iid], "1h", start, end,
                          data_mode="event_time_only")
res = fs.get_features("pv", 1, [iid], as_of, "1h",
                      mode="event_time_only")
fs.verify_integrity()
```

## Limitations and deferred work

- **Derived-feature availability is NOT established.** WP-04 records
  `materialized_at` (computation time) and input lineage but does not
  fabricate a canonical `available_at` for derived features. The
  repository has no approved mechanism for recording availability of
  derived features; this is documented rather than invented. An
  availability-aware query against an event-time-only materialization
  fails closed (returns no rows).
- **No WP-G admission.** Availability-aware mode applies WP-A input
  filtering only; it does not implement formal research admission gates.
- **No streaming platform.** Incremental computation shares the batch
  engine; autonomous streaming/online inference is future work.
- **Cross-asset references are explicit.** Callers must supply
  `reference_instrument_id`; missing references raise `ComputationError`
  (no silent NaN fabrication, no permanent BTC dependency).
- **Funding requires a settlement series.** Instruments without funding
  history yield `NaN` funding features (never zero).
