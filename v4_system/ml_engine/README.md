# ML Engine — Milestone A (ML-1 feature & label pipeline)

**Status: engineering foundation only. This code does NOT authorize any
model training, feature selection, or research evaluation.** ML-1 remains
a DRAFT specification (`v4_system/ML_RESEARCH_SPEC_DRAFT.md`) awaiting
owner approval, PREREG registration, trial-budget resolution, and freeze.

## What this is

The smallest deterministic, leakage-tested pipeline ML-1 needs:

```
historical klines + funding (store.load, event-time only)
  -> causal features   (features.py, spec §3.1–3.3)
  -> forward labels    (labels.py,   spec §5)
  -> purged/embargoed chronological folds (splits.py, spec §7)
  -> validated sample dataset           (dataset.py)
```

**No-OI variant**: open-interest features (spec §3.4) are NOT implemented.
Funding IS included (spec §3.2) — its history exists locally.

## Timestamp conventions

- Candle frames are indexed by candle **open** time (UTC) — the V4 store
  convention.
- **Decision time** `D` = close of the bar that opened at `D - 1h`.
- Feature row `D` uses only bars closed at `D` and funding settlements
  **strictly before** `D`.
- Label: `y(D) = log(close_exit / open_entry)` where entry = open of the
  bar opening at `D` (bar `t+1`) and exit = close of the bar opening at
  `D+3h` (bar `t+4`). **Label maturity = `D + 4h`** — the earliest time
  the target is fully observable. All four bars `t+1…t+4` must be present
  and contiguous or `y = NaN` (sample rejected).

## Data mode: `event_time_only`

Historical bulk data has **unknown `available_at`** — WP-A/WP-E do not
retroactively establish availability. Every emitted dataset carries
`data_mode="event_time_only"` and `pit_label="EVENT-TIME PIT — HISTORICAL
AVAILABILITY UNKNOWN"`. This pipeline makes **no strict-PIT claim**.
Strict availability-time validation requires prospective data (the WP-E
recorder captures `_recv_ts` for bookTicker/liquidations; kline/funding
prospective recording is a separate future requirement).

## Reproducibility

- `feature_version = "ml1-features-v1"`, `label_version = "ml1-label-v1"`.
- Deterministic column order via `feature_columns(asset)`.
- No randomness anywhere in the pipeline.
- Dataset `meta` records asset, versions, data mode, sample count, input
  range, and maturity policy.

## Modules

| Module | Responsibility |
|---|---|
| `features.py` | §3.1 price/volume, §3.2 funding, §3.3 cross-asset features |
| `labels.py` | §5 forward-return target + maturity |
| `splits.py` | §7.1 five folds, purge + 4h embargo |
| `dataset.py` | assembly, eligibility, contracts, store loading |

## Governance boundary

Building this pipeline consumes **zero** trial budget. The first
real-data training run remains blocked until: spec approval → PREREG
amendment → trial registration → freeze. See the audit's Milestone B
prerequisites. Do not interpret this code as authorization to train.
