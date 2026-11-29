# WP-08 — Regime-State Infrastructure (Engineering Prototype)

Typed, versioned, point-in-time-aware **regime-state contracts** and a
**regime-estimator interface** for V4. This is an engineering prototype:
it defines the data model, versioning, typed outputs, scope handling,
WP-04 feature integration, persistence and consumer queries.

It does **NOT** fit any regime model to real data, does **NOT** approve a
canonical regime taxonomy, and does **NOT** make trading claims. Real-data
regime research is separately governed (master architecture §6.6) and is
not authorized here.

## Package layout

```
v4_system/regime/
  models.py      Scope, StateSpace, StateSpaceLabel, RegimeState,
                 NativeOutput base, errors, lifecycle/availability enums
  outputs.py     Typed native outputs: Categorical, Probability,
                 Transition, Vector, Distance (+ validation)
  state_space.py StateSpaceRegistry (immutable, idempotent, content-hash)
  estimator.py   EstimatorSpec, EstimationRequest, EstimationResult,
                 RegimeEstimator ABC
  store.py       RegimeStore — Parquet state batches + JSON manifest
  service.py     RegimeService facade — estimation, validation,
                 persistence, consumer queries
  synthetic.py   TEST-ONLY synthetic estimator + illustrative state space
```

## Regime-state data model

`RegimeState` is one typed estimate of market state for a declared scope
at a decision timestamp. Key fields:

- **Identity/versioning**: `state_id`, `state_space_id`,
  `state_space_version`, `estimator_id`, `estimator_version`,
  `feature_set_id`, `feature_set_version`.
- **Label**: `label_id` (machine), `label` (display, resolved from the
  state space).
- **Scope**: `scope` (`ScopeType` + `instrument_ids` + `scope_key`).
- **Timestamps** (distinct clocks, never conflated):
  - `decision_time` — event time the state is decision-ready.
  - `observation_window_start` / `observation_window_end` — input window.
  - `computed_at` — actual computation time.
  - `available_at` / `available_basis` — availability of the DERIVED
    state. WP-08 has no approved mechanism for canonical availability of
    derived outputs, so `available_basis` defaults to `"unknown"` and
    `available_at` is **never fabricated**.
- **Output**: `native_output` (typed), `data_mode`, `provenance`,
  `status`, `valid_from`/`valid_until`, `batch_id`.

A regime label is **context, not a trade instruction**. A state record
does not imply a strategy decision, opportunity or allocation.

## State spaces and taxonomy versioning

`StateSpace` is an immutable, versioned taxonomy of possible labels.

- `state_space_id` + `version` identify it; `content_hash` is a stable
  hash of canonical content.
- A version is immutable: changing labels or semantics requires a new
  version.
- Re-registering identical content is idempotent; different content under
  the same key is an error.
- Duplicate `label_id` within a version is rejected.
- Unknown `label_id` in a state record is rejected at validation.

The infrastructure **represents** multiple possible answers to the
unresolved regime-design questions (descriptive vs predictive,
asset-specific vs market-wide, stability, transitions, confidence
semantics). It does **not** choose a canonical ontology. The synthetic
test state space (`synthetic.py`) is illustrative and
`authoritative=False`; it is not a production default.

## Typed native outputs

Each estimator output preserves a **distinct native type**; there is no
universal regime score and no silent conversion:

- `CategoricalOutput` — one label + optional `confidence` (NOT claimed
  calibrated).
- `ProbabilityOutput` — distribution over labels (validated: known
  labels, [0,1], sum ~1).
- `TransitionOutput` — from→to transition + optional probability.
- `VectorOutput` — raw state vector + optional label.
- `DistanceOutput` — distance/similarity (NOT a probability).

`validate(state_space)` checks referenced labels exist. Confidence /
probability fields may be absent when the estimator type does not
provide them.

## Estimator interface

`RegimeEstimator` (ABC) declares an `EstimatorSpec` and implements
`estimate(request, feature_provider) -> EstimationResult`.

`EstimatorSpec` declares: estimator id/version, state-space id/version,
supported feature sets, timeframes, scopes, required lookback.

`EstimationRequest` pins: decision_time, scope, feature_set_id/version,
timeframe, data_mode, as_of (availability cutoff), lookback.

`EstimationResult` carries: status (estimated/missing/
insufficient_data/invalid), states, limitations, lineage.

The estimator consumes WP-04 features through an injected
`feature_provider` (the service wires it to `FeatureStore.get_features`).
It must fail closed (missing/insufficient_data) when required inputs are
unavailable — never fabricate zeros, drop columns silently, use future
values, or pretend an incomplete lookback is complete.

**No real algorithm is implemented.** GMM/k-means/HMM/classifiers are
prohibited by governance. The production estimator remains an explicit
interface with no approved algorithm yet.

## Scope representation

`ScopeType`: `instrument`, `market`, `universe`, `asset_group`.

`Scope` carries `scope_type`, `instrument_ids`, `scope_key`. Instrument
scope requires exactly one instrument id; broader scopes may have zero or
more. The infrastructure **represents** these scopes; it does not
automatically compute all of them. Which scopes are relevant is an owner
decision.

## WP-04 integration

WP-08 consumes WP-04 features through public interfaces; it does not
recompute shared features.

- `RegimeService._default_feature_provider` calls
  `FeatureStore.get_features(set_id, version, instrument_ids, as_of,
  timeframe, mode)`.
- `data_mode` reuses WP-04 constants (`event_time_only`,
  `availability_aware`).
- Availability-aware mode requires an `as_of` cutoff; an input with
  canonical availability after the cutoff is excluded (fail closed).
- Multi-timeframe: the request pins a `timeframe`; the interface does not
  assume one universal timeframe. Cross-timeframe alignment is causal
  (no future observation enters an earlier estimate).

## Point-in-time and provenance

- `decision_time` is event time; `computed_at` is computation time; they
  are never conflated. A state computed today from historical data was
  NOT available at its historical `decision_time`.
- `available_basis="unknown"` by default; `available_at` is never
  fabricated. `CANONICAL_AVAILABILITY_BASES = {"receipt"}` is preserved;
  unknown availability is not converted to receipt.
- `provenance` records feature-set id/version, estimator version,
  state-space version, scope, observation interval, data mode, batch
  lineage.
- WP-08 does not implement WP-G research admission gates.

## State lifecycle and validity

`status`: `estimated`, `missing`, `stale`, `invalid`.

`valid_from` / `valid_until` represent an explicit validity interval. A
state does not imply persistence beyond its validity. No hysteresis,
smoothing, minimum-duration or transition rules are invented. Staleness
is explicit via `valid_until` or a caller-supplied `max_age_seconds`.

## Persistence and serialization

`RegimeStore` follows WP-04/WP-02 conventions: Parquet state batches +
JSON manifest, OS byte-range lock, atomic manifest publication,
SHA-256 + row-count integrity, orphan detection/cleanup. No SQLite /
DuckDB.

- State spaces and estimator specs are immutable manifest entries.
- State records are append-only Parquet batches (never overwritten).
- `native_output`, `scope`, `provenance` are JSON-serialized within rows.

## Consumer interfaces

`RegimeService` provides:

- `latest_state(scope, as_of, state_space_key, estimator_key)` — latest
  valid state at a decision timestamp.
- `state_history(scope, start, end, state_space_key)` — state history.
- `is_stale(state, as_of, max_age_seconds)` — explicit staleness check.
- `verify_integrity`, `cleanup_orphans`.

Consumers request state by scope and decision time with version and
provenance metadata. These interfaces do not authorize trading decisions.

## Synthetic test implementation

`synthetic.py` provides:

- `make_synthetic_state_space(version)` — illustrative, non-authoritative
  state space (labels `synthetic_low`/`synthetic_high`/`synthetic_mid`),
  deliberately not named trend/range/vol.
- `SyntheticEstimator` — deterministic threshold mapper over a synthetic
  feature column. Explicitly a test fixture, never a production regime
  model.

## Explicit limitations and unresolved owner decisions

- **No real-data model fitting** is implemented or authorized.
- **No canonical regime taxonomy** has been approved; the infrastructure
  supports owner-defined state spaces later.
- **No calibrated confidence semantics** have been established; confidence
  is estimator-reported metadata only.
- **Descriptive real-data clustering governance** (§6.6 C) remains
  unresolved; no such analysis was performed.
- **No trading or strategy claims** are made; a regime label is context,
  not a trade instruction.
- Derived regime-state availability is not established (mirrors WP-04
  derived-feature limitation).
- The production estimator algorithm is unspecified pending owner
  governance and research registration.

## Public API

```python
from v4_system.regime import (
    RegimeService, RegimeStore, StateSpace, StateSpaceLabel, Scope,
    RegimeState, EstimationRequest, CategoricalOutput)
from v4_system.regime.synthetic import SyntheticEstimator, make_synthetic_state_space

store = RegimeStore("data/regime")
svc = RegimeService(store, feature_store=feature_store)  # optional WP-04
svc.register_state_space(make_synthetic_state_space(1))
est = SyntheticEstimator()
svc.register_estimator(est.spec())
req = EstimationRequest(decision_time=ts, scope=Scope("instrument", (iid,)),
                        feature_set_id="fs", feature_set_version=1,
                        timeframe="1h")
result = svc.run_estimator(est, req, feature_provider=provider)
latest = svc.latest_state(req.scope, ts)
```
