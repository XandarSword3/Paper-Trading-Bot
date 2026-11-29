# V4 — Point-in-Time Data Provenance Audit and Remediation Specification

*Audit date: 2026-11-29. Branch: `autonomous-system-plan` @ `61c731f`+.
Scope: audit and specification only. No data was downloaded, no ingestion
was run, no PIT code was changed, no experiments were executed.*

Evidence labels used throughout: **[V]** verified directly against
repository files/code during this audit; **[D]** reported by existing
repository documentation (plan/spec drafts, validation reports) and not
independently re-verified here; **[I]** inferred; **[U]** unknown;
**[?]** requires external/source verification.

---

## 1. Executive findings

1. **Strict PIT research on historical data is currently impossible.**
   [V] 60 of 64 parquet datasets have **no `available_at` column at all**;
   the remaining 4 are current-snapshot metadata. `pit.apply_cutoff`
   with `strict=True` rejects every row of every market dataset. The
   Item-8 validator's "1 PASS / 63 INCOMPLETE / 0 FAIL" is a *structural*
   verdict; on PIT grounds the honest count is **0 datasets strict-PIT
   admissible for historical research**.
2. **All historical market data is event-time valid but
   availability-unknown (Class B).** Klines, funding, mark/index,
   OI-REST resamples carry exchange event timestamps only. Bulk-download
   time (`manifest.fetched_at`) is ingestion time, not availability.
   No historical publication/availability timestamps exist anywhere in
   the store. [V]
3. **The only Class-A-quality data is prospective.** Live recorder
   JSONL rows carry `_recv_ts` (receipt time, µs ISO) plus exchange event
   time — genuine availability evidence — but only from ~2026-11-27/28
   forward, for 3 symbols, 3 streams. [V]
4. **The deepest recoverable history is archive-side, not local.**
   [D] data.binance.vision audit (2026-11-28): UM klines 1m from
   2019-12-31 (BTC/ETH) / 2020-09-14 (SOL); aggTrades same; metrics
   (5-min OI + long/short ratios) BTC 2020-09-01 / ETH 2021-12-01 →;
   bookDepth ~30s percentage-band snapshots from 2023-01-01 →;
   fundingRate monthly 2020-01 →; premiumIndexKlines 2019-12-24 →.
   **bookTicker archive discontinued ~2024-04; liquidationSnapshot is
   COIN-M only, ended 2024-10-14 — UM liquidation history exists nowhere
   but the live recorder.** None of this is ingested locally yet.
5. **Even after archive ingestion, availability timestamps will remain
   unknown.** Binance archives provide event timestamps, not
   publication/availability times. Archive ingestion improves *coverage*
   and *event-time validity*; it does **not** create strict-PIT
   admissibility. Strict PIT for historical data requires either an
   explicit, documented availability-delay model (an assumption, not
   evidence) or prospective receipt-time recording.
6. **Metadata is snapshot-only (Class D).** contract_specs,
   spot_contract_specs, funding_intervals, margin_tiers are 2026-11-28
   snapshots. `available_at` is populated but equals fetch time; no
   historical effective dates exist. Applying them retrospectively is an
   assumption that must be disclosed, not a PIT fact.
7. **Bottom line**: the data foundation supports *exploratory*
   event-time research today (with disclosed assumptions) and
   *prospective* strict-PIT research going forward. It does **not**
   support strict-PIT claims about any historical period.

---

## 2. Audit methodology and evidence limitations

- Read `v4_system/data_engine/{pit,store,manifest,refresh}.py` in full;
  traced `apply_cutoff`, `save`, `load`, `load_many`, `update_manifest`.
- Inspected all 64 parquet schemas (`pyarrow.parquet.read_schema`) for
  `available_at` presence; sampled `available_at` non-null counts.
- Read `v4_system/data/MANIFEST.json` (64 entries) and repo-root
  `data/MANIFEST.json` (2 entries — a different, older manifest; see
  §11 unresolved questions).
- Read `v4_system/reports/{ITEM8_FINAL_VALIDATION,DATA_AVAILABILITY}.md`
  in full.
- Extracted archive-audit claims from
  `v4_system/AUTONOMOUS_SYSTEM_DEVELOPMENT_PLAN_DRAFT.md` §15/§15.1 and
  `AUTONOMOUS_CRYPTO_TRADING_SYSTEM_SPEC_DRAFT.md` §9 — these cite a
  2026-11-28 direct listing of data.binance.vision. **The remote archive
  itself was not re-queried in this audit**; archive coverage figures
  are [D] unless noted.
- Live data directory measured: ~119,132,112 bytes (~113.6 MiB) across
  `binance_bookticker`, `binance_liquidations`, `bybit_liquidations`,
  `_gaps`, `_state` [V, 2026-11-29].
- No performance results, holdout returns, or H09–H12 outputs were
  accessed.

---

## 3. Current PIT implementation behavior (verified)

### 3.1 Semantics (`v4_system/data_engine/pit.py`)

- **Event time**: dataframe index (candle *open* time for klines) or
  `event_time` column. `_event_mask` (line ~95) rejects rows with event
  time > `as_of`; rows with no temporal info at all get mask `False`
  (rejected).
- **Candle closure**: `drop_unfinished_candles` keeps rows where
  `open_time + delta <= as_of`. `last_closed_open` computes the last
  closed open via epoch-floor arithmetic. Applies identically in strict
  and non-strict mode — an unfinished candle is never usable.
- **Availability time**: `available_at` column, tz-aware UTC. Strict
  mode keeps only `available_at <= as_of` **and non-null**; non-strict
  keeps `available_at <= as_of` **or null**, but always rejects known-
  future availability.
- **No `available_at` column at all**: strict mode returns **empty**
  (`out.iloc[0:0]`); non-strict keeps rows (legacy behavior).
- **`as_of`**: required, must be tz-aware; naive rejected. No wall-clock
  default.
- **`live_record_available_at`**: maps `_recv_ts`/`available_at` from
  live JSONL to tz-aware Timestamp; returns `None` (unknown) when
  absent or naive.

### 3.2 Store/manifest (`store.py`, `manifest.py`)

- `store.save(df, name, source=, symbol=, timeframe=, available_at=)`:
  optional `available_at` scalar/Series written as a column; atomic
  parquet write (`.tmp-` + rename); manifest update.
- `store.load(name, as_of=None, strict=True)`: `as_of=None` is the
  explicit legacy opt-out (no cutoff). With `as_of`, applies
  `pit.apply_cutoff` with timeframe inferred from manifest.
- `store.load_many(names, as_of, strict=True)`: one common cutoff for
  all datasets in a decision.
- Manifest entry: `source, symbol, timeframe, rows, start, end,
  fetched_at, sha256` (+`extra`). **`fetched_at` is ingestion time**
  (`datetime.now(utc)` at save) — provenance, not availability.
  Manifest has **no availability-time field**.

### 3.3 Where unknown availability is permitted

- Non-strict `load`/`apply_cutoff` keeps unknown-`available_at` rows.
  This is the mode all current historical research effectively uses
  (since strict would return empty). **Research implication**: every
  historical backtest to date is event-time PIT only; it cannot detect
  strategies that would have traded on data not yet disseminated
  (e.g., a candle whose close was delayed, a funding print revised
  late). For klines the practical risk is small (exchange klines are
  effectively final at close + propagation delay of seconds), but it is
  an **assumption**, not verified evidence.
- `refresh.py` tail-refresh merges new rows via `_merge` (dedup on
  event-time index, keep newest) — no availability stamping added.

### 3.4 Tests

`tests/test_pit_integrity.py` (21 KB) covers cutoff semantics;
`test_live_recorder*.py` cover `_recv_ts`/`sampled` metadata. No test
asserts that historical datasets carry availability — because none do.

---

## 4. Dataset inventory and PIT classification

Classification key: **A** historically PIT-verifiable; **B** event-time
valid, availability unknown; **C** insufficient coverage; **D**
snapshot/effective-date uncertain; **E** prospective-only.

### 4.1 Local parquet datasets (`v4_system/data/`, 64 manifest entries)

| Dataset family | Count | Coverage (local) | Event ts | `available_at` | Class | Secondary |
|---|---|---|---|---|---|---|
| Perp klines 1m/5m/15m | 9 (3 sym × 3 TF) | 2023-01-01 → 2026-11-28 | open time (UTC) | **none** | **B** | C for pre-2023 (archive exists, not ingested) |
| Perp klines 1h/4h/1d | 9 | BTC 2019-09-08, ETH 2019-11-27, SOL 2020-09-14 → | open time | none | **B** | — |
| Spot klines 1m/5m/15m/1h/4h/1d | 18 | 1m+: 2023-01-01; 1h: BTC/ETH 2017-08-17, SOL 2020-08-11 | open time | none | **B** | minor documented exchange-side gaps |
| Funding settlements | 3 | BTC 2019-09-10, ETH 2019-11-27, SOL 2020-09-13 → | settlement time | none | **B** | publication delay (~minutes) unverified [?] |
| Mark-price klines 1h | 3 | BTC 2019-12-23, ETH 2019-12-23, SOL 2020-09-13 → | open time | none | **B** | — |
| Index-price klines 1h | 3 | BTC/ETH 2019-12-23, SOL 2020-09-01 → | open time | none | **B** | — |
| OI resamples (5m/15m/1h/4h/1d) | 15 | **~2026-10-28/30 → 2026-11-28 only (~30d, REST cap)** | period end? [U — see §11] | none | **B + C** | C: history exists in archive, not ingested |
| contract_specs | 1 | current snapshot (3 rows) | n/a | fetch-time | **D** | — |
| spot_contract_specs | 1 | current snapshot (3 rows) | n/a | fetch-time | **D** | — |
| funding_intervals | 1 | current snapshot (3 rows) | n/a | fetch-time | **D** | historical interval changes partially observable in funding series [I] |
| margin_tiers | 1 | dated snapshot 2026-11-28 (68 rows) | snapshot date | fetch-time | **D** | historical brackets UNKNOWN |

Totals: **60 market datasets = Class B** (event-time valid,
availability unknown); **4 metadata = Class D**. **0 Class A, 0 Class E
among parquet.**

### 4.2 Live-recorded data (`v4_system/data/live/` → junction to
`BTC Strategy\v4_system\data\live`)

| Stream | Dir | Coverage | Event ts | Receipt ts | Class | Notes |
|---|---|---|---|---|---|---|
| Binance bookTicker (BTC/ETH/SOL, 1Hz sampled) | `binance_bookticker/YYYY-MM-DD/*.jsonl` | ~2026-11-27/28 →, ~113 MiB total live dir | `event_time`,`transaction_time` (ms) | `_recv_ts` (µs ISO) | **E → A-prospective** | pre-`821583d` rows mislabeled `sampled:false` [D plan §3]; gaps logged in `_gaps/` |
| Binance liquidations (`!forceOrder@arr`, sampled by exchange) | `binance_liquidations/` | same window | event ts in payload | `_recv_ts` | **E** | exchange-side sampling = unknown subset [? which liquidations are dropped] |
| Bybit liquidations (`allLiquidation`, full) | `bybit_liquidations/` | same window | event ts | `_recv_ts` | **E** | fuller coverage than Binance |
| Gap/health logs | `_gaps/*.jsonl`, `_state/*.json`, `_watchdog_incidents.json` | continuous | — | — | provenance | `disconnected_at`/`last_msg_ts` since `821583d` |
| depth5 probe | `data/live_debug/depth5_probe/2026-11-28.jsonl` | 30 min, 2026-11-28 05:36–06:06 UTC, 10,690 msgs, BTC/ETH/SOL | `E` ms | `_recv_ts` | **E (one-off)** | probe artifact, not production feed |

Class E = prospective-only: trustworthy availability going forward,
no historical availability. Once ≥ the required accumulation window
elapses, the *prospective* portion becomes Class-A-quality for research
that respects the recorder's own coverage gaps.

### 4.3 Not present locally at all (Class C for local purposes)

| Dataset | Local status | Archive status [D] |
|---|---|---|
| aggTrades | downloader only (`data_engine/agg_trades.py`, bounded REST, end-boundary fix present); **no parquet** | daily/monthly zip on data.binance.vision, 2019-12-31 →; multi-GB per symbol-year |
| OI metrics archive (5-min OI, long/short ratios, taker ratios) | REST ~30d only | BTC 2020-09-01 / ETH 2021-12-01 → present; ~5,900 files ~70 MB compressed [D spec §14.1 Q5] |
| bookDepth snapshots | none | ~30s percentage-band snapshots from 2023-01-01 → [D] |
| bookTicker history | live only | **discontinued ~2024-04** [D] |
| UM liquidation history | live only | **does not exist** (liquidationSnapshot is COIN-M, ended 2024-10-14) [D] |
| Long/short positioning, taker buy/sell ratios | none (subset of metrics archive) | in metrics archive [D] |
| Cross-exchange data (Bybit klines etc.) | none | n/a |

---

## 5. Historical source and archive investigation

All archive claims below are **[D]** — from the 2026-11-28 direct
listing of data.binance.vision recorded in plan §15/§15.1 and spec §9;
not re-verified remotely in this audit.

### A. Open interest / positioning metrics
- Archive: `metrics` files, **5-minute rows**, BTC from **2020-09-01**,
  ETH from **2021-12-01** → present. Columns include sumOpenInterest,
  sumOpenInterestValue, long/short account ratios, taker buy/sell
  volume ratios [D].
- Local: REST resamples only, ~30 days (REST endpoint cap, **not** an
  exchange limit — corrected in plan §2.2/ITEM8 wording).
- Timestamp convention change **2026-06-25** requires a per-file
  classifier during ingestion [D plan WP-03].
- **Availability**: archive rows carry period timestamps only; no
  publication-time evidence. Class B at best after ingestion.
- Ingestion: ~5,900 files, ~70 MB compressed [D]; needs checksum
  verification, dedup, resample to existing OI TFs, manifest integration.

### B. aggTrades
- Archive: daily (and monthly) zips, same start dates as klines
  (BTC/ETH 2019-12-31, SOL 2020-09-14) [D].
- Local fetcher `agg_trades.py` is a bounded REST pager with correct
  inclusive-end boundary enforcement (verified lines ~46–52); unsuitable
  for bulk history (BTC ~0.5–1M aggTrades/day [D DATA_AVAILABILITY]).
- Trade IDs allow dedup; `T` (trade time) is event time; no availability
  time. Class B. Storage: multi-GB per symbol-year raw; plan estimates
  ~100s GB stored for selected scope [D WP-09].

### C. bookDepth
- Archive: **~30-second snapshots × 12 percentage bands** (depth and
  notional per band), from **2023-01-01 →** [D].
- This is **snapshot band data, not tick-level book reconstruction** —
  cannot support queue-position or true spread dynamics; can support
  coarse depth-imbalance features.
- No availability timestamps → Class B. Ingestion not started.

### D. bookTicker
- Archive **discontinued ~2024-04** [D]. Recoverable history ends there;
  2024-04 → present exists **only** in the live recorder (3 symbols,
  1Hz sampled, ~2 days old).
- Pre-`821583d` rows mislabeled `sampled:false` — a known provenance
  defect in already-recorded data [D plan §3].

### E. Liquidations
- **No UM historical source exists**: `liquidationSnapshot` archive is
  COIN-M only, ended 2024-10-14 [D]. UM liquidation history is
  recorder-only, prospective, ~2 days.
- Binance `!forceOrder@arr` is exchange-sampled (unknown subset);
  Bybit `allLiquidation` is fuller. Neither has historical depth.
- Any liquidation research is **prospective-data-limited**: needs
  months of accumulation (plan §15.1: ≥90 days clean post-fix coverage
  as reopen criterion [D]).

### F. Contract/margin metadata
- Reconstructible with effort: listing/delisting dates (from kline
  first/last + exchangeInfo status), funding-interval history
  (partially inferable from funding settlement timestamps [I]).
- Not reconstructible from current sources: historical margin-tier
  brackets, historical contract specs, historical liquidation-fee
  schedules. PREREG already flags these UNKNOWN [V PREREG cost table].
- Periodic snapshotting (e.g., daily exchangeInfo + margin-tier dump)
  is the only way to build effective-dated history prospectively.

---

## 6. Strict-PIT readiness assessment

For each family: event ts? availability ts? reconstructible? evidence?
strict-PIT admissible? usable under current rules? prohibited?

| Family | Event ts | Hist. avail ts | Reconstructible? | Evidence available? | Strict-PIT? | Current-rule use | Must remain prohibited |
|---|---|---|---|---|---|---|---|
| Klines (all) | yes (open time) | **no** | only via assumed fixed delay (e.g., close+ε) — an **assumption**, not evidence | none | **NO** | exploratory/event-time backtests with disclosed assumption | strict-PIT claims; latency-sensitive strategies |
| Funding | yes (settlement) | no | funding publication delay (~minutes) documented anecdotally [?] | none in repo | **NO** | event-time carry studies (already done, Programs B/C) | strict-PIT carry claims |
| Mark/index klines | yes | no | same as klines | none | **NO** | exploratory | strict-PIT |
| OI (REST ~30d + future archive) | yes (period) | no | no | none | **NO** | exploratory on 30d; archive extends coverage not PIT | strict-PIT OI signals |
| aggTrades (if ingested) | yes (trade time `T`) | no | no | none | **NO** | exploratory order-flow | strict-PIT microstructure |
| bookDepth snapshots (if ingested) | yes (~30s bucket) | no | no | none | **NO** | coarse depth-imbalance exploration | tick-level book claims |
| bookTicker live | yes + `_recv_ts` | **yes (prospective)** | n/a | receipt timestamps | **YES for post-recorder window** | prospective research after coverage gate | pre-recorder history (doesn't exist) |
| Liquidations live | yes + `_recv_ts` | yes (prospective) | n/a | receipt timestamps | **YES for post-recorder window** | prospective only | any historical liquidation backtest |
| Metadata snapshots | snapshot date | fetch-time only | effective dates mostly no | none | **NO (Class D)** | current-regime assumptions, disclosed | retrospective margin/liquidation modeling presented as PIT |

**Key uncomfortable finding**: *no historical dataset in the repository
can pass `pit.apply_cutoff(strict=True)`.* Strict mode is currently a
prospective-only tool. All historical research to date is non-strict
event-time PIT.

---

## 7. Research eligibility matrix

| Research purpose | Required data | PIT requirement | Readiness |
|---|---|---|---|
| Price-only momentum | OHLCV | completed candles + defensible availability | **Conditionally usable** — event-time OK; availability assumed (close+ε), disclose; strict-PIT blocked |
| Price-only mean reversion | OHLCV | same | **Conditionally usable** (same caveat) |
| Funding carry | funding + price | funding publication/settlement timing | **Conditionally usable** — settlement times known; publication delay assumed small; historical carry already explored (B/C: ~stablecoin yield) |
| OI signals | OHLCV + OI | OI publication/availability timing | **Exploratory only** — 30d local; archive ingestion (WP-B) extends coverage but not PIT |
| Long/short positioning | positioning metrics | publication/update timing | **Blocked** — not ingested; archive exists (WP-B) |
| Order-flow imbalance | aggTrades | trade-time + availability | **Blocked → exploratory after WP-C** — no local data; archive Class B |
| Order-book imbalance | bookDepth/bookTicker | snapshot/quote availability | **Blocked → exploratory after WP-D/E** — snapshots are 30s bands, not tick book |
| Liquidation signals | liquidation feed | event + receipt/publication | **Prospective data collection required** — no history exists anywhere; ≥90d accumulation needed [D] |
| Execution-cost simulation | quotes, spread, depth, trades | PIT market conditions | **Blocked** — spread UNKNOWN [V PREREG]; bookTicker live too young; depth archive is band snapshots |
| Leverage/liquidation modelling | historical margin metadata | effective-date + fee history | **Blocked** — snapshots only; historical schedules UNKNOWN [V PREREG] |

---

## 8. Remediation roadmap (specification only — not authorized)

### WP-A — Provenance and schema foundations (P0, prerequisite for all)
- **Objective**: consistent event/availability/ingestion-time metadata.
- **Components**: `manifest.py` (add availability/provenance fields),
  `store.py` (schema versioning), `pit.py` (unchanged semantics),
  `final_validation.py` (PIT-classification column).
- **New work**: dataset metadata schema (event_time_col,
  availability_col, availability_status ∈ {receipt, published,
  assumed, unknown}, source_endpoint, ingestion_run_id, snapshot_date);
  manifest extension; per-dataset PIT class recorded in manifest.
- **Dependencies**: none.
- **Acceptance**: every dataset declares its PIT class; validator
  reports strict-PIT admissibility per dataset; no `available_at`
  fabrication.
- **Benefit**: PIT validity (foundation). **Risk**: schema migration
  must not rewrite existing parquets — additive manifest fields only.
- **Necessary before serious research**: YES.

### WP-B — Historical OI archive ingestion (P0)
- **Objective**: ingest metrics archive (5-min, BTC 2020-09/ETH
  2021-12 →) with validation.
- **Components**: new `data_engine/oi_archive.py`; `store.py`;
  `final_validation.py`; plan WP-03 spec.
- **New work**: data.binance.vision downloader, checksum verify,
  2026-06-25 timestamp-convention classifier, dedup, resample to
  5m/15m/1h/4h/1d, manifest entries with `availability_status=unknown`.
- **Dependencies**: WP-A recommended (not blocking).
- **Acceptance**: OI history to archive start for BTC/ETH/SOL;
  conventions classified; ITEM8 wording already corrected.
- **Benefit**: historical coverage (5yr OI). **Does NOT improve PIT
  validity** — rows remain Class B. **Risk**: timestamp-convention
  change could silently misalign history if unclassified.
- **Necessary before OI research**: YES; before strict-PIT OI research:
  insufficient alone.

### WP-C — aggTrades archive ingestion (P1)
- **Objective**: selective aggTrades (BTC/ETH/SOL, recent years first),
  1s/1m bar builder.
- **Components**: `agg_trades.py` (archive mode), new bar builder,
  partitioned parquet storage.
- **New work**: archive downloader (multi-GB), dedup on trade `id`/`T`,
  boundary tests (existing `test_agg_trades_boundary.py` pattern),
  storage partitioning (date/symbol).
- **Dependencies**: WP-A; storage decision (§9).
- **Acceptance**: BTC/ETH aggTrades for selected window; 1s bars
  validated against 1m klines.
- **Benefit**: coverage for microstructure research. Class B —
  exploratory only. **Risk**: storage blow-up; download time.
- **Necessary before order-flow research**: YES.

### WP-D — Historical bookDepth acquisition (P1)
- **Objective**: ingest ~30s band snapshots from 2023-01 →.
- **Components**: new downloader; store; validator.
- **New work**: archive fetch, schema mapping (timestamp, percentage,
  depth, notional ×12 bands), gap detection.
- **Acceptance**: snapshots stored with explicit "band-snapshot, not
  tick book" labeling; no order-book reconstruction claims.
- **Benefit**: coarse depth-imbalance features. Class B.
- **Necessary before book-imbalance research**: YES (but research value
  limited by 30s granularity).

### WP-E — Prospective microstructure collection (P0, already running)
- **Objective**: keep recorder healthy; expand only per owner decision.
- **Components**: `live_recorder.py`, `live_watchdog.py`, scheduled
  tasks (now canonical p2), `_gaps`/`_state`.
- **New work (future, not this task)**: top-20 symbols, depth5 stream,
  aggTrade stream (archive covers history; live adds receipt-time
  order-flow), clock-sync check, raw+normalized retention policy,
  automated gap→backfill for klines only.
- **Acceptance**: ≥90 days clean post-fix coverage before
  liquidation/bookTicker research [D plan §15]; coverage report per
  stream; no duplicate writers.
- **Benefit**: the **only** path to Class-A microstructure data.
- **Necessary**: YES — every day not recording is permanently lost
  non-backfillable data.

### WP-F — Historical metadata reconstruction (P2)
- **Objective**: effective-dated contract/margin/funding-interval
  history where defensible.
- **Reconstructible**: listing/delisting (kline bounds + exchangeInfo),
  funding intervals (partially, from settlement series [I]).
- **Not reconstructible**: margin-tier history, liquidation-fee
  history, spec-change history — unless periodic snapshots begin now.
- **New work**: daily metadata snapshot job (exchangeInfo +
  margin-tier dump → dated parquet); effective-date inference rules
  with explicit confidence labels.
- **Acceptance**: every metadata row carries effective_from/to or
  `unknown`; no retrospective application without disclosure.
- **Benefit**: PIT validity for leverage/liquidation modeling
  (prospectively). **Necessary before leveraged-strategy research**:
  YES.

### WP-G — PIT validation and research gates (P0)
- **Objective**: formal admission criteria per PIT class.
- **New work**: `pit_validate` report — per dataset: timestamp
  invariants (monotonic, tz-aware, no future), availability-status
  audit, candle-completion check, coverage vs archive expectation,
  provenance chain (source→manifest→sha256), reproducible as-of query
  test, explicit unknown-availability exclusion in strict mode.
- **Acceptance**: a dataset is admitted to strict-PIT research only
  with `availability_status ∈ {receipt, published}` and documented
  evidence; `assumed`/`unknown` datasets are barred from strict mode.
- **Benefit**: PIT validity. **Necessary**: YES before any strict-PIT
  claim.

### WP-H — Research eligibility prerequisites (P1)
- Map each §7 purpose to minimum dataset+provenance; encode as
  registration requirements in PREREG amendments (future, owner-approved).
- **Necessary**: before registering any new trial family.

---

## 9. Storage and operational estimates

| Item | Figure | Label |
|---|---|---|
| Local parquet (64 datasets) | ~2.06M rows BTC 1m alone; total store size [U — not measured] | measured rows [V ITEM8], bytes [U] |
| Live recorder output | ~113.6 MiB in ~2 days (3 streams, 3 syms) | measured [V] |
| bookTicker top-20 projection | ~2.35 GB/day download, ~0.2–0.35 GB/day stored | [D plan §8.2 probe v2] |
| depth5 top-20 | ~0.37 GB/day download | [D] |
| aggTrade top-20 | ~4.36 GB/day download (largest stream) | [D] |
| OI metrics archive | ~5,900 files, ~70 MB compressed | [D spec §14.1] |
| aggTrades archive | multi-GB per symbol-year raw; ~100s GB stored for selected scope | [D WP-09] |
| bookDepth archive | [U — file count/size not recorded in repo] | unknown |
| Hardware | i7-13650HX 14c, 23.7 GB RAM | [D plan §2.3] |

Unknowns: total parquet store size; bookDepth archive size; aggTrades
selected-window size; live-data growth rate beyond 2 days.

---

## 10. Recommended implementation sequence

1. **WP-A** (provenance schema) — prerequisite, cheap, unblocks honest
   classification.
2. **WP-E continuation** (recorder already running; no action needed
   beyond monitoring) — time-critical, irreversible data loss otherwise.
3. **WP-B** (OI archive) — highest coverage-per-effort; Class B but
   5yr of OI features.
4. **WP-G** (PIT gates) — define admission before any strict-PIT claim.
5. **WP-C** (aggTrades) — large download; start selective.
6. **WP-D** (bookDepth) — modest value (30s bands); after C.
7. **WP-F** (metadata snapshots) — start daily snapshot job early so
   effective-dated history accumulates prospectively.
8. **WP-H** — encode eligibility into future PREREG amendments.

---

## 11. Explicit unresolved questions

1. **OI event-time semantics**: do `sumOpenInterest` rows timestamp
   period-start or period-end? Affects candle-alignment and close-time
   logic. [? — check archive docs / sample files during WP-B]
2. **Funding publication delay**: exact dissemination lag of
   `fundingRate` prints [?].
3. **Binance liquidation sampling**: what fraction of liquidations does
   `!forceOrder@arr` actually push? [U]
4. **Two MANIFEST.json files**: repo-root `data/MANIFEST.json` (2
   entries) vs `v4_system/data/MANIFEST.json` (64 entries) — which is
   authoritative for which consumers? [V both exist; consumers use
   `v4_system/config.py` paths → v4_system one is authoritative for the
   engine; root one appears legacy]
5. **bookDepth archive schema/size**: exact columns, file count, total
   size [?].
6. **Archive availability evidence**: does data.binance.vision publish
   any ingestion/publication timestamps (e.g., file `Last-Modified`)?
   Even if yes, it reflects archive upload time, not original
   dissemination — likely unusable for strict PIT [?].
7. **Whether an assumed-delay model is acceptable** to the owner for
   historical research (e.g., candle available at close+60s): this is a
   governance decision, not an engineering one.

---

## 12. Final go/no-go assessment

- **Strict-PIT historical research: NO-GO.** Zero datasets are
  strict-PIT admissible; no historical availability evidence exists or
  can be legitimately reconstructed.
- **Exploratory event-time research: GO with disclosure.** All Class-B
  data is usable for hypothesis generation and non-strict backtests,
  provided every report states the availability assumption.
- **Prospective strict-PIT research: CONDITIONAL GO.** Live recorder
  data is Class-A-quality from ~2026-11-27/28 forward; sufficient only
  after the coverage gates in plan §15 (≥90 days clean for
  liquidation/bookTicker) and after WP-A/WP-G metadata exists.
- **Coverage expansion: GO.** WP-B (OI archive) is the highest-value
  next data work package; it improves coverage, not PIT validity —
  expectations must be set accordingly.
