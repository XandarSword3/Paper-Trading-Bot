# V4 Data Provenance Schema (WP-A)

*Implementation reference for `v4_system/data_engine/provenance.py`,
`store.py`, `manifest.py`, `refresh.py`. Schema version: 1.*

## 1. Canonical timestamp definitions

Four distinct clocks. They are never interchangeable.

| Clock | Physical location | Meaning |
|---|---|---|
| **Event time** | DataFrame index (candle *open* time for klines; exchange timestamp for event series) or `event_time` column | When the underlying market observation occurred |
| **Availability time** | `available_at` column (nullable) | Earliest time the observation could legitimately be considered available to a strategy |
| **Ingestion time** | `ingested_at` column + `batch_id` column (per-row) | When THIS system acquired/recorded the observation |
| **Manifest generation time** | `fetched_at` in `MANIFEST.json` entry | When the manifest entry was last written (last save) — NOT per-row ingestion |

Ingestion time does **not** establish availability time. An archive
download timestamp is ingestion time only.

## 2. Physical vs logical fields

- Event time keeps existing conventions: klines are indexed by candle
  **open** time (UTC); funding/OI/aggTrades are indexed by exchange
  event/period timestamp. No renames were performed.
- `available_at`: pre-existing optional column, semantics unchanged
  (`pit.apply_cutoff` strict/non-strict rules untouched).
- `ingested_at` (datetime64[ns, UTC]) and `batch_id` (string): new
  optional columns added by `provenance.stamp_rows`. Absent on legacy
  rows → ingestion provenance unknown.
- `available_basis` (string, optional): evidence class for
  `available_at` — see §4.
- `available_ref` (string, optional): pointer to the specific evidence.
- `evidence_batch_id` (string, optional): the acquisition batch that
  produced the availability evidence — independent of `batch_id`.
- `availability_evidence_id` (string, optional): stable id into the
  manifest `provenance.evidence` registry.

## 3. Provenance metadata model

### Acquisition batch (immutable)

```python
AcquisitionBatch(
    batch_id,        # "YYYYMMDDTHHMMSSZ-<8 hex>", unique per run
    source,          # human-readable origin, e.g. "perp klines tail refresh BTCUSDT 1h"
    source_type,     # rest_api | bulk_archive | live_ws | manual | unknown
    endpoint,        # e.g. "fapi/v1/klines"
    method,          # e.g. "tail_refresh", "archive_download", "websocket_record"
    ingested_at,     # tz-aware UTC — when THIS system acquired the rows
    schema_version,  # = 1
    notes,
)
```

Batches are recorded in the dataset's manifest entry under
`provenance.batches[batch_id]`. Batch records are **immutable**:
re-submitting the same `batch_id` with different content raises
`ProvenanceError`.

### Manifest `provenance` block

```json
"provenance": {
  "schema_version": 1,
  "batches": { "<batch_id>": { ...batch record... } },
  "evidence": { "<evidence_id>": { "batch_id", "available_at",
      "available_basis", "available_ref", "dataset", "event_time",
      "payload_sha256" } },
  "conflicts": [ ...deduplicated audit records... ]
}
```

Every `store.save` emits this block (empty `batches` for saves without
provenance). Legacy entries without the block read as schema-unknown /
batches-unrecorded — fully supported.

## 4. Timestamp-quality / evidence classifications

`available_basis` values (`provenance.AVAILABILITY_BASES`):

| basis | meaning | canonical-eligible? |
|---|---|---|
| `receipt` | locally recorded receipt timestamp (e.g. `_recv_ts`) — proves delivery through a V4-connected channel | **yes** |
| `exchange_published` | independently documented exchange publication time | no — source evidence only |
| `vendor_published` | independently documented third-party publication time | no — source evidence only |
| `unknown` | no availability evidence | n/a |

`CANONICAL_AVAILABILITY_BASES = {"receipt"}`: only a receipt timestamp
proves the observation was actually accessible to the V4 pipeline at
that time. Publication timestamps record WHEN the source made the
information public, not when V4 could consume it — they are preserved
in the evidence registry for audit but can never backdate canonical
`available_at`. `available_at` therefore means: **the earliest
defensible time the exact observation was accessible through an
information channel actually available to the V4 strategy** (raw
source availability — not feature readiness or decision time).

`"unknown"` basis requires `available_at` to be null; all other bases
require a non-null `available_at` on the stamped claim.

Event-time quality (`EVENT_TIME_QUALITY`, reserved for future use):
`exchange_timestamp`, `derived`, `unknown`.

No numeric confidence scores are used — classifications describe
actual evidence only.

## 5. Acquisition-batch relationships

- `provenance.stamp_rows(df, batch)` sets `ingested_at` + `batch_id`
  on **newly acquired rows only**; the caller must not pass merged
  history.
- `refresh._stamp_new_rows` stamps only the freshly fetched tail before
  `_merge`; existing rows keep their original `batch_id`/`ingested_at`
  (NaN for legacy rows).
- `_merge` dedups on event-time index `keep="last"`: when a re-fetch
  returns an already-stored timestamp, the **newer batch's** provenance
  wins deterministically.
- `store.save(..., batches={id: dict})` validates every `batch_id`
  referenced by the dataframe resolves to a recorded batch (previously
  recorded or supplied now); orphans are rejected.
- Rows without `batch_id` are allowed — legacy ingestion provenance is
  simply unknown.

## 6. Manifest responsibilities

- `v4_system/data/MANIFEST.json` is the authoritative manifest for the
  engine (`v4_system/config.py: MANIFEST_PATH`). The repo-root
  `data/MANIFEST.json` (2 entries) is a separate legacy artifact — not
  touched by this schema.
- Entry fields: `source, symbol, timeframe, rows, start, end,
  fetched_at, sha256, extra..., provenance`.
- `fetched_at` = manifest-generation time (last save). Preserved for
  backward compatibility; **not** per-row ingestion time. Deprecation:
  none planned — consumers may keep using it as "last refresh".

## 7. Schema versioning

- `PROVENANCE_SCHEMA_VERSION = 1`.
- Writers always emit the current version. Readers tolerate missing
  blocks (legacy) and older versions; a `schema_version` **newer** than
  supported raises `ProvenanceError` on write and on
  `batches_from_manifest_provenance`.
- New versions are introduced by bumping the constant and extending
  the block additively; incompatible changes require a new version.

## 8. Legacy compatibility

- Manifests without `provenance` → `store.load_provenance` returns
  `None`; datasets load normally.
- Parquets without `ingested_at`/`batch_id`/`available_basis` columns
  load normally; PIT behavior is identical (columns are ignored by
  `pit.apply_cutoff`).
- `store.save` signature is backward compatible (`batches` optional).
- `update_manifest` signature is backward compatible (`batches`
  optional).

## 9. Observation identity and conflict resolution

### Identity rule

Within one parquet dataset, an observation's natural key is its
**event-time index value** (candle open time / event timestamp). The
dataset name encodes instrument, market kind and timeframe, so
(dataset, event_time) is the full identity. Both merge inputs must have
a **unique, non-null index** — duplicates inside either input are
ambiguous identity (Case C) and raise `ProvenanceError` naming the
dataset and offending keys. Payload schema drift between the two
observations is treated as a conflict, never silently aligned.

### Exact duplicates (identical market-data payload)

`provenance.merge_observations` merges them:

- The surviving row keeps the **latest acquisition provenance**
  (`batch_id`/`ingested_at` — most recent observation of the same fact).
- `available_at`/`available_basis`/`available_ref` take the **earliest
  canonical-eligible evidence** (`receipt` only) across all duplicates.
  Publication/vendor claims never win canonical selection; if no
  receipt evidence exists the observation stays availability-unknown.
  Ties break deterministically by `batch_id`. A duplicate with no
  evidence never erases existing evidence.
- **Evidence provenance is independent of acquisition provenance.** The
  surviving row's `batch_id` may be batch B while its availability
  evidence originates in batch A: `evidence_batch_id` records the
  evidence's originating batch and `availability_evidence_id` a stable
  registry id — neither is overwritten by a newer acquisition batch.
- ALL distinct evidence records observed for the exact observation
  (canonical and non-canonical) are preserved in the manifest
  `provenance.evidence` registry, each bound to its payload sha256.
- Superseded `batch_id`s are recorded in the manifest conflict ledger
  (`reason="exact_duplicate_merged"`).

### Conflicting observations (same key, different payload)

- The **existing stored observation is kept unchanged** — fail-safe:
  no silent overwrite, and availability evidence is never inherited
  across different payloads (a replacement never acquires the previous
  version's `available_at`).
- A `payload_conflict` record is appended to the manifest ledger with
  both payload sha256 hashes, both batch_ids, both ingestion timestamps,
  and BOTH sides' complete availability evidence (`available_at`,
  `available_basis`, `available_ref`, `availability_evidence_id`,
  `evidence_batch_id`) — the rejected incoming observation remains fully
  auditable, and its evidence is registered without ever being attached
  to the selected payload.
- Resolution is deterministic: `existing` always wins by contract;
  results do not depend on input row order, filesystem order or
  randomness. There is deliberately **no source-priority rule** —
  exchange data is treated as append-only, and a differing payload for
  the same key is an anomaly to audit, not a revision to accept.
- Repeated refreshes re-observing the same conflict produce the same
  semantic ledger key and are deduplicated.

### Conflict ledger

`manifest.provenance.conflicts`: list of audit records, deduplicated by
semantic key `(dataset, event_time, reason, payload hashes)`. Batch ids
and timestamps inside a record describe the run that first detected it.

## 10. Availability evidence traceability

Two independent provenance chains exist per observation:

- **Acquisition provenance**: `batch_id` + `ingested_at` →
  `provenance.batches[batch_id]` — how/when the persisted observation
  was most recently acquired.
- **Availability-evidence provenance**: `available_at` +
  `available_basis` + `available_ref` + `evidence_batch_id` +
  `availability_evidence_id` → `provenance.evidence[evidence_id]` —
  which batch produced the availability evidence and what it claims.

`availability_evidence_id` is deterministic in (batch, event time,
timestamp, basis, ref), so re-observing identical evidence never
creates duplicate registry records. Evidence records carry
`payload_sha256`, binding them to the exact observation payload —
evidence for one payload version can never justify another.

- `available_basis` classifies the evidence category; `available_ref`
  is a free-text pointer to the specific supporting evidence.
  `available_ref` requires a non-null `available_at`.
- Unknown availability carries NO evidence reference (validated).
- Referential integrity is enforced at `store.save`:
  `evidence_batch_id` must resolve to a recorded batch;
  `availability_evidence_id` requires `available_at` +
  `evidence_batch_id`; evidence ids with conflicting content are
  rejected; registry records are immutable.
- Canonical eligibility is enforced at `store.save`: a persisted
  `available_at` with a non-`receipt` `available_basis` is rejected —
  publication/vendor claims must go through `merge_observations`,
  which moves them to the registry and leaves `available_at` unknown.
- An `available_basis` value alone is NOT proof of historical
  availability — WP-G admission gates must verify the evidence itself.

## 11. Event-time quality

`stamp_rows` writes `event_time_quality` (default
`"exchange_timestamp"`; enum: `exchange_timestamp | derived |
unknown`). It is persisted per-row and preserved through merges as part
of the row shell. It is a provenance label, not a confidence score.

## 12. Incremental refresh rules

1. Fetch new tail → stamp with a fresh `AcquisitionBatch`
   (`source_type="rest_api"`, `method="tail_refresh"`).
2. Merge via `provenance.merge_observations` (conflict-aware; see §9).
3. `store.save(merged, ..., batches={new_batch}, conflicts=conflicts)` —
   manifest accumulates all batches ever recorded and appends deduped
   conflict-ledger records.
4. Empty fetches record no batch.
5. Never restamp old rows; never overwrite a batch record; never assign
   the latest batch's `ingested_at` to historical rows.

## 13. Limitations and unsupported inferences

- `ingested_at`/`batch_id` exist only for rows acquired **after** this
  schema; all pre-existing rows have unknown ingestion provenance.
- `available_at` is still only populated where real evidence exists
  (live `_recv_ts` path is JSONL-side, not parquet). No historical
  `available_at` was created.
- `available_basis` is written only by `stamp_rows` when explicitly
  provided; refresh paths leave availability unknown.
- Live recorder JSONL (`_recv_ts`) is outside the parquet/manifest
  schema — its receipt-time evidence is documented in
  `PIT_DATA_PROVENANCE_AUDIT.md` §4.2.
- This module does not implement WP-G admission gates; provenance
  metadata does not make any dataset strict-PIT eligible.

## Examples

**Historical archive observation (unknown availability):**
```python
batch = provenance.new_batch(source="OI metrics archive BTC",
    source_type="bulk_archive", endpoint="data.binance.vision/metrics",
    method="archive_download")
df = provenance.stamp_rows(raw, batch)   # available_at stays absent/NaT
store.save(df, "BTCUSDT_oi_5m", ..., batches={batch.batch_id: batch.to_dict()})
```

**Live observation (recorded receipt):**
```python
df = provenance.stamp_rows(raw, batch,
    available_at=recv_ts, available_basis="receipt")
```

**REST tail refresh (publication unknown):**
```python
# refresh._stamp_new_rows -> stamp_rows(new, batch) with no availability
# -> available_at remains null; strict PIT still rejects these rows.
```

**Conflicting observation (same key, different close):**
```python
merged, conflicts = provenance.merge_observations(existing, new,
                                                  dataset=name)
# existing payload kept; conflicts[0]["reason"] == "payload_conflict";
# store.save(..., conflicts=conflicts) appends it to the manifest ledger.
# The incoming batch's availability evidence is NOT attached to the
# surviving payload.
```

**Exact duplicate from two batches:**
```python
# identical payload, batch A had receipt evidence at t1, batch B none:
# survivor carries batch B's batch_id (latest acquisition) but keeps
# available_at=t1 / basis=receipt / ref from batch A's evidence.
```
