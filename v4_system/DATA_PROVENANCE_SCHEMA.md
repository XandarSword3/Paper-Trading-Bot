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
  "batches": { "<batch_id>": { ...batch record... } }
}
```

Every `store.save` emits this block (empty `batches` for saves without
provenance). Legacy entries without the block read as schema-unknown /
batches-unrecorded — fully supported.

## 4. Timestamp-quality / evidence classifications

`available_basis` values (`provenance.AVAILABILITY_BASES`):

| Value | Meaning | Requires `available_at`? |
|---|---|---|
| `receipt` | locally recorded receipt time (e.g. live `_recv_ts`) | yes |
| `exchange_published` | independently documented exchange publication time | yes |
| `vendor_published` | independently documented third-party publication time | yes |
| `unknown` | no availability evidence | must be null |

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

## 9. Incremental refresh rules

1. Fetch new tail → stamp with a fresh `AcquisitionBatch`
   (`source_type="rest_api"`, `method="tail_refresh"`).
2. Merge (dedup keep-last on event time).
3. `store.save(merged, ..., batches={new_batch})` — manifest accumulates
   all batches ever recorded for the dataset.
4. Empty fetches record no batch.
5. Never restamp old rows; never overwrite a batch record; never assign
   the latest batch's `ingested_at` to historical rows.

## 10. Limitations and unsupported inferences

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
