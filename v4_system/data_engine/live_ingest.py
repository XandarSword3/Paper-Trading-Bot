"""Provenance-aware ingestion of live-recorder JSONL into the V4 store.

Reads the append-only JSONL files written by
``v4_system.data_engine.live_recorder`` WITHOUT modifying them, and
normalizes observations into provenance-stamped parquet datasets via the
WP-A interfaces (``provenance`` / ``store``).

Mapping
-------
* One ``AcquisitionBatch`` per (``session_id``, stream) — a recorder
  session is the natural acquisition unit; individual WebSocket messages
  are not batches.
* ``available_at`` = ``_recv_ts`` (local receipt time, captured before
  parsing) with ``available_basis="receipt"`` — the only canonical-
  eligible basis. Exchange event timestamps stay in payload columns.
* ``available_ref`` = ``live:<stream>:<session_id>`` so the evidence
  record identifies the recorder session that received the observation.
* Datasets are per (stream, symbol): ``live_<stream>_<SYMBOL>`` indexed
  by exchange event time (UTC). Rows without ``_recv_ts`` or a valid
  event time are skipped and counted — never fabricated.

The raw JSONL files remain the source of truth; this module only reads
them. Re-running ingestion is idempotent: identical payloads merge as
exact duplicates and identical evidence maps to the same
``availability_evidence_id``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from v4_system.data_engine import provenance, store

logger = logging.getLogger("live_ingest")

# Payload columns kept per stream (everything except recorder/provenance
# bookkeeping fields). Unknown extra fields are preserved too — the
# payload is whatever the parser emitted.
_BOOKKEEPING = {"_recv_ts", "stream", "session_id", "recorder_schema"}

# stream -> (dataset prefix, event-time column, symbol column)
STREAM_SPECS = {
    "binance_bookticker": ("live_binance_bookticker", "event_time", "symbol"),
    "binance_liquidations": ("live_binance_liquidations", "event_time", "symbol"),
    "bybit_liquidations": ("live_bybit_liquidations", "event_time", "s"),
}


def iter_jsonl(path: Path):
    """Yield parsed records from a JSONL file.

    Tolerant of a partial trailing line after an interrupted write:
    malformed lines are skipped and counted, never fatal. Yields
    ``(lineno, record_or_None, error_or_None)``.
    """
    skipped = 0
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if not isinstance(rec, dict):
                    raise ValueError("record is not a JSON object")
                yield lineno, rec, None
            except Exception as exc:  # noqa: BLE001
                skipped += 1
                yield lineno, None, f"{type(exc).__name__}: {exc}"
    if skipped:
        logger.warning("%s: skipped %d malformed line(s)", path, skipped)


def _event_time_ms(rec: dict, col: str):
    """Exchange event time in ms since epoch -> tz-aware UTC Timestamp."""
    v = rec.get(col)
    if v is None:
        return None
    try:
        ms = int(v)
    except (TypeError, ValueError):
        return None
    if ms <= 0:
        return None
    return pd.Timestamp(ms, unit="ms", tz="UTC")


def _recv_ts(rec: dict):
    v = rec.get("_recv_ts")
    if not v:
        return None
    try:
        ts = pd.Timestamp(v)
    except (TypeError, ValueError):
        return None
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return ts


def records_to_frame(records: list[dict], spec: tuple) -> pd.DataFrame:
    """Normalize raw records into a per-symbol DataFrame indexed by
    exchange event time.

    Returns ``(frames_by_symbol, stats)`` where stats counts skipped
    records by reason.
    """
    prefix, event_col, symbol_col = spec
    stats = {"total": len(records), "no_event_time": 0,
             "no_recv_ts": 0, "no_symbol": 0, "dup_event_time": 0}
    by_symbol: dict[str, list[dict]] = {}
    for rec in records:
        et = _event_time_ms(rec, event_col)
        if et is None:
            stats["no_event_time"] += 1
            continue
        sym = rec.get(symbol_col)
        if not sym:
            stats["no_symbol"] += 1
            continue
        by_symbol.setdefault(str(sym), []).append((et, rec))

    frames = {}
    for sym, items in by_symbol.items():
        # Deterministic dedup: same (symbol, event_time) keeps the record
        # with the LATEST receipt — the most recent observation of the
        # same exchange event.
        items.sort(key=lambda t: (t[0], _recv_ts(t[1]) or pd.Timestamp.min.tz_localize("UTC")))
        deduped = {}
        for et, rec in items:
            if et in deduped:
                stats["dup_event_time"] += 1
            deduped[et] = rec
        rows = []
        index = []
        recv = []
        for et in sorted(deduped):
            rec = deduped[et]
            payload = {k: v for k, v in rec.items() if k not in _BOOKKEEPING}
            rows.append(payload)
            index.append(et)
            rt = _recv_ts(rec)
            if rt is None:
                stats["no_recv_ts"] += 1
            recv.append(rt)
        df = pd.DataFrame(rows, index=pd.DatetimeIndex(index, name="event_time"))
        df["_recv_ts"] = pd.to_datetime(recv, utc=True)
        frames[sym] = df
    return frames, stats


def _batch_for_session(session_id: str, stream: str,
                       started_hint=None) -> provenance.AcquisitionBatch:
    """One acquisition batch per recorder session per stream."""
    batch_id = f"live-{stream}-{session_id}"
    ingested = (pd.Timestamp(started_hint) if started_hint is not None
                else pd.Timestamp.now(tz="UTC"))
    if ingested.tzinfo is None:
        ingested = ingested.tz_localize("UTC")
    return provenance.AcquisitionBatch(
        batch_id=batch_id,
        source=f"live recorder {stream} session {session_id}",
        source_type="live_ws",
        endpoint=stream,
        method="live_ws_record",
        ingested_at=ingested,
    )


def ingest_stream(data_dir: Path, stream: str, *,
                  dry_run: bool = False) -> dict:
    """Ingest all JSONL files of ``stream`` under ``data_dir``.

    Groups records by ``session_id`` (records without one are grouped
    under ``"legacy"``), builds one acquisition batch per session, stamps
    receipt availability, merges with any existing dataset and saves via
    the provenance-aware store. Raw files are only read.

    Returns a report dict; ``dry_run=True`` performs everything except
    ``store.save``.
    """
    if stream not in STREAM_SPECS:
        raise ValueError(f"unknown stream {stream!r}; expected one of "
                         f"{sorted(STREAM_SPECS)}")
    spec = STREAM_SPECS[stream]
    stream_dir = Path(data_dir) / stream
    files = sorted(stream_dir.rglob("*.jsonl")) if stream_dir.exists() else []
    report = {"stream": stream, "files": len(files), "sessions": {},
              "datasets": {}, "skipped_lines": 0}
    if not files:
        return report

    # Read all records, grouped by session.
    sessions: dict[str, list[dict]] = {}
    session_started: dict[str, object] = {}
    for path in files:
        for _lineno, rec, err in iter_jsonl(path):
            if rec is None:
                report["skipped_lines"] += 1
                continue
            sid = str(rec.get("session_id") or "legacy")
            sessions.setdefault(sid, []).append(rec)
            rt = _recv_ts(rec)
            if rt is not None:
                cur = session_started.get(sid)
                if cur is None or rt < cur:
                    session_started[sid] = rt

    for sid, records in sorted(sessions.items()):
        frames, stats = records_to_frame(records, spec)
        report["sessions"][sid] = {"records": stats["total"], **{
            k: v for k, v in stats.items() if k != "total"}}
        batch = _batch_for_session(sid, stream, session_started.get(sid))
        for sym, df in sorted(frames.items()):
            name = f"{spec[0]}_{sym}"
            # Stamp receipt availability per row.
            avail = df["_recv_ts"]
            stamped = provenance.stamp_rows(
                df.drop(columns=["_recv_ts"]), batch,
                available_at=avail, available_basis="receipt",
                available_ref=f"live:{stream}:{sid}")
            if dry_run:
                existing = pd.DataFrame()
            else:
                try:
                    existing = store.load(name)
                except FileNotFoundError:
                    existing = pd.DataFrame()
            if len(existing) == 0 and dry_run:
                merged, conflicts, evidence = stamped, [], \
                    provenance.collect_evidence_records(stamped, dataset=name)
            else:
                merged, conflicts, evidence = provenance.merge_observations(
                    existing, stamped, dataset=name)
            entry = report["datasets"].setdefault(name, {
                "rows": 0, "conflicts": 0, "evidence": 0})
            entry["rows"] = int(len(merged))
            entry["conflicts"] += len(conflicts)
            entry["evidence"] += len(evidence)
            if not dry_run:
                store.save(merged, name,
                           source=f"live ingest {stream} session {sid}",
                           symbol=sym, timeframe=None,
                           batches={batch.batch_id: batch.to_dict()},
                           conflicts=conflicts, evidence=evidence)
    return report


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Ingest live-recorder JSONL "
                                             "into provenance-stamped datasets")
    ap.add_argument("--data-dir", required=True,
                    help="live data dir containing <stream>/ subdirs")
    ap.add_argument("--stream", required=True, choices=sorted(STREAM_SPECS))
    ap.add_argument("--dry-run", action="store_true",
                    help="report what would be ingested without saving")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    report = ingest_stream(Path(args.data_dir), args.stream,
                           dry_run=args.dry_run)
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
