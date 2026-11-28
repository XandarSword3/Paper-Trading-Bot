"""Coverage report for live-recorded streams (READ-ONLY).

Computes per-stream, per-UTC-day coverage from the gap logs in
``data/live/_gaps/*.jsonl`` and separates:

- SHARED outages: gap intervals where >=2 streams were down at once
  (machine sleep / network / recorder restart).
- CHRONIC drops: single-stream gaps (e.g. the bookTicker ~10-25s
  disconnect cycle on Binance /public/stream).

Gap-interval semantics:
- Records written after 2026-11-28 carry ``disconnected_at`` (actual
  socket loss) and ``last_msg_ts``. The coverage gap is
  [disconnected_at, gap_end] — gap_end is the reconnect time.
- Older records only have gap_start = last-message timestamp, which
  for QUIET feeds (liquidations) is inflated by quiet time. Per owner
  instruction, liquidation-feed coverage is computed ONLY from records
  that carry ``disconnected_at``; pre-fix liquidation records are
  counted separately as "unusable (pre-fix format)". bookTicker is
  high-frequency so last-msg ~= disconnect and old records remain
  usable.

Usage:
    python v4_system/data_engine/coverage_report.py
    python v4_system/data_engine/coverage_report.py --json out.json
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

LIVE_DIR = Path(__file__).resolve().parent.parent / "data" / "live"
GAPS_DIR = LIVE_DIR / "_gaps"
QUIET_STREAMS = {"binance_liquidations", "bybit_liquidations"}
DAY_S = 86400.0
# Two streams count as "down at once" if their effective gap intervals
# overlap at all (shared outage), not merely start near each other.


def _parse(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def _iso(dt: datetime) -> str:
    return dt.isoformat(timespec="seconds")


def load_gaps() -> tuple[list[dict], int]:
    """Return (all gap intervals with usability flags, skipped count).

    Every record becomes an interval with ``usable`` False when its
    start timestamp cannot be trusted (pre-fix liquidation records:
    gap_start = last message, inflated by quiet time). Unusable
    intervals still participate in shared-outage clustering because
    gap_end (the reconnect time) is always accurate.
    """
    intervals: list[dict] = []
    skipped = 0
    for f in sorted(GAPS_DIR.glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            try:
                g = json.loads(line)
            except json.JSONDecodeError:
                continue
            stream = g.get("stream")
            end = _parse(g.get("gap_end"))
            if not stream or end is None:
                continue
            disc = _parse(g.get("disconnected_at"))
            usable = True
            if disc is not None:
                start = disc
            elif stream in QUIET_STREAMS:
                start = _parse(g.get("gap_start"))
                usable = False
                skipped += 1
            else:
                start = _parse(g.get("gap_start"))
            if start is None or end <= start:
                continue
            intervals.append({
                "stream": stream,
                "start": start,
                "end": end,
                "seconds": (end - start).total_seconds(),
                "reason": g.get("reason", "?"),
                "usable": usable,
                "has_disconnect_ts": disc is not None,
            })
    return intervals, skipped


SHARED_END_TOLERANCE_S = 20.0
SHARED_MAX_SPAN_S = 60.0


def cluster_shared(intervals: list[dict]) -> tuple[list[dict], list[dict]]:
    """Cluster gap records into shared outages vs chronic drops.

    Shared outages are detected by RECONNECT-time proximity: when the
    recorder/machine dies, every stream reconnects within a few
    seconds of each other, while chronic single-stream drops reconnect
    independently (bookTicker drops every ~15-85s, so a loose tolerance
    would chain them into fake clusters — hence the tight 10s window
    and 60s max span). gap_end is accurate even for pre-fix liquidation
    records (only their gap_start is quiet-inflated), so clustering on
    end times is robust. A cluster is 'shared' when its members span
    >=2 distinct streams.

    Returns (shared_events, chronic_records). Chronic contains only
    coverage-usable records (inflated liquidation records are dropped
    from chronic stats but still count toward shared detection).
    """
    by_end = sorted(intervals, key=lambda r: r["end"])
    clusters: list[list[dict]] = []
    cur: list[dict] = []
    cur_first_end = None
    for iv in by_end:
        if (cur and cur_first_end is not None
                and (iv["end"] - cur_first_end).total_seconds()
                <= SHARED_MAX_SPAN_S
                and all((iv["end"] - m["end"]).total_seconds()
                        <= SHARED_END_TOLERANCE_S for m in cur)):
            cur.append(iv)
        else:
            if cur:
                clusters.append(cur)
            cur = [iv]
            cur_first_end = iv["end"]
    if cur:
        clusters.append(cur)

    shared, chronic = [], []
    for cl in clusters:
        streams = {r["stream"] for r in cl}
        # Evidence filter: coincidental end-time proximity between a
        # chronic bookTicker drop and a liquidation record is possible;
        # require either a restart_or_crash member (process restart —
        # always multi-stream) or two members down >300s (real outage,
        # not a 5-20s chronic drop).
        has_restart = any(r["reason"] == "restart_or_crash" for r in cl)
        long_members = sum(1 for r in cl if r["seconds"] > 300)
        if len(streams) >= 2 and (has_restart or long_members >= 2):
            shared.append({
                "start": min(r["start"] for r in cl),
                "end": max(r["end"] for r in cl),
                "reconnect_end": max(r["end"] for r in cl),
                "streams": sorted(streams),
                "members": cl,
            })
        else:
            chronic.extend(r for r in cl if r["usable"])
    return shared, chronic


def coverage_table(intervals: list[dict]) -> dict:
    """Per stream per UTC day: gap seconds and coverage percent.

    Only coverage-usable intervals count (pre-fix liquidation records
    are excluded — their starts are quiet-time inflated).
    """
    table: dict[str, dict[str, dict]] = defaultdict(
        lambda: defaultdict(lambda: {"gap_s": 0.0, "n_gaps": 0}))
    for iv in intervals:
        if not iv["usable"]:
            continue
        # Attribute gap seconds to each UTC day the interval touches.
        cur = iv["start"]
        while cur < iv["end"]:
            day_end_dt = datetime(cur.year, cur.month, cur.day,
                                  tzinfo=timezone.utc)
            nxt = day_end_dt + timedelta(days=1)
            seg_end = min(iv["end"], nxt)
            seg_s = (seg_end - cur).total_seconds()
            day = cur.date().isoformat()
            table[iv["stream"]][day]["gap_s"] += seg_s
            table[iv["stream"]][day]["n_gaps"] += 1
            cur = seg_end
    out = {}
    for stream, days in table.items():
        out[stream] = {}
        for day, v in sorted(days.items()):
            cov = max(0.0, 100.0 * (1.0 - v["gap_s"] / DAY_S))
            out[stream][day] = {
                "gap_s": round(v["gap_s"], 1),
                "n_gaps": v["n_gaps"],
                "coverage_pct": round(cov, 3),
            }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Live data coverage report")
    ap.add_argument("--json", dest="json_out", default=None,
                    help="also write full report to this path")
    args = ap.parse_args()

    if not GAPS_DIR.is_dir():
        raise SystemExit(f"no gap logs at {GAPS_DIR}")

    intervals, skipped = load_gaps()
    shared, chronic = cluster_shared(intervals)
    cov = coverage_table(intervals)

    # (stream, utc-day) pairs touched by a shared outage, for flagging.
    shared_days: set[tuple[str, str]] = set()
    for e in shared:
        cur = e["start"].date()
        end_day = e["end"].date()
        while cur <= end_day:
            for s in e["streams"]:
                shared_days.add((s, cur.isoformat()))
            cur += timedelta(days=1)

    usable_n = sum(1 for i in intervals if i["usable"])
    print(f"gap records total: {len(intervals)}   usable for coverage: "
          f"{usable_n}   skipped (pre-fix quiet-inflated liquidation "
          f"records): {skipped}")
    print()

    print("=== COVERAGE BY STREAM / UTC DAY ===")
    for stream in sorted(cov):
        for day, v in cov[stream].items():
            flag = "  <-- SHARED-OUTAGE-AFFECTED" if (stream, day) in shared_days else ""
            print(f"{stream:22s} {day}  gaps={v['n_gaps']:>5}  "
                  f"gap_s={v['gap_s']:>9.1f}  coverage={v['coverage_pct']:>7.3f}%"
                  f"{flag}")
        print()

    print("=== SHARED OUTAGES (>=2 streams down at once) ===")
    print("(clustered by reconnect-time proximity <=10s, max span 60s;")
    print(" member start times for pre-fix liquidation records are")
    print(" quiet-inflated)")
    for e in sorted(shared, key=lambda x: x["reconnect_end"]):
        reasons = sorted({r["reason"] for r in e["members"]})
        print(f"reconnect ~{_iso(e['reconnect_end'])}  "
              f"earliest_start={_iso(e['start'])}  "
              f"streams={','.join(e['streams'])}  reasons={','.join(reasons)}")
        for r in sorted(e["members"], key=lambda x: x["stream"]):
            infl = "" if r["usable"] else "  [start inflated: pre-fix record]"
            print(f"    {r['stream']:22s} {_iso(r['start'])} -> {_iso(r['end'])}"
                  f"  ({r['seconds']:.0f}s, {r['reason']}){infl}")
    print()

    quiet = sorted(QUIET_STREAMS)
    if not any(q in cov for q in quiet):
        print("NOTE: no coverage-usable records yet for liquidation feeds "
              "(all pre-fix). Their coverage appears once the recorder "
              "writes disconnected_at (post-2026-11-28 fix).\n")

    print("=== CHRONIC DROPS (single-stream) ===")
    by_stream = defaultdict(list)
    for r in chronic:
        by_stream[r["stream"]].append(r["seconds"])
    for stream in sorted(by_stream):
        durs = sorted(by_stream[stream])
        n = len(durs)
        med = durs[n // 2] if n else 0
        p90 = durs[int(0.9 * (n - 1))] if n else 0
        mx = durs[-1] if n else 0
        total = sum(durs)
        print(f"{stream:22s} n={n:>5}  median={med:6.1f}s  p90={p90:7.1f}s  "
              f"max={mx:8.1f}s  total_gap={total/3600:.2f}h")

    if args.json_out:
        report = {
            "generated_utc": _iso(datetime.now(timezone.utc)),
            "usable_gap_records": len(intervals),
            "skipped_pre_fix_liquidation_records": skipped,
            "coverage": cov,
            "shared_outages": [
                {"start": _iso(e["start"]), "end": _iso(e["end"]),
                 "streams": e["streams"],
                 "reasons": sorted({r["reason"] for r in e["members"]})}
                for e in shared],
            "chronic": {s: {"n": len(v), "total_s": round(sum(v), 1)}
                        for s, v in by_stream.items()},
        }
        Path(args.json_out).write_text(json.dumps(report, indent=2),
                                       encoding="utf-8")
        print(f"\nwrote {args.json_out}")


if __name__ == "__main__":
    main()
