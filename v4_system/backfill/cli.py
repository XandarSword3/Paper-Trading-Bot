"""CLI for WP-06 historical Kline backfill.

Examples::

    # Single instrument, single timeframe, explicit range
    python -m v4_system.backfill.cli \
        --instrument binance:usdm_perp:BTCUSDT --timeframe 1h \
        --start 2023-01-01T00:00:00Z --end 2024-01-01T00:00:00Z

    # Multiple instruments x timeframes (explicit cross-product)
    python -m v4_system.backfill.cli \
        --instrument binance:usdm_perp:BTCUSDT \
        --instrument binance:spot:ETHUSDT \
        --timeframe 1h --timeframe 4h \
        --start 2023-01-01 --end 2024-01-01

    # From a JSON manifest
    python -m v4_system.backfill.cli --manifest backfill_selection.json

    # Dry run (no fetch, no persist)
    python -m v4_system.backfill.cli --instrument ... --timeframe 1h \
        --start ... --end ... --dry-run
"""
from __future__ import annotations

import argparse
import json
import sys

from v4_system.backfill.engine import backfill_requests
from v4_system.backfill.selection import expand_requests, load_manifest


def _parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="WP-06 historical Kline backfill (explicit selection only)")
    ap.add_argument("--instrument", action="append", default=[],
                    help="canonical instrument id (repeatable), e.g. "
                         "binance:usdm_perp:BTCUSDT")
    ap.add_argument("--timeframe", action="append", default=[],
                    help="timeframe (repeatable): 1m/5m/15m/1h/4h/1d")
    ap.add_argument("--start", help="start timestamp (UTC, tz-aware)")
    ap.add_argument("--end", help="end timestamp (UTC, tz-aware, inclusive)")
    ap.add_argument("--manifest", help="JSON selection manifest path")
    ap.add_argument("--dry-run", action="store_true",
                    help="report what would be downloaded; no fetch/persist")
    ap.add_argument("--chunk-bars", type=int, default=50000,
                    help="bars per resumable chunk (default 50000)")
    ap.add_argument("--registry", action="store_true",
                    help="explicitly resolve against the canonical WP-02 "
                         "universe registry (default behavior)")
    ap.add_argument("--registry-root", default=None,
                    help="explicit WP-02 registry path override "
                         "(default: config.UNIVERSE_REGISTRY_DIR)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)

    # Registry resolution is MANDATORY. --registry-root is an explicit
    # path override; --registry explicitly selects the canonical registry.
    # Neither bypasses validation — both are resolved the same way.
    registry_root = args.registry_root
    if args.registry and registry_root is None:
        from v4_system.config import UNIVERSE_REGISTRY_DIR
        registry_root = UNIVERSE_REGISTRY_DIR

    if args.manifest:
        requests = load_manifest(args.manifest, registry_root=registry_root)
        # Apply global dry-run override if set.
        if args.dry_run:
            from dataclasses import replace
            requests = [replace(r, dry_run=True) for r in requests]
    else:
        if not args.instrument:
            print("error: at least one --instrument is required "
                  "(or use --manifest)", file=sys.stderr)
            return 2
        if not args.timeframe:
            print("error: at least one --timeframe is required", file=sys.stderr)
            return 2
        if not args.start:
            print("error: --start is required", file=sys.stderr)
            return 2
        requests = expand_requests(
            args.instrument, args.timeframe, args.start, args.end,
            dry_run=args.dry_run, chunk_bars=args.chunk_bars,
            registry_root=registry_root)

    results = backfill_requests(requests, registry_root=registry_root)

    # Print a concise report.
    n_ok = sum(1 for r in results if r.ok)
    n_fail = sum(1 for r in results if not r.ok)
    for r in results:
        cov = r.coverage
        cov_str = ""
        if cov is not None:
            cov_str = (f" rows={cov.rows} expected={cov.expected_rows} "
                       f"missing={cov.missing_intervals} "
                       f"full={cov.full_coverage}")
        print(f"[{r.status:9s}] {r.request.dataset_name} "
              f"{r.request.instrument.instrument_id}{cov_str}"
              + (f" ERROR: {r.error}" if r.error else ""))
    print(f"\n{n_ok} ok, {n_fail} failed, {len(results)} total")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
