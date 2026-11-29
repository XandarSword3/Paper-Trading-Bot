"""Holdout / protected-window guard for WP-06 backfill.

Mirrors PREREG IV.2: the 2026-11-01 → 2026-11-28 UTC window is
EXPOSED/CONTAMINATED and must not be used for new selection. WP-06 is
data infrastructure, not selection, but the prompt explicitly forbids
retrieving the restricted data. This guard splits or rejects any
requested range that overlaps a protected window.

The protected windows are configuration (not hardcoded into PREREG,
which is not modified). They are documented here and in BACKFILL.md.
The future-only holdout (PREREG IV.3) is NOT yet defined (no freeze
timestamp), so there is no additional protected window beyond the
contaminated November 2026 window.
"""
from __future__ import annotations

from typing import List, Tuple

import pandas as pd

from v4_system.backfill.models import HoldoutError

# Protected windows as (start_inclusive, end_exclusive) UTC.
# 2026-11-01 00:00:00 UTC -> 2026-11-28 00:00:00 UTC (contaminated holdout,
# PREREG IV.2). The window end is the start of 2026-11-28; data on/after
# 2026-11-28 is post-window. We treat the protected interval as
# [2026-11-01, 2026-11-28) so a request ending exactly at 2026-11-28 is
# allowed, and a request starting at 2026-11-28 is allowed.
PROTECTED_WINDOWS: List[Tuple[pd.Timestamp, pd.Timestamp]] = [
    (pd.Timestamp("2026-11-01T00:00:00Z"),
     pd.Timestamp("2026-11-28T00:00:00Z")),
]


def _norm(ts) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    return t.tz_convert("UTC")


def subtract_protected(start: pd.Timestamp, end: pd.Timestamp
                       ) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    """Return the sub-ranges of [start, end) not covered by protected windows.

    ``end`` is treated as EXCLUSIVE for guard purposes (a candle opening
    exactly at ``end`` is outside the requested range). Returns an empty
    list if the entire range is protected.
    """
    start = _norm(start)
    end = _norm(end)
    if end <= start:
        return []
    # Collect cut points.
    cuts = {start, end}
    for ps, pe in PROTECTED_WINDOWS:
        ps, pe = _norm(ps), _norm(pe)
        if pe <= start or ps >= end:
            continue
        cuts.add(max(ps, start))
        cuts.add(min(pe, end))
    points = sorted(cuts)
    allowed = []
    for a, b in zip(points, points[1:]):
        if b <= a:
            continue
        # Check if [a, b) overlaps any protected window.
        protected = any(not (b <= ps or a >= pe)
                        for ps, pe in PROTECTED_WINDOWS)
        if not protected:
            allowed.append((a, b))
    return allowed


def guard_range(start: pd.Timestamp, end: pd.Timestamp,
                instrument_id: str = "") -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    """Validate a requested range against protected windows.

    Returns the allowed sub-ranges. Raises HoldoutError if the ENTIRE
    range is protected. Partial overlaps are split (the protected portion
    is excluded and reported by the caller via the returned sub-ranges).
    """
    allowed = subtract_protected(start, end)
    if not allowed:
        raise HoldoutError(
            f"requested range [{start}, {end}) for {instrument_id!r} lies "
            f"entirely within a protected/holdout window; refusing to "
            f"retrieve restricted data")
    return allowed


def excluded_windows(start: pd.Timestamp, end: pd.Timestamp
                     ) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    """Return the protected sub-ranges within [start, end) for reporting."""
    start = _norm(start)
    end = _norm(end)
    excluded = []
    for ps, pe in PROTECTED_WINDOWS:
        ps, pe = _norm(ps), _norm(pe)
        lo, hi = max(ps, start), min(pe, end)
        if hi > lo:
            excluded.append((lo, hi))
    return excluded
