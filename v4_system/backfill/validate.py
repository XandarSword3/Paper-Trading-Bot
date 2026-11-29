"""Kline data validation for WP-06 backfill.

Validates downloaded OHLCV records BEFORE they become committed data:
identity, timestamp integrity, OHLCV integrity, and coverage. Missing
data is reported, never silently filled. Zero-volume bars are NOT
rejected (legitimate on illiquid instruments).
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from v4_system.data_engine import pit
from v4_system.backfill.models import ValidationReport

# Columns expected from klines._parse_klines (after dropping 'ignore').
REQUIRED_COLUMNS = ["open", "high", "low", "close", "volume"]
OPTIONAL_NUMERIC = ["quote_volume", "trades", "taker_buy_base",
                    "taker_buy_quote"]


def _expected_count(start: pd.Timestamp, end: pd.Timestamp,
                    timeframe: str) -> int:
    """Number of candle open-times in [start, end] inclusive."""
    delta = pit.CANDLE_DELTA[timeframe]
    if end < start:
        return 0
    return int((end - start) / delta) + 1


def validate_klines(df: pd.DataFrame, *, timeframe: str,
                    start: Optional[pd.Timestamp] = None,
                    end: Optional[pd.Timestamp] = None,
                    instrument_id: str = "") -> ValidationReport:
    """Validate a fetched Kline DataFrame.

    ``df`` must be indexed by candle OPEN time (UTC), as produced by
    ``klines._parse_klines``. Returns a ValidationReport; ``ok`` is False
    on any hard failure (invalid OHLCV, duplicates that cannot be
    resolved, out-of-order). Missing intervals reduce ``full_coverage``
    but do not by themselves fail validation (partial data is valid).
    """
    rep = ValidationReport(ok=True)
    if df is None or len(df) == 0:
        rep.ok = False
        rep.issues.append("empty dataframe")
        return rep

    rep.rows = int(len(df))

    # --- index / timestamp integrity ---
    if not isinstance(df.index, pd.DatetimeIndex):
        rep.ok = False
        rep.issues.append("index is not a DatetimeIndex")
        return rep
    idx = df.index
    if idx.tz is None:
        rep.ok = False
        rep.issues.append("index is not timezone-aware")
        return rep
    idx_utc = idx.tz_convert("UTC")

    # Duplicates: count before dedupe. Duplicate candle identities are a
    # hard failure (the engine dedupes before this point, so a duplicate
    # here indicates a real integrity problem).
    rep.duplicates = int(idx_utc.duplicated().sum())
    if rep.duplicates:
        rep.ok = False
        rep.issues.append(f"{rep.duplicates} duplicate open_time(s)")

    # Out-of-order: after sorting, count inversions. Chronological ordering
    # is required for candle integrity.
    sorted_idx = idx_utc.sort_values()
    rep.out_of_order = int((idx_utc != sorted_idx).sum())
    if rep.out_of_order:
        rep.ok = False
        rep.issues.append(f"{rep.out_of_order} out-of-order row(s)")

    rep.first_open = idx_utc.min()
    rep.last_open = idx_utc.max()

    # Boundary enforcement.
    if start is not None:
        start = pd.Timestamp(start).tz_convert("UTC")
        before = int((idx_utc < start).sum())
        if before:
            rep.ok = False
            rep.issues.append(f"{before} row(s) before requested start {start}")
    if end is not None:
        end = pd.Timestamp(end).tz_convert("UTC")
        after = int((idx_utc > end).sum())
        if after:
            rep.ok = False
            rep.issues.append(f"{after} row(s) after requested end {end}")

    # close_time consistency: close_time should equal open_time + delta.
    delta = pit.CANDLE_DELTA[timeframe]
    if "close_time" in df.columns:
        ct = pd.to_datetime(df["close_time"], utc=True, errors="coerce")
        expected_close = idx_utc + delta
        # Binance close_time is open_time + delta - 1ms; allow 1ms tolerance.
        mismatch = (ct - expected_close).abs() > pd.Timedelta(milliseconds=2)
        n_mismatch = int(mismatch.sum())
        if n_mismatch:
            rep.issues.append(
                f"{n_mismatch} row(s) with close_time inconsistent with "
                f"timeframe {timeframe}")

    # --- OHLCV integrity ---
    for col in REQUIRED_COLUMNS:
        if col not in df.columns:
            rep.ok = False
            rep.issues.append(f"missing required column {col!r}")
            return rep

    o = pd.to_numeric(df["open"], errors="coerce")
    h = pd.to_numeric(df["high"], errors="coerce")
    l = pd.to_numeric(df["low"], errors="coerce")
    c = pd.to_numeric(df["close"], errors="coerce")
    v = pd.to_numeric(df["volume"], errors="coerce")

    finite = o.notna() & h.notna() & l.notna() & c.notna() & v.notna()
    n_nonfinite = int((~finite).sum())
    if n_nonfinite:
        rep.ok = False
        rep.issues.append(f"{n_nonfinite} row(s) with non-finite OHLCV")

    # high >= low, high >= open/close, low <= open/close (only where finite).
    bad_hl = finite & (h < l)
    bad_ho = finite & ((h < o) | (h < c))
    bad_lo = finite & ((l > o) | (l > c))
    n_invalid = int((bad_hl | bad_ho | bad_lo).sum())
    rep.invalid_ohlcv = n_invalid
    if n_invalid:
        rep.ok = False
        rep.issues.append(f"{n_invalid} row(s) with invalid OHLC relation")

    # volume finite and non-negative (zero-volume bars are allowed).
    neg_vol = finite & (v < 0)
    rep.negative_volume = int(neg_vol.sum())
    if rep.negative_volume:
        rep.ok = False
        rep.issues.append(f"{rep.negative_volume} row(s) with negative volume")

    # Optional numeric columns: validate where present.
    for col in OPTIONAL_NUMERIC:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce")
            n_bad = int((vals.notna() & (vals < 0)).sum())
            if n_bad and col in ("quote_volume", "trades"):
                rep.issues.append(f"{n_bad} negative {col} value(s)")

    # --- coverage ---
    if start is not None and end is not None:
        start = pd.Timestamp(start).tz_convert("UTC")
        end = pd.Timestamp(end).tz_convert("UTC")
        rep.expected_rows = _expected_count(start, end, timeframe)
        # Missing intervals: expected open-times not present.
        expected_idx = pd.date_range(start, end, freq=delta, tz="UTC")
        present = set(idx_utc)
        missing = [t for t in expected_idx if t not in present]
        rep.missing_intervals = len(missing)
        rep.full_coverage = (rep.missing_intervals == 0
                             and rep.duplicates == 0
                             and rep.out_of_order == 0)
        if rep.missing_intervals:
            rep.issues.append(
                f"{rep.missing_intervals} missing interval(s) in requested range")
    else:
        rep.full_coverage = (rep.duplicates == 0 and rep.out_of_order == 0)

    return rep


def dedupe_klines(df: pd.DataFrame) -> pd.DataFrame:
    """Return df with duplicate open_times removed (keep last), sorted."""
    if df is None or len(df) == 0:
        return df
    out = df.copy()
    out = out[~out.index.duplicated(keep="last")]
    out = out.sort_index()
    return out
