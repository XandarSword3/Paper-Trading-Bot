"""Feature computation engine for the shared feature store (WP-04).

A *computer* is a registered function that turns source data into a
DataFrame indexed by ``decision_time`` (UTC) with the definition's
``output_fields`` columns. Computers are deterministic and causal.

Source data is supplied through a ``ComputeContext``:

- ``bars`` — target instrument OHLCV bars indexed by candle OPEN time.
- ``funding`` — target funding settlement series (or None).
- ``panel`` — ``{instrument_id: bars}`` for cross-asset references.
- ``decision_times`` — UTC decision times to produce rows for.
- ``timeframe`` — the observation timeframe (e.g. "1h").
- ``params`` — the feature definition's parameters.

The engine aligns bar-open-time indicator series to decision times by
``decision_time = bar_open + timeframe_delta`` so only fully-closed bars
contribute. Funding uses strict as-of (settlement strictly before the
decision). Cross-asset references use the last closed reference bar.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Optional

import numpy as np
import pandas as pd

from v4_system.data_engine import pit
from v4_system.feature_store import indicators as ind
from v4_system.feature_store.models import (
    ComputationError, KIND_CROSS_ASSET, KIND_FUNDING, KIND_OHLCV)


@dataclass
class ComputeContext:
    bars: pd.DataFrame
    funding: Optional[pd.DataFrame]
    panel: Dict[str, pd.DataFrame]
    decision_times: pd.DatetimeIndex
    timeframe: str
    params: dict = field(default_factory=dict)

    @property
    def delta(self) -> pd.Timedelta:
        return pit.CANDLE_DELTA[self.timeframe]

    @property
    def last_open(self) -> pd.DatetimeIndex:
        """Bar open time of the last bar closed at each decision time."""
        return self.decision_times - self.delta


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _bar_series(ctx: ComputeContext, series: pd.Series) -> pd.Series:
    """Align a bar-open-indexed series to decision_times (positional)."""
    vals = series.reindex(ctx.last_open).to_numpy()
    return pd.Series(vals, index=ctx.decision_times)


def _ohlcv_frame(ctx: ComputeContext) -> pd.DataFrame:
    return ctx.bars


def _require_ohlcv(ctx: ComputeContext) -> None:
    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(ctx.bars.columns)
    if missing:
        raise ComputationError(f"bars missing columns {sorted(missing)}")


def _require_funding(ctx: ComputeContext) -> pd.DataFrame:
    if ctx.funding is None or len(ctx.funding) == 0:
        raise ComputationError("funding source required but not provided")
    if "fundingRate" not in ctx.funding.columns:
        raise ComputationError("funding frame missing 'fundingRate' column")
    return ctx.funding.sort_index()


def _has_funding(ctx: ComputeContext) -> bool:
    """True when a non-empty funding settlement series is available.

    Instruments without funding history (e.g. spot) yield NaN funding
    features — never zero, never a hard failure.
    """
    return ctx.funding is not None and len(ctx.funding) > 0 \
        and "fundingRate" in ctx.funding.columns


def _nan_value(ctx: ComputeContext) -> pd.DataFrame:
    return pd.DataFrame({"value": np.nan}, index=ctx.decision_times)


def _funding_asof(ctx: ComputeContext, value_col: str) -> pd.DataFrame:
    """As-of join of a funding-derived per-settlement frame to decision_times.

    Returns a frame indexed by decision_time with the funding columns,
    using strict backward as-of (settlement strictly before decision).
    """
    f = _require_funding(ctx)
    rate = f["fundingRate"].astype(float)
    fdf = pd.DataFrame({"rate": rate})
    for n in (1, 3, 7):
        fdf[f"rate_lag{n}"] = rate.shift(n)
    fdf["rate_mean_7d"] = rate.rolling("7D", min_periods=1).mean()
    right = fdf.reset_index().rename(columns={fdf.reset_index().columns[0]:
                                               "settle_time"})
    left = pd.DataFrame({"decision_time": ctx.decision_times})
    merged = pd.merge_asof(
        left.sort_values("decision_time"),
        right.sort_values("settle_time"),
        left_on="decision_time", right_on="settle_time",
        direction="backward", allow_exact_matches=False,
    ).sort_values("decision_time")
    merged["hours_since"] = (
        (merged["decision_time"] - merged["settle_time"])
        .dt.total_seconds() / 3600.0)
    return merged.set_index("decision_time").sort_index()


def _ref_bars(ctx: ComputeContext, instrument_id: str) -> pd.DataFrame:
    ref = ctx.panel.get(instrument_id)
    if ref is None:
        raise ComputationError(
            f"cross-asset reference {instrument_id!r} not provided")
    return ref


# ---------------------------------------------------------------------------
# OHLCV computers (bar-open indexed -> decision_time aligned)
# ---------------------------------------------------------------------------

def _c_log_return(ctx):
    _require_ohlcv(ctx)
    w = int(ctx.params.get("window", 1))
    s = ind.window_log_return(ctx.bars["close"].astype(float), w)
    return pd.DataFrame({"value": _bar_series(ctx, s)},
                        index=ctx.decision_times)


def _c_close_vs_ema(ctx):
    _require_ohlcv(ctx)
    span = int(ctx.params.get("span", 20))
    s = ind.close_vs_ema(ctx.bars["close"].astype(float), span)
    return pd.DataFrame({"value": _bar_series(ctx, s)},
                        index=ctx.decision_times)


def _c_ema_spread(ctx):
    _require_ohlcv(ctx)
    a = int(ctx.params.get("span_a", 20))
    b = int(ctx.params.get("span_b", 50))
    close = ctx.bars["close"].astype(float)
    atr14 = ind.atr(ctx.bars, 14)
    s = ind.ema_spread(close, atr14, a, b)
    return pd.DataFrame({"value": _bar_series(ctx, s)},
                        index=ctx.decision_times)


def _c_rsi(ctx):
    _require_ohlcv(ctx)
    period = int(ctx.params.get("period", 14))
    s = ind.rsi(ctx.bars["close"].astype(float), period)
    return pd.DataFrame({"value": _bar_series(ctx, s)},
                        index=ctx.decision_times)


def _c_macd(ctx):
    _require_ohlcv(ctx)
    fast = int(ctx.params.get("fast", 12))
    slow = int(ctx.params.get("slow", 26))
    sig = int(ctx.params.get("signal", 9))
    line, signal, hist = ind.macd(ctx.bars["close"].astype(float),
                                  fast, slow, sig)
    out = pd.DataFrame(index=ctx.decision_times)
    out["macd_line"] = _bar_series(ctx, line)
    out["macd_signal"] = _bar_series(ctx, signal)
    out["macd_hist"] = _bar_series(ctx, hist)
    return out


def _c_atr(ctx):
    _require_ohlcv(ctx)
    period = int(ctx.params.get("period", 14))
    s = ind.atr(ctx.bars, period)
    return pd.DataFrame({"value": _bar_series(ctx, s)},
                        index=ctx.decision_times)


def _c_realized_vol(ctx):
    _require_ohlcv(ctx)
    w = int(ctx.params.get("window", 24))
    ret1 = ind.log_returns(ctx.bars["close"].astype(float))
    s = ind.realized_vol(ret1, w)
    return pd.DataFrame({"value": _bar_series(ctx, s)},
                        index=ctx.decision_times)


def _c_donchian_pos(ctx):
    _require_ohlcv(ctx)
    w = int(ctx.params.get("window", 20))
    s = ind.donchian_pos(ctx.bars, w)
    return pd.DataFrame({"value": _bar_series(ctx, s)},
                        index=ctx.decision_times)


def _c_bollinger_pctb(ctx):
    _require_ohlcv(ctx)
    w = int(ctx.params.get("window", 20))
    ns = float(ctx.params.get("num_std", 2.0))
    s = ind.bollinger_pctb(ctx.bars, w, ns)
    return pd.DataFrame({"value": _bar_series(ctx, s)},
                        index=ctx.decision_times)


def _c_rel_volume(ctx):
    _require_ohlcv(ctx)
    w = int(ctx.params.get("window", 168))
    s = ind.rel_volume(ctx.bars, w)
    return pd.DataFrame({"value": _bar_series(ctx, s)},
                        index=ctx.decision_times)


# ---------------------------------------------------------------------------
# Funding computers
# ---------------------------------------------------------------------------

def _c_funding_latest(ctx):
    if not _has_funding(ctx):
        return _nan_value(ctx)
    m = _funding_asof(ctx, "rate")
    return pd.DataFrame({"value": m["rate"].to_numpy()},
                        index=ctx.decision_times)


def _c_funding_delta(ctx):
    if not _has_funding(ctx):
        return _nan_value(ctx)
    lag = int(ctx.params.get("lag", 1))
    m = _funding_asof(ctx, "rate")
    col = f"rate_lag{lag}"
    if col not in m.columns:
        raise ComputationError(f"funding lag {lag} not supported")
    return pd.DataFrame({"value": (m["rate"] - m[col]).to_numpy()},
                        index=ctx.decision_times)


def _c_funding_mean(ctx):
    if not _has_funding(ctx):
        return _nan_value(ctx)
    days = int(ctx.params.get("window_days", 7))
    f = _require_funding(ctx)
    rate = f["fundingRate"].astype(float)
    fdf = pd.DataFrame({"rate": rate})
    fdf["mean"] = rate.rolling(f"{days}D", min_periods=1).mean()
    right = fdf.reset_index().rename(columns={fdf.reset_index().columns[0]:
                                               "settle_time"})
    left = pd.DataFrame({"decision_time": ctx.decision_times})
    merged = pd.merge_asof(
        left.sort_values("decision_time"),
        right.sort_values("settle_time"),
        left_on="decision_time", right_on="settle_time",
        direction="backward", allow_exact_matches=False,
    ).sort_values("decision_time")
    return pd.DataFrame({"value": merged["mean"].to_numpy()},
                        index=ctx.decision_times)


def _c_hours_since_funding(ctx):
    if not _has_funding(ctx):
        return _nan_value(ctx)
    m = _funding_asof(ctx, "rate")
    return pd.DataFrame({"value": m["hours_since"].to_numpy()},
                        index=ctx.decision_times)


# ---------------------------------------------------------------------------
# Cross-asset computers
# ---------------------------------------------------------------------------

def _c_ref_log_return(ctx):
    _require_ohlcv(ctx)
    ref_id = ctx.params.get("reference_instrument_id")
    if not ref_id:
        raise ComputationError("reference_instrument_id param required")
    w = int(ctx.params.get("window", 24))
    ref = _ref_bars(ctx, ref_id)
    s = ind.window_log_return(ref["close"].astype(float), w)
    return pd.DataFrame({"value": _bar_series(ctx, s)},
                        index=ctx.decision_times)


def _c_log_return_diff(ctx):
    _require_ohlcv(ctx)
    ref_id = ctx.params.get("reference_instrument_id")
    if not ref_id:
        raise ComputationError("reference_instrument_id param required")
    w = int(ctx.params.get("window", 24))
    ref = _ref_bars(ctx, ref_id)
    a_ret = ind.window_log_return(ctx.bars["close"].astype(float), w)
    b_ret = ind.window_log_return(ref["close"].astype(float), w)
    diff = a_ret - b_ret
    return pd.DataFrame({"value": _bar_series(ctx, diff)},
                        index=ctx.decision_times)


def _c_return_corr(ctx):
    _require_ohlcv(ctx)
    ref_id = ctx.params.get("reference_instrument_id")
    if not ref_id:
        raise ComputationError("reference_instrument_id param required")
    w = int(ctx.params.get("window", 72))
    ref = _ref_bars(ctx, ref_id)
    aret = ind.log_returns(ctx.bars["close"].astype(float))
    bret = ind.log_returns(ref["close"].astype(float))
    joined = pd.concat({"a": aret, "b": bret}, axis=1).dropna()
    if len(joined) >= w:
        corr = joined["a"].rolling(w, min_periods=w).corr(joined["b"])
    else:
        corr = pd.Series(np.nan, index=joined.index)
    return pd.DataFrame({"value": _bar_series(ctx, corr)},
                        index=ctx.decision_times)


# ---------------------------------------------------------------------------
# Computer registry
# ---------------------------------------------------------------------------

COMPUTERS: Dict[str, Callable[[ComputeContext], pd.DataFrame]] = {
    "log_return": _c_log_return,
    "close_vs_ema": _c_close_vs_ema,
    "ema_spread": _c_ema_spread,
    "rsi": _c_rsi,
    "macd": _c_macd,
    "atr": _c_atr,
    "realized_vol": _c_realized_vol,
    "donchian_pos": _c_donchian_pos,
    "bollinger_pctb": _c_bollinger_pctb,
    "rel_volume": _c_rel_volume,
    "funding_latest": _c_funding_latest,
    "funding_delta": _c_funding_delta,
    "funding_mean": _c_funding_mean,
    "hours_since_funding": _c_hours_since_funding,
    "ref_log_return": _c_ref_log_return,
    "log_return_diff": _c_log_return_diff,
    "return_corr": _c_return_corr,
}


def get_computer(name: str) -> Callable[[ComputeContext], pd.DataFrame]:
    if name not in COMPUTERS:
        raise ComputationError(f"unknown feature computer {name!r}")
    return COMPUTERS[name]


def validate_params(computer_name: str, params: dict) -> None:
    """Lightweight param validation; computers also validate at runtime."""
    if not isinstance(params, dict):
        raise ComputationError("params must be a dict")
    get_computer(computer_name)  # raises if unknown
