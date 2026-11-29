"""Causal indicator primitives for the shared feature store (WP-04).

The core EMA/RSI/ATR/log-return primitives are IMPORTED from the tested
ML-1 implementation (``v4_system.ml_engine.features``) so the shared
store reuses verified causal math instead of duplicating formulas. The
per-feature assembly below matches ML-1 semantics exactly; parity is
enforced by ``tests/test_feature_store.py``.

All functions are causal: they use only trailing windows / past values.
Inputs are bar-indexed (candle OPEN time, UTC) OHLCV frames; outputs are
indexed by the same bar open time. The computation engine aligns bar
open time -> decision time (open + interval) so only closed bars are
visible at a decision.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Reuse the tested causal primitives from ML-1 (private but stable,
# same-project import). These are the exact implementations ML-1 uses.
from v4_system.ml_engine.features import _atr as _ml_atr
from v4_system.ml_engine.features import _ema as _ml_ema
from v4_system.ml_engine.features import _log_returns as _ml_log_returns
from v4_system.ml_engine.features import _rsi as _ml_rsi


def ema(s: pd.Series, span: int) -> pd.Series:
    return _ml_ema(s, span)


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    return _ml_rsi(close, period)


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    return _ml_atr(df, period)


def log_returns(close: pd.Series) -> pd.Series:
    return _ml_log_returns(close)


def window_log_return(close: pd.Series, w: int) -> pd.Series:
    """Log return over ``w`` bars ending at each bar (close/close.shift(w))."""
    return np.log(close.astype(float) / close.astype(float).shift(w))


def realized_vol(ret1: pd.Series, window: int) -> pd.Series:
    """Rolling std (ddof=0) of 1-bar log returns over ``window`` bars."""
    return ret1.rolling(window, min_periods=window).std(ddof=0)


def donchian_pos(df: pd.DataFrame, window: int) -> pd.Series:
    """(close - low_N) / (high_N - low_N) over ``window`` bars."""
    close = df["close"].astype(float)
    low_n = df["low"].rolling(window, min_periods=window).min()
    high_n = df["high"].rolling(window, min_periods=window).max()
    return (close - low_n) / (high_n - low_n).replace(0.0, np.nan)


def bollinger_pctb(df: pd.DataFrame, window: int, num_std: float = 2.0
                   ) -> pd.Series:
    """Bollinger %B: (close - lower) / (upper - lower), SMA +/- num_std*sd."""
    close = df["close"].astype(float)
    sma = close.rolling(window, min_periods=window).mean()
    sd = close.rolling(window, min_periods=window).std(ddof=0)
    upper = sma + num_std * sd
    lower = sma - num_std * sd
    return (close - lower) / (upper - lower).replace(0.0, np.nan)


def rel_volume(df: pd.DataFrame, window: int) -> pd.Series:
    """volume / rolling-mean(volume, window)."""
    volume = df["volume"].astype(float)
    vol_sma = volume.rolling(window, min_periods=window).mean()
    return volume / vol_sma


def macd(close: pd.Series, fast: int = 12, slow: int = 26,
         signal: int = 9):
    """Return (macd_line, macd_signal, macd_hist) series."""
    macd_line = ema(close, fast) - ema(close, slow)
    macd_signal = ema(macd_line, signal)
    return macd_line, macd_signal, macd_line - macd_signal


def ema_spread(close: pd.Series, atr14: pd.Series, span_a: int,
               span_b: int) -> pd.Series:
    """(EMA(span_a) - EMA(span_b)) / ATR(14) — matches ML-1 ema_spread."""
    return (ema(close, span_a) - ema(close, span_b)) / atr14


def close_vs_ema(close: pd.Series, span: int) -> pd.Series:
    return close.astype(float) / ema(close, span) - 1.0
