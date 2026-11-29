"""Causal feature construction for ML-1 (No-OI variant).

Implements the feature definitions of ``v4_system/ML_RESEARCH_SPEC_DRAFT.md``
§3.1 (price/volume), §3.2 (funding) and §3.3 (cross-asset panel).
Section §3.4 (open interest) is intentionally NOT implemented — the
No-OI variant excludes it pending the WP-03 archive decision.

Timestamp conventions
---------------------
* Candle frames are indexed by candle **open** time (UTC), matching the
  V4 store convention (``store.load`` output).
* A **decision time** ``D`` is the close of the bar that opened at
  ``D - 1h``. Only bars with ``open_time < D`` (i.e. fully closed by ``D``)
  may contribute to features at ``D``.
* All outputs are indexed by ``decision_time`` (UTC).

Causality
---------
Indicators (EMA/RSI/ATR/rolling statistics) are computed on the bar series
with pandas trailing windows — causal by construction. The feature frame
is then aligned so that row ``D`` only sees bars closed at or before ``D``.
A synthetic future-mutation test (``tests/test_ml_engine.py``) verifies
that changing any observation after ``D`` cannot alter the feature row at
``D``.

Missing data policy
-------------------
Features that require more history than is available produce ``NaN``.
Sample assembly (``dataset.py``) rejects rows with any ``NaN`` feature or
label — nothing is fabricated or forward-filled.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

FEATURE_VERSION = "ml1-features-v1"
DATA_MODE = "event_time_only"  # historical bulk data: available_at unknown
PIT_LABEL = "EVENT-TIME PIT — HISTORICAL AVAILABILITY UNKNOWN"

ASSETS = ("BTCUSDT", "ETHUSDT", "SOLUSDT")
BENCH = "BTCUSDT"
BAR = pd.Timedelta(hours=1)

# --------------------------------------------------------------------------- #
# Indicator primitives (all causal: trailing windows only)
# --------------------------------------------------------------------------- #

def _ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False, min_periods=span).mean()


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder RSI."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False,
                        min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False,
                        min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - 100.0 / (1.0 + rs)


def _atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Wilder ATR on OHLC bars."""
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False,
                  min_periods=period).mean()


def _log_returns(close: pd.Series) -> pd.Series:
    return np.log(close / close.shift(1))


# --------------------------------------------------------------------------- #
# Per-asset price/volume features (§3.1)
# --------------------------------------------------------------------------- #

def _price_volume_features(bars: pd.DataFrame) -> pd.DataFrame:
    """Compute §3.1 features on a bar-indexed (open_time) OHLCV frame.

    Returns a frame indexed by bar **open** time; the caller aligns it to
    decision times (open_time + 1h) so only closed bars are visible.
    """
    close = bars["close"].astype(float)
    volume = bars["volume"].astype(float)
    ret1 = _log_returns(close)

    ema20 = _ema(close, 20)
    ema50 = _ema(close, 50)
    ema200 = _ema(close, 200)
    atr14 = _atr(bars, 14)

    # MACD(12,26,9)
    macd_line = _ema(close, 12) - _ema(close, 26)
    macd_signal = _ema(macd_line, 9)
    macd_hist = macd_line - macd_signal

    # Donchian position over 20 bars
    low20 = bars["low"].rolling(20, min_periods=20).min()
    high20 = bars["high"].rolling(20, min_periods=20).max()
    donchian = (close - low20) / (high20 - low20).replace(0.0, np.nan)

    # Bollinger %B (20, 2σ)
    sma20 = close.rolling(20, min_periods=20).mean()
    sd20 = close.rolling(20, min_periods=20).std(ddof=0)
    upper = sma20 + 2.0 * sd20
    lower = sma20 - 2.0 * sd20
    bollinger = (close - lower) / (upper - lower).replace(0.0, np.nan)

    vol_sma168 = volume.rolling(168, min_periods=168).mean()

    out = pd.DataFrame(index=bars.index)
    for w, name in ((1, "ret_1h"), (4, "ret_4h"), (24, "ret_24h"),
                    (72, "ret_72h"), (168, "ret_168h")):
        # log return over w bars ending at this bar's close
        out[name] = np.log(close / close.shift(w))
    out["ret_1h_bar"] = ret1  # 1h bar-to-bar return (for correlations)

    out["close_vs_ema20"] = close / ema20 - 1.0
    out["close_vs_ema50"] = close / ema50 - 1.0
    out["close_vs_ema200"] = close / ema200 - 1.0
    out["ema_spread_20_50"] = (ema20 - ema50) / atr14
    out["ema_spread_50_200"] = (ema50 - ema200) / atr14
    out["rsi_14"] = _rsi(close, 14)
    out["macd_line"] = macd_line
    out["macd_signal"] = macd_signal
    out["macd_hist"] = macd_hist
    out["atr_14"] = atr14
    out["rv_24h"] = ret1.rolling(24, min_periods=24).std(ddof=0)
    out["rv_168h"] = ret1.rolling(168, min_periods=168).std(ddof=0)
    out["donchian_pos_20"] = donchian
    out["bollinger_pctb_20"] = bollinger
    out["rel_volume_168"] = volume / vol_sma168
    return out


# --------------------------------------------------------------------------- #
# Funding features (§3.2)
# --------------------------------------------------------------------------- #

def _funding_features(funding: pd.DataFrame,
                      decision_times: pd.DatetimeIndex) -> pd.DataFrame:
    """Funding features at each decision time.

    ``funding`` is indexed by settlement time (UTC) with column
    ``fundingRate``. A settlement is usable for decision ``D`` only if its
    timestamp is **strictly before** ``D`` (spec §3.2/§6: "last settlement
    strictly before decision time"). ``merge_asof`` with
    ``allow_exact_matches=False`` enforces this.

    Missing funding history yields ``NaN`` — never zero.
    """
    f = funding.sort_index()
    rate = f["fundingRate"].astype(float)

    # Per-settlement lagged rates for delta features
    fdf = pd.DataFrame({"rate": rate})
    for n in (1, 3, 7):
        fdf[f"rate_lag{n}"] = rate.shift(n)
    # Trailing 7-day mean (time-based window handles 4h/8h cadence)
    fdf["rate_mean_7d"] = rate.rolling("7D", min_periods=1).mean()
    right = fdf.reset_index()
    right = right.rename(columns={right.columns[0]: "settle_time"})

    left = pd.DataFrame({"decision_time": decision_times})
    merged = pd.merge_asof(
        left.sort_values("decision_time"),
        right.sort_values("settle_time"),
        left_on="decision_time", right_on="settle_time",
        direction="backward", allow_exact_matches=False,
    ).sort_values("decision_time")
    merged["hours_since"] = (
        (merged["decision_time"] - merged["settle_time"])
        .dt.total_seconds() / 3600.0
    )
    merged = merged.set_index("decision_time").sort_index()

    out = pd.DataFrame(index=decision_times)
    out["funding_latest"] = merged["rate"]
    for n in (1, 3, 7):
        out[f"funding_delta_{n}"] = merged["rate"] - merged[f"rate_lag{n}"]
    out["funding_mean_7d"] = merged["rate_mean_7d"]
    out["hours_since_funding"] = merged["hours_since"]
    return out


# --------------------------------------------------------------------------- #
# Cross-asset features (§3.3)
# --------------------------------------------------------------------------- #

def _asset_returns(bars: pd.DataFrame) -> pd.Series:
    """Bar-indexed (open_time) log return of close vs w-bars-ago close."""
    close = bars["close"].astype(float)
    return np.log(close / close.shift(1))


def _window_return(close: pd.Series, w: int) -> pd.Series:
    return np.log(close / close.shift(w))


def _cross_asset_features(asset: str,
                          decision_times: pd.DatetimeIndex,
                          panel_bars: Dict[str, pd.DataFrame]
                          ) -> pd.DataFrame:
    """§3.3 cross-asset panel features at each decision time.

    For ETH/SOL: returns vs BTC (difference), BTC 24h/72h returns,
    72h rolling correlation of 1h returns with BTC, relative strength
    (asset return minus BTC return — identical to the return difference;
    implemented once, see module docstring).

    For BTC: spec §3.3 permits ETH/SOL returns as risk-sentiment features
    ("BTC model may use ETH/SOL returns"). Implemented as the other two
    assets' 24h/72h returns.

    Alignment: all series are on the same UTC hourly grid; values are
    taken at the last bar closed by each decision time. Missing panel
    assets or missing bars yield ``NaN`` (sample rejected downstream).
    """
    out = pd.DataFrame(index=decision_times)
    others = [a for a in ASSETS if a != asset]

    # Map decision time -> last closed bar open time (= D - 1h)
    last_open = decision_times - BAR

    def _at(series: pd.Series, opens: pd.DatetimeIndex) -> pd.Series:
        """Value of bar-indexed ``series`` at each decision time.

        ``opens`` = decision_times - 1h (last closed bar's open time).
        The result MUST be indexed by ``decision_times`` — returning a
        bar-open-indexed series would make pandas align it to the wrong
        rows (a one-bar look-ahead). Values are taken positionally.
        """
        vals = series.reindex(opens).to_numpy()
        return pd.Series(vals, index=decision_times)

    if asset == BENCH:
        # BTC: ETH/SOL sentiment returns
        for other in others:
            obars = panel_bars.get(other)
            if obars is None:
                continue
            oclose = obars["close"].astype(float)
            for w in (24, 72):
                s = _window_return(oclose, w)
                out[f"{other.split('USDT')[0].lower()}_ret_{w}h"] = _at(
                    s, last_open)
        # BTC has no "vs BTC" block; correlation with itself is undefined.
        return out

    # ETH/SOL: vs-BTC block
    bbars = panel_bars.get(BENCH)
    if bbars is None:
        return out
    abars = panel_bars[asset]
    aclose = abars["close"].astype(float)
    bclose = bbars["close"].astype(float)

    for w in (4, 24, 72):
        a_ret = _window_return(aclose, w)
        b_ret = _window_return(bclose, w)
        # difference of log returns = log relative performance
        diff = (a_ret - b_ret)
        out[f"ret_diff_{w}h"] = _at(diff, last_open)

    # BTC absolute returns as features
    for w in (24, 72):
        out[f"btc_ret_{w}h"] = _at(_window_return(bclose, w), last_open)

    # 72h rolling correlation of 1h returns with BTC
    aret = _asset_returns(abars)
    bret = _asset_returns(bbars)
    joined = pd.concat({"a": aret, "b": bret}, axis=1).dropna()
    if len(joined) >= 72:
        corr = joined["a"].rolling(72, min_periods=72).corr(joined["b"])
        out["corr_72h"] = _at(corr, last_open)
    else:
        out["corr_72h"] = np.nan

    return out


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def feature_columns(asset: str) -> list:
    """Deterministic feature column order for an asset."""
    cols = [
        "ret_1h", "ret_4h", "ret_24h", "ret_72h", "ret_168h",
        "close_vs_ema20", "close_vs_ema50", "close_vs_ema200",
        "ema_spread_20_50", "ema_spread_50_200",
        "rsi_14", "macd_line", "macd_signal", "macd_hist",
        "atr_14", "rv_24h", "rv_168h",
        "donchian_pos_20", "bollinger_pctb_20", "rel_volume_168",
        "funding_latest", "funding_delta_1", "funding_delta_3",
        "funding_delta_7", "funding_mean_7d", "hours_since_funding",
    ]
    if asset == BENCH:
        cols += ["eth_ret_24h", "eth_ret_72h", "sol_ret_24h", "sol_ret_72h"]
    else:
        cols += ["ret_diff_4h", "ret_diff_24h", "ret_diff_72h",
                 "btc_ret_24h", "btc_ret_72h", "corr_72h"]
    return cols


def build_features(asset: str,
                   bars: pd.DataFrame,
                   funding: pd.DataFrame,
                   panel_bars: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build the ML-1 feature frame for one asset.

    Parameters
    ----------
    bars : DataFrame indexed by candle **open** time (UTC) with columns
        ``open, high, low, close, volume`` (V4 store convention).
    funding : DataFrame indexed by settlement time (UTC), column
        ``fundingRate``.
    panel_bars : ``{asset: bars}`` for all panel assets (must include
        ``asset`` itself and ``BTCUSDT`` for non-BTC assets).

    Returns
    -------
    DataFrame indexed by ``decision_time`` (UTC) with columns from
    :func:`feature_columns`. Row ``D`` uses only information available at
    ``D`` (bars closed at ``D``, settlements strictly before ``D``).
    """
    _validate_bars(bars, asset)
    if asset not in panel_bars:
        raise ValueError(f"panel_bars missing {asset}")

    pv = _price_volume_features(bars)
    # Align bar-open-time features to decision times: the bar closing at D
    # opened at D - 1h, so feature row for decision D = pv row at open D-1h.
    pv.index = bars.index + BAR
    pv = pv.sort_index()
    decision_times = bars.index + BAR

    fund = _funding_features(funding, decision_times)
    cross = _cross_asset_features(asset, decision_times, panel_bars)

    out = pd.concat([pv, fund, cross], axis=1)
    out = out.reindex(columns=feature_columns(asset))
    out.index.name = "decision_time"
    if not out.index.is_unique:
        raise ValueError(f"{asset}: duplicate decision times after alignment")
    if str(out.index.tz) not in ("UTC", "datetime.timezone.utc"):
        raise ValueError(f"{asset}: decision index not UTC")
    return out


def _validate_bars(bars: pd.DataFrame, asset: str) -> None:
    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(bars.columns)
    if missing:
        raise ValueError(f"{asset}: bars missing columns {sorted(missing)}")
    idx = bars.index
    if not isinstance(idx, pd.DatetimeIndex):
        raise ValueError(f"{asset}: bars index is not a DatetimeIndex")
    if idx.tz is None:
        raise ValueError(f"{asset}: bars index is timezone-naive; "
                         "UTC required")
    if idx.has_duplicates:
        raise ValueError(f"{asset}: bars index has duplicate timestamps")
    if not idx.is_monotonic_increasing:
        raise ValueError(f"{asset}: bars index not sorted")
