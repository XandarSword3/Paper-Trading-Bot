"""Built-in feature catalog for the shared feature store (WP-04).

The initial catalog reuses the deterministic, causal calculations already
verified in ML-1 (``v4_system.ml_engine.features``) and generalizes them
across instruments and timeframes. No indicator is selected for
predictive value; this is an engineering catalog, not a research choice.

Feature identities encode their parameterization (e.g. ``rsi_14``,
``log_return_w24``) so each (feature_id, version) is a stable, immutable
definition. Cross-asset features take an explicit
``reference_instrument_id`` supplied at compute/materialization time —
there is NO hardcoded BTC dependency.
"""
from __future__ import annotations

from typing import Dict

from v4_system.feature_store.models import (
    KIND_CROSS_ASSET, KIND_FUNDING, KIND_OHLCV, FeatureDefinition)

_IMPL = "feature_store.compute.v1"


def _fd(fid, computer, params, outputs, *, kinds=(KIND_OHLCV,),
        lookback=0, timeframe=None, desc="", scope="any") -> FeatureDefinition:
    return FeatureDefinition(
        feature_id=fid, version=1, description=desc or fid,
        computer=computer, params=params, source_kinds=tuple(kinds),
        timeframe=timeframe, output_fields=tuple(outputs),
        lookback_bars=lookback, scope=scope, implementation=_IMPL)


def build_catalog() -> Dict[str, FeatureDefinition]:
    """Return the built-in catalog keyed by ``feature_id@v1``."""
    cat: Dict[str, FeatureDefinition] = {}

    def add(fd: FeatureDefinition):
        cat[fd.key] = fd

    # --- Price/volume (OHLCV) ---
    for w in (1, 4, 24, 72, 168):
        add(_fd(f"log_return_w{w}", "log_return", {"window": w},
                [f"log_return_w{w}"], lookback=w + 1,
                desc=f"Log return over {w} bars"))
    for span in (20, 50, 200):
        add(_fd(f"close_vs_ema{span}", "close_vs_ema", {"span": span},
                [f"close_vs_ema{span}"], lookback=span + 1,
                desc=f"Close / EMA({span}) - 1"))
    add(_fd("ema_spread_20_50", "ema_spread",
            {"span_a": 20, "span_b": 50}, ["ema_spread_20_50"],
            lookback=51, desc="(EMA20-EMA50)/ATR14"))
    add(_fd("ema_spread_50_200", "ema_spread",
            {"span_a": 50, "span_b": 200}, ["ema_spread_50_200"],
            lookback=201, desc="(EMA50-EMA200)/ATR14"))
    add(_fd("rsi_14", "rsi", {"period": 14}, ["rsi_14"], lookback=15,
            desc="Wilder RSI(14)"))
    add(_fd("macd_12_26_9", "macd", {"fast": 12, "slow": 26, "signal": 9},
            ["macd_line", "macd_signal", "macd_hist"], lookback=35,
            desc="MACD(12,26,9)"))
    add(_fd("atr_14", "atr", {"period": 14}, ["atr_14"], lookback=15,
            desc="Wilder ATR(14)"))
    add(_fd("realized_vol_24", "realized_vol", {"window": 24},
            ["realized_vol_24"], lookback=25,
            desc="Std of 1-bar log returns over 24 bars"))
    add(_fd("realized_vol_168", "realized_vol", {"window": 168},
            ["realized_vol_168"], lookback=169,
            desc="Std of 1-bar log returns over 168 bars"))
    add(_fd("donchian_pos_20", "donchian_pos", {"window": 20},
            ["donchian_pos_20"], lookback=20,
            desc="Donchian position over 20 bars"))
    add(_fd("bollinger_pctb_20", "bollinger_pctb",
            {"window": 20, "num_std": 2.0}, ["bollinger_pctb_20"],
            lookback=20, desc="Bollinger %B (20, 2sd)"))
    add(_fd("rel_volume_168", "rel_volume", {"window": 168},
            ["rel_volume_168"], lookback=168,
            desc="Volume / 168-bar mean volume"))

    # --- Funding (settlement series) ---
    fk = (KIND_FUNDING,)
    add(_fd("funding_latest", "funding_latest", {}, ["funding_latest"],
            kinds=fk, lookback=1, desc="Latest funding rate (strict as-of)"))
    for n in (1, 3, 7):
        add(_fd(f"funding_delta_{n}", "funding_delta", {"lag": n},
                [f"funding_delta_{n}"], kinds=fk, lookback=n + 1,
                desc=f"Funding rate minus rate {n} settlements ago"))
    add(_fd("funding_mean_7d", "funding_mean", {"window_days": 7},
            ["funding_mean_7d"], kinds=fk, lookback=1,
            desc="Trailing 7-day mean funding rate"))
    add(_fd("hours_since_funding", "hours_since_funding", {},
            ["hours_since_funding"], kinds=fk, lookback=1,
            desc="Hours since last funding settlement"))

    # --- Cross-asset (explicit reference instrument at compute time) ---
    ck = (KIND_OHLCV, KIND_CROSS_ASSET)
    add(_fd("ref_log_return_24", "ref_log_return", {"window": 24},
            ["ref_log_return_24"], kinds=ck, lookback=25,
            desc="Reference instrument 24-bar log return"))
    add(_fd("log_return_diff_24", "log_return_diff", {"window": 24},
            ["log_return_diff_24"], kinds=ck, lookback=25,
            desc="Target minus reference 24-bar log return"))
    add(_fd("return_corr_72", "return_corr", {"window": 72},
            ["return_corr_72"], kinds=ck, lookback=73,
            desc="72-bar rolling corr of 1-bar returns with reference"))

    return cat


# A ready-made price/volume feature set (1h-oriented but timeframe-agnostic
# definitions; the materialization records the actual timeframe).
def default_price_volume_set() -> "FeatureSet":  # noqa: F821
    from v4_system.feature_store.models import FeatureSet, FeatureSetMember
    ids = [
        "log_return_w1", "log_return_w4", "log_return_w24", "log_return_w72",
        "log_return_w168", "close_vs_ema20", "close_vs_ema50",
        "close_vs_ema200", "ema_spread_20_50", "ema_spread_50_200",
        "rsi_14", "macd_12_26_9", "atr_14", "realized_vol_24",
        "realized_vol_168", "donchian_pos_20", "bollinger_pctb_20",
        "rel_volume_168",
    ]
    members = tuple(FeatureSetMember(feature_id=i, version=1) for i in ids)
    return FeatureSet(set_id="price_volume", version=1, members=members,
                      description="ML-1-equivalent price/volume features")
