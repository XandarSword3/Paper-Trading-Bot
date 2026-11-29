"""Dataset assembly and validation for ML-1 (Milestone A).

Joins features and labels on ``decision_time``, enforces sample
eligibility (no NaN features/labels, mature labels only where required),
and attaches the reproducibility metadata required by the task spec.

Data mode
---------
Historical bulk klines/funding have **unknown** ``available_at`` — the
store records none. This pipeline therefore operates in
``event_time_only`` mode: event-time causality is enforced, but NO
strict-PIT availability claim is made. The label
``PIT_LABEL`` is attached to every emitted dataset so reports cannot
silently claim strict point-in-time validity.

This module does NOT modify ``provenance.py``, ``pit.py``, or any
WP-A/WP-E canonical availability semantics. It uses
``store.load(name)`` without ``as_of`` (full history, event-time only).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Optional

import numpy as np
import pandas as pd

from v4_system.data_engine import store

from .features import (ASSETS, BENCH, DATA_MODE, FEATURE_VERSION,
                       PIT_LABEL, build_features, feature_columns)
from .labels import LABEL_VERSION, build_labels

FORBIDDEN_FEATURE_COLUMNS = frozenset({
    "y", "entry_time", "exit_time", "label_maturity",
    "entry_open", "exit_close",
    "open", "high", "low", "close", "volume",
})


@dataclass
class MLDataset:
    """One asset's assembled ML-1 sample frame."""
    asset: str
    features: pd.DataFrame          # indexed by decision_time
    labels: pd.DataFrame            # indexed by decision_time (aligned)
    meta: Dict = field(default_factory=dict)

    @property
    def decision_times(self) -> pd.DatetimeIndex:
        return self.features.index


def load_market_data(asset: str,
                     store_load: Callable = store.load
                     ) -> tuple:
    """Load perp 1h bars and funding for ``asset`` via the data engine.

    Returns ``(bars, funding)``. Uses ``store.load(name)`` with no
    ``as_of`` — full history, event-time only. The store's own PIT
    machinery is untouched.
    """
    bars = store_load(f"{asset}_perp_1h")
    funding = store_load(f"{asset}_funding")
    return bars, funding


def load_panel(store_load: Callable = store.load
               ) -> Dict[str, pd.DataFrame]:
    """Load perp 1h bars for all panel assets (BTC/ETH/SOL)."""
    return {a: store_load(f"{a}_perp_1h") for a in ASSETS}


def assemble_dataset(asset: str,
                     bars: Optional[pd.DataFrame] = None,
                     funding: Optional[pd.DataFrame] = None,
                     panel_bars: Optional[Dict[str, pd.DataFrame]] = None,
                     store_load: Callable = store.load,
                     require_mature_labels: bool = False,
                     maturity_cutoff: Optional[pd.Timestamp] = None
                     ) -> MLDataset:
    """Build features + labels for ``asset`` and join on decision_time.

    Parameters
    ----------
    bars, funding, panel_bars : pre-loaded frames (tests); if ``None``,
        loaded via ``store_load``.
    require_mature_labels : if True, drop samples whose
        ``label_maturity`` is after ``maturity_cutoff`` (or NaT).
        Used by split construction to guarantee no immature label enters
        a training set.
    maturity_cutoff : timestamp; required when
        ``require_mature_labels`` is True.

    Returns
    -------
    MLDataset with aligned feature/label frames and metadata.
    """
    if bars is None or funding is None:
        b, f = load_market_data(asset, store_load)
        bars = bars if bars is not None else b
        funding = funding if funding is not None else f
    if panel_bars is None:
        panel_bars = load_panel(store_load)
    if asset not in panel_bars:
        panel_bars = dict(panel_bars)
        panel_bars[asset] = bars

    feats = build_features(asset, bars, funding, panel_bars)
    labs = build_labels(bars)

    # Align on decision_time (inner join — both indexed identically)
    common = feats.index.intersection(labs.index)
    feats = feats.reindex(common)
    labs = labs.reindex(common)

    # Eligibility: no NaN features, no NaN label
    feat_cols = feature_columns(asset)
    valid = feats[feat_cols].notna().all(axis=1) & labs["y"].notna()
    if require_mature_labels:
        if maturity_cutoff is None:
            raise ValueError("maturity_cutoff required when "
                             "require_mature_labels=True")
        mature = labs["label_maturity"].notna() & (
            labs["label_maturity"] <= maturity_cutoff)
        valid &= mature

    feats = feats.loc[valid]
    labs = labs.loc[valid]

    _validate_dataset(asset, feats, labs, feat_cols)

    meta = {
        "asset": asset,
        "market": "perp",
        "timeframe": "1h",
        "feature_version": FEATURE_VERSION,
        "label_version": LABEL_VERSION,
        "data_mode": DATA_MODE,
        "pit_label": PIT_LABEL,
        "n_samples": int(len(feats)),
        "feature_columns": feat_cols,
        "input_range": [str(feats.index.min()), str(feats.index.max())]
        if len(feats) else None,
        "require_mature_labels": require_mature_labels,
        "maturity_cutoff": str(maturity_cutoff)
        if maturity_cutoff is not None else None,
    }
    return MLDataset(asset=asset, features=feats, labels=labs, meta=meta)


def _validate_dataset(asset: str, feats: pd.DataFrame,
                      labs: pd.DataFrame, feat_cols: list) -> None:
    """Contract checks on the assembled frame."""
    if not feats.index.equals(labs.index):
        raise ValueError(f"{asset}: feature/label index mismatch")
    if list(feats.columns) != feat_cols:
        raise ValueError(f"{asset}: feature columns not in canonical order")
    # No target/future columns may appear in features
    bad = [c for c in feats.columns if c in FORBIDDEN_FEATURE_COLUMNS]
    if bad:
        raise ValueError(f"{asset}: forbidden columns in features: {bad}")
    if feats.index.has_duplicates:
        raise ValueError(f"{asset}: duplicate decision times")
    if feats.index.tz is None:
        raise ValueError(f"{asset}: decision index not UTC")
    # Non-null labels must be finite
    y = labs["y"].dropna()
    if len(y) and not np.isfinite(y.to_numpy(dtype=float)).all():
        raise ValueError(f"{asset}: non-finite label values")
