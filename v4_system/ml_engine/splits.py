"""Chronological walk-forward folds with purge and embargo (spec §7).

Fold structure (spec §7.1, boundaries "to be finalized at freeze"):

    | Fold | Train (decision_time <= train_end)      | Validation          |
    |------|----------------------------------------|---------------------|
    | F1   | earliest -> 2023-12-31                 | 2024-01-01 -> 2024-06-30 |
    | F2   | earliest -> 2024-06-30                 | 2024-07-01 -> 2024-12-31 |
    | F3   | earliest -> 2024-12-31                 | 2025-01-01 -> 2025-06-30 |
    | F4   | earliest -> 2025-06-30                 | 2025-07-01 -> 2025-12-31 |
    | F5   | earliest -> 2025-12-31                 | 2026-01-01 -> 2026-10-31 |

Purge (spec §7.2): a training sample is dropped if its label interval
``[entry_time, label_maturity]`` overlaps the validation interval.
For expanding-window folds (train_end < val_start) this reduces to
``label_maturity > val_start``.

Embargo (spec §7.2): an additional ``EMBARGO = 4h`` gap — training
samples whose label matures within ``(val_start - 4h, val_start]`` are
dropped even though purge did not flag them. This guarantees no training
label window touches the validation period or its 4h embargo buffer.

No random shuffling; fold membership is a pure function of timestamps.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd

EMBARGO = pd.Timedelta(hours=4)  # spec §7.2: one full horizon

# Spec §7.1 fold table (decision_time boundaries, UTC).
DEFAULT_FOLDS: List[Dict[str, str]] = [
    {"name": "F1", "train_end": "2023-12-31",
     "val_start": "2024-01-01", "val_end": "2024-06-30"},
    {"name": "F2", "train_end": "2024-06-30",
     "val_start": "2024-07-01", "val_end": "2024-12-31"},
    {"name": "F3", "train_end": "2024-12-31",
     "val_start": "2025-01-01", "val_end": "2025-06-30"},
    {"name": "F4", "train_end": "2025-06-30",
     "val_start": "2025-07-01", "val_end": "2025-12-31"},
    {"name": "F5", "train_end": "2025-12-31",
     "val_start": "2026-01-01", "val_end": "2026-10-31"},
]


@dataclass
class FoldResult:
    name: str
    train_mask: pd.Series
    val_mask: pd.Series
    n_train: int
    n_val: int
    n_purged: int
    n_embargoed: int
    train_start: Optional[pd.Timestamp]
    train_end: Optional[pd.Timestamp]
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    earliest_maturity: Optional[pd.Timestamp]
    latest_maturity: Optional[pd.Timestamp]


def _ts(s: str) -> pd.Timestamp:
    t = pd.Timestamp(s)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    return t


def _is_date_only(s: str) -> bool:
    return len(s.strip()) == 10  # "YYYY-MM-DD" -> whole-day bound


def _end_bound(s: str) -> pd.Timestamp:
    """Exclusive upper bound: a date-only spec means end-of-that-day."""
    t = _ts(s)
    return t + pd.Timedelta(days=1) if _is_date_only(s) else t


def make_folds(df: pd.DataFrame,
               folds: Optional[List[Dict[str, str]]] = None
               ) -> List[FoldResult]:
    """Split a decision-time-indexed frame into purged/embargoed folds.

    Parameters
    ----------
    df : DataFrame indexed by ``decision_time`` (UTC) containing at least
        ``entry_time`` and ``label_maturity`` columns (from
        ``labels.build_labels``). Rows with ``NaN`` labels should already
        be excluded by the caller.
    folds : fold spec list; defaults to ``DEFAULT_FOLDS`` (spec §7.1).

    Returns
    -------
    List of :class:`FoldResult` with boolean masks aligned to ``df``.
    """
    folds = folds if folds is not None else DEFAULT_FOLDS
    idx = df.index
    if not isinstance(idx, pd.DatetimeIndex):
        raise ValueError("df index must be a DatetimeIndex")
    if idx.tz is None:
        raise ValueError("df index must be timezone-aware (UTC)")
    for col in ("entry_time", "label_maturity"):
        if col not in df.columns:
            raise ValueError(f"df missing required column {col!r}")

    entry = pd.to_datetime(df["entry_time"], utc=True)
    maturity = pd.to_datetime(df["label_maturity"], utc=True)

    results: List[FoldResult] = []
    for spec in folds:
        train_end_excl = _end_bound(spec["train_end"])
        val_start = _ts(spec["val_start"])
        val_end_excl = _end_bound(spec["val_end"])
        # Display bound: last instant inside the validation window.
        val_end = val_end_excl - pd.Timedelta(microseconds=1)
        if not (train_end_excl <= val_start < val_end_excl):
            raise ValueError(
                f"fold {spec['name']}: require train_end < val_start < val_end")

        # Candidate train: decision_time < train_end_excl (expanding
        # window — all earlier history is eligible). Masks are Series
        # aligned to df.index for clean downstream use.
        train_cand = pd.Series(idx < train_end_excl, index=idx)
        val = pd.Series((idx >= val_start) & (idx < val_end_excl),
                        index=idx)

        # Purge: label interval [entry, maturity] overlaps the validation
        # interval [val_start, val_end_excl)
        overlaps = (entry < val_end_excl) & (maturity > val_start)
        purged = train_cand & overlaps.fillna(False)

        # Embargo: maturity inside (val_start - EMBARGO, val_start]
        embargo_zone = (maturity > val_start - EMBARGO) & (maturity <= val_start)
        embargoed = train_cand & ~purged & embargo_zone.fillna(False)

        train = train_cand & ~purged & ~embargoed

        tr_idx = idx[train.to_numpy()]
        results.append(FoldResult(
            name=spec["name"],
            train_mask=train,
            val_mask=val,
            n_train=int(train.sum()),
            n_val=int(val.sum()),
            n_purged=int(purged.sum()),
            n_embargoed=int(embargoed.sum()),
            train_start=tr_idx.min() if len(tr_idx) else None,
            train_end=tr_idx.max() if len(tr_idx) else None,
            val_start=val_start,
            val_end=val_end,
            earliest_maturity=(maturity[train].min()
                               if train.any() else None),
            latest_maturity=(maturity[train].max()
                             if train.any() else None),
        ))
    return results


def fold_summary(results: List[FoldResult]) -> pd.DataFrame:
    """Audit table of fold membership (counts + boundary timestamps)."""
    rows = []
    for r in results:
        rows.append({
            "fold": r.name,
            "n_train": r.n_train,
            "n_val": r.n_val,
            "n_purged": r.n_purged,
            "n_embargoed": r.n_embargoed,
            "train_start": r.train_start,
            "train_end": r.train_end,
            "val_start": r.val_start,
            "val_end": r.val_end,
            "earliest_maturity": r.earliest_maturity,
            "latest_maturity": r.latest_maturity,
        })
    return pd.DataFrame(rows)
