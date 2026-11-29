"""ML-1 forward-return label construction (spec §5).

Target (spec §5.1, primary):

    y(D) = log( close_exit / open_entry )

where, for decision time ``D`` (= close of bar ``t``):

* **entry** = ``open`` of bar ``t+1`` — the first tradable price after the
  decision bar closes. Bar ``t+1`` opens exactly at ``D``.
* **exit**  = ``close`` of bar ``t+4`` — bar ``t+4`` opens at ``D+3h`` and
  closes at ``D+4h``.
* **label maturity** = ``D + 4h`` — the earliest time ``y`` is fully
  observable. A sample may enter training only after maturity.

This resolves the T+4/T+5 indexing question: the holding period from
entry open (``D``) to exit close (``D+4h``) is exactly 4 hours, matching
the spec's "4 hourly bars after entry bar" (bars ``t+2, t+3, t+4`` close
the window; bar ``t+4``'s close is at ``D+4h``).

Missing-data policy: all four bars ``t+1 … t+4`` (opens ``D, D+1h,
D+2h, D+3h``) must be present with valid OHLC; otherwise ``y = NaN`` and
the sample is rejected downstream. No prices are fabricated.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LABEL_VERSION = "ml1-label-v1"
BAR = pd.Timedelta(hours=1)
HORIZON = pd.Timedelta(hours=4)

LABEL_COLUMNS = ["y", "entry_time", "exit_time", "label_maturity",
                 "entry_open", "exit_close"]
# entry_time = decision time D (open of bar t+1);
# exit_time = close of bar t+4 = D+4h = label_maturity.


def build_labels(bars: pd.DataFrame) -> pd.DataFrame:
    """Build ML-1 labels for one asset's bar frame.

    Parameters
    ----------
    bars : DataFrame indexed by candle **open** time (UTC) with columns
        ``open, high, low, close, volume``.

    Returns
    -------
    DataFrame indexed by ``decision_time`` (UTC) with columns
    ``LABEL_COLUMNS``. ``decision_time`` = bar open time + 1h (bar close).
    Rows with incomplete forward windows have ``y = NaN``.
    """
    _validate(bars)
    opens = bars.index
    closes = bars["close"].astype(float)
    openp = bars["open"].astype(float)

    # For each candidate decision D = open_t + 1h:
    #   entry bar opens at D        -> position of open_t + 1 in `opens`
    #   exit  bar opens at D + 3h   -> position of open_t + 4 in `opens`
    # We iterate over bar positions; vectorized via shift on the bar index.
    n = len(opens)
    pos = {t: i for i, t in enumerate(opens)}

    records = []
    # decision for bar i (open time opens[i]) is opens[i] + 1h;
    # entry bar is i+1, exit bar is i+4.
    for i in range(n - 4):
        d = opens[i] + BAR
        entry_bar = i + 1
        exit_bar = i + 4
        # All four bars t+1..t+4 must exist contiguously (no gaps):
        # opens must be exactly 1h apart.
        if opens[entry_bar] != d or opens[exit_bar] != d + 3 * BAR:
            # gap inside the forward window -> cannot form a clean label
            records.append((d, np.nan, pd.NaT, pd.NaT, pd.NaT,
                            np.nan, np.nan))
            continue
        # verify intermediate bars also contiguous
        if not (opens[i + 2] == d + BAR and opens[i + 3] == d + 2 * BAR):
            records.append((d, np.nan, pd.NaT, pd.NaT, pd.NaT,
                            np.nan, np.nan))
            continue
        e_open = openp.iloc[entry_bar]
        x_close = closes.iloc[exit_bar]
        if not (np.isfinite(e_open) and np.isfinite(x_close)
                and e_open > 0 and x_close > 0):
            records.append((d, np.nan, pd.NaT, pd.NaT, pd.NaT,
                            np.nan, np.nan))
            continue
        y = float(np.log(x_close / e_open))
        # entry at D (open of bar t+1); exit bar t+4 closes at D+4h,
        # which is also the label-maturity instant.
        records.append((d, y, d, d + HORIZON, d + HORIZON,
                        float(e_open), float(x_close)))

    # Decisions for the last 4 bars have no complete forward window.
    for i in range(max(0, n - 4), n):
        d = opens[i] + BAR
        records.append((d, np.nan, pd.NaT, pd.NaT, pd.NaT,
                        np.nan, np.nan))

    out = pd.DataFrame(records, columns=[
        "decision_time", "y", "entry_time", "exit_time",
        "label_maturity", "entry_open", "exit_close"])
    out = out.set_index("decision_time").sort_index()
    out.index.name = "decision_time"
    if not out.index.is_unique:
        raise ValueError("duplicate decision times in label frame")
    return out


def _validate(bars: pd.DataFrame) -> None:
    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(bars.columns)
    if missing:
        raise ValueError(f"bars missing columns {sorted(missing)}")
    idx = bars.index
    if not isinstance(idx, pd.DatetimeIndex):
        raise ValueError("bars index is not a DatetimeIndex")
    if idx.tz is None:
        raise ValueError("bars index is timezone-naive; UTC required")
    if idx.has_duplicates:
        raise ValueError("bars index has duplicate timestamps")
    if not idx.is_monotonic_increasing:
        raise ValueError("bars index not sorted")
