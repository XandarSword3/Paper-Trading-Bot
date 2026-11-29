"""High-level runner for portfolio backtests (WP-07).

Ties together market-data loading (data engine / injected loader),
account construction, the event-driven engine and optional Parquet +
JSON-manifest persistence.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional

import pandas as pd

from quant_research.core.engine import CostModel

from v4_system.backtesting.account import PortfolioAccount
from v4_system.backtesting.engine import PortfolioEngine
from v4_system.backtesting.models import (
    BacktestResult, RunConfig, TradingIntent)
from v4_system.backtesting.persistence import RunStore
from v4_system.data_engine import store as data_store


def _dataset_name(instrument_id: str, timeframe: str) -> str:
    """Convention: ``{native_symbol}_{market}_{timeframe}``."""
    parts = instrument_id.split(":", 2)
    if len(parts) != 3:
        raise ValueError(f"invalid instrument_id {instrument_id!r}")
    _, market_type, native = parts
    market = {"usdm_perp": "perp", "coin_perp": "perp",
              "spot": "spot"}.get(market_type, market_type)
    return f"{native}_{market}_{timeframe}"


def load_market_data(instrument_ids: List[str], timeframe: str,
                     data_loader: Optional[Callable] = None,
                     include_funding: bool = True) -> Dict[str, dict]:
    """Load OHLCV (+funding) for instruments via the data engine.

    ``data_loader`` defaults to ``data_engine.store.load``. Returns the
    ``market_data`` dict expected by ``PortfolioEngine.run``.
    """
    loader = data_loader or data_store.load
    out: Dict[str, dict] = {}
    for iid in instrument_ids:
        parts = iid.split(":", 2)
        market_type = parts[1] if len(parts) == 3 else "usdm_perp"
        bars_name = _dataset_name(iid, timeframe)
        bars = loader(bars_name)
        funding = None
        if include_funding and market_type in ("usdm_perp", "coin_perp"):
            native = parts[2]
            try:
                funding = loader(f"{native}_funding")
            except Exception:
                funding = None
        out[iid] = {"bars": bars, "funding": funding,
                    "market_type": market_type}
    return out


def run_portfolio_backtest(
    intents: List[TradingIntent],
    config: RunConfig,
    market_data: Optional[Dict[str, dict]] = None,
    instrument_ids: Optional[List[str]] = None,
    timeframe: str = "1h",
    initial_capital: Optional[float] = None,
    leverage: Optional[float] = None,
    cost_model: Optional[CostModel] = None,
    data_loader: Optional[Callable] = None,
    run_store: Optional[RunStore] = None,
    persist: bool = False,
) -> BacktestResult:
    """Run a portfolio backtest and optionally persist artifacts.

    Provide EITHER ``market_data`` (explicit, for tests) OR
    ``instrument_ids`` + ``timeframe`` (loaded via data engine).
    """
    if market_data is None:
        if instrument_ids is None:
            raise ValueError("provide market_data or instrument_ids")
        market_data = load_market_data(instrument_ids, timeframe,
                                       data_loader=data_loader)
    capital = initial_capital if initial_capital is not None \
        else config.initial_capital
    lev = leverage if leverage is not None else config.leverage
    account = PortfolioAccount(capital, leverage=lev)
    engine = PortfolioEngine(account, config, cost_model=cost_model,
                             data_loader=data_loader)
    result = engine.run(intents, market_data)
    if persist and run_store is not None:
        with run_store.transaction("save_run", note=config.run_id):
            run_store.save_run(result, config.to_dict(),
                               data_mode=config.data_mode)
    return result
