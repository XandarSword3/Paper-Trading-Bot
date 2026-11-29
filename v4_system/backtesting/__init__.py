"""Portfolio-level backtesting (WP-07).

Event-driven simulation of a shared USDT account across multiple
instruments, market types and strategy identifiers, with capital
competition, margin constraints, cost/funding accounting and
attribution. See ``v4_system/BACKTESTING.md``.
"""
from v4_system.backtesting.models import (
    BacktestResult, ConstraintConfig, Fill, FundingEvent, Order,
    RejectedIntent, RunConfig, TradingIntent, Position,
    MARKET_USDM_PERP, MARKET_SPOT, SUPPORTED_MARKETS, ACCOUNT_COLLATERAL,
    BacktestError, IntentError, UnsupportedMarketError, ConstraintError,
    AccountingError)
from v4_system.backtesting.account import PortfolioAccount
from v4_system.backtesting.engine import PortfolioEngine
from v4_system.backtesting.persistence import RunStore, RunStoreError
from v4_system.backtesting.runner import run_portfolio_backtest, \
    load_market_data

__all__ = [
    "PortfolioEngine", "PortfolioAccount", "RunStore", "RunStoreError",
    "run_portfolio_backtest", "load_market_data",
    "TradingIntent", "Order", "Fill", "RejectedIntent", "FundingEvent",
    "Position", "RunConfig", "ConstraintConfig", "BacktestResult",
    "MARKET_USDM_PERP", "MARKET_SPOT", "SUPPORTED_MARKETS",
    "ACCOUNT_COLLATERAL", "BacktestError", "IntentError",
    "UnsupportedMarketError", "ConstraintError", "AccountingError",
]
