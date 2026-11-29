"""Data model for the V4 portfolio-level backtester (WP-07).

A *trading intent* is a strategy's proposed change to its own position in
one instrument. The engine resolves intents against the shared account,
simulates fills, applies costs/funding and enforces configured capital
and risk constraints.

Supported market/account scope (v1):

- Linear USDT-margined perpetuals (``usdm_perp``) — the model exercised by
  the existing ``quant_research`` engine. Long/short, margin, funding.
- Spot (``spot``) — base/quote accounting, no leverage, no shorting,
  no funding. Implemented as a distinct accounting mode.

Unsupported (raise ``UnsupportedMarketError``): inverse perpetuals,
coin-margined contracts, options, and any mixed-settlement portfolio
(all instruments must settle in the account collateral currency, USDT).

Timestamp semantics follow WP-A / the data engine:

- ``reference_time`` on an intent is the DECISION instant (typically a
  bar close). It is an event time.
- Fills occur at the first instrument bar OPEN at-or-after
  ``reference_time`` (next-open convention, matching the existing
  single-asset engine). A signal never fills at an earlier price.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Optional

import pandas as pd


class BacktestError(ValueError):
    """Base error for portfolio-backtest validation failures."""


class IntentError(BacktestError):
    """Invalid trading intent."""


class UnsupportedMarketError(BacktestError):
    """Market/account type not supported by the v1 engine."""


class ConstraintError(BacktestError):
    """Constraint configuration invalid."""


class AccountingError(BacktestError):
    """Accounting invariant violated."""


# ---------------------------------------------------------------------------
# Market / account scope
# ---------------------------------------------------------------------------

MARKET_USDM_PERP = "usdm_perp"   # linear USDT-margined perpetual
MARKET_SPOT = "spot"             # spot base/quote
SUPPORTED_MARKETS = (MARKET_USDM_PERP, MARKET_SPOT)
ACCOUNT_COLLATERAL = "USDT"      # single collateral currency for v1


# ---------------------------------------------------------------------------
# Trading intent
# ---------------------------------------------------------------------------

INTENT_MARKET = "market"         # only market orders in v1
INTENT_ACTIONS = ("target", "close", "flatten")


@dataclass(frozen=True)
class TradingIntent:
    """A strategy's proposed position change for one instrument.

    Exactly one sizing mode must be supplied:

    - ``target_qty`` — signed base-unit target for THIS strategy's
      position in the instrument (positive = long, negative = short).
    - ``target_notional`` — signed USDT notional target (sign = side).
    - ``action="close"`` / ``"flatten"`` — reduce THIS strategy's
      position to zero.

    ``reference_time`` is the decision instant; the fill occurs at the
    next instrument bar open at-or-after it. ``priority`` is an explicit
    upstream-supplied ordering hint used only by priority admission;
    ties break deterministically by ``intent_id``.
    """
    intent_id: str
    strategy_id: str
    instrument_id: str
    reference_time: pd.Timestamp
    target_qty: Optional[float] = None
    target_notional: Optional[float] = None
    action: str = "target"
    family_id: str = ""
    order_type: str = INTENT_MARKET
    priority: int = 0
    valid_until: Optional[pd.Timestamp] = None
    provenance: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.intent_id:
            raise IntentError("intent_id required")
        if not self.strategy_id:
            raise IntentError("strategy_id required")
        if not self.instrument_id:
            raise IntentError("instrument_id required")
        rt = pd.Timestamp(self.reference_time)
        if rt.tzinfo is None:
            raise IntentError("reference_time must be timezone-aware")
        object.__setattr__(self, "reference_time",
                           rt.tz_convert("UTC"))
        if self.action not in INTENT_ACTIONS:
            raise IntentError(f"unknown action {self.action!r}")
        if self.order_type != INTENT_MARKET:
            raise IntentError(
                f"only market orders supported in v1, got {self.order_type!r}")
        n_sized = sum(x is not None for x in
                      (self.target_qty, self.target_notional))
        if self.action == "target" and n_sized != 1:
            raise IntentError(
                "target action requires exactly one of target_qty / "
                "target_notional")
        if self.action in ("close", "flatten") and n_sized != 0:
            raise IntentError(
                f"{self.action} action must not carry a size")

    def to_dict(self) -> dict:
        return {
            "intent_id": self.intent_id,
            "strategy_id": self.strategy_id,
            "instrument_id": self.instrument_id,
            "reference_time": self.reference_time,
            "target_qty": self.target_qty,
            "target_notional": self.target_notional,
            "action": self.action,
            "family_id": self.family_id,
            "order_type": self.order_type,
            "priority": self.priority,
            "valid_until": (self.valid_until
                            if self.valid_until is not None else None),
            "provenance": json.dumps(dict(self.provenance), default=str),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TradingIntent":
        return cls(
            intent_id=d["intent_id"], strategy_id=d["strategy_id"],
            instrument_id=d["instrument_id"],
            reference_time=pd.Timestamp(d["reference_time"]),
            target_qty=d.get("target_qty"),
            target_notional=d.get("target_notional"),
            action=d.get("action", "target"),
            family_id=d.get("family_id", ""),
            order_type=d.get("order_type", INTENT_MARKET),
            priority=int(d.get("priority", 0)),
            valid_until=(pd.Timestamp(d["valid_until"])
                         if d.get("valid_until") else None),
            provenance=dict(d.get("provenance") or {}),
        )


# ---------------------------------------------------------------------------
# Orders, fills, rejections
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Order:
    """A simulated order generated from an accepted intent."""
    order_id: str
    intent_id: str
    strategy_id: str
    instrument_id: str
    delta_qty: float          # signed base-unit change to apply
    reference_time: pd.Timestamp
    created_at: pd.Timestamp  # = reference_time (decision instant)

    def to_dict(self) -> dict:
        return {
            "order_id": self.order_id, "intent_id": self.intent_id,
            "strategy_id": self.strategy_id,
            "instrument_id": self.instrument_id,
            "delta_qty": self.delta_qty,
            "reference_time": self.reference_time,
            "created_at": self.created_at,
        }


@dataclass(frozen=True)
class Fill:
    """A simulated execution of an order at a bar open."""
    fill_id: str
    order_id: str
    intent_id: str
    strategy_id: str
    instrument_id: str
    family_id: str
    side: str                 # 'buy' or 'sell' (signed delta direction)
    qty: float                # absolute base units filled
    signed_qty: float         # signed base-unit change (+/-)
    bar_open_time: pd.Timestamp   # fill timestamp (bar OPEN)
    bar_close_time: pd.Timestamp  # bar open + interval
    mark_price: float         # raw bar open price
    exec_price: float         # price after slippage+fee (CostModel)
    fee_and_slippage: float   # USDT friction embedded in exec price
    realized_pnl: float       # USDT realized on this fill (0 if opening)
    funding_at_fill: float    # funding accrued up to fill (usually 0)
    market_type: str

    def to_dict(self) -> dict:
        return {
            "fill_id": self.fill_id, "order_id": self.order_id,
            "intent_id": self.intent_id, "strategy_id": self.strategy_id,
            "instrument_id": self.instrument_id, "family_id": self.family_id,
            "side": self.side, "qty": self.qty, "signed_qty": self.signed_qty,
            "bar_open_time": self.bar_open_time,
            "bar_close_time": self.bar_close_time,
            "mark_price": self.mark_price, "exec_price": self.exec_price,
            "fee_and_slippage": self.fee_and_slippage,
            "realized_pnl": self.realized_pnl,
            "funding_at_fill": self.funding_at_fill,
            "market_type": self.market_type,
        }


@dataclass(frozen=True)
class RejectedIntent:
    """An intent that could not be admitted, with explicit reason."""
    intent_id: str
    strategy_id: str
    instrument_id: str
    reference_time: pd.Timestamp
    reason: str
    constraint: str
    detail: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "intent_id": self.intent_id, "strategy_id": self.strategy_id,
            "instrument_id": self.instrument_id,
            "reference_time": self.reference_time,
            "reason": self.reason, "constraint": self.constraint,
            "detail": dict(self.detail),
        }


@dataclass(frozen=True)
class FundingEvent:
    """A funding settlement applied to open positions."""
    event_id: str
    instrument_id: str
    settlement_time: pd.Timestamp
    funding_rate: float
    mark_price: float
    cash_flow: float          # + received / - paid (USDT)
    positions_affected: int

    def to_dict(self) -> dict:
        return {
            "event_id": self.event_id, "instrument_id": self.instrument_id,
            "settlement_time": self.settlement_time,
            "funding_rate": self.funding_rate, "mark_price": self.mark_price,
            "cash_flow": self.cash_flow,
            "positions_affected": self.positions_affected,
        }


# ---------------------------------------------------------------------------
# Position state
# ---------------------------------------------------------------------------

@dataclass
class Position:
    """One strategy's position in one instrument (perp or spot)."""
    instrument_id: str
    strategy_id: str
    market_type: str
    signed_qty: float = 0.0        # perp: signed base; spot: base held (>=0)
    avg_entry_price: float = 0.0   # exec price (USDT per base)
    realized_pnl: float = 0.0
    fees_paid: float = 0.0
    funding_paid: float = 0.0      # + received / - paid
    opened_at: Optional[pd.Timestamp] = None
    last_update: Optional[pd.Timestamp] = None
    family_id: str = ""

    @property
    def is_open(self) -> bool:
        return abs(self.signed_qty) > 1e-12

    def to_dict(self) -> dict:
        return {
            "instrument_id": self.instrument_id,
            "strategy_id": self.strategy_id,
            "market_type": self.market_type,
            "signed_qty": self.signed_qty,
            "avg_entry_price": self.avg_entry_price,
            "realized_pnl": self.realized_pnl,
            "fees_paid": self.fees_paid,
            "funding_paid": self.funding_paid,
            "opened_at": self.opened_at
            if self.opened_at is not None else None,
            "last_update": self.last_update
            if self.last_update is not None else None,
            "family_id": self.family_id,
        }


# ---------------------------------------------------------------------------
# Constraints
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ConstraintConfig:
    """Portfolio risk/capital constraints. ``None`` = unconstrained.

    These are simulation parameters, NOT owner-approved live risk
    policies. Unset constraints are documented as unconstrained; the
    engine never substitutes an aggressive default.
    """
    max_gross_exposure: Optional[float] = None      # USDT notional
    max_net_exposure: Optional[float] = None        # USDT notional
    max_position_notional: Optional[float] = None   # per instrument USDT
    max_instrument_concentration: Optional[float] = None  # fraction of equity
    max_strategy_exposure: Optional[float] = None   # per strategy USDT
    max_leverage: Optional[float] = None            # gross / equity
    max_positions: Optional[int] = None             # open position count
    max_turnover_notional: Optional[float] = None   # per-run USDT
    min_free_collateral: float = 0.0                # USDT must remain >= 0

    def __post_init__(self):
        for name in ("max_gross_exposure", "max_net_exposure",
                     "max_position_notional", "max_strategy_exposure",
                     "max_turnover_notional"):
            v = getattr(self, name)
            if v is not None and v <= 0:
                raise ConstraintError(f"{name} must be > 0 or None")
        for name in ("max_instrument_concentration", "max_leverage"):
            v = getattr(self, name)
            if v is not None and v <= 0:
                raise ConstraintError(f"{name} must be > 0 or None")
        if self.max_positions is not None and self.max_positions < 0:
            raise ConstraintError("max_positions must be >= 0 or None")

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in (
            "max_gross_exposure", "max_net_exposure",
            "max_position_notional", "max_instrument_concentration",
            "max_strategy_exposure", "max_leverage", "max_positions",
            "max_turnover_notional", "min_free_collateral")}

    @classmethod
    def from_dict(cls, d: dict) -> "ConstraintConfig":
        return cls(**{k: d.get(k) for k in (
            "max_gross_exposure", "max_net_exposure",
            "max_position_notional", "max_instrument_concentration",
            "max_strategy_exposure", "max_leverage", "max_positions",
            "max_turnover_notional", "min_free_collateral")})


# ---------------------------------------------------------------------------
# Run configuration / result
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RunConfig:
    """Reproducible simulation-run configuration."""
    run_id: str
    initial_capital: float
    account_collateral: str = ACCOUNT_COLLATERAL
    leverage: float = 1.0                  # perp margin leverage
    constraints: ConstraintConfig = field(default_factory=ConstraintConfig)
    data_mode: str = "event_time_only"     # event_time_only | availability_aware
    admission_policy: str = "explicit"     # explicit | priority | proportional
    proportional_scale: float = 1.0        # only used by proportional policy
    cost_model_id: str = "quant_research.CostModel.v1"
    execution_model_id: str = "next_open.v1"
    universe_policy_id: Optional[str] = None
    universe_policy_version: Optional[int] = None
    universe_scope: str = "general"
    feature_set_refs: tuple = ()
    notes: str = ""
    config_hash: str = ""

    def __post_init__(self):
        if self.initial_capital <= 0:
            raise BacktestError("initial_capital must be > 0")
        if self.account_collateral != ACCOUNT_COLLATERAL:
            raise UnsupportedMarketError(
                f"only {ACCOUNT_COLLATERAL} collateral supported in v1")
        if self.leverage <= 0:
            raise BacktestError("leverage must be > 0")
        if self.data_mode not in ("event_time_only", "availability_aware"):
            raise BacktestError(f"unknown data_mode {self.data_mode!r}")
        if self.admission_policy not in (
                "explicit", "priority", "proportional"):
            raise BacktestError(
                f"unknown admission_policy {self.admission_policy!r}")

    def compute_hash(self) -> str:
        raw = json.dumps(self.to_dict(), sort_keys=True, default=str)
        return hashlib.sha256(raw.encode()).hexdigest()[:16]

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "initial_capital": self.initial_capital,
            "account_collateral": self.account_collateral,
            "leverage": self.leverage,
            "constraints": self.constraints.to_dict(),
            "data_mode": self.data_mode,
            "admission_policy": self.admission_policy,
            "proportional_scale": self.proportional_scale,
            "cost_model_id": self.cost_model_id,
            "execution_model_id": self.execution_model_id,
            "universe_policy_id": self.universe_policy_id,
            "universe_policy_version": self.universe_policy_version,
            "universe_scope": self.universe_scope,
            "feature_set_refs": list(self.feature_set_refs),
            "notes": self.notes,
        }


@dataclass
class BacktestResult:
    """Outputs of a portfolio simulation run."""
    run_id: str
    config: RunConfig
    equity_curve: pd.DataFrame          # timestamp, equity, cash, unrealized, gross, net, margin
    fills: pd.DataFrame
    intents: pd.DataFrame
    orders: pd.DataFrame
    rejections: pd.DataFrame
    funding_events: pd.DataFrame
    positions_final: pd.DataFrame
    metrics: dict
    strategy_attribution: pd.DataFrame
    instrument_attribution: pd.DataFrame
    constraint_breaches: pd.DataFrame
    data_mode: str
    limitations: list
    integrity: dict
