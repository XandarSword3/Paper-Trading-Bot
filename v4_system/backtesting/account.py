"""Portfolio account state and position accounting (WP-07).

Models a single USDT-collateral account holding linear USDT-margined
perpetuals (``usdm_perp``) and spot (``spot``) positions. Positions are
tracked per ``(instrument_id, strategy_id)`` for attribution, while
margin, exposure and netting are computed on the aggregate per-instrument
net quantity — two strategies on the same instrument share one account
and net exposure, never two independent balances.

Accounting conventions (documented, not hidden):

- Perpetual: opening/increasing does NOT move cash (margin is locked
  collateral, still owned). Closing realizes P&L into cash. Fees and
  slippage are embedded in the execution price (via the reused
  ``CostModel``), so they affect P&L exactly once through price; they are
  ALSO reported separately as ``fees_paid`` for attribution.
- Funding: cash flow ``-side * qty * mark * rate`` per settlement
  (``QuantEngine.funding_payment``), applied at settlement timestamps.
- Spot: buying spends quote cash, selling receives quote cash; no
  leverage, no shorting, no funding, no margin.
- Equity = cash + sum(unrealized P&L at mark). Marks are the last bar
  OPEN price at-or-before the snapshot time (stale-price policy: a
  position with no mark is valued at its average entry, i.e. zero
  unrealized — never a future price).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import pandas as pd

from v4_system.backtesting.models import (
    ACCOUNT_COLLATERAL, MARKET_SPOT, MARKET_USDM_PERP, AccountingError,
    Position, SUPPORTED_MARKETS, UnsupportedMarketError)

_EPS = 1e-12


def _sign(x: float) -> float:
    if x > _EPS:
        return 1.0
    if x < -_EPS:
        return -1.0
    return 0.0


class PortfolioAccount:
    """Shared USDT account across instruments and strategies."""

    def __init__(self, initial_capital: float, leverage: float = 1.0,
                 collateral: str = ACCOUNT_COLLATERAL):
        if initial_capital <= 0:
            raise AccountingError("initial_capital must be > 0")
        if collateral != ACCOUNT_COLLATERAL:
            raise UnsupportedMarketError(
                f"only {ACCOUNT_COLLATERAL} collateral supported in v1")
        if leverage <= 0:
            raise AccountingError("leverage must be > 0")
        self.initial_capital = float(initial_capital)
        self.cash = float(initial_capital)
        self.leverage = float(leverage)
        self.collateral = collateral
        self.positions: Dict[tuple, Position] = {}
        self.realized_pnl_total = 0.0
        self.fees_paid_total = 0.0
        self.funding_total = 0.0

    # ------------------------------------------------------------------
    # Position access
    # ------------------------------------------------------------------
    def position_for(self, instrument_id: str, strategy_id: str
                     ) -> Optional[Position]:
        return self.positions.get((instrument_id, strategy_id))

    def get_or_create_position(self, instrument_id: str, strategy_id: str,
                               market_type: str, family_id: str = ""
                               ) -> Position:
        key = (instrument_id, strategy_id)
        pos = self.positions.get(key)
        if pos is None:
            if market_type not in SUPPORTED_MARKETS:
                raise UnsupportedMarketError(
                    f"market_type {market_type!r} not supported in v1")
            pos = Position(instrument_id=instrument_id,
                           strategy_id=strategy_id,
                           market_type=market_type, family_id=family_id)
            self.positions[key] = pos
        return pos

    def positions_for_instrument(self, instrument_id: str) -> list[Position]:
        return [p for (iid, _), p in self.positions.items()
                if iid == instrument_id and p.is_open]

    def open_positions(self) -> list[Position]:
        return [p for p in self.positions.values() if p.is_open]

    def net_qty_for_instrument(self, instrument_id: str) -> float:
        return sum(p.signed_qty for p in self.positions_for_instrument(
            instrument_id))

    # ------------------------------------------------------------------
    # Fill application
    # ------------------------------------------------------------------
    def apply_fill(self, *, instrument_id: str, strategy_id: str,
                   market_type: str, delta_qty: float, exec_price: float,
                   fee_and_slippage: float, ts: pd.Timestamp,
                   family_id: str = "") -> float:
        """Apply a simulated fill. Returns realized P&L (USDT) booked.

        ``delta_qty`` is the signed base-unit change (+ buy / - sell for
        spot; signed position change for perp). ``exec_price`` is the
        cost-adjusted execution price.
        """
        if market_type == MARKET_USDM_PERP:
            return self._apply_perp_fill(instrument_id, strategy_id,
                                         delta_qty, exec_price,
                                         fee_and_slippage, ts, family_id)
        if market_type == MARKET_SPOT:
            return self._apply_spot_fill(instrument_id, strategy_id,
                                         delta_qty, exec_price,
                                         fee_and_slippage, ts, family_id)
        raise UnsupportedMarketError(
            f"market_type {market_type!r} not supported in v1")

    def _apply_perp_fill(self, iid, sid, D, exec_price, fee, ts,
                         family_id) -> float:
        pos = self.get_or_create_position(iid, sid, MARKET_USDM_PERP,
                                          family_id)
        S = pos.signed_qty
        E = pos.avg_entry_price
        realized = 0.0

        if S == 0.0 or _sign(D) == _sign(S):
            # Opening or increasing in the same direction.
            new_S = S + D
            if abs(new_S) < _EPS:
                new_S = 0.0
            if S == 0.0:
                E_new = exec_price
            else:
                E_new = (S * E + D * exec_price) / new_S
            realized = 0.0
        else:
            # Reducing or reversing.
            closed = _sign(S) * min(abs(S), abs(D))
            realized = closed * (exec_price - E)
            new_S = S + D
            if abs(new_S) < _EPS:
                new_S = 0.0
            if new_S == 0.0:
                E_new = 0.0
            elif _sign(new_S) == _sign(S):
                E_new = E
            else:
                E_new = exec_price  # reversal: new side at exec price

        pos.signed_qty = new_S
        pos.avg_entry_price = E_new if new_S != 0.0 else 0.0
        if pos.opened_at is None and new_S != 0.0:
            pos.opened_at = ts
        pos.last_update = ts
        pos.realized_pnl += realized
        pos.fees_paid += fee
        self.realized_pnl_total += realized
        self.fees_paid_total += fee
        self.cash += realized
        return realized

    def _apply_spot_fill(self, iid, sid, D, exec_price, fee, ts,
                         family_id) -> float:
        pos = self.get_or_create_position(iid, sid, MARKET_SPOT,
                                          family_id)
        qty = pos.signed_qty  # base held, >= 0
        E = pos.avg_entry_price
        realized = 0.0

        if D >= 0:
            # Buy base, spend quote.
            new_qty = qty + D
            pos.avg_entry_price = ((qty * E + D * exec_price) / new_qty
                                   if new_qty > _EPS else 0.0)
            pos.signed_qty = new_qty
            self.cash -= D * exec_price
        else:
            # Sell base, receive quote.
            sell_qty = -D
            if sell_qty > qty + _EPS:
                raise AccountingError(
                    f"spot sell {sell_qty} exceeds held {qty} for "
                    f"{iid}/{sid}")
            realized = sell_qty * (exec_price - E)
            new_qty = qty - sell_qty
            pos.signed_qty = max(0.0, new_qty)
            if pos.signed_qty <= _EPS:
                pos.signed_qty = 0.0
                pos.avg_entry_price = 0.0
            self.cash += sell_qty * exec_price

        if pos.opened_at is None and pos.signed_qty > 0:
            pos.opened_at = ts
        pos.last_update = ts
        pos.realized_pnl += realized
        pos.fees_paid += fee
        self.realized_pnl_total += realized
        self.fees_paid_total += fee
        return realized

    # ------------------------------------------------------------------
    # Funding
    # ------------------------------------------------------------------
    def apply_funding(self, instrument_id: str, funding_rate: float,
                      mark_price: float, settlement_time: pd.Timestamp
                      ) -> float:
        """Apply one funding settlement to all open perp positions in an
        instrument. Returns total cash flow (USDT, + received / - paid).

        Uses ``QuantEngine.funding_payment`` semantics: long pays,
        short receives (reversed for negative rates). Spot positions are
        unaffected. Funding is attributed to each strategy position
        pro-rata by absolute quantity.
        """
        from quant_research.core.engine import QuantEngine
        qe = QuantEngine()
        total_flow = 0.0
        positions = [p for p in self.positions_for_instrument(instrument_id)
                     if p.market_type == MARKET_USDM_PERP and p.is_open]
        if not positions:
            return 0.0
        for pos in positions:
            direction = "long" if pos.signed_qty > 0 else "short"
            qty = abs(pos.signed_qty)
            flow = qe.funding_payment(direction, qty, mark_price,
                                      funding_rate)
            pos.funding_paid += flow
            pos.last_update = settlement_time
            self.funding_total += flow
            total_flow += flow
        self.cash += total_flow
        return total_flow

    # ------------------------------------------------------------------
    # Valuation / exposure
    # ------------------------------------------------------------------
    def unrealized_pnl(self, instrument_id: str, mark_price: float) -> float:
        total = 0.0
        for pos in self.positions_for_instrument(instrument_id):
            if pos.market_type == MARKET_USDM_PERP:
                total += pos.signed_qty * (mark_price - pos.avg_entry_price)
            else:  # spot
                total += pos.signed_qty * (mark_price - pos.avg_entry_price)
        return total

    def total_unrealized(self, marks: Dict[str, float]) -> float:
        total = 0.0
        for (iid, _), pos in self.positions.items():
            if not pos.is_open:
                continue
            mark = marks.get(iid, pos.avg_entry_price)
            total += pos.signed_qty * (mark - pos.avg_entry_price)
        return total

    def equity(self, marks: Dict[str, float]) -> float:
        return self.cash + self.total_unrealized(marks)

    def gross_exposure(self, marks: Dict[str, float]) -> float:
        """Sum of absolute per-instrument net notional (USDT)."""
        total = 0.0
        for iid in self._open_instruments():
            mark = marks.get(iid)
            if mark is None:
                continue
            net_qty = self.net_qty_for_instrument(iid)
            total += abs(net_qty) * mark
        return total

    def net_exposure(self, marks: Dict[str, float]) -> float:
        """Signed per-instrument net notional (USDT)."""
        total = 0.0
        for iid in self._open_instruments():
            mark = marks.get(iid)
            if mark is None:
                continue
            total += self.net_qty_for_instrument(iid) * mark
        return total

    def margin_used(self, marks: Dict[str, float]) -> float:
        """Perp margin = gross perp notional / leverage. Spot has none."""
        perp_gross = 0.0
        for iid in self._open_instruments():
            mark = marks.get(iid)
            if mark is None:
                continue
            # Only perp positions contribute margin.
            net_perp = sum(p.signed_qty for p in
                           self.positions_for_instrument(iid)
                           if p.market_type == MARKET_USDM_PERP)
            perp_gross += abs(net_perp) * mark
        return perp_gross / self.leverage

    def free_collateral(self, marks: Dict[str, float]) -> float:
        return self.equity(marks) - self.margin_used(marks)

    def _open_instruments(self):
        return {iid for (iid, _), p in self.positions.items() if p.is_open}

    # ------------------------------------------------------------------
    # Snapshots / attribution
    # ------------------------------------------------------------------
    def snapshot(self, ts: pd.Timestamp, marks: Dict[str, float]) -> dict:
        eq = self.equity(marks)
        unreal = self.total_unrealized(marks)
        return {
            "timestamp": ts,
            "equity": eq,
            "cash": self.cash,
            "unrealized_pnl": unreal,
            "realized_pnl": self.realized_pnl_total,
            "gross_exposure": self.gross_exposure(marks),
            "net_exposure": self.net_exposure(marks),
            "margin_used": self.margin_used(marks),
            "free_collateral": self.free_collateral(marks),
            "fees_paid": self.fees_paid_total,
            "funding_total": self.funding_total,
            "open_positions": len(self.open_positions()),
        }

    def strategy_attribution(self, marks: Dict[str, float]) -> list[dict]:
        """Per-strategy realized/unrealized/fees/funding/exposure."""
        by_strategy: Dict[str, dict] = {}
        for (iid, sid), pos in self.positions.items():
            if not pos.is_open and pos.realized_pnl == 0 and \
                    pos.fees_paid == 0 and pos.funding_paid == 0:
                continue
            mark = marks.get(iid, pos.avg_entry_price)
            unreal = pos.signed_qty * (mark - pos.avg_entry_price)
            notional = abs(pos.signed_qty) * mark
            row = by_strategy.setdefault(sid, {
                "strategy_id": sid, "realized_pnl": 0.0,
                "unrealized_pnl": 0.0, "fees_paid": 0.0,
                "funding": 0.0, "gross_exposure": 0.0,
                "position_count": 0, "instruments": set()})
            row["realized_pnl"] += pos.realized_pnl
            row["unrealized_pnl"] += unreal
            row["fees_paid"] += pos.fees_paid
            row["funding"] += pos.funding_paid
            row["gross_exposure"] += notional
            row["instruments"].add(iid)
            if pos.is_open:
                row["position_count"] += 1
        out = []
        for sid, row in by_strategy.items():
            row["instruments"] = sorted(row["instruments"])
            out.append(row)
        return sorted(out, key=lambda r: r["strategy_id"])

    def instrument_attribution(self, marks: Dict[str, float]) -> list[dict]:
        """Per-instrument realized/unrealized/fees/funding/exposure."""
        by_inst: Dict[str, dict] = {}
        for (iid, sid), pos in self.positions.items():
            if not pos.is_open and pos.realized_pnl == 0 and \
                    pos.fees_paid == 0 and pos.funding_paid == 0:
                continue
            mark = marks.get(iid, pos.avg_entry_price)
            unreal = pos.signed_qty * (mark - pos.avg_entry_price)
            notional = abs(pos.signed_qty) * mark
            row = by_inst.setdefault(iid, {
                "instrument_id": iid, "realized_pnl": 0.0,
                "unrealized_pnl": 0.0, "fees_paid": 0.0,
                "funding": 0.0, "gross_exposure": 0.0,
                "position_count": 0, "strategies": set()})
            row["realized_pnl"] += pos.realized_pnl
            row["unrealized_pnl"] += unreal
            row["fees_paid"] += pos.fees_paid
            row["funding"] += pos.funding_paid
            row["gross_exposure"] += notional
            row["strategies"].add(sid)
            if pos.is_open:
                row["position_count"] += 1
        out = []
        for iid, row in by_inst.items():
            row["strategies"] = sorted(row["strategies"])
            out.append(row)
        return sorted(out, key=lambda r: r["instrument_id"])
