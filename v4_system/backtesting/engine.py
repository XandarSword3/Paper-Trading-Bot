"""Portfolio-level backtesting engine (WP-07).

Event-driven, clock-driven simulation of a shared USDT account across
multiple instruments, market types (linear USDT-margined perpetuals and
spot) and strategy identifiers.

Event model (deterministic, causal):

- A global clock advances through the union of (a) instrument bar OPEN
  times, (b) funding settlement times and (c) intent DECISION times
  (``reference_time``).
- At a decision time, marks are computed as the close of the last bar
  CLOSED at-or-before that instant (never a future price). Pending
  intents for that instant are admitted/rejected under the configured
  constraints; admitted intents become orders.
- An order fills at the first instrument bar OPEN at-or-after its
  decision instant (next-open convention, matching the existing
  single-asset engine). A signal never fills at an earlier price.
- Funding settles at its own timestamps using the then-current mark.
- Equity is snapshotted after every event using last-known marks
  (stale-price policy: last close at-or-before the snapshot; a position
  with no mark is valued at its average entry => zero unrealized).

The engine reuses ``quant_research.core.engine.QuantEngine`` for
``CostModel`` execution-cost and funding semantics and
``quant_research.core.metrics`` for performance metrics. It does NOT
reimplement cost, funding or metric math.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import pandas as pd

from quant_research.core.engine import CostModel, QuantEngine
from quant_research.core.metrics import calculate_daily_sharpe

from v4_system.backtesting.account import PortfolioAccount
from v4_system.backtesting.allocator import Proposal, admit
from v4_system.backtesting.models import (
    BacktestResult, Fill, FundingEvent, Order, RejectedIntent, RunConfig,
    TradingIntent, MARKET_SPOT, SUPPORTED_MARKETS)


@dataclass
class _InstrumentData:
    instrument_id: str
    market_type: str
    bars: pd.DataFrame          # open-time indexed OHLCV
    funding: Optional[pd.DataFrame]  # settlement-time indexed fundingRate
    open_times: pd.DatetimeIndex
    delta: pd.Timedelta
    mark_close: pd.Series       # close_time -> close (for asof marks)


@dataclass
class _Scheduled:
    """An intent scheduled for a decision instant, before delta is known.

    The signed delta is computed at DECISION time against the live
    account position (so later intents see earlier fills), not upfront.
    """
    intent: TradingIntent
    target_qty: float
    reference_price: float
    fill_time: pd.Timestamp


class PortfolioEngine:
    """Portfolio-level event-driven backtester."""

    def __init__(self, account: PortfolioAccount, config: RunConfig,
                 cost_model: Optional[CostModel] = None,
                 data_loader: Optional[Callable[[str], pd.DataFrame]] = None):
        self.account = account
        self.config = config
        self.qe = QuantEngine(cost_model or CostModel())
        self.costs = self.qe.costs
        self._data_loader = data_loader
        self._turnover_used = 0.0
        self._fills: List[Fill] = []
        self._orders: List[Order] = []
        self._intents_seen: List[TradingIntent] = []
        self._rejections: List[RejectedIntent] = []
        self._funding_events: List[FundingEvent] = []
        self._equity_rows: List[dict] = []
        self._breaches: List[dict] = []
        self._proposal_fill_times: Dict[str, pd.Timestamp] = {}
        self._order_seq = 0
        self._fill_seq = 0
        self._funding_seq = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def run(self, intents: List[TradingIntent],
            market_data: Dict[str, dict]) -> BacktestResult:
        """Run a simulation.

        ``intents`` — trading intents from one or more strategies.
        ``market_data`` — ``{instrument_id: {"bars": df, "funding": df|None,
        "market_type": str}}``. ``bars`` is open-time indexed OHLCV;
        ``funding`` is settlement-time indexed with ``fundingRate``.
        """
        self._reset()
        instruments = self._prepare_instruments(market_data)
        self._intents_seen = list(intents)
        scheduled_by_decision = self._schedule_intents(intents, instruments)
        timeline = self._build_timeline(instruments, scheduled_by_decision)
        self._process_timeline(timeline, instruments, scheduled_by_decision)
        return self._build_result(instruments)

    # ------------------------------------------------------------------
    # Reset / preparation
    # ------------------------------------------------------------------
    def _reset(self) -> None:
        self._turnover_used = 0.0
        self._fills = []
        self._orders = []
        self._intents_seen = []
        self._rejections = []
        self._funding_events = []
        self._equity_rows = []
        self._breaches = []
        self._proposal_fill_times = {}
        self._order_seq = 0
        self._fill_seq = 0
        self._funding_seq = 0

    def _prepare_instruments(self, market_data) -> Dict[str, _InstrumentData]:
        out: Dict[str, _InstrumentData] = {}
        for iid, spec in market_data.items():
            bars = spec["bars"]
            funding = spec.get("funding")
            market_type = spec.get("market_type", "usdm_perp")
            if market_type not in SUPPORTED_MARKETS:
                raise ValueError(
                    f"{iid}: market_type {market_type!r} not supported")
            if not isinstance(bars.index, pd.DatetimeIndex):
                raise ValueError(f"{iid}: bars index not DatetimeIndex")
            if bars.index.tz is None:
                raise ValueError(f"{iid}: bars index timezone-naive")
            if bars.index.has_duplicates:
                raise ValueError(f"{iid}: duplicate bar open times")
            if not bars.index.is_monotonic_increasing:
                raise ValueError(f"{iid}: bars not sorted")
            req = {"open", "high", "low", "close", "volume"}
            missing = req - set(bars.columns)
            if missing:
                raise ValueError(f"{iid}: bars missing {sorted(missing)}")
            diffs = bars.index.to_series().diff().dropna()
            delta = diffs.median() if len(diffs) else pd.Timedelta(hours=1)
            close_times = bars.index + delta
            mark_close = pd.Series(bars["close"].values, index=close_times)
            mark_close = mark_close[~mark_close.index.duplicated(
                keep="last")].sort_index()
            out[iid] = _InstrumentData(
                instrument_id=iid, market_type=market_type, bars=bars,
                funding=funding, open_times=pd.DatetimeIndex(bars.index),
                delta=delta, mark_close=mark_close)
        return out

    # ------------------------------------------------------------------
    # Marks / prices
    # ------------------------------------------------------------------
    def _mark_at(self, inst: _InstrumentData, t: pd.Timestamp
                 ) -> Optional[float]:
        s = inst.mark_close
        idx = s.index.searchsorted(t, side="right") - 1
        if idx < 0:
            return None
        return float(s.iloc[idx])

    def _marks_at(self, instruments, t) -> Dict[str, float]:
        marks = {}
        for iid, inst in instruments.items():
            m = self._mark_at(inst, t)
            if m is not None:
                marks[iid] = m
        return marks

    def _open_price_at(self, inst: _InstrumentData, open_time) -> float:
        return float(inst.bars.loc[open_time, "open"])

    # ------------------------------------------------------------------
    # Proposals
    # ------------------------------------------------------------------
    def _schedule_intents(self, intents, instruments
                          ) -> Dict[pd.Timestamp, List[_Scheduled]]:
        """Schedule intents by decision time, deferring delta computation.

        Records rejections for unknown instruments, expired intents and
        invalid spot targets. The signed delta is computed later at
        decision time against the live account.
        """
        by_decision: Dict[pd.Timestamp, List[_Scheduled]] = {}
        for intent in intents:
            inst = instruments.get(intent.instrument_id)
            if inst is None:
                self._rejections.append(RejectedIntent(
                    intent.intent_id, intent.strategy_id,
                    intent.instrument_id, intent.reference_time,
                    "unknown instrument", "instrument",
                    {"instrument_id": intent.instrument_id}))
                continue
            opens = inst.open_times
            pos = opens.searchsorted(intent.reference_time, side="left")
            if pos >= len(opens):
                self._rejections.append(RejectedIntent(
                    intent.intent_id, intent.strategy_id,
                    intent.instrument_id, intent.reference_time,
                    "no bar open at-or-after reference_time",
                    "execution", {}))
                continue
            fill_time = opens[pos]
            ref_price = self._mark_at(inst, intent.reference_time)
            if ref_price is None:
                ref_price = self._open_price_at(inst, fill_time)
            if intent.action in ("close", "flatten"):
                target_qty = 0.0
            elif intent.target_qty is not None:
                target_qty = float(intent.target_qty)
            else:
                target_qty = float(intent.target_notional) / ref_price
            if inst.market_type == MARKET_SPOT and target_qty < -1e-12:
                self._rejections.append(RejectedIntent(
                    intent.intent_id, intent.strategy_id,
                    intent.instrument_id, intent.reference_time,
                    "spot target_qty cannot be negative", "market",
                    {"target_qty": target_qty}))
                continue
            self._proposal_fill_times[intent.intent_id] = fill_time
            by_decision.setdefault(intent.reference_time, []).append(
                _Scheduled(intent, target_qty, ref_price, fill_time))
        return by_decision

    def _materialize_proposals(self, scheduled: List[_Scheduled]
                               ) -> List[Proposal]:
        """Compute signed deltas against the LIVE account at decision time.

        Intents are applied in deterministic ``intent_id`` order. For
        multiple intents targeting the SAME (strategy, instrument) at one
        decision instant, each subsequent intent's delta is computed
        against the running target so they compose correctly rather than
        double-counting against the pre-batch position.
        """
        proposals: List[Proposal] = []
        effective: Dict[Tuple[str, str], float] = {}
        for s in sorted(scheduled, key=lambda x: x.intent.intent_id):
            key = (s.intent.instrument_id, s.intent.strategy_id)
            if key not in effective:
                pos_obj = self.account.position_for(*key)
                effective[key] = pos_obj.signed_qty if pos_obj is not None \
                    else 0.0
            delta = s.target_qty - effective[key]
            effective[key] = s.target_qty
            if abs(delta) < 1e-12:
                continue
            proposals.append(Proposal(s.intent, delta, s.reference_price))
        return proposals

    # ------------------------------------------------------------------
    # Timeline
    # ------------------------------------------------------------------
    def _build_timeline(self, instruments, scheduled_by_decision):
        times = set()
        for t in scheduled_by_decision:
            times.add(t)
        for iid, inst in instruments.items():
            # Bar opens (for fills + dense equity snapshots).
            for ot in inst.open_times:
                times.add(ot)
            if inst.funding is not None and len(inst.funding) > 0:
                for st in inst.funding.index:
                    times.add(st)
        return sorted(times)

    # ------------------------------------------------------------------
    # Processing
    # ------------------------------------------------------------------
    def _process_timeline(self, timeline, instruments,
                          scheduled_by_decision):
        pending_orders: List[Tuple[pd.Timestamp, str, Order]] = []
        funding_by_time: Dict[pd.Timestamp, List[str]] = {}
        for iid, inst in instruments.items():
            if inst.funding is not None and len(inst.funding) > 0:
                for st in inst.funding.index:
                    funding_by_time.setdefault(st, []).append(iid)

        for t in timeline:
            # 1. Decisions at this instant.
            if t in scheduled_by_decision:
                scheduled = scheduled_by_decision[t]
                proposals = self._materialize_proposals(scheduled)
                marks = self._marks_at(instruments, t)
                admitted, decisions = self._admit_batch(
                    proposals, marks, t)
                for d in decisions:
                    if not d.admitted:
                        intent = next(p.intent for p in proposals
                                      if p.intent.intent_id == d.intent_id)
                        self._rejections.append(RejectedIntent(
                            d.intent_id, intent.strategy_id,
                            intent.instrument_id, intent.reference_time,
                            d.reason, d.constraint, d.detail))
                for p in admitted:
                    fill_time = self._proposal_fill_times[p.intent.intent_id]
                    self._order_seq += 1
                    order = Order(
                        order_id=f"o-{self._order_seq:06d}",
                        intent_id=p.intent.intent_id,
                        strategy_id=p.intent.strategy_id,
                        instrument_id=p.intent.instrument_id,
                        delta_qty=p.delta_qty,
                        reference_time=p.intent.reference_time,
                        created_at=t)
                    self._orders.append(order)
                    pending_orders.append((fill_time,
                                           p.intent.instrument_id, order))
            # 2. Fills scheduled at this bar open.
            self._execute_fills_at(t, pending_orders, instruments)
            # 3. Funding settlements at this instant.
            for iid in funding_by_time.get(t, []):
                self._apply_funding(iid, t, instruments)
            # 4. Equity snapshot + breach check.
            self._snapshot(t, instruments)
            self._check_breaches(t, instruments)

        # Safety: flush any fills not yet executed (e.g. fill_time beyond
        # last timeline event). Execute at their scheduled fill_time.
        for ft, iid, order in sorted(pending_orders,
                                     key=lambda x: (x[0], x[1])):
            self._execute_single_fill(ft, iid, order, instruments)
            self._snapshot(ft, instruments)

    def _apply_funding(self, iid, st, instruments):
        inst = instruments[iid]
        rate = self._funding_rate_at(inst, st)
        if rate is None:
            return
        mark = self._mark_at(inst, st)
        if mark is None:
            return
        flow = self.account.apply_funding(iid, rate, mark, st)
        if abs(flow) > 1e-12:
            self._funding_seq += 1
            self._funding_events.append(FundingEvent(
                event_id=f"fe-{self._funding_seq:06d}",
                instrument_id=iid, settlement_time=st,
                funding_rate=rate, mark_price=mark, cash_flow=flow,
                positions_affected=len(
                    self.account.positions_for_instrument(iid))))

    def _funding_rate_at(self, inst: _InstrumentData, st) -> Optional[float]:
        if inst.funding is None or "fundingRate" not in inst.funding.columns:
            return None
        s = inst.funding["fundingRate"]
        idx = s.index.searchsorted(st, side="right") - 1
        if idx < 0:
            return None
        if s.index[idx] == st:
            return float(s.iloc[idx])
        return None

    def _execute_fills_at(self, t, pending_orders, instruments):
        remaining = []
        for ft, iid, order in pending_orders:
            if ft == t:
                self._execute_single_fill(ft, iid, order, instruments)
            else:
                remaining.append((ft, iid, order))
        pending_orders[:] = remaining

    def _execute_single_fill(self, fill_time, iid, order, instruments):
        inst = instruments[iid]
        if fill_time not in inst.open_times:
            return
        open_price = self._open_price_at(inst, fill_time)
        delta = order.delta_qty
        is_buy = delta > 0
        exec_price = self.qe.apply_execution_costs(
            open_price, "long", is_entry=is_buy)
        qty = abs(delta)
        fee_slip = abs(exec_price - open_price) * qty
        pos = self.account.position_for(iid, order.strategy_id)
        market_type = pos.market_type if pos is not None else inst.market_type
        family_id = pos.family_id if pos is not None else ""
        realized = self.account.apply_fill(
            instrument_id=iid, strategy_id=order.strategy_id,
            market_type=market_type, delta_qty=delta,
            exec_price=exec_price, fee_and_slippage=fee_slip,
            ts=fill_time, family_id=family_id)
        side = "buy" if is_buy else "sell"
        self._fill_seq += 1
        self._fills.append(Fill(
            fill_id=f"f-{self._fill_seq:06d}", order_id=order.order_id,
            intent_id=order.intent_id, strategy_id=order.strategy_id,
            instrument_id=iid, family_id=family_id, side=side, qty=qty,
            signed_qty=delta, bar_open_time=fill_time,
            bar_close_time=fill_time + inst.delta,
            mark_price=open_price, exec_price=exec_price,
            fee_and_slippage=fee_slip, realized_pnl=realized,
            funding_at_fill=0.0, market_type=market_type))

    # ------------------------------------------------------------------
    # Admission
    # ------------------------------------------------------------------
    def _policy_sort_key(self, p: Proposal):
        if self.config.admission_policy == "priority":
            return (-p.intent.priority, p.intent.intent_id)
        return (p.intent.intent_id,)

    def _admit_batch(self, proposals, marks, t):
        constraints = self.config.constraints
        # Turnover pre-filter in policy order; reserve notional at admission.
        turn_rejected: List[Proposal] = []
        if constraints.max_turnover_notional is not None:
            remaining = constraints.max_turnover_notional - self._turnover_used
            kept = []
            for p in sorted(proposals, key=self._policy_sort_key):
                notional = abs(p.delta_qty) * p.reference_price
                if notional <= remaining + 1e-9:
                    kept.append(p)
                    remaining -= notional
                else:
                    turn_rejected.append(p)
            proposals = kept
        admitted, decisions = admit(
            self.config.admission_policy, proposals, self.account, marks,
            constraints, self.account.leverage,
            self.config.proportional_scale)
        # Reserve turnover for admitted proposals.
        for p in admitted:
            self._turnover_used += abs(p.delta_qty) * p.reference_price
        # Record turnover rejections.
        for p in turn_rejected:
            self._rejections.append(RejectedIntent(
                p.intent.intent_id, p.intent.strategy_id,
                p.intent.instrument_id, p.intent.reference_time,
                "max_turnover_notional exceeded", "max_turnover_notional",
                {"notional": abs(p.delta_qty) * p.reference_price}))
        return admitted, decisions

    # ------------------------------------------------------------------
    # Snapshots / breaches
    # ------------------------------------------------------------------
    def _snapshot(self, t, instruments):
        marks = self._marks_at(instruments, t)
        self._equity_rows.append(self.account.snapshot(t, marks))

    def _check_breaches(self, t, instruments):
        constraints = self.config.constraints
        marks = self._marks_at(instruments, t)
        equity = self.account.equity(marks)
        margin = self.account.margin_used(marks)
        free = equity - margin
        gross = self.account.gross_exposure(marks)
        lev = gross / equity if equity > 0 else 0.0
        if constraints.min_free_collateral is not None and \
                free < constraints.min_free_collateral - 1e-9:
            self._breaches.append({
                "timestamp": t, "constraint": "min_free_collateral",
                "free_collateral": free,
                "min": constraints.min_free_collateral})
        if constraints.max_leverage is not None and \
                lev > constraints.max_leverage + 1e-9:
            self._breaches.append({
                "timestamp": t, "constraint": "max_leverage",
                "leverage": lev, "limit": constraints.max_leverage})

    # ------------------------------------------------------------------
    # Result
    # ------------------------------------------------------------------
    def _build_result(self, instruments) -> BacktestResult:
        equity_df = pd.DataFrame(self._equity_rows)
        last_ts = equity_df["timestamp"].max() if not equity_df.empty \
            else pd.Timestamp.now(tz="UTC")
        final_marks = self._marks_at(instruments, last_ts)
        fills_df = pd.DataFrame([f.to_dict() for f in self._fills])
        orders_df = pd.DataFrame([o.to_dict() for o in self._orders])
        intents_df = pd.DataFrame([i.to_dict() for i in self._intents_seen])
        rejections_df = pd.DataFrame([r.to_dict() for r in self._rejections])
        funding_df = pd.DataFrame([f.to_dict() for f in self._funding_events])
        positions_df = pd.DataFrame(
            [p.to_dict() for p in self.account.positions.values()])
        breaches_df = pd.DataFrame(self._breaches)

        metrics = self._compute_metrics(equity_df)
        strat_attr = pd.DataFrame(
            self.account.strategy_attribution(final_marks))
        inst_attr = pd.DataFrame(
            self.account.instrument_attribution(final_marks))

        limitations = [
            "event_time_only: historical availability unknown unless "
            "data_mode=availability_aware",
            "next-open market fills only; no limit orders, partial fills "
            "or book-aware execution (WP-12)",
            "linear USDT-margined perpetuals and spot only; inverse, "
            "coin-margined and options unsupported",
            "single USDT collateral; no cross-margin/isolated-margin "
            "distinction",
        ]
        integrity = {"fills": len(self._fills), "orders": len(self._orders),
                     "rejections": len(self._rejections),
                     "equity_snapshots": len(self._equity_rows)}

        return BacktestResult(
            run_id=self.config.run_id, config=self.config,
            equity_curve=equity_df, fills=fills_df, intents=intents_df,
            orders=orders_df, rejections=rejections_df,
            funding_events=funding_df, positions_final=positions_df,
            metrics=metrics, strategy_attribution=strat_attr,
            instrument_attribution=inst_attr,
            constraint_breaches=breaches_df,
            data_mode=self.config.data_mode, limitations=limitations,
            integrity=integrity)

    def _compute_metrics(self, equity_df: pd.DataFrame) -> dict:
        if equity_df.empty or len(equity_df) < 2:
            return {"total_return_pct": 0.0,
                    "final_equity": self.config.initial_capital}
        eq = equity_df.set_index("timestamp")["equity"].sort_index()
        eq = eq[~eq.index.duplicated(keep="last")]
        initial = self.config.initial_capital
        final = float(eq.iloc[-1])
        total_return = (final / initial - 1.0) * 100.0
        running_max = eq.expanding().max()
        dd = (eq - running_max) / running_max
        max_dd = float(abs(dd.min()) * 100.0) if len(dd) else 0.0
        sharpe = calculate_daily_sharpe(eq)
        return {
            "total_return_pct": round(total_return, 4),
            "final_equity": round(final, 4),
            "max_drawdown_pct": round(max_dd, 4),
            "daily_sharpe": round(sharpe, 4),
            "total_fees": round(self.account.fees_paid_total, 4),
            "total_funding": round(self.account.funding_total, 4),
            "realized_pnl": round(self.account.realized_pnl_total, 4),
        }
