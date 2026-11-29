"""Portfolio constraint evaluation (WP-07).

Evaluates configured ``ConstraintConfig`` limits against the account
state plus a set of PROPOSED position deltas (the current admission
batch). A constraint that is ``None`` is unconstrained and is reported
as such — the engine never substitutes an aggressive default.

The evaluator is pure: it does not mutate the account. It returns a list
of ``Violation`` records; an empty list means the proposal is feasible.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from v4_system.backtesting.account import PortfolioAccount
from v4_system.backtesting.models import ConstraintConfig


@dataclass(frozen=True)
class Violation:
    constraint: str
    reason: str
    detail: dict

    def to_dict(self) -> dict:
        return {"constraint": self.constraint, "reason": self.reason,
                "detail": dict(self.detail)}


def _effective_positions(account: PortfolioAccount,
                         batch_delta: Dict[Tuple[str, str], float]
                         ) -> Dict[Tuple[str, str], Tuple[float, str]]:
    """Return ``{(iid, sid): (effective_qty, market_type)}`` for every
    position touched by current state or the batch."""
    eff: Dict[Tuple[str, str], Tuple[float, str]] = {}
    for (iid, sid), pos in account.positions.items():
        if pos.is_open:
            eff[(iid, sid)] = (pos.signed_qty, pos.market_type)
    for (iid, sid), d in batch_delta.items():
        cur, mkt = eff.get((iid, sid), (0.0, ""))
        if not mkt:
            pos = account.position_for(iid, sid)
            mkt = pos.market_type if pos is not None else ""
        eff[(iid, sid)] = (cur + d, mkt or "usdm_perp")
    return eff


def evaluate_proposal(account: PortfolioAccount,
                      marks: Dict[str, float],
                      constraints: ConstraintConfig,
                      batch_delta: Dict[Tuple[str, str], float],
                      leverage: float) -> List[Violation]:
    """Check all configured constraints for a proposed batch of deltas.

    ``batch_delta`` maps ``(instrument_id, strategy_id)`` -> signed base
    change. Current positions are overlaid with the batch deltas.
    """
    violations: List[Violation] = []
    eff = _effective_positions(account, batch_delta)

    per_inst_net: Dict[str, float] = {}
    per_inst_gross: Dict[str, float] = {}
    per_strat_gross: Dict[str, float] = {}
    inst_net_qty: Dict[str, float] = {}

    for (iid, sid), (qty, mkt) in eff.items():
        mark = marks.get(iid)
        inst_net_qty[iid] = inst_net_qty.get(iid, 0.0) + qty
        if mark is None or abs(qty) <= 1e-12:
            continue
        notional = abs(qty) * mark
        per_inst_net[iid] = per_inst_net.get(iid, 0.0) + qty * mark
        per_inst_gross[iid] = per_inst_gross.get(iid, 0.0) + notional
        per_strat_gross[sid] = per_strat_gross.get(sid, 0.0) + notional

    open_count = sum(1 for q in inst_net_qty.values() if abs(q) > 1e-12)
    gross = sum(per_inst_gross.values())
    net = sum(per_inst_net.values())
    equity = account.equity(marks)

    if constraints.max_gross_exposure is not None and \
            gross > constraints.max_gross_exposure + 1e-9:
        violations.append(Violation(
            "max_gross_exposure",
            f"gross {gross:.2f} > limit {constraints.max_gross_exposure}",
            {"gross": gross, "limit": constraints.max_gross_exposure}))

    if constraints.max_net_exposure is not None and \
            abs(net) > constraints.max_net_exposure + 1e-9:
        violations.append(Violation(
            "max_net_exposure",
            f"|net| {abs(net):.2f} > limit {constraints.max_net_exposure}",
            {"net": net, "limit": constraints.max_net_exposure}))

    if constraints.max_position_notional is not None:
        for iid, notional in per_inst_gross.items():
            if notional > constraints.max_position_notional + 1e-9:
                violations.append(Violation(
                    "max_position_notional",
                    f"{iid} notional {notional:.2f} > limit "
                    f"{constraints.max_position_notional}",
                    {"instrument_id": iid, "notional": notional,
                     "limit": constraints.max_position_notional}))

    if constraints.max_instrument_concentration is not None and equity > 0:
        for iid, notional in per_inst_gross.items():
            conc = notional / equity
            if conc > constraints.max_instrument_concentration + 1e-9:
                violations.append(Violation(
                    "max_instrument_concentration",
                    f"{iid} concentration {conc:.4f} > limit "
                    f"{constraints.max_instrument_concentration}",
                    {"instrument_id": iid, "concentration": conc,
                     "limit": constraints.max_instrument_concentration}))

    if constraints.max_strategy_exposure is not None:
        for sid, notional in per_strat_gross.items():
            if notional > constraints.max_strategy_exposure + 1e-9:
                violations.append(Violation(
                    "max_strategy_exposure",
                    f"{sid} exposure {notional:.2f} > limit "
                    f"{constraints.max_strategy_exposure}",
                    {"strategy_id": sid, "exposure": notional,
                     "limit": constraints.max_strategy_exposure}))

    if constraints.max_leverage is not None and equity > 0:
        lev = gross / equity
        if lev > constraints.max_leverage + 1e-9:
            violations.append(Violation(
                "max_leverage",
                f"leverage {lev:.4f} > limit {constraints.max_leverage}",
                {"leverage": lev, "limit": constraints.max_leverage}))

    if constraints.max_positions is not None and \
            open_count > constraints.max_positions:
        violations.append(Violation(
            "max_positions",
            f"open positions {open_count} > limit "
            f"{constraints.max_positions}",
            {"open_positions": open_count,
             "limit": constraints.max_positions}))

    margin = _margin_for(eff, marks, leverage)
    free = equity - margin
    if free < constraints.min_free_collateral - 1e-9:
        violations.append(Violation(
            "min_free_collateral",
            f"free collateral {free:.2f} < min "
            f"{constraints.min_free_collateral}",
            {"free_collateral": free,
             "min_free_collateral": constraints.min_free_collateral,
             "equity": equity, "margin_used": margin}))

    return violations


def _margin_for(eff: Dict[Tuple[str, str], Tuple[float, str]],
                marks: Dict[str, float], leverage: float) -> float:
    """Perp margin on aggregate net notional per instrument / leverage."""
    inst_net_qty: Dict[str, float] = {}
    for (iid, sid), (qty, mkt) in eff.items():
        if mkt == "spot":
            continue
        inst_net_qty[iid] = inst_net_qty.get(iid, 0.0) + qty
    total = 0.0
    for iid, qty in inst_net_qty.items():
        mark = marks.get(iid)
        if mark is not None:
            total += abs(qty) * mark
    return total / leverage
