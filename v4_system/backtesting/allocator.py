"""Allocation / admission policies for trading intents (WP-07).

WP-07 does NOT implement opportunity ranking (WP-11) or learned
allocation (WP-15). It provides a small, explicit, deterministic
admission layer that decides which candidate intents receive available
capital under configured constraints.

Policies:

- ``explicit`` — intents already carry approved target sizes; each is
  validated independently in deterministic ``intent_id`` order.
- ``priority`` — intents are admitted greedily in ``(priority desc,
  intent_id asc)`` order while constraints allow.
- ``proportional`` — ALL intents in a batch are scaled by a single
  factor so the batch fits constraints; clearly named and explicitly
  selected, never a hidden default.

Every rejection is recorded with the exact constraint and the available
capital/exposure at the time — never silently dropped.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from v4_system.backtesting.constraints import evaluate_proposal
from v4_system.backtesting.models import TradingIntent


@dataclass
class Proposal:
    """An intent plus its computed signed base-unit delta."""
    intent: TradingIntent
    delta_qty: float
    reference_price: float


@dataclass
class AdmissionDecision:
    intent_id: str
    admitted: bool
    admitted_qty: float
    reason: str = ""
    constraint: str = ""
    detail: dict = field(default_factory=dict)


def _sort_key(policy: str, p: Proposal):
    if policy == "priority":
        return (-p.intent.priority, p.intent.intent_id)
    return (p.intent.intent_id,)


def _admit_greedy(proposals: List[Proposal], policy: str, account,
                  marks, constraints, leverage
                  ) -> Tuple[List[Proposal], List[AdmissionDecision]]:
    """Greedy admission: process proposals in policy order, admitting
    each only if the cumulative batch stays within constraints."""
    admitted: List[Proposal] = []
    decisions: List[AdmissionDecision] = []
    batch_delta: Dict[Tuple[str, str], float] = {}
    for p in sorted(proposals, key=lambda x: _sort_key(policy, x)):
        trial = dict(batch_delta)
        key = (p.intent.instrument_id, p.intent.strategy_id)
        trial[key] = trial.get(key, 0.0) + p.delta_qty
        violations = evaluate_proposal(account, marks, constraints,
                                       trial, leverage)
        if violations:
            v = violations[0]
            decisions.append(AdmissionDecision(
                p.intent.intent_id, False, 0.0, v.reason, v.constraint,
                v.detail))
        else:
            batch_delta = trial
            admitted.append(p)
            decisions.append(AdmissionDecision(p.intent.intent_id, True,
                                               p.delta_qty))
    return admitted, decisions


def admit_explicit(proposals, account, marks, constraints, leverage):
    return _admit_greedy(proposals, "explicit", account, marks,
                         constraints, leverage)


def admit_priority(proposals, account, marks, constraints, leverage):
    return _admit_greedy(proposals, "priority", account, marks,
                         constraints, leverage)


def admit_proportional(proposals: List[Proposal], account, marks,
                       constraints, leverage,
                       max_scale: float = 1.0
                       ) -> Tuple[List[Proposal], List[AdmissionDecision]]:
    """Scale ALL proposals by one factor so the batch fits constraints.

    The factor is the largest value on a deterministic grid in
    ``[0, max_scale]`` for which the scaled batch produces no violations.
    If even the smallest grid step violates, all are rejected.
    """
    if not proposals:
        return [], []
    grid = [max_scale * i / 20.0 for i in range(21)]
    best_scale = 0.0
    for scale in grid:
        batch_delta: Dict[Tuple[str, str], float] = {}
        for p in proposals:
            key = (p.intent.instrument_id, p.intent.strategy_id)
            batch_delta[key] = batch_delta.get(key, 0.0) + \
                p.delta_qty * scale
        violations = evaluate_proposal(account, marks, constraints,
                                       batch_delta, leverage)
        if not violations:
            best_scale = scale
        else:
            break
    decisions: List[AdmissionDecision] = []
    if best_scale <= 0.0:
        for p in proposals:
            decisions.append(AdmissionDecision(
                p.intent.intent_id, False, 0.0,
                "proportional scale 0: batch infeasible",
                "proportional", {}))
        return [], decisions
    admitted: List[Proposal] = []
    for p in proposals:
        scaled = p.delta_qty * best_scale
        admitted.append(Proposal(p.intent, scaled, p.reference_price))
        decisions.append(AdmissionDecision(
            p.intent.intent_id, True, scaled, "", "",
            {"scale": best_scale}))
    return admitted, decisions


def admit(policy: str, proposals: List[Proposal], account, marks,
          constraints, leverage, proportional_scale: float = 1.0
          ) -> Tuple[List[Proposal], List[AdmissionDecision]]:
    if policy == "explicit":
        return admit_explicit(proposals, account, marks, constraints,
                              leverage)
    if policy == "priority":
        return admit_priority(proposals, account, marks, constraints,
                              leverage)
    if policy == "proportional":
        return admit_proportional(proposals, account, marks, constraints,
                                  leverage, proportional_scale)
    raise ValueError(f"unknown admission policy {policy!r}")
