"""Eligibility policy model and deterministic evaluator (WP-02).

A policy is an explicit, versioned requirements document. Evaluation is
a pure function of (policy spec, instrument state, caller-supplied
inputs) — no hidden state, no wall-clock, fully reproducible.

Fail-closed rules:
- A requirement whose field cannot be resolved (missing instrument
  attribute AND missing input) makes the decision UNASSESSED — never
  eligible.
- A malformed policy spec is rejected at registration; if one somehow
  reaches evaluation, the decision is POLICY_ERROR.
- No requirement may silently default to a favorable value.

Field resolution order for each requirement's ``field``:
1. Instrument attributes (exchange_status, market_type, native_symbol,
   base_asset, quote_asset, settlement_asset, contract_type,
   exchange, instrument_id).
2. The caller-supplied ``inputs`` mapping (e.g. quote_volume_24h,
   spread_bps, history_days, has_funding_history, has_oi_history,
   has_trade_book_history, has_spot_perp_pair).

This module invents NO thresholds. Policies carry whatever
owner-approved values the registrant supplies; the registry ships with
zero policies, so instruments remain ``unassessed`` until a policy is
explicitly registered.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Optional

from v4_system.universe.models import (
    DECISION_ELIGIBLE, DECISION_INELIGIBLE, DECISION_POLICY_ERROR,
    DECISION_UNASSESSED, SCOPE_GENERAL, EligibilityPolicy,
    normalize_exchange_status,
)

ALLOWED_OPS = frozenset({
    "eq", "ne", "in", "not_in", "gt", "ge", "lt", "le",
    "exists", "not_exists",
})

_INSTRUMENT_FIELDS = frozenset({
    "exchange_status", "exchange_status_raw", "market_type",
    "native_symbol", "base_asset", "quote_asset", "settlement_asset",
    "contract_type", "exchange", "instrument_id",
})


class PolicyError(ValueError):
    """Raised when a policy spec is malformed."""


def validate_policy_spec(spec: dict) -> None:
    """Validate a policy spec; raise PolicyError on any violation."""
    if not isinstance(spec, dict):
        raise PolicyError("policy spec must be a dict")
    reqs = spec.get("requirements")
    if not isinstance(reqs, list):
        raise PolicyError("policy spec requires a 'requirements' list")
    for i, req in enumerate(reqs):
        if not isinstance(req, dict):
            raise PolicyError(f"requirement {i} must be a dict")
        field = req.get("field")
        op = req.get("op")
        if not isinstance(field, str) or not field:
            raise PolicyError(
                f"requirement {i}: 'field' must be a non-empty string")
        if op not in ALLOWED_OPS:
            raise PolicyError(
                f"requirement {i}: op {op!r} not in {sorted(ALLOWED_OPS)}")
        if op in ("eq", "ne", "in", "not_in", "gt", "ge", "lt", "le") \
                and "value" not in req:
            raise PolicyError(f"requirement {i}: op {op!r} requires 'value'")
        if op in ("in", "not_in") and not isinstance(req["value"], list):
            raise PolicyError(
                f"requirement {i}: op {op!r} requires a list value")


def validate_scope(scope: str) -> None:
    """Validate a scope; raise PolicyError on any violation."""
    if scope != SCOPE_GENERAL and (not scope or not isinstance(scope, str)):
        raise PolicyError(f"invalid scope {scope!r}")
    if scope == SCOPE_GENERAL:
        return
    if not scope.replace("_", "").replace("-", "").isalnum():
        raise PolicyError(f"invalid family scope {scope!r}")


def inputs_hash(inputs: dict) -> str:
    """Deterministic hash of the evaluation inputs for reproducibility."""
    return hashlib.sha256(
        json.dumps(inputs, sort_keys=True, default=str).encode()
    ).hexdigest()


def _resolve_field(field: str, instrument: dict, observation: Optional[dict],
                   inputs: dict) -> tuple[bool, Any]:
    """Return (found, value). ``found=False`` means unresolvable."""
    if field in _INSTRUMENT_FIELDS:
        if field == "exchange_status":
            if observation is not None:
                return True, observation.get("exchange_status")
            return True, normalize_exchange_status(None)
        if field == "exchange_status_raw":
            if observation is not None:
                return True, observation.get("exchange_status_raw")
            return True, ""
        return True, instrument.get(field)
    if field in inputs:
        return True, inputs[field]
    return False, None


def _compare(op: str, actual, expected) -> bool:
    if op == "eq":
        return actual == expected
    if op == "ne":
        return actual != expected
    if op == "in":
        return actual in expected
    if op == "not_in":
        return actual not in expected
    if op in ("gt", "ge", "lt", "le"):
        try:
            a = float(actual)
            e = float(expected)
        except (TypeError, ValueError):
            return False
        return {"gt": a > e, "ge": a >= e, "lt": a < e, "le": a <= e}[op]
    raise PolicyError(f"unsupported op {op!r}")


def evaluate_policy(policy: EligibilityPolicy, instrument: dict,
                    observation: Optional[dict], inputs: dict
                    ) -> tuple[str, str, list]:
    """Evaluate ``policy`` against one instrument.

    Returns ``(decision, reason, details)`` where details is a list of
    per-requirement result dicts for audit.
    """
    try:
        validate_policy_spec(policy.spec)
    except PolicyError as exc:
        return DECISION_POLICY_ERROR, f"malformed policy spec: {exc}", []

    details: list = []
    unevaluated: list = []
    failed: list = []

    for req in policy.spec["requirements"]:
        field = req["field"]
        op = req["op"]

        if op == "exists":
            found, _ = _resolve_field(field, instrument, observation, inputs)
            ok = found
            details.append({"field": field, "op": op, "ok": ok})
            if not ok:
                unevaluated.append(field)
            continue

        if op == "not_exists":
            found, _ = _resolve_field(field, instrument, observation, inputs)
            ok = not found
            details.append({"field": field, "op": op, "ok": ok})
            if not ok:
                failed.append(field)
            continue

        found, actual = _resolve_field(field, instrument, observation, inputs)
        if not found:
            details.append({"field": field, "op": op, "ok": None,
                            "missing": True})
            unevaluated.append(field)
            continue

        ok = _compare(op, actual, req["value"])
        details.append({"field": field, "op": op, "ok": ok,
                        "actual": actual, "expected": req["value"]})
        if not ok:
            failed.append(field)

    if unevaluated:
        return (DECISION_UNASSESSED,
                f"missing required inputs/fields: {sorted(set(unevaluated))}",
                details)
    if failed:
        return (DECISION_INELIGIBLE,
                f"failed requirements: {sorted(set(failed))}", details)
    return DECISION_ELIGIBLE, "all requirements satisfied", details
