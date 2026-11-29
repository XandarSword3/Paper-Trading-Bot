"""Binance discovery adapter for the universe registry (WP-02).

Fetches instrument metadata from Binance public exchangeInfo endpoints
and normalizes it into registry records + observations.

Supported markets (initial scope):
- ``spot``      — /api/v3/exchangeInfo
- ``usdm_perp`` — /fapi/v1/exchangeInfo, contractType == PERPETUAL only

Design rules:
- ``observed_at`` is the receipt time (when the response reached V4) —
  canonical availability (``available_basis="receipt"``).
- ``source_effective_at`` carries exchange-claimed dates (e.g. fapi
  ``onboardDate``) as metadata ONLY — never used for PIT availability.
- No thresholds are invented here; eligibility is policy-driven.
- Partial failure is explicit: a failed market is recorded in the run's
  ``markets`` map with status "error" and the run status becomes
  "partial" — never a silently complete-looking universe.
- Tests inject fixture clients; no live API calls in tests.
"""
from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Optional

import pandas as pd

from v4_system.data_engine import provenance
from v4_system.data_engine.binance_client import BinanceClient
from v4_system.universe.identity import build_instrument
from v4_system.universe.models import (
    DiscoveryRun, InstrumentObservation, InstrumentRecord,
    normalize_exchange_status,
)

EXCHANGE = "binance"
MARKET_SPOT = "spot"
MARKET_USDM_PERP = "usdm_perp"

_ENDPOINTS = {
    MARKET_SPOT: "/api/v3/exchangeInfo",
    MARKET_USDM_PERP: "/fapi/v1/exchangeInfo",
}

def _ms_to_utc(ms) -> Optional[pd.Timestamp]:
    """Convert an exchange epoch-ms field to a tz-aware UTC Timestamp.

    Returns None for missing/invalid values — never fabricates.
    """
    if ms is None:
        return None
    try:
        return pd.Timestamp(int(ms), unit="ms", tz="UTC")
    except (TypeError, ValueError, OverflowError):
        return None


def _filters_dict(symbol_entry: dict) -> dict:
    return {f.get("filterType"): f for f in symbol_entry.get("filters", [])
            if isinstance(f, dict)}


def _f(filters: dict, key: str, field: str):
    f = filters.get(key)
    return f.get(field) if isinstance(f, dict) else None


def normalize_spot_symbol(s: dict) -> tuple[InstrumentRecord, dict, str]:
    """Normalize one /api/v3/exchangeInfo symbol entry."""
    symbol = str(s.get("symbol") or "").strip()
    base = str(s.get("baseAsset") or "").strip()
    quote = str(s.get("quoteAsset") or "").strip()
    if not symbol or not base or not quote:
        raise ValueError(f"spot symbol entry missing identity fields: {s!r}")
    status_raw = str(s.get("status") or "")
    filters = _filters_dict(s)
    metadata = {
        "exchange": EXCHANGE,
        "market_type": MARKET_SPOT,
        "native_symbol": symbol,
        "base_asset": base,
        "quote_asset": quote,
        "settlement_asset": quote,
        "contract_type": "SPOT",
        "exchange_status_raw": status_raw,
        "is_spot_trading_allowed": s.get("isSpotTradingAllowed"),
        "permissions": s.get("permissions"),
        "filters": {k: v for k, v in filters.items()},
        "tick_size": _f(filters, "PRICE_FILTER", "tickSize"),
        "step_size": _f(filters, "LOT_SIZE", "stepSize"),
        "min_qty": _f(filters, "LOT_SIZE", "minQty"),
        "min_notional": (_f(filters, "NOTIONAL", "minNotional")
                         or _f(filters, "MIN_NOTIONAL", "notional")),
        "base_asset_precision": s.get("baseAssetPrecision"),
        "quote_asset_precision": s.get("quoteAssetPrecision"),
        "permissions_note": "spot permissions are per-symbol flags",
    }
    rec = build_instrument(EXCHANGE, MARKET_SPOT, symbol, base, quote,
                           settlement_asset=quote, contract_type="SPOT")
    return rec, metadata, status_raw


def normalize_usdm_perp_symbol(s: dict) -> Optional[tuple]:
    """Normalize one /fapi/v1/exchangeInfo symbol entry.

    Returns None for non-PERPETUAL contract types (out of WP-02 scope).
    """
    contract_type = str(s.get("contractType") or "")
    if contract_type != "PERPETUAL":
        return None
    symbol = str(s.get("symbol") or "").strip()
    base = str(s.get("baseAsset") or "").strip()
    quote = str(s.get("quoteAsset") or "").strip()
    if not symbol or not base or not quote:
        raise ValueError(f"perp symbol entry missing identity fields: {s!r}")
    status_raw = str(s.get("status") or "")
    filters = _filters_dict(s)
    margin_asset = s.get("marginAsset") or quote
    metadata = {
        "exchange": EXCHANGE,
        "market_type": MARKET_USDM_PERP,
        "native_symbol": symbol,
        "base_asset": base,
        "quote_asset": quote,
        "settlement_asset": margin_asset,
        "contract_type": contract_type,
        "exchange_status_raw": status_raw,
        "onboard_date_ms": s.get("onboardDate"),
        "maint_margin_percent": s.get("maintMarginPercent"),
        "required_margin_percent": s.get("requiredMarginPercent"),
        "liquidation_fee": s.get("liquidationFee"),
        "filters": {k: v for k, v in filters.items()},
        "tick_size": _f(filters, "PRICE_FILTER", "tickSize"),
        "step_size": _f(filters, "LOT_SIZE", "stepSize"),
        "min_qty": _f(filters, "LOT_SIZE", "minQty"),
        "min_notional": _f(filters, "MIN_NOTIONAL", "notional"),
        "base_asset_precision": s.get("baseAssetPrecision"),
        "quote_asset_precision": s.get("quoteAssetPrecision"),
    }
    rec = build_instrument(EXCHANGE, MARKET_USDM_PERP, symbol, base, quote,
                           settlement_asset=margin_asset,
                           contract_type=contract_type)
    return rec, metadata, status_raw, _ms_to_utc(s.get("onboardDate"))


def _metadata_hash(metadata: dict) -> str:
    return hashlib.sha256(
        json.dumps(metadata, sort_keys=True, default=str).encode()
    ).hexdigest()


class BinanceUniverseAdapter:
    """Discovers Binance spot + USDⓈ-M perpetual instruments.

    ``clients`` may inject fixture clients (anything with ``.get(path)``
    returning parsed JSON) keyed by market type; defaults build real
    ``BinanceClient`` instances. ``now`` injects the receipt clock for
    deterministic tests.
    """

    def __init__(self, clients: Optional[dict] = None,
                 now: Optional[Callable[[], pd.Timestamp]] = None):
        self._clients = clients or {}
        self._now = now or (lambda: pd.Timestamp.now(tz="UTC"))

    def _client_for(self, market: str):
        if market in self._clients:
            return self._clients[market]
        if market == MARKET_SPOT:
            return BinanceClient.spot()
        if market == MARKET_USDM_PERP:
            return BinanceClient.futures()
        raise ValueError(f"unsupported market {market!r}")

    def discover(self, markets: Iterable[str] = (MARKET_SPOT,
                                                 MARKET_USDM_PERP),
                 adapter_name: str = "binance-universe-v1") -> tuple:
        """Run discovery; return (DiscoveryRun, records, observations).

        Each market is fetched independently: a failure in one market is
        recorded and does not hide the other's results. ``status`` is
        "complete" only when every requested market succeeded.
        """
        started = self._now()
        run_id = f"run-{started.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
        batch = provenance.new_batch(
            source="binance exchangeInfo", source_type="rest_api",
            endpoint=",".join(_ENDPOINTS[m] for m in markets),
            method="GET", ingested_at=started,
            notes="WP-02 universe discovery")

        market_results: dict[str, dict] = {}
        all_records: list[InstrumentRecord] = []
        all_obs: list[InstrumentObservation] = []
        errors: list[str] = []

        for market in markets:
            endpoint = _ENDPOINTS[market]
            try:
                client = self._client_for(market)
                info = client.get(endpoint)
                symbols = info.get("symbols") if isinstance(info, dict) else None
                if not isinstance(symbols, list):
                    raise ValueError("exchangeInfo response missing 'symbols' list")
                received_at = self._now()
                count = 0
                skipped = 0
                for s in symbols:
                    if not isinstance(s, dict):
                        skipped += 1
                        continue
                    try:
                        if market == MARKET_SPOT:
                            rec, meta, status_raw = normalize_spot_symbol(s)
                            eff = None
                        else:
                            norm = normalize_usdm_perp_symbol(s)
                            if norm is None:
                                skipped += 1
                                continue
                            rec, meta, status_raw, eff = norm
                        obs = InstrumentObservation(
                            instrument_id=rec.instrument_id,
                            observed_at=received_at,
                            exchange_status_raw=status_raw,
                            exchange_status=normalize_exchange_status(status_raw),
                            metadata=meta,
                            metadata_hash=_metadata_hash(meta),
                            source_effective_at=eff,
                            batch_id=batch.batch_id,
                            ingested_at=received_at,
                            available_at=received_at,
                            available_basis="receipt",
                            available_ref=f"{endpoint} receipt")
                        all_records.append(rec)
                        all_obs.append(obs)
                        count += 1
                    except (ValueError, KeyError, TypeError) as exc:
                        # Malformed individual symbol: quarantine, don't
                        # silently drop or crash the whole market.
                        skipped += 1
                        errors.append(f"{market}:{s.get('symbol', '?')}: {exc}")
                market_results[market] = {
                    "status": "ok", "count": count, "skipped": skipped,
                    "endpoint": endpoint}
            except Exception as exc:  # noqa: BLE001 — record, don't hide
                market_results[market] = {
                    "status": "error", "count": 0, "skipped": 0,
                    "endpoint": endpoint, "error": str(exc)}
                errors.append(f"{market}: {exc}")

        finished = self._now()
        n_ok = sum(1 for m in market_results.values() if m["status"] == "ok")
        status = "complete" if n_ok == len(market_results) else (
            "partial" if n_ok > 0 else "failed")
        run = DiscoveryRun(
            run_id=run_id, adapter=adapter_name, started_at=started,
            finished_at=finished, status=status, markets=market_results,
            batch_id=batch.batch_id,
            notes="; ".join(errors) if errors else "")
        return run, all_records, all_obs
