"""Instrument identity for the universe registry (WP-02).

Binance does not expose a permanent numeric instrument identifier, so
the registry uses a documented composite identity:

    instrument_id = "{exchange}:{market_type}:{native_symbol}"

Examples: ``binance:spot:BTCUSDT``, ``binance:usdm_perp:BTCUSDT``.

Rules enforced here:
- BTCUSDT spot and BTCUSDT perpetual are DIFFERENT instruments.
- The same ticker on different exchanges is NEVER conflated.
- Symbols are not assumed globally unique — the exchange+market prefix
  is part of the identity.
- Symbol changes / relistings / contract changes must not silently
  merge instruments: identity is keyed on the native symbol at
  observation time; a changed native symbol is a different instrument
  unless the exchange explicitly maps it (no such mapping exists in
  scope).
"""
from __future__ import annotations

import re

from v4_system.universe.models import InstrumentRecord

# Conservative symbol charset: alphanumerics plus a few separators used
# by exchanges (e.g. BTC-USDT style on some venues). Uppercase-normalized
# by callers; we do NOT silently rewrite case here — validation only.
_SYMBOL_RE = re.compile(r"^[A-Za-z0-9._\-:/]+$")


def make_instrument_id(exchange: str, market_type: str,
                       native_symbol: str) -> str:
    """Build the composite instrument id."""
    return f"{exchange}:{market_type}:{native_symbol}"


def parse_instrument_id(instrument_id: str) -> tuple[str, str, str]:
    """Split a composite id into (exchange, market_type, native_symbol).

    native_symbol may itself contain ':' on exotic venues, so we split
    on the FIRST two separators only.
    """
    parts = instrument_id.split(":", 2)
    if len(parts) != 3 or not all(parts):
        raise ValueError(f"invalid instrument_id {instrument_id!r}")
    return parts[0], parts[1], parts[2]


def validate_symbol(native_symbol: str) -> None:
    if not native_symbol or not _SYMBOL_RE.match(native_symbol):
        raise ValueError(f"invalid native_symbol {native_symbol!r}")


def build_instrument(exchange: str, market_type: str, native_symbol: str,
                     base_asset: str, quote_asset: str,
                     settlement_asset: str = "",
                     contract_type: str = "") -> InstrumentRecord:
    """Construct and validate an InstrumentRecord."""
    for name, val in (("exchange", exchange), ("market_type", market_type),
                      ("native_symbol", native_symbol),
                      ("base_asset", base_asset), ("quote_asset", quote_asset)):
        if not val or not str(val).strip():
            raise ValueError(f"{name} is required")
    validate_symbol(native_symbol)
    exch = exchange.strip().lower()
    mkt = market_type.strip().lower()
    sym = native_symbol.strip().upper()
    rec = InstrumentRecord(
        instrument_id=make_instrument_id(exch, mkt, sym),
        exchange=exch,
        market_type=mkt,
        native_symbol=sym,
        base_asset=base_asset.strip().upper(),
        quote_asset=quote_asset.strip().upper(),
        settlement_asset=(settlement_asset or "").strip().upper(),
        contract_type=(contract_type or "").strip().upper(),
    )
    rec.validate()
    return rec
