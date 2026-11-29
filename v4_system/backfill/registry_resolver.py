"""Mandatory WP-02 Universe Registry resolution for WP-06 backfill.

Every backfill request MUST resolve its selected instrument through the
existing WP-02 Universe Registry before any exchange request can occur.
Registry membership establishes canonical instrument IDENTITY only — it
does NOT establish trading eligibility or historical universe membership.

Resolution rules:
- The canonical registry location is ``config.UNIVERSE_REGISTRY_DIR``.
- An explicit ``registry`` (UniverseRegistry or UniverseStore) or
  ``registry_root`` may be supplied as an override; it is validated the
  same way. It is NOT a bypass.
- If no usable registry is available (no committed manifest), resolution
  fails clearly BEFORE any exchange access.
- The instrument must be registered; a syntactically valid but
  unregistered id is rejected.
- The registered exchange, market_type and native_symbol must match the
  requested canonical id exactly.

No symbol-only lookup, no fallback to exchange metadata, no automatic
instrument registration.
"""
from __future__ import annotations

import os
from typing import Optional

from v4_system.universe.identity import parse_instrument_id
from v4_system.backfill.models import InstrumentSelection, SelectionError


def _default_registry_root() -> str:
    from v4_system.config import UNIVERSE_REGISTRY_DIR
    return UNIVERSE_REGISTRY_DIR


def _store_of(registry):
    """Return the UniverseStore backing ``registry``.

    Accepts a UniverseRegistry (has .store), a UniverseStore (has
    .get_instrument), or None.
    """
    if registry is None:
        return None
    if hasattr(registry, "store") and hasattr(registry.store, "get_instrument"):
        return registry.store
    if hasattr(registry, "get_instrument"):
        return registry
    raise SelectionError(
        f"unsupported registry object {type(registry).__name__!r}; "
        f"expected UniverseRegistry or UniverseStore")


def _open_default_store(registry_root: Optional[str]):
    """Open the canonical (or overridden) registry store for reading.

    Fails clearly if no committed registry manifest exists — a backfill
    must never silently create or use an uninitialized registry.
    """
    from v4_system.universe.store import UniverseStore
    root = registry_root or _default_registry_root()
    manifest = os.path.join(root, "MANIFEST.json")
    if not os.path.exists(manifest):
        raise SelectionError(
            f"universe registry at {root!r} has no committed manifest; "
            f"cannot resolve instrument identity. Initialize and commit "
            f"the WP-02 registry before backfilling.")
    return UniverseStore(root)


def resolve_instrument(instrument_id: str, registry=None,
                       registry_root: Optional[str] = None
                       ) -> InstrumentSelection:
    """Resolve a canonical instrument id through the WP-02 registry.

    Returns an InstrumentSelection with ``registered_in_universe=True``
    and registry metadata. Raises SelectionError on any resolution
    failure. Never falls back to symbol-only lookup.
    """
    if not instrument_id or not isinstance(instrument_id, str):
        raise SelectionError("instrument_id must be a non-empty string")
    instrument_id = instrument_id.strip()

    # Parse the canonical id (WP-02 conventions).
    try:
        exchange, market_type, native_symbol = parse_instrument_id(instrument_id)
    except ValueError as exc:
        raise SelectionError(f"invalid instrument_id {instrument_id!r}: {exc}") from exc
    exchange = exchange.strip().lower()
    market_type = market_type.strip().lower()
    native_symbol = native_symbol.strip().upper()
    canonical_id = f"{exchange}:{market_type}:{native_symbol}"

    # Obtain the registry store (explicit override or canonical default).
    if registry is not None:
        store = _store_of(registry)
    else:
        store = _open_default_store(registry_root)

    # Resolve by canonical id (never symbol-only).
    rec = store.get_instrument(canonical_id)
    if rec is None:
        raise SelectionError(
            f"instrument {canonical_id!r} is not registered in the "
            f"universe registry; backfill requires a registered canonical "
            f"instrument identity")

    # Verify the registered identity matches the requested canonical id
    # field-by-field (defense against inconsistent registry records).
    rec_id = rec.get("instrument_id", "")
    rec_exchange = str(rec.get("exchange", "")).strip().lower()
    rec_market = str(rec.get("market_type", "")).strip().lower()
    rec_symbol = str(rec.get("native_symbol", "")).strip().upper()
    if rec_id != canonical_id:
        raise SelectionError(
            f"registry identity mismatch for {canonical_id!r}: "
            f"record instrument_id {rec_id!r}")
    if rec_exchange != exchange:
        raise SelectionError(
            f"registry exchange mismatch for {canonical_id!r}: "
            f"requested {exchange!r}, registered {rec_exchange!r}")
    if rec_market != market_type:
        raise SelectionError(
            f"registry market_type mismatch for {canonical_id!r}: "
            f"requested {market_type!r}, registered {rec_market!r}")
    if rec_symbol != native_symbol:
        raise SelectionError(
            f"registry native_symbol mismatch for {canonical_id!r}: "
            f"requested {native_symbol!r}, registered {rec_symbol!r}")

    return InstrumentSelection(
        instrument_id=canonical_id,
        exchange=exchange,
        market_type=market_type,
        native_symbol=native_symbol,
        base_asset=str(rec.get("base_asset", "") or ""),
        quote_asset=str(rec.get("quote_asset", "") or ""),
        registered_in_universe=True)
