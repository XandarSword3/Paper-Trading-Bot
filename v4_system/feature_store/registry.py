"""FeatureStore facade — public API for the shared feature store (WP-04).

Wraps the persistence backend (``store.FeatureStore``) with definition /
feature-set registration, deterministic causal computation, materialization
and point-in-time retrieval.

Public surface::

    fs = FeatureStore(root, data_loader=..., universe_registry=...)
    fs.register_definition(fd)
    fs.register_feature_set(fset)
    batch_id = fs.materialize(set_id, version, instrument_ids, timeframe,
                              start, end, data_mode=...)
    result = fs.get_features(set_id, version, instrument_ids, as_of,
                             timeframe, mode=...)

``data_loader`` is a callable ``dataset_name -> DataFrame``; it defaults
to ``v4_system.data_engine.store.load``. Tests inject synthetic loaders.

``universe_registry`` is an optional ``UniverseRegistry`` (WP-02). When
provided, ``instrument_ids`` may be the string ``"universe"`` to select
instruments via ``get_eligible_instruments(as_of, scope, ...)``. Explicit
instrument-id lists are always supported for engineering/testing and are
NOT treated as production-eligible universe membership.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from v4_system.data_engine import pit, store as data_store
from v4_system.feature_store import compute
from v4_system.feature_store.catalog import build_catalog
from v4_system.feature_store.models import (
    DATA_MODE_AVAILABILITY, DATA_MODE_EVENT_TIME, DATA_MODES,
    KIND_CROSS_ASSET, KIND_FUNDING, KIND_OHLCV, PIT_LABEL_AVAILABILITY,
    PIT_LABEL_EVENT_TIME, ComputationError, FeatureDefinition, FeatureSet,
    FeatureSetMember, MaterializationError, MaterializationRecord)
from v4_system.feature_store.store import FeatureStore as _Backend
from v4_system.feature_store.store import _utcnow

# Map universe market_type -> data-engine dataset market token.
_MARKET_MAP = {
    "usdm_perp": "perp",
    "coin_perp": "perp",
    "spot": "spot",
}


def _norm_ts(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _parse_instrument_id(instrument_id: str):
    parts = instrument_id.split(":", 2)
    if len(parts) != 3:
        raise ComputationError(f"invalid instrument_id {instrument_id!r}")
    return parts[0], parts[1], parts[2]


def dataset_name_for(instrument_id: str, timeframe: str,
                     kind: str = KIND_OHLCV) -> str:
    """Convention: ``{native_symbol}_{market}_{timeframe}`` for OHLCV,
    ``{native_symbol}_funding`` for funding."""
    _, market_type, native = _parse_instrument_id(instrument_id)
    market = _MARKET_MAP.get(market_type, market_type)
    if kind == KIND_FUNDING:
        return f"{native}_funding"
    return f"{native}_{market}_{timeframe}"


@dataclass
class FeatureResult:
    """Result of a point-in-time feature query."""
    data: pd.DataFrame
    data_mode: str
    pit_label: str
    batch_id: str
    set_id: str
    set_version: int
    materialized_at: Optional[pd.Timestamp]
    limitations: List[str] = field(default_factory=list)


class FeatureStore:
    def __init__(self, root: str,
                 data_loader: Optional[Callable[[str], pd.DataFrame]] = None,
                 universe_registry=None):
        self.root = root
        self._backend = _Backend(root)
        self._data_loader = data_loader or data_store.load
        self._universe = universe_registry
        self._catalog = build_catalog()

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------
    def register_definition(self, fd: FeatureDefinition) -> None:
        with self._backend.transaction("register_definition",
                                       note=fd.key):
            self._backend.register_definition(fd)

    def register_feature_set(self, fs: FeatureSet) -> None:
        with self._backend.transaction("register_feature_set",
                                       note=fs.key):
            self._backend.register_feature_set(fs)

    def register_catalog(self) -> int:
        """Register all built-in catalog definitions. Returns count."""
        n = 0
        with self._backend.transaction("register_catalog"):
            for fd in self._catalog.values():
                before = len(self._backend._manifest["definitions"])
                self._backend.register_definition(fd)
                if len(self._backend._manifest["definitions"]) > before:
                    n += 1
        return n

    def get_definition(self, feature_id: str,
                       version: Optional[int] = None
                       ) -> Optional[FeatureDefinition]:
        # Prefer persisted registry; fall back to built-in catalog.
        fd = self._backend.get_definition(feature_id, version)
        if fd is not None:
            return fd
        if version is None:
            version = 1
        return self._catalog.get(f"{feature_id}@v{version}")

    def get_feature_set(self, set_id: str,
                        version: Optional[int] = None) -> Optional[FeatureSet]:
        return self._backend.get_feature_set(set_id, version)

    def list_definitions(self) -> list:
        return self._backend.list_definitions()

    def list_feature_sets(self) -> list:
        return self._backend.list_feature_sets()

    def list_materializations(self, set_id: Optional[str] = None) -> list:
        return self._backend.list_materializations(set_id)

    # ------------------------------------------------------------------
    # Instrument resolution
    # ------------------------------------------------------------------
    def _resolve_instruments(self, instrument_ids, universe_as_of=None,
                             scope: str = "general",
                             policy_id: Optional[str] = None,
                             policy_version: Optional[int] = None
                             ) -> List[str]:
        if instrument_ids == "universe":
            if self._universe is None:
                raise ComputationError(
                    "instrument_ids='universe' requires a universe_registry")
            if universe_as_of is None:
                raise ComputationError(
                    "universe selection requires universe_as_of")
            rows = self._universe.get_eligible_instruments(
                universe_as_of, scope=scope, policy_id=policy_id,
                policy_version=policy_version)
            return [r["instrument_id"] for r in rows]
        return list(instrument_ids)

    # ------------------------------------------------------------------
    # Source loading
    # ------------------------------------------------------------------
    def _load_bars(self, instrument_id: str, timeframe: str) -> pd.DataFrame:
        name = dataset_name_for(instrument_id, timeframe, KIND_OHLCV)
        try:
            return self._data_loader(name)
        except Exception as exc:
            raise ComputationError(
                f"cannot load OHLCV bars for {instrument_id} "
                f"({name}): {exc}") from exc

    def _load_funding(self, instrument_id: str) -> Optional[pd.DataFrame]:
        name = dataset_name_for(instrument_id, "", KIND_FUNDING)
        try:
            df = self._data_loader(name)
        except Exception:
            return None
        return df

    # ------------------------------------------------------------------
    # Computation
    # ------------------------------------------------------------------
    def _effective_params(self, fd: FeatureDefinition, set_params: dict,
                          overrides: dict) -> dict:
        params = dict(fd.params)
        params.update(set_params or {})
        params.update(overrides or {})
        return params

    def compute(self, set_id: str, version: Optional[int],
                instrument_ids, timeframe: str,
                start=None, end=None,
                data_mode: str = DATA_MODE_EVENT_TIME,
                universe_as_of=None, scope: str = "general",
                policy_id: Optional[str] = None,
                policy_version: Optional[int] = None,
                param_overrides: Optional[dict] = None,
                as_of=None) -> pd.DataFrame:
        """Compute a feature set for instruments over a range (not persisted).

        Returns a DataFrame indexed by ``decision_time`` with one row per
        (instrument, decision_time) and columns for identity + features.
        """
        if data_mode not in DATA_MODES:
            raise ComputationError(f"unknown data_mode {data_mode!r}")
        fset = self.get_feature_set(set_id, version)
        if fset is None:
            raise ComputationError(f"unknown feature set {set_id!r}")
        defs = self._resolve_definitions(fset)
        instruments = self._resolve_instruments(
            instrument_ids, universe_as_of=universe_as_of, scope=scope,
            policy_id=policy_id, policy_version=policy_version)
        if not instruments:
            return self._empty_frame(fset, timeframe, data_mode)

        # Target OHLCV bars are ALWAYS required: they establish the
        # decision-time grid (observation timeframe) even for funding- or
        # cross-asset-only feature sets.
        need_funding = any(KIND_FUNDING in d.source_kinds for d in defs.values())
        need_cross = any(KIND_CROSS_ASSET in d.source_kinds
                         for d in defs.values())

        # Cross-asset references: collect unique reference_instrument_id.
        ref_ids = set()
        for m in fset.members:
            fd = defs[m.key]
            if KIND_CROSS_ASSET in fd.source_kinds:
                eff = self._effective_params(fd, fset.params,
                                             param_overrides or {})
                rid = eff.get("reference_instrument_id")
                if rid:
                    ref_ids.add(rid)

        frames = []
        for iid in instruments:
            bars = self._load_bars(iid, timeframe)
            funding = self._load_funding(iid) if need_funding else None
            panel = {}
            if need_cross:
                panel[iid] = bars
                for rid in ref_ids:
                    if rid == iid:
                        continue
                    panel[rid] = self._load_bars(rid, timeframe)
            df = self._compute_instrument(
                iid, fset, defs, bars, funding, panel, timeframe,
                start, end, data_mode, as_of, param_overrides or {})
            frames.append(df)

        if not frames:
            return self._empty_frame(fset, timeframe, data_mode)
        out = pd.concat(frames, ignore_index=True)
        return out

    def _resolve_definitions(self, fset: FeatureSet) -> Dict[str, FeatureDefinition]:
        defs = {}
        for m in fset.members:
            fd = self.get_definition(m.feature_id, m.version)
            if fd is None:
                raise ComputationError(
                    f"feature set {fset.key} references unregistered {m.key}")
            defs[m.key] = fd
        return defs

    def _empty_frame(self, fset, timeframe, data_mode) -> pd.DataFrame:
        cols = ["instrument_id", "exchange", "market_type", "native_symbol",
                "decision_time", "timeframe", "data_mode", "set_id",
                "set_version", "schema_hash", "is_warmup",
                "n_features_present"]
        for m in fset.members:
            fd = self.get_definition(m.feature_id, m.version)
            if fd:
                cols.extend(fd.output_fields)
        return pd.DataFrame(columns=cols)

    def _compute_instrument(self, iid, fset, defs, bars, funding, panel,
                            timeframe, start, end, data_mode, as_of,
                            overrides) -> pd.DataFrame:
        exchange, market_type, native = _parse_instrument_id(iid)
        # Determine decision times from bars if OHLCV needed, else from
        # a synthetic range is not possible -> require bars for candle TF.
        if bars is None:
            raise ComputationError(
                f"{iid}: OHLCV bars required to establish decision times")
        bars = self._validate_bars(bars, iid)

        # Availability-aware mode: filter inputs by canonical availability.
        if data_mode == DATA_MODE_AVAILABILITY:
            if as_of is None:
                raise ComputationError(
                    "availability_aware mode requires as_of cutoff")
            bars = pit.apply_cutoff(bars, as_of, timeframe=timeframe,
                                    strict=True)
            if funding is not None:
                funding = pit.apply_cutoff(funding, as_of, timeframe=None,
                                           strict=True)
            for k in list(panel):
                panel[k] = pit.apply_cutoff(panel[k], as_of,
                                            timeframe=timeframe, strict=True)

        delta = pit.CANDLE_DELTA.get(timeframe)
        if delta is None:
            raise ComputationError(f"unsupported candle timeframe {timeframe!r}")
        decision_times = bars.index + delta
        decision_times = pd.DatetimeIndex(decision_times)
        if start is not None:
            decision_times = decision_times[decision_times >= _norm_ts(start)]
        if end is not None:
            decision_times = decision_times[decision_times <= _norm_ts(end)]
        if len(decision_times) == 0:
            return self._empty_instrument_frame(iid, exchange, market_type,
                                                native, fset, defs,
                                                timeframe, data_mode)

        feat_frames = []
        feat_cols = []
        for m in fset.members:
            fd = defs[m.key]
            params = self._effective_params(fd, fset.params, overrides)
            ctx = compute.ComputeContext(
                bars=bars, funding=funding, panel=panel,
                decision_times=decision_times, timeframe=timeframe,
                params=params)
            comp = compute.get_computer(fd.computer)
            raw = comp(ctx)
            # Rename computer output columns positionally to output_fields.
            raw = raw.reset_index(drop=True)
            if len(raw.columns) != len(fd.output_fields):
                raise ComputationError(
                    f"{fd.key}: computer produced {len(raw.columns)} columns, "
                    f"expected {len(fd.output_fields)}")
            raw.columns = list(fd.output_fields)
            feat_frames.append(raw)
            feat_cols.extend(fd.output_fields)

        feats = pd.concat(feat_frames, axis=1)
        feats.index = decision_times

        out = pd.DataFrame(index=decision_times)
        out["instrument_id"] = iid
        out["exchange"] = exchange
        out["market_type"] = market_type
        out["native_symbol"] = native
        out["decision_time"] = decision_times
        out["timeframe"] = timeframe
        out["data_mode"] = data_mode
        out["set_id"] = fset.set_id
        out["set_version"] = fset.version
        out["schema_hash"] = fset.schema_hash(
            {k: defs[k] for k in defs})
        for c in feat_cols:
            out[c] = feats[c].to_numpy()
        # Quality indicators.
        feat_matrix = out[feat_cols]
        out["n_features_present"] = feat_matrix.notna().sum(axis=1).astype(int)
        out["is_warmup"] = feat_matrix.isna().all(axis=1)
        return out.reset_index(drop=True)

    def _empty_instrument_frame(self, iid, exchange, market_type, native,
                                fset, defs, timeframe, data_mode):
        cols = ["instrument_id", "exchange", "market_type", "native_symbol",
                "decision_time", "timeframe", "data_mode", "set_id",
                "set_version", "schema_hash", "is_warmup",
                "n_features_present"]
        for m in fset.members:
            fd = defs.get(m.key)
            if fd:
                cols.extend(fd.output_fields)
        return pd.DataFrame(columns=cols)

    def _validate_bars(self, bars: pd.DataFrame, iid: str) -> pd.DataFrame:
        required = {"open", "high", "low", "close", "volume"}
        missing = required - set(bars.columns)
        if missing:
            raise ComputationError(f"{iid}: bars missing {sorted(missing)}")
        idx = bars.index
        if not isinstance(idx, pd.DatetimeIndex):
            raise ComputationError(f"{iid}: bars index not DatetimeIndex")
        if idx.tz is None:
            raise ComputationError(f"{iid}: bars index timezone-naive")
        if idx.has_duplicates:
            raise ComputationError(f"{iid}: duplicate bar timestamps")
        if not idx.is_monotonic_increasing:
            raise ComputationError(f"{iid}: bars not sorted")
        return bars

    # ------------------------------------------------------------------
    # Materialization
    # ------------------------------------------------------------------
    def materialize(self, set_id: str, version: Optional[int],
                    instrument_ids, timeframe: str,
                    start=None, end=None,
                    data_mode: str = DATA_MODE_EVENT_TIME,
                    universe_as_of=None, scope: str = "general",
                    policy_id: Optional[str] = None,
                    policy_version: Optional[int] = None,
                    param_overrides: Optional[dict] = None,
                    as_of=None, note: str = "") -> str:
        """Compute and persist a feature set as an immutable batch.

        Returns the ``batch_id``. The batch is committed atomically; a
        crash before manifest publication leaves an orphan file, never a
        partially-visible materialization.
        """
        fset = self.get_feature_set(set_id, version)
        if fset is None:
            raise ComputationError(f"unknown feature set {set_id!r}")
        df = self.compute(
            set_id, version, instrument_ids, timeframe, start, end,
            data_mode=data_mode, universe_as_of=universe_as_of, scope=scope,
            policy_id=policy_id, policy_version=policy_version,
            param_overrides=param_overrides, as_of=as_of)
        if len(df) == 0:
            raise ComputationError("materialization produced zero rows")

        batch_id = f"f-{_utcnow().strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
        rel_path = f"batches/{batch_id}.parquet"
        # Resolve instruments actually present for lineage.
        instruments = tuple(sorted(df["instrument_id"].unique())) \
            if "instrument_id" in df.columns else ()
        lineage = {
            "set_id": fset.set_id, "set_version": fset.version,
            "member_keys": list(fset.member_keys),
            "timeframe": timeframe,
            "data_mode": data_mode,
            "instruments": list(instruments),
            "start": str(start), "end": str(end),
            "as_of": str(as_of) if as_of is not None else None,
            "universe_as_of": str(universe_as_of)
            if universe_as_of is not None else None,
            "scope": scope,
            "param_overrides": dict(param_overrides or {}),
            "input_range": [str(df["decision_time"].min()),
                            str(df["decision_time"].max())]
            if len(df) else None,
        }
        rec = MaterializationRecord(
            batch_id=batch_id, set_id=fset.set_id, set_version=fset.version,
            schema_hash=fset.schema_hash(self._all_definitions()),
            data_mode=data_mode, timeframe=timeframe,
            instruments=instruments, materialized_at=pd.Timestamp.now(tz="UTC"),
            path=rel_path, rows=len(df), sha256="",
            lineage=lineage, operation="materialize", note=note)
        with self._backend.transaction("materialize", note=note or batch_id):
            self._backend.commit_materialization(df, rec)
        return batch_id

    def _all_definitions(self) -> Dict[str, FeatureDefinition]:
        defs = {fd.key: fd for fd in self._backend.list_definitions()}
        defs.update(self._catalog)
        return defs

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------
    def get_features(self, set_id: str, version: Optional[int],
                     instrument_ids, as_of, timeframe: str,
                     mode: str = DATA_MODE_EVENT_TIME,
                     scope: str = "general") -> FeatureResult:
        """Point-in-time feature retrieval.

        Returns the latest committed materialization for ``set_id`` at
        ``timeframe`` covering the requested instruments, filtered to
        ``decision_time <= as_of``.

        Modes:
        - ``event_time_only``: returns rows from any materialization,
          labeled event-time-only (no strict-PIT availability claim).
        - ``availability_aware``: returns rows ONLY from materializations
          computed in availability-aware mode; otherwise returns empty
          with an explanatory limitation (fail closed). Derived-feature
          canonical availability is NOT established by WP-04.
        """
        if mode not in DATA_MODES:
            raise ComputationError(f"unknown mode {mode!r}")
        as_of = pit.normalize_as_of(as_of)
        instruments = self._resolve_instruments(
            instrument_ids, universe_as_of=None, scope=scope) \
            if instrument_ids != "universe" else None
        if instrument_ids == "universe":
            raise ComputationError(
                "get_features does not support universe selection; pass "
                "explicit instrument_ids")

        # Find candidate materializations for this set + timeframe.
        candidates = [r for r in self._backend.list_materializations(set_id)
                      if r.timeframe == timeframe
                      and (version is None or r.set_version == version)]
        if not candidates:
            return FeatureResult(
                data=self._empty_result_frame(), data_mode=mode,
                pit_label=PIT_LABEL_EVENT_TIME if mode == DATA_MODE_EVENT_TIME
                else PIT_LABEL_AVAILABILITY,
                batch_id="", set_id=set_id, set_version=version or 0,
                materialized_at=None,
                limitations=["no committed materialization found"])

        # Pick the latest materialization that covers ALL requested
        # instruments (or the latest overall if instruments is None).
        chosen = None
        for rec in reversed(candidates):
            if instruments is None or set(instruments).issubset(
                    set(rec.instruments)):
                chosen = rec
                break
        if chosen is None:
            return FeatureResult(
                data=self._empty_result_frame(), data_mode=mode,
                pit_label=PIT_LABEL_EVENT_TIME, batch_id="",
                set_id=set_id, set_version=version or 0,
                materialized_at=None,
                limitations=["no materialization covers requested instruments"])

        df = self._backend.load_materialization(chosen.batch_id)
        # PIT filter: decision_time <= as_of.
        df = df[pd.to_datetime(df["decision_time"], utc=True) <= as_of]
        if instruments is not None:
            df = df[df["instrument_id"].isin(instruments)]

        limitations = []
        pit_label = PIT_LABEL_EVENT_TIME
        if mode == DATA_MODE_AVAILABILITY:
            if chosen.data_mode != DATA_MODE_AVAILABILITY:
                # Fail closed: event-time-only materialization cannot
                # satisfy an availability-aware query.
                df = df.iloc[0:0]
                limitations.append(
                    "materialization was computed in event_time_only mode; "
                    "availability-aware query returns no rows (fail closed)")
            else:
                pit_label = PIT_LABEL_AVAILABILITY
                limitations.append(
                    "derived-feature canonical availability is NOT "
                    "established; rows reflect availability-aware INPUTS "
                    "only")
        else:
            limitations.append(
                "event-time-only result; historical availability unknown")

        return FeatureResult(
            data=df.reset_index(drop=True), data_mode=mode,
            pit_label=pit_label, batch_id=chosen.batch_id,
            set_id=chosen.set_id, set_version=chosen.set_version,
            materialized_at=chosen.materialized_at,
            limitations=limitations)

    def _empty_result_frame(self) -> pd.DataFrame:
        return pd.DataFrame()

    # ------------------------------------------------------------------
    # Integrity
    # ------------------------------------------------------------------
    def verify_integrity(self) -> dict:
        return self._backend.verify_integrity()

    def cleanup_orphans(self) -> list:
        return self._backend.cleanup_orphans()

    def orphaned_files(self) -> list:
        return self._backend.orphaned_files()

    def close(self) -> None:
        self._backend.close()

    def __enter__(self) -> "FeatureStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
