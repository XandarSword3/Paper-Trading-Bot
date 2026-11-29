"""Live recorder for Binance liquidations + order book, and Bybit liquidations.

Purpose
-------
``research/new_edge/FINDINGS.md`` lists "no historical liquidations / order
book" as the data gap that blocks several hypotheses. Binance only *pushes*
these over WebSocket — there is no historical endpoint — so the only way to
get them is to record them live, starting now.

Streams recorded
----------------
* ``binance_liquidations`` — ``!forceOrder@arr`` on
  ``wss://fstream.binance.com/market/ws``. **SAMPLED**: Binance pushes at most
  the largest liquidation per symbol per second, so this is NOT the complete
  liquidation flow. Every row carries ``sampled=true``.
* ``binance_bookticker`` — ``btcusdt/ethusdt/solusdt@bookTicker`` on
  ``wss://fstream.binance.com/public/stream`` (top-of-book; full depth diffs
  are a later upgrade).
* ``bybit_liquidations`` — ``allLiquidation`` on
  ``wss://stream.bybit.com/v5/public/linear``. Bybit pushes every liquidation
  (fuller coverage than Binance's sampled feed), stored separately so the two
  sources are never mixed.

Durability
----------
* Messages are buffered and flushed every ``--flush-seconds`` (default 60) to
  one JSONL file per stream per minute, written via tmp-file + ``os.replace``
  (atomic — a crash never leaves a half-written file).
* Every disconnect/reconnect is appended to ``gaps.jsonl`` with the gap
  duration, so missing data is always visible instead of silent.
* On startup the recorder prints the last recorded timestamp per stream so a
  restart gap is obvious.

Usage
-----
Run forever::

    python -m v4_system.data_engine.live_recorder

One-hour self-test with a forced disconnect at the 15-minute mark::

    python -m v4_system.data_engine.live_recorder --duration 3600 --self-test
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import shutil
import struct
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import websocket

try:
    import msvcrt  # Windows byte-range lock (auto-released on process death)
except ImportError:  # pragma: no cover - non-Windows fallback
    msvcrt = None
try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None

logger = logging.getLogger("live_recorder")

V4_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = V4_ROOT / "data" / "live"

# Per-process session identity: every record written by this run carries
# it, so downstream provenance can group observations by recorder session
# (one AcquisitionBatch per session per stream).
SESSION_ID = uuid.uuid4().hex[:12]
RECORDER_SCHEMA_VERSION = 1
PROCESS_STARTED_AT: datetime | None = None  # set in main()

# Minimum free disk space required before a flush is attempted.
MIN_FREE_BYTES = 256 * 1024 * 1024  # 256 MiB


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.isoformat(timespec="milliseconds")


class InstanceLock:
    """Singleton guard: at most one recorder process per data directory.

    Uses an OS-level byte-range lock on ``<data_dir>/_state/recorder.lock``.
    The lock is held by the open file handle and released automatically by
    the OS if the process crashes — no stale-lock cleanup is ever needed.
    A second recorder started against the same data dir fails fast instead
    of silently becoming a duplicate writer.
    """

    def __init__(self, data_dir: Path):
        self.path = data_dir / "_state" / "recorder.lock"
        self._fh = None

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(self.path, "a+b")
        try:
            if msvcrt is not None:
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            elif fcntl is not None:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            else:  # pragma: no cover - no locking primitive available
                logger.warning("no file-lock primitive; singleton not enforced")
        except (OSError, IOError) as exc:
            fh.close()
            raise RuntimeError(
                f"another recorder instance holds the lock for {self.path} "
                f"({exc}); refusing to start a duplicate writer") from exc
        fh.seek(0)
        fh.truncate()
        fh.write(f"pid={os.getpid()} session={SESSION_ID} "
                 f"started={_iso(_utcnow())}\n".encode("utf-8"))
        fh.flush()
        self._fh = fh  # keep open for the process lifetime

    def release(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            except OSError:
                pass
            self._fh = None

    def __enter__(self) -> "InstanceLock":
        self.acquire()
        return self

    def __exit__(self, *exc) -> None:
        self.release()


def clock_health(timeout: float = 5.0) -> dict:
    """Best-effort Windows time-sync status via ``w32tm /query /status``.

    Returns a machine-readable record. When the status cannot be
    established the limitation is recorded honestly — no confidence
    score is fabricated. Never modifies system time configuration.
    """
    rec = {"checked_at": _iso(_utcnow()), "source": "w32tm",
           "status": "unavailable", "detail": None}
    try:
        out = subprocess.run(
            ["w32tm", "/query", "/status"],
            capture_output=True, text=True, timeout=timeout)
        text = out.stdout or ""
        fields = {}
        for line in text.splitlines():
            if ":" in line:
                k, _, v = line.partition(":")
                fields[k.strip().lower()] = v.strip()
        rec["status"] = "ok" if out.returncode == 0 else "error"
        rec["detail"] = {
            "source": fields.get("source"),
            "last_successful_sync": fields.get("last successful sync time"),
            "stratum": fields.get("stratum"),
            "poll_interval": fields.get("poll interval"),
        }
    except Exception as exc:  # noqa: BLE001
        rec["detail"] = f"{type(exc).__name__}: {exc}"
    return rec


def _write_clock_health(data_dir: Path) -> None:
    path = data_dir / "_state" / "clock.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(clock_health()), encoding="utf-8")
    os.replace(tmp, path)


CLOCK_REFRESH_SECONDS = 900.0  # well under the watchdog's 2h stale limit


def _clock_refresher(data_dir: Path, stop: threading.Event) -> None:
    """Periodically refresh _state/clock.json while the recorder runs.

    clock.json is a LIVE health record, not a startup snapshot: the
    watchdog alerts when checked_at is older than 2h, so a healthy
    long-running recorder must keep it fresh. Refresh failures are logged
    and retried on the next cycle — they never affect recording.
    """
    while not stop.wait(CLOCK_REFRESH_SECONDS):
        try:
            _write_clock_health(data_dir)
        except Exception as exc:  # noqa: BLE001
            logger.warning("clock health refresh failed: %s", exc)


BINANCE_LIQ_URL = "wss://fstream.binance.com/market/ws/!forceOrder@arr"
BINANCE_BOOK_URL = (
    "wss://fstream.binance.com/public/stream?streams="
    "btcusdt@bookTicker/ethusdt@bookTicker/solusdt@bookTicker"
)
BYBIT_LIQ_URL = "wss://stream.bybit.com/v5/public/linear"
# Bybit has no all-symbol liquidation topic; subscribe per symbol.
BYBIT_SUBSCRIBE = json.dumps({"op": "subscribe", "args": [
    "allLiquidation.BTCUSDT", "allLiquidation.ETHUSDT", "allLiquidation.SOLUSDT",
]})
BYBIT_PING = json.dumps({"op": "ping"})

RECONNECT_BASE_DELAY = 1.0
RECONNECT_MAX_DELAY = 60.0


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.isoformat(timespec="milliseconds")


class StreamRecorder:
    """One WebSocket stream: reconnect loop, gap log, atomic minute files."""

    def __init__(self, name: str, url: str, parse, subscribe_msg: str | None = None,
                 flush_seconds: float = 60.0, sample_seconds: float | None = None,
                 sample_key=None, ping_msg: str | None = None,
                 ping_interval: float = 20.0,
                 staleness_timeout: float | None = None,
                 ws_ping_interval: float | None = None,
                 ws_ping_timeout: float | None = None,
                 ws_recv_timeout: float = 5.0,
                 backoff_initial: float = RECONNECT_BASE_DELAY,
                 backoff_max: float = RECONNECT_MAX_DELAY,
                 healthy_reset_seconds: float = 300.0,
                 backoff_reset_seconds: float | None = None,
                 require_data_for_reset: bool = False,
                 track_health: bool = False) -> None:
        self.name = name
        self.url = url
        self.parse = parse            # raw json dict -> list[dict]
        self.subscribe_msg = subscribe_msg
        self.ping_msg = ping_msg      # app-level keepalive (Bybit requires it)
        self.ping_interval = ping_interval
        self.staleness_timeout = staleness_timeout  # None = quiet is normal
        # Protocol-level ping/pong (websocket-client has no built-in keepalive:
        # create_connection ignores ping_interval/ping_timeout).
        self.ws_ping_interval = ws_ping_interval
        self.ws_ping_timeout = ws_ping_timeout
        self.ws_recv_timeout = ws_recv_timeout
        self._last_pong_mono: float | None = None
        self.flush_seconds = flush_seconds
        self.sample_seconds = sample_seconds
        self.sample_key = sample_key  # rec -> hashable key for sampling
        self._last_emit: dict = {}
        self._last_flush_mono = time.monotonic()  # monotonic elapsed clock
        self.buffer: list[dict] = []
        self.buffer_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.msg_count = 0
        self.last_msg_ts: float | None = None
        self._forced_disconnect_at: float | None = None
        self._pending_gap_start: datetime | None = None
        self._pending_disconnect: datetime | None = None
        self._last_close: dict | None = None
        self._last_error: str | None = None
        self._flush_seq = 0
        self._subscribe_failures = 0
        # Reconnect backoff state. A successful handshake does NOT reset
        # this; only a connection that stays up for backoff_reset_seconds
        # (and, when require_data_for_reset, actually receives data) does.
        # backoff_reset_seconds is deliberately separate from
        # healthy_reset_seconds: health confirmation can demand a long
        # streak while backoff only needs proof the link is usable again.
        self.backoff_initial = backoff_initial
        self.backoff_max = backoff_max
        self.healthy_reset_seconds = healthy_reset_seconds
        self.backoff_reset_seconds = (backoff_reset_seconds
                                      if backoff_reset_seconds is not None
                                      else healthy_reset_seconds)
        self.require_data_for_reset = require_data_for_reset
        self._backoff_failures = 0
        # Health tracking (opt-in via track_health): a stream is UNHEALTHY
        # from the first failure (recv error, stale timeout, close frame,
        # connect failure) until it has received data continuously for
        # healthy_reset_seconds. A handshake alone or a single message never
        # clears this. Only high-frequency streams (bookTicker) enable it:
        # quiet-by-nature feeds (liquidations) cannot prove health from data.
        self.track_health = track_health
        self._streak_start_mono: float | None = None
        self._confirmed_healthy = False
        self._unhealthy_since: str | None = None
        # Set by _record_attempt_outcome once the current connection attempt
        # has been counted in the backoff state; lets the run-loop exception
        # handler avoid double-counting the same attempt.
        self._outcome_counted = False

    # -- storage ---------------------------------------------------------
    def _flush_key(self) -> str:
        # Unique per flush: timestamp + per-recorder sequence. The clock alone
        # is NOT enough — Windows clock granularity (~15.6ms) can hand out the
        # same microsecond twice, which would overwrite a data file.
        self._flush_seq += 1
        return (f"{_utcnow().strftime('%Y-%m-%d/%H-%M-%S-%f')}"
                f"-{self._flush_seq:06d}")

    def _flush(self) -> None:
        with self.buffer_lock:
            records = list(self.buffer)
            self.buffer = []
        if not records:
            # No data to write; still persist liveness for the watchdog.
            self._persist_state()
            return
        # Disk-space guard: refuse to write when free space is below the
        # safety margin rather than filling the disk silently.
        try:
            free = shutil.disk_usage(DATA_DIR).free
        except OSError:
            free = None
        if free is not None and free < MIN_FREE_BYTES:
            with self.buffer_lock:
                self.buffer = records + self.buffer  # never lose rows
            self._last_error = (f"disk space low: {free / 1e9:.1f} GB free "
                                f"(< {MIN_FREE_BYTES / 1e9:.1f} GB required)")
            self._mark_unhealthy("disk space low")
            logger.error("%s: %s — flush deferred, records retained",
                         self.name, self._last_error)
            self._persist_state()
            return
        flush_key = self._flush_key()
        out_dir = DATA_DIR / self.name
        final = out_dir / f"{flush_key}.jsonl"
        final.parent.mkdir(parents=True, exist_ok=True)
        tmp = final.with_suffix(".jsonl.tmp")
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                for rec in records:
                    fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, final)
        except Exception as exc:  # noqa: BLE001 — never lose acknowledged rows
            # Restore the records to the FRONT of the buffer so the next
            # flush retries them; record the persistence failure.
            with self.buffer_lock:
                self.buffer = records + self.buffer
            self._last_error = f"persist error: {type(exc).__name__}: {exc}"
            self._mark_unhealthy("persist error")
            logger.exception("%s: flush failed, %d records requeued: %s",
                             self.name, len(records), exc)
            self._persist_state()
            return
        # State is saved only AFTER the data write succeeded.
        self._persist_state()
        logger.debug("%s: flushed %d records -> %s", self.name, len(records), final)

    def _state_path(self) -> Path:
        return DATA_DIR / "_state" / f"{self.name}.json"

    def _persist_state(self) -> None:
        """Persist last-message time (and any error) so restarts/crashes and
        subscribe rejections are visible to the watchdog."""
        if (self.last_msg_ts is None and not self._last_error
                and not self._unhealthy_since):
            return
        path = self._state_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "last_msg_ts": (_iso(datetime.fromtimestamp(self.last_msg_ts, tz=timezone.utc))
                            if self.last_msg_ts is not None else None),
            "updated": _iso(_utcnow()),
            "healthy": self._confirmed_healthy,
        }
        if self._last_error:
            state["error"] = self._last_error
        if self._unhealthy_since:
            state["unhealthy_since"] = self._unhealthy_since
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state), encoding="utf-8")
        os.replace(tmp, path)

    def _report_startup(self) -> None:
        """Log the last recorded message time (docstring startup claim)."""
        path = self._state_path()
        if not path.exists():
            logger.info("%s: no previous state (first run)", self.name)
            return
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
            if state.get("last_msg_ts") is None:
                logger.info("%s: previous state has no messages yet (error: %s)",
                            self.name, state.get("error", "none"))
                return
            last = datetime.fromisoformat(state["last_msg_ts"])
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s: unreadable state file: %s", self.name, exc)
            return
        age = (_utcnow() - last).total_seconds()
        logger.info("%s: last recorded message at %s (%.0fs ago)",
                    self.name, state["last_msg_ts"], age)
        # Any restart gap is logged, however short.
        self._log_gap(last, _utcnow(), "restart_or_crash")

    def _sample_emit(self, rec: dict) -> bool:
        """Sample at most once per clock bucket per key; append to buffer.

        Returns True if the record was emitted. Clock-second buckets mean
        bookTicker yields exactly one row per symbol per clock second.
        """
        if not (self.sample_seconds and self.sample_key):
            with self.buffer_lock:
                self.buffer.append(rec)
            return True
        key = self.sample_key(rec)
        bucket = int(time.time() // self.sample_seconds)
        with self.buffer_lock:
            if self._last_emit.get(key) == bucket:
                return False
            self._last_emit[key] = bucket
            self.buffer.append(rec)
        return True

    def _maybe_flush(self) -> None:
        # Monotonic clock for elapsed-time logic (immune to wall-clock
        # adjustments); _recv_ts remains the wall-clock receipt time.
        if time.monotonic() - self._last_flush_mono >= self.flush_seconds:
            self._flush()
            self._last_flush_mono = time.monotonic()

    def _log_gap(self, gap_start: datetime, gap_end: datetime, reason: str,
                 details: dict | None = None) -> None:
        gaps_dir = DATA_DIR / "_gaps"
        gaps_dir.mkdir(parents=True, exist_ok=True)
        rec = {
            "stream": self.name,
            "gap_start": _iso(gap_start),
            "gap_end": _iso(gap_end),
            "seconds": round((gap_end - gap_start).total_seconds(), 3),
            "reason": reason,
        }
        if details:
            rec.update(details)
        path = gaps_dir / f"{_utcnow().strftime('%Y-%m-%d')}.jsonl"
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        logger.warning("%s: GAP %.1fs (%s) %s -> %s", self.name, rec["seconds"],
                       reason, rec["gap_start"], rec["gap_end"])

    def _mark_unhealthy(self, reason: str) -> None:
        """Record a health failure. Cleared only after healthy_reset_seconds
        of continuous connected data ingestion (see _note_message)."""
        if not self.track_health:
            return
        if self._unhealthy_since is None:
            self._unhealthy_since = _iso(_utcnow())
            logger.info("%s: marked unhealthy (%s)", self.name, reason)
        self._streak_start_mono = None
        self._confirmed_healthy = False

    def _note_message(self) -> None:
        """Called on every received data message. Builds the continuous
        healthy-ingestion streak; confirms health after healthy_reset_seconds."""
        if not self.track_health:
            return
        now = time.monotonic()
        if self._streak_start_mono is None:
            self._streak_start_mono = now
        if (not self._confirmed_healthy
                and now - self._streak_start_mono >= self.healthy_reset_seconds):
            self._confirmed_healthy = True
            self._unhealthy_since = None
            logger.info("%s: healthy for %.0fs, health incident cleared",
                        self.name, self.healthy_reset_seconds)

    def _next_delay(self) -> float:
        """Exponential backoff with ±25% jitter and a HARD cap.

        failures=1 (first failure) -> initial; each further failure doubles.
        The exponent is capped so 2**exp can never overflow (failures=1025
        used to raise OverflowError and kill the stream thread). The
        jittered delay is clamped so it can never exceed backoff_max.
        """
        exp = min(max(0, self._backoff_failures - 1), 30)
        base = min(self.backoff_initial * (2 ** exp), self.backoff_max)
        jittered = base * (0.75 + 0.5 * random.random())
        return min(jittered, self.backoff_max)

    def _record_attempt_outcome(self, conn_start_mono: float | None,
                                msg_count_at_connect: int) -> None:
        """Update backoff after a connection attempt ends.

        Only a genuinely stable connection (up for backoff_reset_seconds
        and, if required, having received data) resets the failure counter.
        A handshake that drops after seconds counts as a failure.
        """
        if conn_start_mono is None:
            self._backoff_failures += 1  # handshake never completed
            self._outcome_counted = True
            return
        uptime = time.monotonic() - conn_start_mono
        got_data = self.msg_count > msg_count_at_connect
        if uptime >= self.backoff_reset_seconds and (
                got_data or not self.require_data_for_reset):
            if self._backoff_failures:
                logger.info("%s: connection stable for %.0fs, backoff reset",
                            self.name, uptime)
            self._backoff_failures = 0
        else:
            self._backoff_failures += 1
        self._outcome_counted = True

    # -- main loop -------------------------------------------------------
    def run(self, duration: float | None = None, self_test: bool = False) -> None:
        try:
            self._report_startup()
        except Exception as exc:  # noqa: BLE001
            logger.exception("%s: startup report failed: %s", self.name, exc)
        deadline = time.time() + duration if duration else None
        if self_test and duration:
            self._forced_disconnect_at = time.time() + duration * 0.25
        while not self.stop_event.is_set():
            if deadline and time.time() >= deadline:
                break
            try:
                self._run_iteration(deadline)
            except Exception as exc:  # noqa: BLE001 — never end the thread
                logger.exception("%s: unexpected error in run loop: %s",
                                 self.name, exc)
                try:
                    # An escaped exception is a stream failure: record it in
                    # health/error state and count it toward backoff exactly
                    # once (skip if this attempt was already counted).
                    self._last_error = f"{type(exc).__name__}: {exc}"
                    self._mark_unhealthy("unexpected error")
                    if not self._outcome_counted:
                        self._backoff_failures += 1
                        self._outcome_counted = True
                    self._persist_state()
                    delay = self._next_delay()
                except Exception:  # noqa: BLE001 — handler must not kill thread
                    logger.exception("%s: error handler failed", self.name)
                    delay = 1.0
                time.sleep(delay)
        try:
            self._flush()
        except Exception as exc:  # noqa: BLE001
            logger.exception("%s: final flush failed: %s", self.name, exc)

    def _run_iteration(self, deadline: float | None) -> None:
            self._outcome_counted = False
            attempt_start = _utcnow()
            conn_start_mono: float | None = None
            msg_count_at_connect = self.msg_count
            connected = False
            try:
                ws = websocket.create_connection(self.url, timeout=20)
                ws.settimeout(self.ws_recv_timeout)
                if self.subscribe_msg:
                    ws.send(self.subscribe_msg)
                connected = True
                conn_start_mono = time.monotonic()
                logger.info("%s: connected to %s", self.name, self.url)
                if self._pending_gap_start is not None:
                    gap_end = _utcnow()
                    if (gap_end - self._pending_gap_start).total_seconds() > 1.0:
                        details = {}
                        if self._last_close:
                            details["close_code"] = self._last_close.get("code")
                            details["close_reason"] = self._last_close.get("reason")
                        if self._last_error:
                            details["error"] = self._last_error
                        # gap_start/gap_end span last-message -> reconnect
                        # (the true no-data window). disconnected_at records
                        # when the socket actually died, so quiet feeds are
                        # not mislabeled as disconnected for hours.
                        if self._pending_disconnect is not None:
                            details["disconnected_at"] = _iso(self._pending_disconnect)
                        if self.last_msg_ts is not None:
                            details["last_msg_ts"] = _iso(datetime.fromtimestamp(
                                self.last_msg_ts, tz=timezone.utc))
                        self._log_gap(self._pending_gap_start, gap_end, "disconnect",
                                      details or None)
                    self._pending_gap_start = None
                    self._pending_disconnect = None
                    self._last_close = None
                    self._last_error = None
                self._last_pong_mono = time.monotonic()  # grace after connect
                pinger_stop = threading.Event()
                pinger = None
                if self.ping_msg:
                    pinger = threading.Thread(
                        target=self._ping_loop, args=(ws, pinger_stop),
                        name=f"{self.name}-ping", daemon=True)
                    pinger.start()
                ws_pinger_stop = threading.Event()
                ws_pinger = None
                if self.ws_ping_interval:
                    ws_pinger = threading.Thread(
                        target=self._ws_ping_loop, args=(ws, ws_pinger_stop),
                        name=f"{self.name}-ws-ping", daemon=True)
                    ws_pinger.start()
                try:
                    self._receive_loop(ws, deadline)
                finally:
                    # A connection has ended: the healthy streak cannot span
                    # reconnects. _confirmed_healthy is only cleared by
                    # _mark_unhealthy (a real failure), not by a clean exit.
                    self._streak_start_mono = None
                    pinger_stop.set()
                    ws_pinger_stop.set()
                    if pinger:
                        pinger.join(timeout=2)
                    if ws_pinger:
                        ws_pinger.join(timeout=2)
            except Exception as exc:  # noqa: BLE001
                self._mark_unhealthy(f"connect: {type(exc).__name__}: {exc}")
                logger.warning("%s: connection error: %s", self.name, exc)
            finally:
                try:
                    # Short timeout: a silent peer must not stall the reconnect.
                    ws.close(timeout=1)  # type: ignore[name-defined]
                except Exception:  # noqa: BLE001
                    pass
                # Socket teardown time — distinct from last_msg_ts so gap
                # records show both the data-coverage window and the actual
                # disconnect duration.
                self._pending_disconnect = _utcnow()
            # Backoff accounting: a handshake alone never resets the counter.
            self._record_attempt_outcome(conn_start_mono, msg_count_at_connect)
            # Gap starts at the last received message (not at disconnect);
            # a healthy connection's lifetime is NOT a gap.
            if self.last_msg_ts is not None:
                self._pending_gap_start = datetime.fromtimestamp(
                    self.last_msg_ts, tz=timezone.utc)
            elif connected:
                self._pending_gap_start = _utcnow()
            elif self._pending_gap_start is None:
                self._pending_gap_start = attempt_start
            if deadline and time.time() >= deadline:
                return
            time.sleep(self._next_delay())

    def _ws_ping_loop(self, ws, stop: threading.Event) -> None:
        """Protocol-level keepalive: ws.ping() every ws_ping_interval."""
        while not stop.wait(self.ws_ping_interval):
            if stop.is_set():
                return
            try:
                ws.ping()
            except Exception:  # noqa: BLE001 — connection already gone
                return

    def _ping_loop(self, ws, stop: threading.Event) -> None:
        while not stop.is_set():
            stop.wait(self.ping_interval)
            if stop.is_set():
                return
            try:
                ws.send(self.ping_msg)
            except Exception:  # noqa: BLE001 — connection already gone
                return

    def _receive_loop(self, ws, deadline: float | None) -> None:
        try:
            self._receive_loop_inner(ws, deadline)
        finally:
            # Flush on ANY exit (error, close frame, forced disconnect,
            # deadline) so buffered rows are never stranded across a reconnect.
            self._flush()

    def _receive_loop_inner(self, ws, deadline: float | None) -> None:
        conn_last_msg = time.monotonic()  # per-connection staleness grace
        while not self.stop_event.is_set():
            if deadline and time.time() >= deadline:
                return
            if self._forced_disconnect_at and time.time() >= self._forced_disconnect_at:
                logger.warning("%s: SELF-TEST forced disconnect", self.name)
                self._forced_disconnect_at = None
                return
            try:
                opcode, data = ws.recv_data(control_frame=True)
            except websocket.WebSocketTimeoutException:
                self._maybe_flush()
                if (self.staleness_timeout and conn_last_msg
                        and time.monotonic() - conn_last_msg > self.staleness_timeout):
                    logger.warning("%s: stale (no message for %.1fs), reconnecting",
                                   self.name, time.monotonic() - conn_last_msg)
                    self._mark_unhealthy("stale timeout")
                    return
                if (self.ws_ping_timeout and self._last_pong_mono
                        and time.monotonic() - self._last_pong_mono > self.ws_ping_timeout):
                    logger.warning("%s: no pong for %.1fs, reconnecting",
                                   self.name, time.monotonic() - self._last_pong_mono)
                    self._mark_unhealthy("pong timeout")
                    return
                continue
            except Exception as exc:  # noqa: BLE001
                self._last_error = f"{type(exc).__name__}: {exc}"
                self._mark_unhealthy("recv error")
                logger.warning("%s: recv error: %s", self.name, exc)
                return
            if opcode == 0x8:  # close frame: 2-byte code + reason
                code = None
                reason = ""
                if isinstance(data, (bytes, bytearray)) and len(data) >= 2:
                    code = struct.unpack(">H", data[:2])[0]
                    reason = data[2:].decode("utf-8", errors="replace")
                self._last_close = {"code": code, "reason": reason}
                self._mark_unhealthy("close frame")
                logger.warning("%s: close frame code=%s reason=%r", self.name, code, reason)
                return
            if opcode == 0xA:  # pong: proof of life for the ping keepalive
                self._last_pong_mono = time.monotonic()
                conn_last_msg = time.monotonic()
                continue
            if opcode in (0x9,):  # ping
                try:
                    ws.pong(data)
                except Exception:  # noqa: BLE001
                    pass
                conn_last_msg = time.monotonic()
                continue
            if not data:
                continue
            # Receipt timestamp: captured at the moment the WebSocket
            # message reaches the application, BEFORE decode/parse/
            # sampling — this is the canonical availability evidence.
            recv_wall = _utcnow()
            recv_ts_mono = time.monotonic()
            if isinstance(data, (bytes, bytearray)):
                raw = data.decode("utf-8", errors="replace")
            else:
                raw = data
            self.last_msg_ts = recv_wall.timestamp()
            conn_last_msg = recv_ts_mono
            self._note_message()
            try:
                msg = json.loads(raw)
            except Exception:  # noqa: BLE001
                continue
            # Bybit subscribe replies: log them; a rejection means the
            # subscription is broken, so reconnect instead of sitting idle.
            if isinstance(msg, dict) and msg.get("op") == "subscribe":
                if msg.get("success"):
                    self._subscribe_failures = 0
                    logger.info("%s: subscribe confirmed (%s)", self.name,
                                msg.get("req_id", "?"))
                else:
                    self._subscribe_failures += 1
                    logger.error("%s: subscribe REJECTED: %s", self.name, msg)
                    self._last_error = f"subscribe rejected: {msg.get('ret_msg')}"
                    self._mark_unhealthy("subscribe rejected")
                    return
                continue
            # Binance combined streams wrap payloads in {"stream": ..., "data": {...}}.
            # Bybit messages carry topic/ts/data themselves and must be passed whole.
            if isinstance(msg, dict) and "stream" in msg:
                payload = msg.get("data", msg)
            else:
                payload = msg
            try:
                recs = self.parse(payload)
            except Exception as exc:  # noqa: BLE001 — a bad message must never kill the stream
                logger.warning("%s: parse error (skipped): %s", self.name, exc)
                continue
            if not recs:
                continue
            for rec in recs:
                rec["_recv_ts"] = _iso(recv_wall)
                rec["stream"] = self.name
                rec["session_id"] = SESSION_ID
                rec["recorder_schema"] = RECORDER_SCHEMA_VERSION
                self._sample_emit(rec)
                self.msg_count += 1
            self._maybe_flush()


# -- parsers -------------------------------------------------------------

def parse_binance_liquidation(msg: dict) -> list[dict]:
    """Binance forceOrder. SAMPLED feed: largest liquidation per symbol/sec."""
    if not isinstance(msg, dict) or msg.get("e") != "forceOrder":
        return []
    o = msg.get("o", {})
    return [{
        "source": "binance",
        "sampled": True,
        "event_type": "liquidation",
        "event_time": msg.get("E"),
        "symbol": o.get("s"),
        "side": o.get("S"),
        "order_type": o.get("o"),
        "time_in_force": o.get("f"),
        "orig_qty": o.get("q"),
        "price": o.get("p"),
        "avg_price": o.get("ap"),
        "status": o.get("X"),
        "last_filled_qty": o.get("l"),
        "filled_qty": o.get("z"),
        "trade_time": o.get("T"),
    }]


def parse_binance_bookticker(msg: dict) -> list[dict]:
    if not isinstance(msg, dict) or msg.get("e") != "bookTicker":
        return []
    return [{
        "source": "binance",
        # NOT full tick data: the recorder keeps only the first bookTicker
        # per symbol per clock-second bucket (sample_seconds=1.0). Rows are
        # 1 Hz first-in-bucket snapshots — label them so downstream
        # microstructure analysis does not treat them as complete ticks.
        "sampled": True,
        "sample_rule": "first_per_symbol_per_1s_bucket",
        "event_type": "book_ticker",
        "event_time": msg.get("E"),
        "update_id": msg.get("u"),
        "symbol": msg.get("s"),
        "bid_price": msg.get("b"),
        "bid_qty": msg.get("B"),
        "ask_price": msg.get("a"),
        "ask_qty": msg.get("A"),
        "transaction_time": msg.get("T"),
    }]


def parse_bybit_liquidation(msg: dict) -> list[dict]:
    """Bybit v5 allLiquidation.{SYMBOL} — full coverage (not sampled).

    Bybit's ``data`` is a LIST of liquidation entries; one row is emitted per
    entry. ``S`` is the POSITION side: ``Buy`` means a long was liquidated.
    """
    if not isinstance(msg, dict):
        return []
    topic = msg.get("topic", "")
    if not topic.startswith("allLiquidation"):
        if topic:
            logger.info("bybit: unrecognised topic %r (skipped)", topic)
        return []
    data = msg.get("data", [])
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        return []
    rows = []
    for d in data:
        if not isinstance(d, dict):
            continue
        rows.append({
            "source": "bybit",
            "sampled": False,
            "event_type": "liquidation",
            "event_time": msg.get("ts"),
            "T": d.get("T"),
            "s": d.get("s"),
            "S": d.get("S"),
            "v": d.get("v"),
            "p": d.get("p"),
            "ts": msg.get("ts"),
        })
    return rows


def build_recorders(flush_seconds: float) -> list[StreamRecorder]:
    return [
        # Liquidation feeds are quiet by nature: no data-staleness timeout;
        # protocol ping/pong detects a dead socket instead.
        StreamRecorder("binance_liquidations", BINANCE_LIQ_URL,
                       parse_binance_liquidation, flush_seconds=flush_seconds,
                       ws_ping_interval=20.0, ws_ping_timeout=30.0,
                       backoff_max=10.0),
        # bookTicker is high-frequency: a few seconds of silence means a dead
        # socket, so use a data-staleness timeout. Reconnect policy: 1s
        # initial, x2, cap 5s, jitter; backoff resets after 30s up WITH
        # data (backoff_reset_seconds, separate from the 300s health streak).
        # Binance's /public/stream drops it every ~15-85s, so a 300s reset
        # threshold meant the failure counter never reset and every retry
        # paid the full cap delay.
        StreamRecorder("binance_bookticker", BINANCE_BOOK_URL,
                       parse_binance_bookticker, flush_seconds=flush_seconds,
                       sample_seconds=1.0, sample_key=lambda r: r.get("symbol"),
                       staleness_timeout=5.0,
                       backoff_initial=1.0, backoff_max=5.0,
                       backoff_reset_seconds=30.0,
                       healthy_reset_seconds=300.0, require_data_for_reset=True,
                       track_health=True),
        StreamRecorder("bybit_liquidations", BYBIT_LIQ_URL,
                       parse_bybit_liquidation, BYBIT_SUBSCRIBE,
                       flush_seconds=flush_seconds,
                       ping_msg=BYBIT_PING, ping_interval=20.0,
                       staleness_timeout=60.0, backoff_max=10.0),
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description="Live liquidation/order-book recorder")
    ap.add_argument("--duration", type=float, default=None,
                    help="seconds to run, then exit (default: forever)")
    ap.add_argument("--self-test", action="store_true",
                    help="force a disconnect at 25%% of --duration to test reconnect")
    ap.add_argument("--flush-seconds", type=float, default=60.0)
    ap.add_argument("--streams", nargs="*", default=None,
                    help="subset of: binance_liquidations binance_bookticker bybit_liquidations")
    ap.add_argument("--data-dir", default=None,
                    help="override output directory (default: data/live). "
                         "Use for tests/self-tests so they never write "
                         "into production data.")
    args = ap.parse_args()

    global DATA_DIR, PROCESS_STARTED_AT
    if args.data_dir:
        DATA_DIR = Path(args.data_dir)

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESS_STARTED_AT = _utcnow()

    # Singleton: refuse to start a second recorder against the same data
    # dir — duplicate writers would corrupt the append-only JSONL stream.
    lock = InstanceLock(DATA_DIR)
    try:
        lock.acquire()
    except RuntimeError as exc:
        logger.error("%s", exc)
        raise SystemExit(2) from exc

    # Session metadata + clock health for provenance and monitoring.
    try:
        _write_clock_health(DATA_DIR)
        session = {
            "session_id": SESSION_ID,
            "pid": os.getpid(),
            "started_at": _iso(PROCESS_STARTED_AT),
            "recorder_schema": RECORDER_SCHEMA_VERSION,
            "streams": [r.name for r in build_recorders(args.flush_seconds)],
            "clock": clock_health(),
        }
        spath = DATA_DIR / "_state" / "session.json"
        spath.parent.mkdir(parents=True, exist_ok=True)
        stmp = spath.with_suffix(".json.tmp")
        stmp.write_text(json.dumps(session, indent=2), encoding="utf-8")
        os.replace(stmp, spath)
    except Exception as exc:  # noqa: BLE001 — metadata must not stop recording
        logger.warning("session/clock metadata write failed: %s", exc)

    recorders = build_recorders(args.flush_seconds)
    if args.streams:
        wanted = set(args.streams)
        recorders = [r for r in recorders if r.name in wanted]
        unknown = wanted - {r.name for r in recorders}
        if unknown:
            raise SystemExit(f"unknown streams: {unknown}")

    threads = [threading.Thread(target=r.run, args=(args.duration, args.self_test),
                                name=r.name, daemon=True) for r in recorders]
    for t in threads:
        t.start()
    clock_stop = threading.Event()
    clock_thread = threading.Thread(target=_clock_refresher,
                                    args=(DATA_DIR, clock_stop),
                                    name="clock-health", daemon=True)
    clock_thread.start()
    logger.info("Recorder started: %s -> %s", [r.name for r in recorders], DATA_DIR)
    try:
        for t in threads:
            t.join()
    except KeyboardInterrupt:
        logger.info("Stopping (KeyboardInterrupt)")
        for r in recorders:
            r.stop_event.set()
        for t in threads:
            t.join(timeout=10)

    clock_stop.set()
    clock_thread.join(timeout=5)
    lock.release()
    for r in recorders:
        logger.info("%s: %d messages recorded", r.name, r.msg_count)


if __name__ == "__main__":
    main()
