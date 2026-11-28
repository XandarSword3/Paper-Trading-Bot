"""Drop-test: measure WebSocket disconnect behavior per Binance endpoint.

Runs ONE bookTicker connection on /public/stream and ONE aggTrade
connection on /market/stream simultaneously, one symbol each, for
--duration seconds (default 600). Reconnect delay is a flat 1 s.

Every drop is logged (JSONL + stdout) with: timestamp, connection
lifetime, exception or close code, and seconds since the last message.
At the end a per-endpoint summary prints drop count, uptime percent,
and connection-lifetime percentiles.

Protocol ping flag: --ping-interval SEC (default 0 = OFF).
websocket-client's create_connection ignores ping_interval/
ping_timeout, so pings are sent manually on a thread.

RUN PLAN (owner): first run with ping OFF (default), second run with
--ping-interval 20, third run on a phone hotspot to separate local
network from exchange-side drops.

Usage:
    python v4_system/tools/drop_test.py
    python v4_system/tools/drop_test.py --ping-interval 20
    python v4_system/tools/drop_test.py --duration 600 --symbol ETHUSDT
"""

from __future__ import annotations

import argparse
import json
import statistics
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import websocket

PUBLIC_URL = "wss://fstream.binance.com/public/stream"
MARKET_URL = "wss://fstream.binance.com/market/stream"

OUT_DIR = Path(__file__).resolve().parent / "drop_test_out"


def _iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[k]


class EndpointProbe:
    """One WS connection loop for a single stream on a single symbol."""

    def __init__(self, name: str, url: str, stream: str, symbol: str,
                 duration: float, ping_interval: float,
                 drops: list[dict], lock: threading.Lock) -> None:
        self.name = name
        self.url = url
        self.stream = stream
        self.symbol = symbol
        self.duration = duration
        self.ping_interval = ping_interval
        self.drops = drops
        self.lock = lock
        self.stop = threading.Event()
        # stats
        self.lifetimes: list[float] = []
        self.msgs = 0
        self.connected_time = 0.0
        self._conn_start: float | None = None
        self._last_msg_mono: float | None = None
        self._ws: websocket.WebSocket | None = None

    # -- protocol ping thread -------------------------------------------
    def _ping_loop(self) -> None:
        while not self.stop.is_set():
            ws = self._ws
            if ws is not None and self.ping_interval > 0:
                try:
                    ws.ping(b"hb")
                except Exception:  # noqa: BLE001 - dead socket; recv loop handles
                    pass
            self.stop.wait(self.ping_interval if self.ping_interval > 0 else 3600)

    # -- main loop --------------------------------------------------------
    def run(self) -> None:
        deadline = time.monotonic() + self.duration
        ping_thread = threading.Thread(target=self._ping_loop, daemon=True)
        ping_thread.start()
        while not self.stop.is_set() and time.monotonic() < deadline:
            conn_start = time.monotonic()
            self._conn_start = conn_start
            self._last_msg_mono = conn_start
            ws = None
            try:
                ws = websocket.create_connection(self.url, timeout=20)
                self._ws = ws
                ws.send(json.dumps({"method": "SUBSCRIBE",
                                    "params": [self.stream],
                                    "id": 1}))
                ws.settimeout(5.0)
                while not self.stop.is_set() and time.monotonic() < deadline:
                    try:
                        opcode, data = ws.recv_data(control_frame=False)
                    except websocket.WebSocketTimeoutException:
                        continue
                    now = time.monotonic()
                    if opcode == 0x1:  # text frame
                        self.msgs += 1
                        self._last_msg_mono = now
                    elif opcode == 0x8:  # close frame
                        code = int.from_bytes(data[:2], "big") if len(data) >= 2 else None
                        raise ConnectionError(f"close frame code={code}")
                    elif opcode == 0x9:  # ping -> pong
                        try:
                            ws.pong(data)
                        except Exception:  # noqa: BLE001
                            pass
            except Exception as exc:  # noqa: BLE001 - record and reconnect
                lifetime = time.monotonic() - conn_start
                self.lifetimes.append(lifetime)
                self.connected_time += lifetime
                since_msg = (time.monotonic() - self._last_msg_mono
                             if self._last_msg_mono else None)
                rec = {
                    "endpoint": self.name,
                    "stream": self.stream,
                    "symbol": self.symbol,
                    "ts": _iso(),
                    "lifetime_s": round(lifetime, 3),
                    "error": f"{type(exc).__name__}: {exc}",
                    "close_code": (int(exc.args[0].split("code=")[1].rstrip(")"))
                                   if "close frame code=" in str(exc) else None),
                    "secs_since_last_msg": (round(since_msg, 3)
                                            if since_msg is not None else None),
                    "msgs_this_conn": self.msgs,
                }
                with self.lock:
                    self.drops.append(rec)
                print(f"[{self.name}] DROP t={rec['ts']} life={lifetime:.1f}s "
                      f"err={rec['error']} since_msg={rec['secs_since_last_msg']}",
                      flush=True)
            finally:
                self._ws = None
                if ws is not None:
                    try:
                        ws.close()
                    except Exception:  # noqa: BLE001
                        pass
            # flat 1s reconnect
            if not self.stop.is_set() and time.monotonic() < deadline:
                self.stop.wait(1.0)
        self.stop.set()

    def summary(self, elapsed: float) -> dict:
        n = len(self.lifetimes)
        return {
            "endpoint": self.name,
            "stream": self.stream,
            "symbol": self.symbol,
            "elapsed_s": round(elapsed, 1),
            "drops": n,
            "uptime_pct": round(100.0 * self.connected_time / elapsed, 2)
            if elapsed else 0.0,
            "msgs_total": self.msgs,
            "lifetime_p50": round(_pct(self.lifetimes, 50), 2),
            "lifetime_p90": round(_pct(self.lifetimes, 90), 2),
            "lifetime_p99": round(_pct(self.lifetimes, 99), 2),
            "lifetime_max": round(max(self.lifetimes), 2) if self.lifetimes else 0.0,
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="Binance WS drop test")
    ap.add_argument("--duration", type=float, default=600.0,
                    help="seconds to run (default 600)")
    ap.add_argument("--symbol", default="BTCUSDT",
                    help="single symbol for both streams (default BTCUSDT)")
    ap.add_argument("--ping-interval", type=float, default=0.0,
                    help="protocol ping interval seconds; 0 disables (default 0)")
    ap.add_argument("--out", default=str(OUT_DIR / "drop_test_result.json"),
                    help="output JSON path")
    args = ap.parse_args()

    drops: list[dict] = []
    lock = threading.Lock()
    probes = [
        EndpointProbe("bookTicker/public", PUBLIC_URL,
                      f"{args.symbol.lower()}@bookTicker", args.symbol,
                      args.duration, args.ping_interval, drops, lock),
        EndpointProbe("aggTrade/market", MARKET_URL,
                      f"{args.symbol.lower()}@aggTrade", args.symbol,
                      args.duration, args.ping_interval, drops, lock),
    ]
    t0 = time.monotonic()
    threads = [threading.Thread(target=p.run, daemon=True) for p in probes]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = time.monotonic() - t0

    summaries = [p.summary(elapsed) for p in probes]
    result = {
        "started_utc": _iso(),
        "duration_s": round(elapsed, 1),
        "symbol": args.symbol,
        "ping_interval_s": args.ping_interval,
        "summaries": summaries,
        "drops": drops,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("\n=== SUMMARY ===")
    for s in summaries:
        print(f"{s['endpoint']:>18}  drops={s['drops']:>3}  "
              f"uptime={s['uptime_pct']:>6.2f}%  msgs={s['msgs_total']:>7}  "
              f"life p50={s['lifetime_p50']:>7.2f}s p90={s['lifetime_p90']:>7.2f}s "
              f"p99={s['lifetime_p99']:>8.2f}s max={s['lifetime_max']:>8.2f}s")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
