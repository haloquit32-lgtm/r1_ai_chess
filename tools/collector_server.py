#!/usr/bin/env python3
"""The collector: the one server that receives contributed games from every device.

    python tools/collector_server.py --root contrib_store --port 8787

The lite app uploads a gzipped shard with a plain HTTP POST (`HttpTransport`):

    POST /shard             body = the shard, headers X-Shard-Id / X-Device
    200 {"new": 12, "games": 12}     stored
    409 {"new": 0, "games": 12}      everything in it was already known
    GET  /                          health + counters

What it does with a shard: unpacks it (`contrib.unpack_shard`), checks every game against
its own signature index (the same "never twice" rule the app has), appends the NEW games to
`<root>/incoming.jsonl` and updates `<root>/index.bin`.  Nothing personal is stored: no IPs,
no device ids in the games file (the device id is only in the shard header and not kept).

Then:  python tools/merge_contributions.py --incoming <root>/incoming.jsonl
turns the new games into PGN rows for `tools/train_play.py` and refreshes the shipped Bloom
index (`tools/build_contrib_index.py`).
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from boardvlm import contrib as C  # noqa: E402

MAX_BODY = 64 * 1024 * 1024        # a shard is a few hundred KB; 64 MB is a sane ceiling


class Collector:
    """Server-side store: new games only, one JSONL file, a Bloom index for the dedupe."""

    def __init__(self, root, *, log=print):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.log = log
        self.incoming = self.root / "incoming.jsonl"
        self.index_path = self.root / "index.bin"
        self.lock = threading.Lock()
        self.total = 0
        self.shards = 0
        self._last_save = 0.0
        self.bloom = self._load_index()

    def _load_index(self) -> C.BloomFilter:
        try:
            return C.BloomFilter.load(self.index_path)
        except Exception:  # noqa: BLE001 - a fresh server starts with an empty index
            return C.BloomFilter(n_bits=C.DEFAULT_BLOOM_BITS, k=C.DEFAULT_BLOOM_K)

    def _save_index(self) -> None:
        try:
            self.bloom.save(self.index_path)
            self._last_save = time.time()
        except OSError as e:
            self.log(f"[collector] index save failed: {e}")

    def accept(self, payload: bytes) -> dict:
        """Store the games of one shard that are new.  Raises ValueError on a bad shard."""
        manifest, records = C.unpack_shard(payload)
        with self.lock:
            new: list[C.GameRecord] = []
            for rec in records:
                sig = rec.signature()
                if sig in self.bloom or not rec.valid():
                    continue
                self.bloom.add(sig)
                new.append(rec)
            if new:
                with open(self.incoming, "a", encoding="utf-8") as f:
                    for rec in new:
                        f.write(rec.to_json() + "\n")
                self.total += len(new)
                self._save_index()
            self.shards += 1
            return {"new": len(new), "games": len(records), "shard": manifest.get("shard"),
                    "total": self.total}

    def stats(self) -> dict:
        return {"total_games": self.total, "shards": self.shards,
                "index_bits": self.bloom.n_bits, "index_items": self.bloom.n_items}


def make_handler(collector: Collector):
    class Handler(BaseHTTPRequestHandler):
        server_version = "chessvlm-collector/1.0"

        def log_message(self, fmt, *args):        # no request log spam
            pass

        def _send(self, code: int, obj: dict) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except OSError:
                pass

        def do_GET(self):                          # noqa: N802 - http.server's naming
            if self.path.rstrip("/") in ("", "/health", "/stats"):
                self._send(200, {"ok": True, **collector.stats()})
            else:
                self._send(404, {"ok": False, "error": "not found"})

        def do_POST(self):                         # noqa: N802
            if self.path.rstrip("/") != "/shard":
                self._send(404, {"ok": False, "error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            if length <= 0 or length > MAX_BODY:
                self._send(413, {"ok": False, "error": "bad content length"})
                return
            payload = self.rfile.read(length)
            try:
                res = collector.accept(payload)
            except ValueError as e:
                self._send(400, {"ok": False, "error": str(e)})
                return
            except Exception as e:  # noqa: BLE001 - a bad shard must not kill the server
                collector.log(f"[collector] accept failed: {e}")
                self._send(500, {"ok": False, "error": "internal error"})
                return
            code = 200 if res["new"] > 0 else 409
            collector.log(f"[collector] shard {res.get('shard')}: {res['new']} new of "
                          f"{res['games']} games (total {res['total']})")
            self._send(code, {"ok": True, **res})

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="contrib_store", help="where the games are stored")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8787)
    a = ap.parse_args()
    col = Collector(a.root)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(col))
    print(f"[collector] listening on http://{a.host}:{a.port}  root={col.root}")
    print(f"[collector] games so far: {col.total}; POST /shard, GET / for stats")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        col._save_index()
    return 0


if __name__ == "__main__":
    sys.exit(main())
