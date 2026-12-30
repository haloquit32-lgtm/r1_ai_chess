"""v3.22.0-lite: the shared training dataset - games from every device, never twice.

What makes a game useful here
    the lite build already plays like a ~1800 human (`play_net`: policy = human moves,
    value = the eval bar, time = the thinking time).  Every real game a user plays on screen
    carries the three things that network is missing: MORE human moves, THE RESULT of the
    game (who really won from that position) and THE TIME people actually spent.

"Every device contributes, and nothing is learned twice"
    * a game is content-addressed: `game_signature` hashes the start position, the move
      list and the result - the same game from two devices has the same signature;
    * the signatures of everything that is already in the shipped dataset are packed into
      a small Bloom filter (`boardvlm/data/contrib_bloom.bin`, 250 KB) that ships with the
      app: a device never uploads a game the dataset already has;
    * the local store remembers its own games (queued or already sent), so a game is queued
      once and uploaded once;
    * the collector (`tools/collector_server.py`) and the merge tool (`tools/
      merge_contributions.py`) repeat the same check on the server side, position-level too;
    * the shipped filter is rebuilt on every merge (`tools/build_contrib_index.py`), so the
      guarantee is true for the NEXT dataset as well.

Transport
    `LocalTransport`  - a shard is written to a folder (no server configured: nothing is lost)
    `HttpTransport`   - POST <url>/shard with the gzipped shard (stdlib urllib only)
    `NullTransport`   - contributions off
No `requests`, no third-party imports: the lite import graph stays clean.

No personal data leaves the machine: positions, moves, milliseconds, the result and a random
device id (for "one device - one shard" bookkeeping).  No screenshots, no nicknames, no FENs
of anything but the game itself.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import quote
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import chess

SHARD_VERSION = 1
# the exact fen `chess.Board().fen()` gives: the dataset signatures must match the dataset
START_FEN = chess.STARTING_FEN
USER_AGENT = "chess-vlm-lite/3.22"
MAX_MOVES_A_GAME = 400
MAX_TIME_S = 600.0
DEFAULT_BLOOM_BITS = 1 << 21          # 2 097 152 bits = 256 KB, k = 7 -> ~0.8 % at 150k games
DEFAULT_BLOOM_K = 7


# --------------------------------------------------------------------------- paths
def user_home() -> Path:
    """%LOCALAPPDATA%/ChessVLM on Windows, ~/.chessvlm-lite elsewhere (or CHESSVLM_LITE_HOME)."""
    env = os.environ.get("CHESSVLM_LITE_HOME")
    if env:
        return Path(env)
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "ChessVLM"
    return Path.home() / ".chessvlm-lite"


def default_index_path() -> Path | None:
    """The shipped Bloom filter of the game signatures already in the dataset."""
    name = "contrib_bloom.bin"
    cands: list[Path] = []
    base = getattr(sys, "_MEIPASS", None)
    if base:
        cands += [Path(base) / "boardvlm" / "data" / name, Path(base) / "data" / name]
    here = Path(__file__).resolve().parent
    cands += [here / "data" / name]
    for p in cands:
        try:
            if p.is_file():
                return p
        except OSError:
            continue
    return None


# --------------------------------------------------------------------------- bloom filter
class BloomFilter:
    """A tiny Bloom filter for game signatures (double hashing, blake2b)."""

    MAGIC = b"CVLB1\x00"

    def __init__(self, n_bits: int = DEFAULT_BLOOM_BITS, k: int = DEFAULT_BLOOM_K):
        self.n_bits = max(8, int(n_bits))
        self.k = max(1, int(k))
        self.bits = bytearray((self.n_bits + 7) // 8)
        self.n_items = 0

    # -- hashing
    def _positions(self, key: str):
        h = hashlib.blake2b(str(key).encode("utf-8"), digest_size=16).digest()
        h1 = int.from_bytes(h[:8], "big")
        h2 = int.from_bytes(h[8:], "big") | 1
        for i in range(self.k):
            yield (h1 + i * h2) % self.n_bits

    def add(self, key: str) -> None:
        for pos in self._positions(key):
            self.bits[pos >> 3] |= (1 << (pos & 7))
        self.n_items += 1

    def __contains__(self, key: str) -> bool:
        for pos in self._positions(key):
            if not (self.bits[pos >> 3] & (1 << (pos & 7))):
                return False
        return True

    # -- io
    def to_bytes(self) -> bytes:
        head = self.MAGIC + self.n_bits.to_bytes(8, "little") + self.k.to_bytes(2, "little")
        head += int(self.n_items).to_bytes(4, "little")
        return head + bytes(self.bits)

    @classmethod
    def from_bytes(cls, data: bytes) -> "BloomFilter":
        if not data.startswith(cls.MAGIC):
            raise ValueError("not a contribution index")
        off = len(cls.MAGIC)
        n_bits = int.from_bytes(data[off:off + 8], "little")
        k = int.from_bytes(data[off + 8:off + 10], "little")
        n_items = int.from_bytes(data[off + 10:off + 14], "little")
        bf = cls(n_bits, k)
        bf.n_items = n_items
        bits = data[off + 14:]
        bf.bits = bytearray(bits[:len(bf.bits)])
        if len(bf.bits) < (n_bits + 7) // 8:
            bf.bits.extend(b"\x00" * ((n_bits + 7) // 8 - len(bf.bits)))
        return bf

    def save(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(self.to_bytes())

    @classmethod
    def load(cls, path) -> "BloomFilter":
        return cls.from_bytes(Path(path).read_bytes())


# --------------------------------------------------------------------------- the record
def game_signature(start_fen: str, moves: Iterable[str], result: str) -> str:
    """16 hex chars: the same game from any device has the same signature."""
    payload = f"{start_fen}|{' '.join(str(m) for m in moves)}|{result}".encode("utf-8")
    return hashlib.blake2b(payload, digest_size=8).hexdigest()


@dataclass
class GameRecord:
    """One game: where it started, the moves people played, how long they thought, the result."""

    moves: list[str] = field(default_factory=list)          # uci
    start_fen: str = START_FEN
    times: list[float] = field(default_factory=list)        # seconds per move, -1 = unknown
    result: str = "*"                                        # 1-0 | 0-1 | 1/2-1/2 | *
    source: str = "screen"
    device: str = ""
    app: str = ""
    created: float = field(default_factory=time.time)

    def signature(self) -> str:
        return game_signature(self.start_fen, self.moves, self.result)

    def to_json(self) -> str:
        return json.dumps({
            "v": SHARD_VERSION, "moves": self.moves, "start_fen": self.start_fen,
            "times": [round(float(t), 2) for t in self.times], "result": self.result,
            "source": self.source, "device": self.device, "app": self.app,
            "created": float(self.created)}, ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def from_json(cls, line: str) -> "GameRecord":
        d = json.loads(line)
        moves = [str(m) for m in (d.get("moves") or [])][:MAX_MOVES_A_GAME]
        times = [float(t) for t in (d.get("times") or [])][:len(moves)]
        if len(times) < len(moves):
            times += [-1.0] * (len(moves) - len(times))
        return cls(moves=moves, start_fen=str(d.get("start_fen") or START_FEN), times=times,
                   result=str(d.get("result") or "*"), source=str(d.get("source") or "screen"),
                   device=str(d.get("device") or ""), app=str(d.get("app") or ""),
                   created=float(d.get("created") or 0.0))

    def positions(self) -> int:
        return len(self.moves)

    def valid(self) -> bool:
        if not self.moves or len(self.moves) > MAX_MOVES_A_GAME:
            return False
        try:
            board = chess.Board(self.start_fen)
        except ValueError:
            return False
        for uci in self.moves:
            try:
                mv = chess.Move.from_uci(uci)
            except ValueError:
                return False
            if mv not in board.legal_moves:
                return False
            board.push(mv)
        return True

    def replay(self) -> list[tuple[chess.Board, str, float, int]]:
        """[(board before the move, uci, seconds, result_sign)] for training."""
        out: list[tuple[chess.Board, str, float, int]] = []
        if self.result == "1-0":
            winner = 1
        elif self.result == "0-1":
            winner = -1
        else:
            winner = 0
        try:
            board = chess.Board(self.start_fen)
        except ValueError:
            return out
        for i, uci in enumerate(self.moves):
            mv = chess.Move.from_uci(uci)
            if mv not in board.legal_moves:
                break
            side_white = board.turn == chess.WHITE
            res = 0 if winner == 0 else (1 if ((winner == 1) == side_white) else -1)
            t = float(self.times[i]) if i < len(self.times) else -1.0
            out.append((board.copy(), uci, t, res))
            board.push(mv)
        return out


# --------------------------------------------------------------------------- shards
def pack_shard(records: list[GameRecord], *, device: str = "", app: str = "",
               created: float | None = None) -> tuple[str, bytes]:
    """All records in one gzipped shard: manifest line + one JSON record per line."""
    created = float(created if created is not None else time.time())
    sigs = [r.signature() for r in records]
    shard_id = hashlib.blake2b(
        ("|".join(sigs) + str(device)).encode("utf-8"), digest_size=12).hexdigest()
    manifest = {"v": SHARD_VERSION, "shard": shard_id, "device": device, "app": app,
                "created": created, "games": len(records),
                "positions": sum(r.positions() for r in records), "sigs": sigs}
    body = [json.dumps(manifest, separators=(",", ":"))]
    body += [r.to_json() for r in records]
    payload = gzip.compress("\n".join(body).encode("utf-8"), compresslevel=9)
    return shard_id, payload


def unpack_shard(payload: bytes) -> tuple[dict, list[GameRecord]]:
    """Inverse of `pack_shard` (raises ValueError on anything malformed)."""
    try:
        text = gzip.decompress(payload).decode("utf-8")
    except OSError as e:
        raise ValueError(f"not a gzipped shard: {e}") from e
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError("empty shard")
    try:
        manifest = json.loads(lines[0])
    except json.JSONDecodeError as e:
        raise ValueError(f"bad manifest: {e}") from e
    if not isinstance(manifest, dict) or manifest.get("v") != SHARD_VERSION:
        raise ValueError("unsupported shard version")
    return manifest, [GameRecord.from_json(ln) for ln in lines[1:]]


# --------------------------------------------------------------------------- the store
class Store:
    """This device's games: a JSONL queue waiting to be uploaded/trained, and a state file."""

    def __init__(self, base=None, *, log: Callable[[str], None] = print, max_queue: int = 4000):
        self.dir = Path(base) if base else (user_home() / "contrib")
        self.log = log
        self.max_queue = int(max_queue)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._state = self._read_state()
        self._queue_cache: list[GameRecord] | None = None

    # -- state
    def _state_path(self) -> Path:
        return self.dir / "state.json"

    def _read_state(self) -> dict:
        try:
            d = json.loads(self._state_path().read_text(encoding="utf-8"))
            if isinstance(d, dict):
                return d
        except Exception:  # noqa: BLE001
            pass
        return {}

    def _save_state(self) -> None:
        try:
            self._state_path().write_text(json.dumps(self._state, ensure_ascii=False),
                                          encoding="utf-8")
        except OSError:
            pass

    @property
    def device(self) -> str:
        dev = self._state.get("device")
        if not dev:
            dev = hashlib.blake2b(os.urandom(16), digest_size=8).hexdigest()
            self._state["device"] = dev
            self._save_state()
        return str(dev)

    def _sent_sigs(self) -> set[str]:
        return set(self._state.get("sent") or [])

    def _trained_sigs(self) -> set[str]:
        return set(self._state.get("trained_sigs") or [])

    def stats(self) -> dict:
        return dict(self._state.get("stats") or {})

    def _bump(self, **kw) -> None:
        st = dict(self._state.get("stats") or {})
        for k, v in kw.items():
            st[k] = st.get(k, 0) + v if isinstance(v, (int, float)) else v
        self._state["stats"] = st

    # -- the queue
    def _queue_path(self) -> Path:
        return self.dir / "queue.jsonl"

    def queue(self) -> list[GameRecord]:
        """Everything waiting in this device's queue (parsed once, cached)."""
        if self._queue_cache is not None:
            return self._queue_cache
        out: list[GameRecord] = []
        try:
            for line in self._queue_path().read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(GameRecord.from_json(line))
                except Exception:  # noqa: BLE001 - one bad line must not hide the queue
                    continue
        except FileNotFoundError:
            pass
        self._queue_cache = out
        return out

    def _rewrite_queue(self, records: list[GameRecord]) -> None:
        tmp = self._queue_path().with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for r in records:
                f.write(r.to_json() + "\n")
        os.replace(tmp, self._queue_path())
        self._queue_cache = list(records)

    def add(self, rec: GameRecord, index: BloomFilter | None = None) -> bool:
        """Queue a game unless it is already queued / already sent / already in the dataset."""
        if not rec.valid():
            return False
        sig = rec.signature()
        with self._lock:
            if sig in self._sent_sigs():
                return False
            if index is not None and sig in index:
                return False
            q = self.queue()
            if any(r.signature() == sig for r in q):
                return False
            if len(q) >= self.max_queue:
                return False
            with open(self._queue_path(), "a", encoding="utf-8") as f:
                f.write(rec.to_json() + "\n")
            q.append(rec)
            self._queue_cache = q
            self._bump(added=1)
            self._save_state()
        return True

    def drop(self, sigs: Iterable[str]) -> int:
        """Remove games from the queue (they were sent or trained in)."""
        drop = set(sigs)
        if not drop:
            return 0
        with self._lock:
            q = self.queue()
            kept = [r for r in q if r.signature() not in drop]
            n = len(q) - len(kept)
            if n:
                self._rewrite_queue(kept)
            return n

    def prune(self, require_sent: bool = True) -> int:
        """Drop the games that are done: sent (when there is somewhere to send) AND trained."""
        with self._lock:
            q = self.queue()
            sent, trained = self._sent_sigs(), self._trained_sigs()
            kept = []
            for r in q:
                sig = r.signature()
                done = sig in trained and (sig in sent or not require_sent)
                if not done:
                    kept.append(r)
            n = len(q) - len(kept)
            if n:
                self._rewrite_queue(kept)
            return n

    def waiting_upload(self) -> list[GameRecord]:
        sent = self._sent_sigs()
        return [r for r in self.queue() if r.signature() not in sent]

    def waiting_train(self) -> list[GameRecord]:
        trained = self._trained_sigs()
        return [r for r in self.queue() if r.signature() not in trained]

    def mark_sent(self, sigs: Iterable[str], *, counted: bool = True) -> None:
        """Remember the uploaded games (kept trimmed: only the tail is needed for dedupe)."""
        sigs = list(sigs)
        with self._lock:
            sent = list(self._state.get("sent") or [])
            for s in sigs:
                if s not in sent:
                    sent.append(s)
            self._state["sent"] = sent[-5000:]
            if counted:
                self._bump(sent=len(sigs))
                self._state["last_upload"] = time.time()
            self._save_state()

    def mark_trained(self, sigs: Iterable[str], *, counted: int = 0) -> None:
        sigs = list(sigs)
        with self._lock:
            done = list(self._state.get("trained_sigs") or [])
            for s in sigs:
                if s not in done:
                    done.append(s)
            self._state["trained_sigs"] = done[-5000:]
            self._bump(trained=int(counted))
            self._state["last_train"] = time.time()
            self._save_state()


# --------------------------------------------------------------------------- collector (session side)
class Collector:
    """Turns the boards the tracker sees into `GameRecord`s: the moves people actually played
    and how long they took.  Fed by `LiteSession._read`, one call per tracked change."""

    def __init__(self, store: Store | None = None, index: BloomFilter | None = None, *,
                 app: str = "", log: Callable[[str], None] = print, min_plies: int = 6,
                 enabled: bool = True):
        self.store = store
        self.index = index
        self.app = str(app)
        self.log = log
        self.min_plies = int(min_plies)
        self.enabled = bool(enabled)
        self._board: chess.Board | None = None
        self._start_fen: str = START_FEN
        self._moves: list[str] = []
        self._times: list[float] = []
        self._t_last: float | None = None
        self._pending_auto = False
        self.games = 0                 # games finished (and queued if a store is given)
        self.skipped = 0

    # -- lifecycle
    def reset(self) -> None:
        self._board = None
        self._start_fen = START_FEN
        self._moves = []
        self._times = []
        self._t_last = None
        self._pending_auto = False

    def mark_auto_move(self) -> None:
        """The next move is made by auto-play: its wait is the NETWORK's time, not a human's,
        so that move is stored with `time = -1` (the time head must not learn from itself)."""
        self._pending_auto = True

    def _begin(self, board: chess.Board, now: float) -> None:
        self._board = board.copy()
        self._start_fen = board.fen()
        self._moves = []
        self._times = []
        self._t_last = float(now)

    @staticmethod
    def _is_start(board: chess.Board) -> bool:
        return board.board_fen() == chess.STARTING_BOARD_FEN and board.turn == chess.WHITE

    # -- the feed
    def observe(self, board: chess.Board, san: str | None, *, now: float) -> None:
        """A new position was tracked.  `san` is the move the tracker saw, if any."""
        if not self.enabled or board is None:
            return
        now = float(now)
        if self._board is None:
            self._begin(board, now)
            return
        if board.fen() == self._board.fen():
            return
        if self._is_start(board):
            # a new game from the initial position: close the previous one first
            self.finish(self._guess_result(self._board))
            self._begin(board, now)
            return
        cand = self._board.copy()
        mv: chess.Move | None = None
        if san:
            try:
                mv = cand.parse_san(str(san))
            except Exception:  # noqa: BLE001 - not a legal san for our board
                mv = None
        if mv is None:
            # the tracker may have jumped (a reset, a missed ply): try to find a move that
            # lands on the new position
            for m in cand.legal_moves:
                probe = cand.copy()
                probe.push(m)
                if probe.board_fen() == board.board_fen():
                    mv = m
                    break
        if mv is None or len(self._moves) >= MAX_MOVES_A_GAME:
            # not a move of this game (a reset / an undo / a different board): start over
            self.finish(self._guess_result(self._board))
            self._begin(board, now)
            return
        self._moves.append(mv.uci())
        if self._t_last is None or self._pending_auto or len(self._moves) == 1 and not self._times:
            spent = -1.0 if self._pending_auto else (max(0.0, min(MAX_TIME_S, now - self._t_last))
                                                     if self._t_last is not None else -1.0)
        else:
            spent = max(0.0, min(MAX_TIME_S, now - self._t_last))
        self._pending_auto = False
        self._times.append(float(spent))
        self._t_last = now
        self._board = board.copy()

    def _guess_result(self, board: chess.Board | None) -> str:
        """A result only when the board says so; otherwise '*' (not used by the trainer)."""
        if board is None:
            return "*"
        try:
            if board.is_checkmate():
                return "0-1" if board.turn == chess.WHITE else "1-0"
            if board.is_stalemate() or board.is_insufficient_material():
                return "1/2-1/2"
        except Exception:  # noqa: BLE001
            pass
        return "*"

    def finish(self, result: str = "*") -> GameRecord | None:
        """Close the current game; queue it when it is long enough (and new)."""
        board, moves, times = self._board, list(self._moves), list(self._times)
        start_fen = self._start_fen
        self.reset()
        if board is None or len(moves) < self.min_plies:
            if moves:
                self.skipped += 1
            return None
        rec = GameRecord(moves=moves, start_fen=start_fen, times=times, result=result,
                         source="screen",
                         device=(self.store.device if self.store is not None else ""),
                         app=self.app, created=time.time())
        self.games += 1
        if self.store is not None:
            if self.store.add(rec, index=self.index):
                self.log(f"[contrib] game queued: {len(moves)} moves, result {result}")
            else:
                self.log("[contrib] game skipped (already in the dataset)")
        return rec


# --------------------------------------------------------------------------- transports
class NullTransport:
    """Contributions off: nothing leaves the machine."""

    def upload(self, shard_id: str, payload: bytes) -> bool:  # noqa: D401
        return False

    def describe(self) -> str:
        return "off"


class LocalTransport:
    """Write the shard into a folder (no server configured / offline / for the collector)."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    def upload(self, shard_id: str, payload: bytes) -> bool:
        try:
            dst = self.folder / f"{shard_id}.shard.gz"
            if dst.exists():                      # never write the same shard twice
                return True
            tmp = dst.with_suffix(".part")
            tmp.write_bytes(payload)
            os.replace(tmp, dst)
            return True
        except OSError:
            return False

    def describe(self) -> str:
        return f"folder {self.folder}"


class HttpTransport:
    """POST the shard to the collector: `<url>/shard`, headers X-Shard-Id / X-Device.

    The collector (`tools/collector_server.py`) answers 200 for a stored shard, 409 when it
    already has it (both are "delivered"), anything else is retried later.
    """

    def __init__(self, url: str, *, device: str = "", timeout: float = 30.0):
        self.url = str(url).rstrip("/")
        self.device = str(device)
        self.timeout = float(timeout)

    def upload(self, shard_id: str, payload: bytes) -> bool:
        req = urllib.request.Request(
            f"{self.url}/shard", data=payload, method="POST",
            headers={"User-Agent": USER_AGENT, "Content-Type": "application/gzip",
                     "X-Shard-Id": shard_id, "X-Device": self.device})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return int(getattr(r, "status", r.getcode())) in (200, 201, 202, 204, 409)
        except urllib.error.HTTPError as e:
            return e.code in (200, 201, 202, 204, 409)
        except Exception:  # noqa: BLE001 - no network is a normal situation
            return False

    def describe(self) -> str:
        return self.url


def make_transport(url: str | None, *, device: str = "", log=print):
    """What `--contrib-url` means: empty/None -> no upload at all, 'off' -> NullTransport,
    'file:<dir>' or a plain path -> LocalTransport, anything else -> HttpTransport."""
    u = str(url or "").strip()
    if not u:
        return None
    if u.lower() in ("off", "none", "0", "false", "no"):
        return NullTransport()
    if u.lower().startswith("file:"):
        return LocalTransport(u[5:])
    if u.startswith(("/", "\\")) or (len(u) > 2 and u[1] == ":" and u[2] in "/\\"):
        return LocalTransport(u)
    return HttpTransport(u, device=device)


# --------------------------------------------------------------------------- the pool (v3.24)
class PoolError(RuntimeError):
    """The shared pool could not be reached, or answered with something unusable."""


class PoolClient:
    """The other half of the shared dataset: take games OUT of the pool.

    `GET <url>/pool?device=<id>&want=<n>` -> the collector answers with a gzipped shard of
    games that were never handed to ANY device (one game - one device), so two people never
    train on the same games.  `{"games": 0}` means the pool has nothing new for this device.
    """

    def __init__(self, url: str, *, device: str = "", timeout: float = 30.0):
        self.url = str(url).rstrip("/")
        self.device = str(device)
        self.timeout = float(timeout)

    def fetch(self, want: int = 40) -> tuple[list[GameRecord], dict]:
        """Up to `want` unique pool games.  Raises PoolError on any transport problem."""
        want = max(1, min(int(want), 500))
        url = f"{self.url}/pool?device={quote(self.device)}&want={want}"
        req = urllib.request.Request(url, method="GET",
                                     headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                ctype = str(r.headers.get("Content-Type") or "").lower()
                left = int(r.headers.get("X-Pool-Left") or 0)
                body = r.read()
        except Exception as e:  # noqa: BLE001 - offline / 404 / timeout: one error type
            raise PoolError(str(e)) from e
        if "gzip" not in ctype:
            return [], {"games": 0, "left": left, "total": 0}
        try:
            manifest, recs = unpack_shard(body)
        except ValueError as e:
            raise PoolError(str(e)) from e
        return recs, {"games": len(recs), "left": left,
                      "total": int(manifest.get("games") or len(recs))}


# --------------------------------------------------------------------------- the manager
class Contribution:
    """What the tray toggle and the background worker talk to.

    `cycle()` = upload the queued games as shards (when a transport is configured) and then
    teach the local copy of the network (`online_learn.LocalLearner`).
    """

    def __init__(self, *, home=None, enabled: bool = True, url: str | None = None,
                 app: str = "", log: Callable[[str], None] = print,
                 interval_s: float = 600.0, shard_games: int = 40,
                 min_games_train: int = 4, trainer=None, background: bool = True):
        self.log = log
        self.app = str(app)
        self.home = Path(home) if home else user_home()
        self.store = Store(self.home / "contrib", log=log)
        self.index = self._load_index()
        self._enabled = bool(enabled)
        self.url = url
        self.transport = make_transport(url, device=self.store.device, log=log)
        self.interval_s = float(interval_s)
        self.shard_games = int(shard_games)
        self.min_games_train = int(min_games_train)
        self._trainer = trainer
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_error: str | None = None
        self.background = bool(background)

    # -- setup
    def _load_index(self) -> BloomFilter | None:
        p = default_index_path()
        if p is None:
            return None
        try:
            return BloomFilter.load(p)
        except Exception as e:  # noqa: BLE001 - a broken index must not stop the app
            self.log(f"[contrib] index unreadable ({e}) - dedupe by signature only")
            return None

    @property
    def enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, value: bool) -> None:
        self._enabled = bool(value)
        self.log(f"[contrib] {'on' if self._enabled else 'off'}")

    def _trainer_obj(self):
        if self._trainer is None:
            from .online_learn import LocalLearner     # lazy: numpy + play_net only
            self._trainer = LocalLearner(home=self.home, log=self.log)
        return self._trainer

    # -- status for the tray
    def status(self) -> dict:
        q = self.store.queue()
        st = self.store.stats()
        return {
            "enabled": self._enabled,
            "pending_games": len(q),
            "pending_positions": sum(r.positions() for r in q),
            "sent_games": int(st.get("sent") or 0),
            "trained_games": int(st.get("trained") or 0),
            "last_upload": self.store._state.get("last_upload"),
            "last_train": self.store._state.get("last_train"),
            "transport": (self.transport.describe() if self.transport is not None
                          else "local only (no collector configured)"),
            "error": self._last_error,
        }

    # -- work
    def _can_upload(self) -> bool:
        return self.transport is not None and not isinstance(self.transport, NullTransport)

    def upload_pending(self) -> int:
        """Pack the waiting games into shards and send them.  Returns the number sent."""
        if not self._enabled or not self._can_upload():
            return 0
        with self._lock:
            waiting = self.store.waiting_upload()
            if not waiting:
                return 0
            sent = 0
            for i in range(0, len(waiting), self.shard_games):
                chunk = waiting[i:i + self.shard_games]
                shard_id, payload = pack_shard(chunk, device=self.store.device, app=self.app)
                if not self.transport.upload(shard_id, payload):
                    self._last_error = "upload failed (will retry)"
                    self.log("[contrib] upload failed - the games stay in the queue")
                    break
                self.store.mark_sent([r.signature() for r in chunk])
                sent += len(chunk)
            if sent:
                self._last_error = None
                self.log(f"[contrib] uploaded {sent} games ({self.transport.describe()})")
            self.store.prune(require_sent=True)
            return sent

    def train_local(self) -> dict | None:
        """Teach the local copy of the network on the games not trained in yet."""
        if not self._enabled:
            return None
        waiting = self.store.waiting_train()
        if len(waiting) < self.min_games_train:
            return None
        try:
            res = self._trainer_obj().train(waiting)
        except Exception as e:  # noqa: BLE001 - training must never hurt the app
            self._last_error = f"train: {e}"
            self.log(f"[contrib] local training failed: {e}")
            return None
        if res and res.get("ok"):
            self.store.mark_trained([r.signature() for r in waiting],
                                    counted=int(res.get("games") or len(waiting)))
            self.store.prune(require_sent=self._can_upload())
            self.log(f"[contrib] local model updated: {res.get('games')} games, "
                     f"val {res.get('val_before'):.3f} -> {res.get('val_after'):.3f}")
        return res

    def cycle(self) -> dict:
        """One pass: upload first (a game is never lost if training fails), then train."""
        if not self._enabled:
            return {"uploaded": 0, "trained": None}
        up = self.upload_pending()
        tr = self.train_local()
        return {"uploaded": up, "trained": tr}

    # -- worker
    def start(self) -> None:
        if not self._enabled or not self.background:
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="chessvlm-lite-contrib",
                                        daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.cycle()
            except Exception as e:  # noqa: BLE001
                self._last_error = str(e)
                self.log(f"[contrib] cycle: {e}")
            self._stop.wait(self.interval_s)

    def stop(self) -> None:
        self._stop.set()

