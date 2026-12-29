"""Thin UCI wrapper around a Stockfish binary."""
from __future__ import annotations

import os
import subprocess
import sys
import time


class EngineError(RuntimeError):
    """The engine process is dead or stopped answering (pipe broken, crashed, killed)."""


def _no_window_flags() -> int:
    """Windows: do not pop a console window for the engine process (pythonw / no console)."""
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0


class Stockfish:
    def __init__(self, path: str, threads: int = 1, hash_mb: int = 64):
        self.path = path
        self.proc = subprocess.Popen(
            [path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1,
            creationflags=_no_window_flags(),
        )
        self._send("uci")
        self._read_until("uciok")
        if not self.alive() or not self._ready_ok():
            raise RuntimeError(f"Stockfish did not start: {path}")
        self.set_option("Threads", threads)
        self.set_option("Hash", hash_mb)
        self._send("isready")
        self._read_until("readyok")
        self._multipv: int | None = None      # v3.9: MultiPV is only sent when it changes

    def alive(self) -> bool:
        """False when the engine process has already exited (crash, killed, killed by the OS)."""
        try:
            return self.proc.poll() is None
        except Exception:  # noqa: BLE001
            return False

    def _ready_ok(self) -> bool:
        try:
            return self.alive()
        except Exception:  # noqa: BLE001
            return False

    def kill(self) -> None:
        """Stop the process at once (crash recovery: a dead / hung engine is killed, not asked)."""
        try:
            self.proc.kill()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.proc.wait(timeout=2)
        except Exception:  # noqa: BLE001
            pass

    # -- plumbing ---------------------------------------------------------
    def _send(self, cmd: str) -> None:
        """Write one UCI command. A dead engine is an EngineError, never a bare OSError.

        Windows raises OSError [Errno 22] Invalid argument ("invalid argument") when writing
        to the pipe of a process that has already exited: with the old code that raw error
        went straight to the overlay and the dead engine stayed in place forever.
        """
        if not self.alive():
            raise EngineError("stockfish stopped (process has exited)")
        try:
            self.proc.stdin.write(cmd + "\n")
            self.proc.stdin.flush()
        except (OSError, ValueError) as e:
            raise EngineError(f"stockfish pipe is closed: {e}") from e

    def _read_until(self, token: str) -> list[str]:
        lines = []
        assert self.proc.stdout
        for line in self.proc.stdout:
            line = line.strip()
            lines.append(line)
            if line.startswith(token):
                break
        else:
            raise EngineError(f"stockfish exited before answering '{token}'")
        return lines

    def set_option(self, name: str, value) -> None:
        self._send(f"setoption name {name} value {value}")
        if name.lower() == "multipv":
            self._multipv = int(value)

    def _set_multipv(self, multipv: int) -> None:
        """Send MultiPV only when it really changes (v3.9: one UCI command less per move)."""
        if self._multipv != int(multipv):
            self.set_option("MultiPV", int(multipv))

    def new_game(self) -> None:
        self._send("ucinewgame")

    # -- analysis ---------------------------------------------------------
    def analyze(self, fen: str, depth: int | None = None, movetime_ms: int | None = None,
                multipv: int = 3, nodes: int | None = None) -> dict:
        """Search `fen`, return best move + up to `multipv` principal variations."""
        self.new_game()
        self._set_multipv(multipv)
        self._send(f"position fen {fen}")

        go = "go"
        if depth is not None:
            go += f" depth {depth}"
        elif movetime_ms is not None:
            go += f" movetime {int(movetime_ms)}"
        elif nodes is not None:
            go += f" nodes {int(nodes)}"
        else:
            go += " movetime 1000"
        t0 = time.time()
        self._send(go)

        lines: dict[int, dict] = {}
        bestmove = None
        for raw in self.proc.stdout:  # type: ignore[union-attr]
            raw = raw.strip()
            if raw.startswith("info") and " pv " in raw + " ":
                info = _parse_info(raw)
                if info and "multipv" in info:
                    lines[info["multipv"]] = info
            elif raw.startswith("bestmove"):
                bestmove = raw.split()[1]
                break

        if bestmove is None and not self.alive():
            raise EngineError("stockfish crashed during the search")
        elapsed = time.time() - t0
        pv = [lines[k] for k in sorted(lines)]
        return {
            "fen": fen,
            "bestmove": bestmove,
            "ponder": None,
            "lines": pv,
            "elapsed_s": round(elapsed, 3),
            "nodes": max((l.get("nodes", 0) for l in pv), default=0),
            "depth": max((l.get("depth", 0) for l in pv), default=0),
        }

    # -- streaming analysis (live mode) -----------------------------------
    def start_infinite(self, fen: str, multipv: int = 3, new_game: bool = True) -> None:
        """Start `go infinite`. Read updates with iter_updates(), end the search with stop().

        `new_game=False` keeps the transposition table (positions of one game overlap, so the
        first reported depth is higher right away).
        """
        # v3.9: one write for the whole preamble instead of three write+flush pairs, and no
        # `setoption name MultiPV` when the value did not change (it is the same every move)
        cmd = []
        if new_game:
            cmd.append("ucinewgame")
        if self._multipv != int(multipv):
            cmd.append(f"setoption name MultiPV value {int(multipv)}")
            self._multipv = int(multipv)
        cmd.append(f"position fen {fen}")
        cmd.append("go infinite")
        self._send("\n".join(cmd))

    def iter_updates(self):
        """Yield parsed `info` dicts as the search deepens; stops after `bestmove`.

        Raises EngineError when the process dies without answering `bestmove`: otherwise the
        loop just ended silently and the session stayed without arrows and without an error.
        """
        assert self.proc.stdout
        finished = False
        for raw in self.proc.stdout:
            raw = raw.strip()
            if raw.startswith("info") and " pv " in raw + " ":
                if "lowerbound" in raw or "upperbound" in raw:
                    continue      # a score bound in the middle of an iteration is not a result
                info = _parse_info(raw)
                if info and "multipv" in info:
                    yield info
            elif raw.startswith("bestmove"):
                parts = raw.split()
                finished = True
                yield {"bestmove": parts[1] if len(parts) > 1 else None}
                break
        if not finished:
            # the pipe closed without a `bestmove`: the engine died (killed / crashed).
            # Do not rely on alive() alone here: when stdout closes the process may not have
            # been reaped yet, poll() still says "running" for a moment - the worker then
            # ended quietly and the session never restarted the engine.
            try:
                self.proc.wait(timeout=0.5)
            except Exception:  # noqa: BLE001 - still running? then it is stuck: treat as dead
                pass
            raise EngineError("stockfish crashed during the search")

    def stop(self) -> None:
        """Ask an infinite search to stop. Safe to call from another thread."""
        try:
            self._send("stop")
        except Exception:
            pass

    def quit(self) -> None:
        try:
            if self.alive():
                self._send("quit")
            self.proc.wait(timeout=5)
        except Exception:  # noqa: BLE001
            self.kill()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.quit()


def _parse_info(line: str) -> dict | None:
    toks = line.split()
    out: dict = {"pv": []}
    i = 0
    while i < len(toks):
        t = toks[i]
        if t == "depth":
            out["depth"] = int(toks[i + 1]); i += 2
        elif t == "seldepth":
            out["seldepth"] = int(toks[i + 1]); i += 2
        elif t == "multipv":
            out["multipv"] = int(toks[i + 1]); i += 2
        elif t == "nodes":
            out["nodes"] = int(toks[i + 1]); i += 2
        elif t == "nps":
            out["nps"] = int(toks[i + 1]); i += 2
        elif t == "time":
            out["time_ms"] = int(toks[i + 1]); i += 2
        elif t == "score":
            kind = toks[i + 1]  # cp | mate
            out["score_kind"] = kind
            out["score"] = int(toks[i + 2])
            i += 3
            if i < len(toks) and toks[i] in ("lowerbound", "upperbound"):
                i += 1
        elif t == "pv":
            out["pv"] = toks[i + 1:]
            break
        else:
            i += 1
    return out if "score" in out else None


def score_to_white(line: dict, turn: str) -> tuple[str, int]:
    """Score relative to White: ('cp', 34) or ('mate', -3)."""
    sign = 1 if turn == "w" else -1
    return line["score_kind"], sign * line["score"]


def format_score(kind: str, val_white: int) -> str:
    if kind == "mate":
        return f"#{val_white}" if val_white > 0 else f"#-{abs(val_white)}"
    return f"{val_white / 100:+.2f}"
