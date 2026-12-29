"""Engine-checked premoves (v3.15).

The static check of `premove.quick_eval` (material + piece-square) cannot see a tactic: a
premove that walks into a fork, a pin or a mate net leaves the material untouched, scores 0
there, and the premove was dragged.  In a real game the user stood at +5, the static verdict
said "the premove costs nothing", the premove was played - and the position was lost.

`PremoveVerifier` asks Stockfish for the real number.  For his most punishing answers (the
static scan's worst few plus his engine lines) it compares

    the position after his move alone            (what we get by simply playing on)
  with
    the position after his move + our premove    (the engine, his turn again)

and refuses a premove whose worst cost is above `max_loss` (`--premove-slack`, 60 cp).

The engine is a SEPARATE, small Stockfish process (1 thread, 16 MB hash): the shared one is
busy with the analysis of his position (`go infinite`) and must not be disturbed.  It is
started lazily on the first premove decision and lives for the whole session.
"""
from __future__ import annotations

import threading

import chess

from .engine import EngineError, Stockfish
from .premove import MATE, _same_move, colour_of, worst_answers

# depth of the verify search: ~15 ms per call on a modern CPU, deep enough to see a fork, a
# pin or a mate in two (the static scan stays the cheap filter in front of it)
DEFAULT_DEPTH = 10


def _score_side(line: dict, turn: str, side: str) -> int:
    """centipawns of a UCI info line from `side`'s point of view.

    `turn` = the side to move in the analysed position ("w"/"b"), the UCI score is always
    from its point of view.  A mate is worth +-MATE (a little less per move to mate).
    """
    kind = line.get("score_kind", "cp")
    val = int(line.get("score", 0) or 0)
    if kind == "mate":
        sign = 1 if val > 0 else -1
        white = sign * (MATE - 100 * min(abs(val), 100)) * (1 if turn == "w" else -1)
    else:
        white = val if turn == "w" else -val
    return white if side == "w" else -white


class PremoveVerifier:
    """Stockfish verdict on a premove candidate: how much does it really cost?"""

    def __init__(self, sf_path: str, depth: int = DEFAULT_DEPTH,
                 threads: int = 1, hash_mb: int = 16):
        self.sf_path = sf_path
        self.depth = max(1, int(depth))
        self.threads = int(threads)
        self.hash_mb = int(hash_mb)
        self._sf: Stockfish | None = None
        self._lock = threading.Lock()
        self.calls = 0

    # -- the engine ----------------------------------------------------------
    def _engine(self) -> Stockfish | None:
        sf = self._sf
        if sf is not None and sf.alive():
            return sf
        try:
            sf = Stockfish(self.sf_path, threads=self.threads, hash_mb=self.hash_mb)
        except Exception:  # noqa: BLE001 - no verifier is better than a crashed session
            self._sf = None
            return None
        self._sf = sf
        return sf

    def close(self) -> None:
        sf, self._sf = self._sf, None
        if sf is not None:
            try:
                sf.quit()
            except Exception:  # noqa: BLE001
                pass

    def score(self, board: chess.Board, side: str = "w") -> int | None:
        """`side`-POV centipawns of `board` at `self.depth`; None when the engine is out."""
        with self._lock:
            sf = self._engine()
            if sf is None:
                return None
            try:
                res = sf.analyze(board.fen(), depth=self.depth, multipv=1)
            except (EngineError, Exception):  # noqa: BLE001 - a dead engine is "no verdict"
                self.close()
                return None
            self.calls += 1
        lines = res.get("lines") or []
        if not lines:
            return None
        return _score_side(lines[0], "w" if board.turn else "b", side)

    # -- the verdict -----------------------------------------------------------
    def confirm(self, board: chess.Board, uci: str, side="w", answers=None,
                max_loss: int = 60) -> tuple[bool, int, str | None] | None:
        """(ok, worst loss in cp, his answer that costs it) — None when the engine is out.

        `answers` = the answers of his to check (uci).  None -> the static worst ones.  An
        answer that makes the premove illegal costs nothing: the site drops the premove and
        the position is simply the one after his move.
        """
        if board is None:
            return None
        mine = colour_of(side)
        if board.turn == mine:
            return None
        try:
            mv = chess.Move.from_uci(str(uci))
        except ValueError:
            return None
        if answers is None:
            answers = worst_answers(board, str(uci), side, k=3)
        place = board.copy()
        worst_loss, worst_o = 0, None
        for o_uci in list(answers)[:6]:
            try:
                o = chess.Move.from_uci(str(o_uci))
            except ValueError:
                continue
            if o not in place.legal_moves:
                continue
            place.push(o)
            quiet = self.score(place, side)               # his move alone, us to move
            if quiet is None:
                place.pop()
                return None
            mm = _same_move(place, mv)
            if mm is None:                                # the site cancels the premove
                place.pop()
                continue
            place.push(mm)
            after = self.score(place, side)               # his move + our premove, his turn
            place.pop()
            place.pop()
            if after is None:
                return None
            loss = int(quiet - after)
            if loss > worst_loss:
                worst_loss, worst_o = loss, str(o_uci)
            if worst_loss > max_loss:
                break
        return worst_loss <= max_loss, worst_loss, worst_o


def confirm(board: chess.Board, uci: str, sf_path: str, side="w", answers=None,
            max_loss: int = 60, depth: int = DEFAULT_DEPTH) -> tuple[bool, int, str | None] | None:
    """One-shot version of `PremoveVerifier.confirm` (one engine for one question)."""
    v = PremoveVerifier(sf_path, depth=depth)
    try:
        return v.confirm(board, uci, side, answers, max_loss)
    finally:
        v.close()
