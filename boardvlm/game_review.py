"""v3.27: Game Review — a chess.com-style analysis of a whole game, inside our launcher.

`review_game(moves, evaluate, ...)` walks the game, asks Stockfish for the eval of every
position and grades each move with `move_marks.classify` (the same nine classes).

`evaluate(fen, moves_uci)` is injected: the real one wraps `engine.Stockfish.analyze`
(depth 12 by default), the tests pass a dict, so the whole review is testable without a
chess engine.

The output is one plain dict (JSON-ready) the review window draws:

    {
      "white": {"accuracy": 87.4, "counts": {"best": 12, ...}},
      "black": {"accuracy": 71.2, "counts": {...}},
      "moves": [{"ply": 1, "san": "e4", "uci": "e2e4", "side": "w", "cp": 24,
                 "loss_cp": 0.0, "mark": "book", "accuracy": 100.0, "best": "e2e4",
                 "phase": "opening"}, ...],
      "opening": "1. e4 e5 2. Nf3 ...",
      "result": "*"
    }
"""
from __future__ import annotations

from dataclasses import dataclass, field

import chess

from . import move_marks as MM

BOOK_PLIES = 8               # a move inside the first 8 plies that is the engine's best = book
WINNING_CP = 250.0           # "clearly winning" threshold for the brilliant/blunder rules


@dataclass
class ReviewResult:
    moves: list[dict] = field(default_factory=list)
    white: dict = field(default_factory=lambda: {"accuracy": 0.0, "counts": {}})
    black: dict = field(default_factory=lambda: {"accuracy": 0.0, "counts": {}})
    opening: str = ""
    result: str = "*"
    error: str = ""

    def to_dict(self) -> dict:
        return {"moves": self.moves, "white": self.white, "black": self.black,
                "opening": self.opening, "result": self.result, "error": self.error}


class _Score:
    """The evaluation of one position from WHITE's point of view (cp, or ±10000 for a mate)."""

    __slots__ = ("cp", "best")

    def __init__(self, cp: float, best: str = ""):
        self.cp = float(cp)
        self.best = str(best or "")


def _score_from_info(info: dict | None, board: chess.Board) -> _Score:
    """Stockfish info dict ({'score_kind', 'score', 'pv'}) -> white-perspective cp + best move."""
    if not info:
        return _Score(0.0, "")
    kind = str(info.get("score_kind") or "cp")
    val = float(info.get("score") or 0.0)
    # the engine speaks from the side to move: flip it to White's view
    sign = 1.0 if board.turn == chess.WHITE else -1.0
    if kind.startswith("mate"):
        cp = sign * MM.cp_after_mate(int(val) if val else 0)
    else:
        cp = sign * val
    pv = info.get("pv") or []
    return _Score(max(-10000.0, min(10000.0, cp)), str(pv[0]) if pv else "")


def _material(after: chess.Board) -> int:
    """Material balance from White's point of view (pawns = 1)."""
    vals = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
    total = 0
    for p in after.piece_map().values():
        v = vals.get(p.piece_type, 0)
        total += v if p.color == chess.WHITE else -v
    return total


def _is_sacrifice(before: chess.Board, after: chess.Board, mover_white: bool,
                  win_loss: float, still_winning: bool) -> bool:
    """Did the mover give away material on purpose (a real sacrifice, not a capture back)?"""
    if not (still_winning or win_loss >= -1e9):
        return False
    mat_before = _material(before) * (1 if mover_white else -1)
    mat_after = _material(after) * (1 if mover_white else -1)
    return (mat_before - mat_after) >= 2          # at least a piece/pawn given for nothing


def _is_only_move(sf, board: chess.Board, best_uci: str, depth: int) -> bool:
    """Is the best move the ONLY one that keeps the evaluation?  (previous position, best)

    A cheap check: if the position has no other legal move -> True; otherwise ask the engine
    whether the second-best alternative is much worse (multipv 2).
    """
    try:
        n = board.legal_moves.count()
    except Exception:  # noqa: BLE001
        return False
    if n <= 1:
        return True
    try:
        lines = sf.analyze_multi(board.fen(), depth=depth, multipv=2) or []
    except Exception:  # noqa: BLE001 - no multipv -> never "only move"
        return False
    if len(lines) < 2:
        return True
    first, second = lines[0], lines[1]
    if first.get("pv", [""])[0] != best_uci:
        return False
    v1 = float(first.get("cp") if first.get("score_kind") == "cp" else
               MM.cp_after_mate(first.get("score")) if first.get("score_kind", "").startswith("mate")
               else 0.0)
    v2 = float(second.get("cp") if second.get("score_kind") == "cp" else
               MM.cp_after_mate(second.get("score")) if second.get("score_kind", "").startswith("mate")
               else 0.0)
    return (v1 - v2) >= 150.0        # the second move loses a lot: the first one is "only"


def review_game(moves_uci: list[str], evaluate, *, start_fen: str | None = None,
                result: str = "*", depth: int = 12, sf=None,
                progress=None, book_plies: int = BOOK_PLIES) -> ReviewResult:
    """Grade every move of a game.

    `evaluate(fen, next_moves_uci) -> info dict` is the Stockfish call; it must return
    {"score_kind": "cp"|"mate", "score": number, "pv": [uci, ...]} spoken from the side to
    move.  `sf` is optional: when given, "the only move" (great) is detected too.
    """
    res = ReviewResult(result=str(result or "*"))
    board = chess.Board(start_fen) if start_fen else chess.Board()
    start = board.copy()

    # eval of the position BEFORE each move, plus the best move in it
    scores: list[_Score] = []
    bests: list[str] = []
    for i, uci in enumerate(moves_uci):
        try:
            info = evaluate(board.fen(), list(moves_uci[i:]))
        except Exception as e:  # noqa: BLE001 - no eval -> the review stops cleanly
            res.error = f"evaluate failed at ply {i + 1}: {e}"
            break
        sc = _score_from_info(info, board)
        scores.append(sc)
        bests.append(sc.best)
        if progress is not None:
            progress(i + 1, len(moves_uci))
        # advance the board (a broken move ends the review: the rest is unknown)
        try:
            mv = chess.Move.from_uci(str(uci))
            if mv not in board.legal_moves:
                mv = board.parse_san(str(uci))     # a SAN move list is accepted too
        except Exception:  # noqa: BLE001
            res.error = f"illegal move at ply {i + 1}: {uci}"
            break
        board.push(mv)

    if not scores:
        return res

    # eval AFTER each move = the eval of the next position (flipped to White's view) —
    # the last move of the game has no next position: use the engine's value of the final one
    if board is not None and len(scores) == len(moves_uci):
        try:
            final = _score_from_info(evaluate(board.fen(), []), board)
        except Exception:  # noqa: BLE001
            final = scores[-1]
    else:
        final = scores[-1]

    san_moves: list[str] = []
    b = start.copy() if start_fen else chess.Board()
    acc: dict[str, list[float]] = {"w": [], "b": []}
    counts: dict[str, dict[str, int]] = {"w": {}, "b": {}}
    for i, uci in enumerate(moves_uci[:len(scores)]):
        try:
            mv = chess.Move.from_uci(str(uci))
            if mv not in b.legal_moves:
                mv = b.parse_san(str(uci))
        except Exception:  # noqa: BLE001
            break
        side = "w" if b.turn == chess.WHITE else "b"
        mover_white = side == "w"
        san = b.san(mv)
        san_moves.append(san)
        before_board = b.copy()
        # eval before (white view) and after (white view, the next score or the final one)
        cp_before = scores[i].cp
        cp_after = scores[i + 1].cp if i + 1 < len(scores) else final.cp
        # convert both to the MOVER's point of view
        f = 1.0 if mover_white else -1.0
        m_before = max(-10000.0, min(10000.0, cp_before * f))
        m_after = max(-10000.0, min(10000.0, cp_after * f))
        w_before = MM.win_prob(m_before)
        w_after = MM.win_prob(m_after)
        win_loss = max(0.0, w_before - w_after)
        loss_cp = max(0.0, m_before - m_after)
        is_best = bool(bests[i]) and (mv.uci() == bests[i])
        is_book = (i < int(book_plies)) and is_best
        was_winning = m_before >= WINNING_CP
        still_winning = m_after >= WINNING_CP
        b.push(mv)
        is_mate = after_mate(b)
        sac = (is_best and _is_sacrifice(before_board, b, mover_white, win_loss, still_winning))
        only = bool(is_best and sf is not None and _is_only_move(
            sf, before_board, bests[i], max(6, int(depth) // 2)))
        ev = MM.MoveEval(loss_cp=loss_cp, win_loss=win_loss, is_best=is_best,
                         is_book=is_book, is_only=only, is_sacrifice=sac,
                         was_winning=was_winning, still_winning=still_winning, is_mate=is_mate)
        gid = MM.classify(ev)
        acc_move = MM.accuracy(w_before, w_after)
        acc[side].append(acc_move)
        counts[side][gid] = counts[side].get(gid, 0) + 1
        res.moves.append({
            "ply": i + 1, "san": san, "uci": mv.uci(), "side": side,
            "cp": round(cp_after if mover_white else -cp_after, 1),
            "loss_cp": round(loss_cp, 1), "win_loss": round(win_loss, 4),
            "mark": gid, "accuracy": round(acc_move, 1),
            "best": bests[i] if not is_best else "",
            "phase": phase_of(before_board),
        })

    for side in ("w", "b"):
        vals = acc[side]
        res.__dict__["white" if side == "w" else "black"] = {
            "accuracy": round(sum(vals) / len(vals), 1) if vals else 0.0,
            "counts": counts[side],
        }
    res.opening = " ".join(san_moves[:min(8, len(san_moves))])
    return res


def after_mate(board: chess.Board) -> bool:
    """The move that was just played delivered mate / ended the game by mate."""
    try:
        return bool(board.is_checkmate())
    except Exception:  # noqa: BLE001
        return False


def phase_of(board: chess.Board) -> str:
    """opening / middlegame / endgame by the number of pieces left (chess.com-like)."""
    n = len(board.piece_map())
    if n >= 25:
        return "opening"
    if n <= 12:
        return "endgame"
    return "middlegame"


def summary_line(res: ReviewResult, lang: str = "ru") -> str:
    """One line for the window header: 'Точность: белые 87.4% · чёрные 71.2%'."""
    w = float((res.white or {}).get("accuracy") or 0.0)
    b = float((res.black or {}).get("accuracy") or 0.0)
    if str(lang).lower().startswith("ru"):
        return f"Точность: белые {w:.1f}%  ·  чёрные {b:.1f}%"
    return f"Accuracy: white {w:.1f}%  ·  black {b:.1f}%"


class StockfishEvaluator:
    """The real `evaluate` for `review_game`: a long-lived Stockfish, `go depth N`."""

    def __init__(self, sf_path: str, depth: int = 12, hash_mb: int = 64, threads: int = 2):
        from .engine import Stockfish           # local import: no engine needed for tests
        self.sf = Stockfish(sf_path, threads=threads, hash_mb=hash_mb)
        self.depth = int(depth)

    def __call__(self, fen: str, _moves: list[str] | None = None) -> dict:
        info = self.sf.analyze(fen, depth=self.depth, multipv=1)
        return info or {}

    def close(self) -> None:
        try:
            self.sf.close()
        except Exception:  # noqa: BLE001
            pass
