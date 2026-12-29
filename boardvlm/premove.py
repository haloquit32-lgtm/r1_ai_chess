"""Premoves (v3.11): a move made while the OPPONENT is to move.

The site keeps a premove and plays it the instant the opponent's move arrives, so the whole
reply is instantaneous.  Everything here works on the POSITION only (no site UI is read), so
the same code recognises premoves on any site and in any game:

  * `detect_premove` - a move of MY colour appeared on the board while it is the opponent's
    turn: that picture can only be a premove (a normal move is impossible then);
  * `decide`         - what to premove: a mate premove if there is one, else the SAFEST move:
    think ahead (his likely answers -> our reply) and take a move that holds in the worst
    case, including "does he have an answer to it at all" (`_answer_score`);
  * `premove_mate`   - our move that checkmates right after his move (the instant mate).

`quick_eval` is a cheap static score (material + piece-square) used to compare candidates
without an engine call; tests and the session may pass any `evaluate(board, side) -> int`.
"""
from __future__ import annotations

from dataclasses import dataclass

import chess

MATE = 100_000
"""Score of a mate: bigger than any material difference."""

CANCEL_PENALTY = 60
"""Centipawns taken off a premove that the opponent's move made illegal (the site drops it)."""

# --- the static evaluation: material + piece-square tables (a8..h1 reading order) ----------
_VALUE = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330,
          chess.ROOK: 500, chess.QUEEN: 900, chess.KING: 0}

_PAWN = (
    0, 0, 0, 0, 0, 0, 0, 0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
    5, 5, 10, 25, 25, 10, 5, 5,
    0, 0, 0, 20, 20, 0, 0, 0,
    5, -5, -10, 0, 0, -10, -5, 5,
    5, 10, 10, -20, -20, 10, 10, 5,
    0, 0, 0, 0, 0, 0, 0, 0,
)
_KNIGHT = (
    -50, -40, -30, -30, -30, -30, -40, -50,
    -40, -20, 0, 0, 0, 0, -20, -40,
    -30, 0, 10, 15, 15, 10, 0, -30,
    -30, 5, 15, 20, 20, 15, 5, -30,
    -30, 0, 15, 20, 20, 15, 0, -30,
    -30, 5, 10, 15, 15, 10, 5, -30,
    -40, -20, 0, 5, 5, 0, -20, -40,
    -50, -40, -30, -30, -30, -30, -40, -50,
)
_BISHOP = (
    -20, -10, -10, -10, -10, -10, -10, -20,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -10, 0, 5, 10, 10, 5, 0, -10,
    -10, 5, 5, 10, 10, 5, 5, -10,
    -10, 0, 10, 10, 10, 10, 0, -10,
    -10, 10, 10, 10, 10, 10, 10, -10,
    -10, 5, 0, 0, 0, 0, 5, -10,
    -20, -10, -10, -10, -10, -10, -10, -20,
)
_ROOK = (
    0, 0, 0, 0, 0, 0, 0, 0,
    5, 10, 10, 10, 10, 10, 10, 5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    0, 0, 0, 5, 5, 0, 0, 0,
)
_QUEEN = (
    -20, -10, -10, -5, -5, -10, -10, -20,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -10, 0, 5, 5, 5, 5, 0, -10,
    -5, 0, 5, 5, 5, 5, 0, -5,
    0, 0, 5, 5, 5, 5, 0, -5,
    -10, 5, 5, 5, 5, 5, 0, -10,
    -10, 0, 5, 0, 0, 0, 0, -10,
    -20, -10, -10, -5, -5, -10, -10, -20,
)
_KING = (
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -20, -30, -30, -40, -40, -30, -30, -20,
    -10, -20, -20, -20, -20, -20, -20, -10,
    20, 20, 0, 0, 0, 0, 20, 20,
    20, 30, 10, 0, 0, 10, 30, 20,
)
_PST = {chess.PAWN: _PAWN, chess.KNIGHT: _KNIGHT, chess.BISHOP: _BISHOP,
        chess.ROOK: _ROOK, chess.QUEEN: _QUEEN, chess.KING: _KING}


def colour_of(side) -> chess.Color:
    """'w'/'b' (or a bool / chess.WHITE / chess.BLACK) -> chess.WHITE / chess.BLACK."""
    if side in ("w", "white", True):
        return chess.WHITE
    return chess.BLACK


def _pst_index(square: int, color: chess.Color) -> int:
    """The table index of a square: the tables read a8..h1, a black piece is mirrored."""
    rank, file = square >> 3, square & 7
    if color == chess.BLACK:
        rank = 7 - rank
    return (7 - rank) * 8 + file


def quick_eval(board: chess.Board, side="w") -> int:
    """Static score in centipawns from `side`'s point of view: material + piece-square.

    Deliberately cheap (no search): it only has to tell a safe premove from a blunder (a hung
    piece, an allowed mate). Not a replacement for Stockfish - for the engine the session
    passes its own evaluator.
    """
    mine = colour_of(side)
    if board.is_checkmate():
        return -MATE if board.turn == mine else MATE
    if board.is_stalemate() or board.is_insufficient_material():
        return 0
    total = 0
    for sq, piece in board.piece_map().items():
        v = _VALUE[piece.piece_type] + _PST[piece.piece_type][_pst_index(sq, piece.color)]
        total += v if piece.color == chess.WHITE else -v
    return total if mine == chess.WHITE else -total


def my_turn_copy(board: chess.Board, side="w") -> chess.Board:
    """The same position with `side` to move: the base for premove legality.

    The en-passant square belongs to the side that was to move (the opponent), so it is
    dropped: with the turn flipped it would describe a capture that cannot exist in this
    position.
    """
    b = board.copy()
    b.turn = colour_of(side)
    b.ep_square = None
    b.halfmove_clock = 0
    return b


def _key(mv: chess.Move) -> tuple[int, int, int | None]:
    return mv.from_square, mv.to_square, mv.promotion


def _same_move(after: chess.Board, mv: chess.Move) -> chess.Move | None:
    """`mv` as a legal move of `after` (same from/to/promotion), or None when it is illegal."""
    for m in after.legal_moves:
        if (m.from_square == mv.from_square and m.to_square == mv.to_square
                and m.promotion == mv.promotion):
            return m
    return None


def detect_premove(board: chess.Board | None, placement: str, side="w") -> str | None:
    """The uci of the premove when `placement` is `board` plus one move of MY colour.

    While it is the opponent's turn a move of my colour on the board can only be a premove,
    on any site: this compares positions, not interfaces. Returns None when the picture is
    not such a move (his own move, a two-move jump, a rewind, the same position).
    """
    if board is None or not placement:
        return None
    mine = colour_of(side)
    if board.turn == mine:
        return None                      # it is my move: a normal move, not a premove
    base = board.copy()
    base.turn = mine
    try:
        moves = list(base.legal_moves)
    except Exception:  # noqa: BLE001 - a broken position: no premove rather than an exception
        return None
    for mv in moves:
        b = base.copy()
        b.push(mv)
        if b.board_fen() == placement:
            return mv.uci()
    return None


def mate_in_one(board: chess.Board) -> list[str]:
    """Moves of the side to move that checkmate at once (uci). Empty when there is none."""
    out: list[str] = []
    if board is None:
        return out
    for mv in board.legal_moves:
        if not board.gives_check(mv):
            continue
        b = board.copy()
        b.push(mv)
        if b.is_checkmate():
            out.append(mv.uci())
    return out


def premove_mate(board: chess.Board, side="w", opponent_moves=None) -> str | None:
    """Our move that is checkmate right after the opponent's move -> an instant mate premove.

    `opponent_moves=None`: every legal answer of his is tried - the mate is FORCED (he has no
    escape). A list: only those (predicted) answers have to be mated - an insurance premove,
    the fastest way to finish when the prediction holds.
    """
    if board is None:
        return None
    mine = colour_of(side)
    if board.turn == mine:
        return None                      # his turn only: a premove exists only then
    if opponent_moves is None:
        opp = [m.uci() for m in board.legal_moves]
    else:
        opp = [str(u) for u in opponent_moves if u]
    if not opp:
        return None

    after_boards: list[chess.Board] = []
    for o_uci in opp:
        try:
            o = chess.Move.from_uci(o_uci)
        except ValueError:
            return None
        if o not in board.legal_moves:
            return None
        b = board.copy()
        b.push(o)
        if b.turn != mine:
            return None
        after_boards.append(b)

    # a premove has to be legal after EVERY answer we consider
    legal_keys = [{_key(m) for m in b.legal_moves} for b in after_boards]
    common = set.intersection(*legal_keys) if legal_keys else set()
    if not common:
        return None
    # only a move that gives check in at least one line can be the mate
    checking = set()
    for b in after_boards:
        for m in b.legal_moves:
            k = _key(m)
            if k in common and b.gives_check(m):
                checking.add(k)
    # `sorted`: several mate premoves can exist and the choice must not depend on the hash seed
    for key in sorted(common & checking):
        ok = True
        for b in after_boards:
            c = b.copy()
            c.push(chess.Move(key[0], key[1], promotion=key[2]))
            if not c.is_checkmate():
                ok = False
                break
        if ok:
            return chess.Move(key[0], key[1], promotion=key[2]).uci()
    return None


@dataclass
class Decision:
    """A chosen premove: what to drag, why, and how bad the worst answer is."""
    uci: str
    kind: str                       # "mate" | "safe"
    score: int = 0                  # worst-case score for us, centipawns (`evaluate`)
    answer: str | None = None       # his move that is the worst for us (uci)
    reason: str = ""


def _answer_score(after: chess.Board, side, evaluate) -> int:
    """Score for us after OUR premove is on the board, with his best answer included.

    "He has no answer to the move": even his best reply leaves us at this value. A mate is
    +MATE, a stalemate 0.
    """
    if after.is_checkmate():
        return MATE
    if after.is_stalemate() or after.is_insufficient_material():
        return 0
    worst = None
    for r in after.legal_moves:
        b = after.copy()
        b.push(r)
        sc = evaluate(b, side)
        if worst is None or sc < worst:
            worst = sc
    return 0 if worst is None else worst


def _after_boards(board: chess.Board, opp: list[str]) -> list[tuple[str, chess.Board]]:
    """[(his move, position after it)] for the legal answers only."""
    out: list[tuple[str, chess.Board]] = []
    for o_uci in opp:
        try:
            o = chess.Move.from_uci(o_uci)
        except ValueError:
            continue
        if o not in board.legal_moves:
            continue
        b = board.copy()
        b.push(o)
        out.append((o_uci, b))
    return out


def safe_premove(board: chess.Board, side="w", opponent_moves=None, candidates=None,
                 evaluate=None, min_score: int | None = None) -> Decision | None:
    """The premove that holds in the worst case among his likely answers.

    For every candidate premove and every likely opponent answer the position is scored from
    our side with his best reply included (`_answer_score`). A premove the answer made illegal
    is scored as "the site drops it" (no gain, no loss - a small penalty). The candidate with
    the best worst case wins; with `min_score` it is only returned when it reaches that bar
    (the session passes the current standing minus a slack, so a premove never makes the
    position worse).
    """
    ev = evaluate or quick_eval
    if board is None:
        return None
    mine = colour_of(side)
    if board.turn == mine:
        return None                      # my turn: play a normal move, not a premove
    opp = [str(u) for u in (opponent_moves or []) if u]
    if not opp:
        opp = [m.uci() for m in board.legal_moves]
    after = _after_boards(board, opp)
    if not after:
        return None

    # Candidate premoves are the moves that are legal AFTER one of his answers: a capture
    # like exd5 only becomes legal after ...d5, so the list cannot come from the position
    # before his move. One move object per (from, to, promotion).
    pool: dict[tuple, chess.Move] = {}
    for _o_uci, after_o in after:
        for m in after_o.legal_moves:
            pool.setdefault(_key(m), m)
    want = {str(u) for u in (candidates or []) if u}
    cand = [m for m in pool.values() if m.uci() in want] if want else []
    if not cand:
        # no engine replies given: take the best few moves after his most likely answer
        after0 = after[0][1]
        scored: list[tuple[int, chess.Move]] = []
        for mv in pool.values():
            mm = _same_move(after0, mv)
            if mm is None:
                continue
            b = after0.copy()
            b.push(mm)
            scored.append((ev(b, side), mv))
        scored.sort(key=lambda x: -x[0])
        cand = [mv for _, mv in scored[:6]]
    if not cand:
        return None

    best: Decision | None = None
    for mv in cand:
        worst: int | None = None
        worst_o: str | None = None
        for o_uci, after_o in after:
            mm = _same_move(after_o, mv)
            if mm is None:
                # his answer made the premove illegal: the site drops it and we play normally
                sc = ev(after_o, side) - CANCEL_PENALTY
            else:
                b = after_o.copy()
                b.push(mm)
                sc = _answer_score(b, side, ev)
            if worst is None or sc < worst:
                worst, worst_o = sc, o_uci
        if worst is None:
            continue
        if best is None or worst > best.score:
            best = Decision(mv.uci(), "safe", worst, worst_o)
    if best is None:
        return None
    if min_score is not None and best.score < min_score:
        return None
    best.reason = f"worst case {best.score} cp after {best.answer}"
    return best


def decide(board: chess.Board, side="w", opponent_moves=None, candidates=None,
           evaluate=None, min_score: int | None = None, mate: bool = True) -> Decision | None:
    """What to premove now: a mate premove first, else the safest move that holds.

    `opponent_moves` = his likely answers, best first (engine MultiPV); `candidates` = our
    replies the engine suggested for those lines.
    """
    if board is None:
        return None
    if board.turn == colour_of(side):
        return None
    if mate:
        forced = premove_mate(board, side, None)          # he has no escape at all
        if forced:
            return Decision(forced, "mate", MATE, None, "mate after any answer")
        if opponent_moves:
            guess = premove_mate(board, side, [str(u) for u in list(opponent_moves)[:2]])
            if guess:
                return Decision(guess, "mate", MATE, str(list(opponent_moves)[0]),
                                "mate after his likely answer")
    return safe_premove(board, side, opponent_moves, candidates, evaluate, min_score)


def likely_lines(infos: dict | None, limit: int = 3) -> tuple[list[str], list[str]]:
    """(his likely moves, our replies) from the engine MultiPV lines (index 1 = best line).

    On the opponent's turn a line is [his move, our reply, ...], so the first two moves of
    every line are exactly the prediction a premove needs.
    """
    opp: list[str] = []
    rep: list[str] = []
    for idx in sorted((infos or {}).keys()):
        info = (infos or {}).get(idx) or {}
        pv = info.get("pv") or []
        if not pv:
            continue
        opp.append(str(pv[0]))
        if len(pv) > 1:
            rep.append(str(pv[1]))
        if len(opp) >= limit:
            break
    return opp, rep
