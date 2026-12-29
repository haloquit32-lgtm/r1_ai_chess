"""Premoves (v3.11): a move made while the OPPONENT is to move.

The site keeps a premove and plays it the instant the opponent's move arrives, so the whole
reply is instantaneous.  Everything here works on the POSITION only (no site UI is read), so
the same code recognises premoves on any site and in any game:

  * `detect_premove` - a move of MY colour appeared on the board while it is the opponent's
    turn: that picture can only be a premove (a normal move is impossible then);
  * `decide`         - what to premove: a mate premove if there is one, else the SAFEST move:
    the worst case is taken over EVERY legal answer of his (v3.12 - the site plays the premove
    after any move that leaves it legal, not only after the predicted one) and includes "does
    he have an answer to it at all" (`_answer_score`);
  * `premove_mate`   - our move that checkmates right after his move (the instant mate).

`quick_eval` is a cheap static score (material + piece-square) used to compare candidates
without an engine call; tests and the session may pass any `evaluate(board, side) -> int`.
"""
from __future__ import annotations

from dataclasses import dataclass

import chess

MATE = 100_000
"""Score of a mate: bigger than any material difference."""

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


def quick_eval(board: chess.Board, side="w") -> int:
    """Static score in centipawns from `side`'s point of view: material + piece-square.

    Deliberately cheap (no search): it only has to tell a safe premove from a blunder (a hung
    piece, an allowed mate). Not a replacement for Stockfish - for the engine the session
    passes its own evaluator.
    """
    mine = colour_of(side)
    # v3.19: `is_checkmate()` and `is_stalemate()` each asked `is_check()` and each generated
    # legal moves (the second one even twice: is_stalemate calls is_checkmate).  One check,
    # one move generation.
    if board.is_insufficient_material():
        return 0
    if board.is_check():
        if not any(board.generate_legal_moves()):
            return -MATE if board.turn == mine else MATE
    elif not any(board.generate_legal_moves()):
        return 0                     # stalemate
    # v3.12: the piece bitboards instead of piece_map() - same score, 1.8x faster (this runs
    # thousands of times per premove decision: every candidate x every answer of his)
    total = 0
    for pt in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING):
        tab, val = _PST[pt], _VALUE[pt]
        bb = board.pieces_mask(pt, chess.WHITE)
        while bb:                    # white: the tables read a8..h1, rank 8 is index 0
            lsb = bb & -bb
            sq = lsb.bit_length() - 1
            bb ^= lsb
            total += val + tab[(7 - (sq >> 3)) * 8 + (sq & 7)]
        bb = board.pieces_mask(pt, chess.BLACK)
        while bb:                    # black: the same tables mirrored
            lsb = bb & -bb
            sq = lsb.bit_length() - 1
            bb ^= lsb
            total -= val + tab[(sq >> 3) * 8 + (sq & 7)]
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
    """`mv` as a legal move of `after` (same from/to/promotion), or None when it is illegal.

    v3.19: the generation is restricted to the two squares of the move (`from_mask`/`to_mask`):
    a full `legal_moves` list was built for every answer of his for every candidate premove.
    """
    try:
        for m in after.generate_legal_moves(from_mask=chess.BB_SQUARES[mv.from_square],
                                            to_mask=chess.BB_SQUARES[mv.to_square]):
            if m.promotion == mv.promotion:
                return m
        # the masked generation leaves out castling (the king's two-square move) and en
        # passant (a capture onto an EMPTY square): ask `is_legal` directly - it does not
        # build the whole move list either, and it is the exact rule check
        cand = chess.Move(mv.from_square, mv.to_square, promotion=mv.promotion)
        if after.is_legal(cand):
            return cand
    except Exception:  # noqa: BLE001 - an older python-chess: the plain loop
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
    loss: int = 0                   # v3.12: cp the premove may cost vs. playing normally


def _answer_score(after: chess.Board, side, evaluate) -> int:
    """Score for us after OUR premove is on the board, with his best answer included.

    "He has no answer to the move": even his best reply leaves us at this value. A mate is
    +MATE, a stalemate 0.  v3.12: only his captures and checks are tried (plus the quiet
    position) - a static evaluation drops on a capture, a quiet move only shifts a piece-square
    value a little, and this runs for EVERY answer of his for every candidate, so it has to
    stay cheap.  The board is pushed and popped in place (no copies).
    """
    if after.is_checkmate():
        return MATE
    if after.is_stalemate() or after.is_insufficient_material():
        return 0
    worst = evaluate(after, side)
    # v3.19: one push per answer of his instead of two.  `gives_check` pushes and pops the move
    # to ask `is_check()`, and the old loop pushed it again right after: 30 answers x 2 pushes
    # per `_answer_score` call, ~3500 pushes per decision.  Now the move is pushed once and
    # `is_check()` is asked in place; and the recapture scan generates only moves TO the
    # square he moved to (`to_mask`) instead of his whole legal move list again.
    for r in list(after.legal_moves):
        capture = after.is_capture(r)
        after.push(r)
        check = after.is_check()
        if not (capture or check):
            after.pop()
            continue
        sc = evaluate(after, side)
        to_sq = chess.BB_SQUARES[r.to_square]
        for c in after.generate_legal_moves(to_mask=to_sq):
            if not after.is_capture(c):
                continue
            after.push(c)
            sc2 = evaluate(after, side)
            after.pop()
            if sc2 > sc:
                sc = sc2
        after.pop()
        if sc < worst:
            worst = sc
    return worst


def _prepared_answers(board: chess.Board, side, ev) -> list[tuple[chess.Move, int]]:
    """[(his move, our score BEFORE our premove)] for every legal answer of his.

    The same for every candidate premove, so it is computed once per position.
    """
    place = board.copy()
    out: list[tuple[chess.Move, int]] = []
    for o in list(place.legal_moves):
        place.push(o)
        out.append((o, ev(place, side)))
        place.pop()
    return out


def _premove_worst(board: chess.Board, mv: chess.Move, side, ev,
                   prepared: list[tuple[chess.Move, int]] | None = None,
                   stop_over: int | None = None) -> tuple[int, str | None, int]:
    """(worst-case score, his worst answer, worst-case cost) of one premove, over ALL his moves.

    The site plays a premove after ANY answer of his that leaves it legal, so every legal
    answer is scored: the position after the premove with his best reply included
    (`_answer_score`).  An answer that makes the premove illegal drops it on the site: the
    position is then exactly the one after his move - no premove, no cost.

    The cost is measured PER LINE against what his move alone gives us (`quiet`), so a move of
    his that wins material by itself is not counted against the premove: only what the premove
    itself costs counts.  Negative (the premove gained something) is clamped to 0.
    """
    if prepared is None:
        prepared = _prepared_answers(board, side, ev)
    place = board.copy()
    worst: int | None = None
    worst_o: str | None = None
    max_loss = 0
    for o, quiet in prepared:
        o_uci = o.uci()
        place.push(o)
        mm = _same_move(place, mv)
        if mm is None:
            sc = quiet                            # the site drops the premove: just his move
        else:
            place.push(mm)
            sc = _answer_score(place, side, ev)
            place.pop()
        place.pop()
        if worst is None or sc < worst:
            worst, worst_o = sc, o_uci
        if quiet - sc > max_loss:
            max_loss = quiet - sc
            if stop_over is not None and max_loss > stop_over:
                break                             # already too expensive: do not finish
    return (0 if worst is None else worst), worst_o, max_loss


def _pick_answer(answers: list[chess.Move], predicted) -> chess.Move:
    """His predicted answer when it is legal here, else the first legal one."""
    for u in [str(x) for x in (predicted or []) if x]:
        for a in answers:
            if a.uci() == u:
                return a
    return answers[0]


def worst_answers(board: chess.Board, uci: str, side="w", k: int = 3,
                  evaluate=None) -> list[str]:
    """His `k` most punishing answers to this premove (the cheap static scan, worst first).

    v3.15: the engine check (`premove_verify`) verifies a candidate on a handful of his
    answers, not on all 30-40 (each one costs two engine searches).  These are the ones the
    static scan already calls the worst - the tactical shots the engine has to look at.
    """
    ev = evaluate or quick_eval
    try:
        mv = chess.Move.from_uci(str(uci))
    except ValueError:
        return []
    prepared = _prepared_answers(board, side, ev)
    place = board.copy()
    scored: list[tuple[int, str]] = []
    for o, quiet in prepared:
        place.push(o)
        mm = _same_move(place, mv)
        if mm is None:
            sc = quiet
        else:
            place.push(mm)
            sc = _answer_score(place, side, ev)
            place.pop()
        place.pop()
        scored.append((quiet - sc, o.uci()))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [u for _c, u in scored[:max(1, int(k))]]


def safe_premove(board: chess.Board, side="w", opponent_moves=None, candidates=None,
                 evaluate=None, min_score: int | None = None,
                 max_loss: int | None = None) -> Decision | None:
    """The premove that holds NO MATTER WHAT he plays: the worst case over ALL his answers.

    The site plays a premove after ANY move of his that leaves it legal, so the engine's top
    lines are not the worst case - a human plays the move nobody predicted.  v3.12: after
    1.e4 c5 2.Nf3 Nc6 3.Bb5 a premoved castle passed a check over three engine lines and lost
    the bishop to 3...a6!.  Now every legal answer of his is scored: the position after our
    premove with his best reply included (`_answer_score`).  If his answer makes the premove
    illegal the site cancels it: the score is then the position after his move itself.

    The candidate with the best worst case wins.  `max_loss` = how many centipawns the premove
    may cost in the worst line compared with simply playing a normal move after his move (the
    session passes --premove-slack, 60 by default): that is the safety bar.  `min_score` is the
    older absolute bar (worst-case score >= min_score) and is kept for callers that want it.
    `opponent_moves` - his likely answers, best first: only used to pick the candidates when
    the engine gave no replies.
    """
    ev = evaluate or quick_eval
    if board is None:
        return None
    mine = colour_of(side)
    if board.turn == mine:
        return None                      # my turn: play a normal move, not a premove
    if board.is_game_over():
        return None                      # a finished game is never premoved
    place = board.copy()
    answers = list(place.legal_moves)
    if not answers:                      # a broken position: no premove rather than a guess
        return None

    # Candidate premoves are the moves that are legal AFTER one of his answers: a capture
    # like exd5 only becomes legal after ...d5, so the list cannot come from the position
    # before his move. One move object per (from, to, promotion).
    pool: dict[tuple, chess.Move] = {}
    for o in answers:
        place.push(o)
        for m in place.legal_moves:
            pool.setdefault(_key(m), m)
        place.pop()
    want = {str(u) for u in (candidates or []) if u}
    cand = [m for m in pool.values() if m.uci() in want] if want else []
    if not cand:
        # no engine replies given: the best few moves after his most likely answer
        place.push(_pick_answer(answers, opponent_moves))
        scored: list[tuple[int, chess.Move]] = []
        for mv in pool.values():
            mm = _same_move(place, mv)
            if mm is None:
                continue
            place.push(mm)
            scored.append((ev(place, side), mv))
            place.pop()
        place.pop()
        scored.sort(key=lambda x: -x[0])
        cand = [mv for _, mv in scored[:6]]
    if not cand:
        return None

    prepared = _prepared_answers(board, side, ev)
    best: Decision | None = None
    for mv in cand:
        worst, worst_o, loss = _premove_worst(board, mv, side, ev, prepared, max_loss)
        if max_loss is not None and loss > max_loss:
            continue                              # this one may cost too much: never drag it
        if best is None or worst > best.score:
            best = Decision(mv.uci(), "safe", worst, worst_o, loss=loss)
    if best is None:
        return None
    if min_score is not None and best.score < min_score:
        return None
    best.reason = (f"worst case {best.score} cp over all {len(answers)} answers "
                   f"(worst: {best.answer}), costs at most {best.loss} cp")
    return best


def decide(board: chess.Board, side="w", opponent_moves=None, candidates=None,
           evaluate=None, min_score: int | None = None, mate: bool = True,
           max_loss: int | None = None) -> Decision | None:
    """What to premove now: a mate premove first, else the safest move that holds.

    `opponent_moves` = his likely answers, best first (engine MultiPV); `candidates` = our
    replies the engine suggested for those lines.
    """
    if board is None:
        return None
    if board.turn == colour_of(side):
        return None
    if board.is_game_over():
        return None
    ev = evaluate or quick_eval
    if mate:
        forced = premove_mate(board, side, None)          # he has no escape at all
        if forced:
            return Decision(forced, "mate", MATE, None, "mate after any answer")
        if opponent_moves:
            guess = premove_mate(board, side, [str(u) for u in list(opponent_moves)[:2]])
            if guess:
                # v3.12: a guess is not a promise - the premove also fires when he plays
                # something else, as long as it stays legal, so it has to hold there too
                worst, worst_o, loss = _premove_worst(board, chess.Move.from_uci(guess),
                                                     side, ev)
                ok = (min_score is None or worst >= min_score) and (max_loss is None
                                                                    or loss <= max_loss)
                if ok:
                    return Decision(guess, "mate", worst, worst_o, loss=loss,
                                    reason="mate after his likely answer, holds after the others")
    return safe_premove(board, side, opponent_moves, candidates, ev, min_score, max_loss)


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
