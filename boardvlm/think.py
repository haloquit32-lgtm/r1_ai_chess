"""Thought stream: what the network sees on the board and what follows from it.

Every line from here goes to the live-mode log with the ``[thought]`` prefix.
The app is English-only: the old bilingual helpers are kept as no-op shims so
existing call sites (``think._t(...)``, ``think.ru_san(...)`` ...) keep working.
"""
from __future__ import annotations

import chess


def score_to_white(line: dict, turn: str) -> tuple[str, int]:
    """Score relative to White: ('cp', 34) or ('mate', -3).

    v3.21: a local copy of the two-line helper (same as boardvlm.engine's) so that think.py
    does not import boardvlm.engine: the lite bundle has NO Stockfish and excludes that
    module - a stale import here crashed the frozen exe at start-up.
    """
    sign = 1 if turn == "w" else -1
    return line["score_kind"], sign * line["score"]

_LANG = "en"

PIECE_EN = {"P": "pawn", "N": "knight", "B": "bishop", "R": "rook", "Q": "queen", "K": "king",
            "p": "pawn", "n": "knight", "b": "bishop", "r": "rook", "q": "queen", "k": "king"}
# legacy alias (older imports referenced PIECE_RU)
PIECE_RU = PIECE_EN
VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


def set_lang(lang: str | None) -> str:
    """Accepted for backwards compatibility; the app is English-only, so this returns 'en'."""
    return _LANG


def get_lang() -> str:
    return _LANG


def _en() -> bool:
    return True


def _t(_legacy, en: str = "") -> str:
    """Return the English text.

    Old code called ``_t(russian, english)``; with the Russian text gone this simply
    returns the English argument (or the only argument when called with one).
    """
    return en if isinstance(en, str) and en else (_legacy if isinstance(_legacy, str) else "")


def _plural(n: int, one: str, few: str, many: str) -> str:
    n = abs(int(n))
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many


def _n_thing(n: int, _ru_one: str = "", _ru_few: str = "", _ru_many: str = "",
             en_one: str = "", en_many: str = "") -> str:
    """'5 pieces' / '1 piece'.  The Russian arguments are legacy and ignored."""
    word = en_one if n == 1 else (en_many or en_one)
    return f"{n} {word}".rstrip()


def ru_san(san: str | None) -> str:
    """SAN in English: Nf3 -> Nf3, O-O -> 'O-O (king-side castling)'."""
    if not san:
        return ""
    if san in ("O-O", "0-0"):
        return "O-O (king-side castling)"
    if san in ("O-O-O", "0-0-0"):
        return "O-O-O (queen-side castling)"
    return san


def piece_ru(piece: chess.Piece | None) -> str:
    """English piece name (the function keeps its historical name)."""
    if piece is None:
        return ""
    return PIECE_EN.get(piece.symbol(), "")


def material(board: chess.Board) -> int:
    """Material: white minus black, in pawns."""
    s = 0
    for p in board.piece_map().values():
        v = VALUES.get(p.piece_type, 0)
        s += v if p.color == chess.WHITE else -v
    return s


_CASTLING_SPECS = ((True, "e1g1", chess.BB_H1), (True, "e1c1", chess.BB_A1),
                   (False, "e8g8", chess.BB_H8), (False, "e8c8", chess.BB_A8))


def castling_candidates(board: chess.Board):
    """Castling moves of the side to move that the board does not know how to make.

    The tracked board does not carry castling rights (a screenshot does not show them), so
    O-O / O-O-O are not among its legal moves and the king's two-square move used to look
    like "the position jumped". Returns [(board_after, san, move)] for castling moves that
    are legal once the right rook's right is granted.
    """
    out = []
    turn = board.turn
    for white, uci, rook in _CASTLING_SPECS:
        if white != bool(turn):
            continue
        try:
            mv = chess.Move.from_uci(uci)
        except ValueError:
            continue
        king = board.piece_at(mv.from_square)
        if king is None or king.piece_type != chess.KING or king.color != turn:
            continue
        cand = board.copy()
        cand.castling_rights = int(cand.castling_rights) | int(rook)
        if mv not in cand.legal_moves:
            continue
        after = cand.copy()
        after.push(mv)
        out.append((after, cand.san(mv), mv))
    return out


def find_move(before: chess.Board, after: chess.Board):
    """(san, move) of the move that turns `before` into `after`; (None, None) if there is none."""
    target = after.board_fen()
    # v3.9: a candidate move has to touch a square whose piece differs - the loop used to
    # copy + push + format every legal move (~3 ms per move on the live path)
    diff = {sq for sq in chess.SQUARES if before.piece_at(sq) != after.piece_at(sq)}
    for mv in before.legal_moves:
        if mv.from_square not in diff and mv.to_square not in diff:
            continue
        nb = before.copy()
        nb.push(mv)
        if nb.board_fen() == target:
            return before.san(mv), mv
    # castling: the tracked board has no castling rights, so O-O is not in legal_moves
    for after_c, san, mv in castling_candidates(before):
        if after_c.board_fen() == target:
            return san, mv
    return None, None


def variation_ru(board: chess.Board, pv_uci: list[str], limit: int = 6) -> str:
    """Main line of Stockfish: 'Ng1-f3 Kg8-h8 ...'."""
    b = board.copy()
    out = []
    for uci in list(pv_uci)[:limit]:
        try:
            mv = chess.Move.from_uci(uci)
        except ValueError:
            break
        if mv not in b.legal_moves:
            break
        out.append(ru_san(b.san(mv)))
        b.push(mv)
    return " ".join(out)


# modern aliases
san = ru_san
piece_name = piece_ru
variation = variation_ru


def _side(color: bool) -> str:
    return "white" if color else "black"


def explain_position(board: chess.Board, rec=None, my_turn: bool | None = None) -> str:
    """What is visible on the board: piece count, material, last move from the highlight, side to move."""
    pieces = board.piece_map()
    w = sum(1 for p in pieces.values() if p.color == chess.WHITE)
    b = len(pieces) - w
    mat = material(board)
    who = _side(board.turn)
    lines = [f"I see a position: {_n_thing(len(pieces), '', '', '', 'piece', 'pieces')} "
             f"(white {w}, black {b}), material {mat:+d}."]

    lm = getattr(rec, "last_move", None) if rec is not None else None
    if isinstance(lm, str) and len(lm) >= 4:
        try:
            to_sq = chess.parse_square(lm[2:4])
            pc = board.piece_at(to_sq)
            nm = piece_ru(pc)
            lines.append(f"The highlight shows the last move: {lm[:2]}-{lm[2:4]}"
                         + (f" ({nm})." if nm else "."))
        except ValueError:
            pass

    conf = getattr(rec, "confidence", None) if rec is not None else None
    if conf:
        lines.append(f"Board reading confidence: {float(conf):.2f}.")

    if rec is None:
        lines.append(f"Side to move: {who}.")
    elif getattr(rec, "turn_known", False):
        lines.append(f"Side to move (from the highlight): {who}.")
    else:
        lines.append(f"Side to move is not visible on the picture, taking it from the previous "
                     f"position: {who}.")

    over = game_over_text(board)
    if over:
        lines.append(over)
    else:
        chk = check_text(board)
        if chk:
            lines.append(chk)
    if over:
        return "\n".join(lines)

    if my_turn is True:
        lines.append("It is my turn — showing my best move.")
    elif my_turn is False:
        lines.append("It is the opponent's move — showing their best move.")
    return "\n".join(lines)


def explain_move(before: chess.Board, after: chess.Board) -> str:
    """What the move was: 'Got the move: e2-e4 (pawn; e2 -> e4). Now it is black's turn.'"""
    san_, mv = find_move(before, after)
    if san_ is None or mv is None:
        return ""
    pc = before.piece_at(mv.from_square)
    taken = before.piece_at(mv.to_square)
    what = piece_ru(pc) or "piece"
    if taken is not None:
        what += f", captures the {piece_ru(taken)}"
    frm, to = chess.square_name(mv.from_square), chess.square_name(mv.to_square)
    turn_en = "white" if after.turn else "black"
    base = f"Got the move: {ru_san(san_)} ({what}; {frm} -> {to}). Now it is {turn_en}'s turn."
    # check / mate / stalemate after this move
    over = game_over_text(after)
    if over:
        return base + " " + over
    chk = check_text(after)
    if chk:
        return base + " " + chk
    return base


def explain_rewind(before: chess.Board, after: chess.Board) -> str:
    """The position changed by more than one move: a rewind of the game or a rearrangement."""
    diff = sum(1 for sq in chess.SQUARES if before.piece_at(sq) != after.piece_at(sq))
    turn = _side(after.turn)
    return (f"The position changed by more than one move: {_n_thing(diff, '', '', '', 'square', 'squares')} "
            f"differ. Looks like the game was rewound or the pieces were rearranged. "
            f"Re-reading the board; {turn} to move.")


def check_text(board: chess.Board) -> str:
    """'Check! ...' when the side to move is in check (and it is not mate)."""
    if board.is_checkmate() or not board.is_check():
        return ""
    who_en = "white" if board.turn else "black"
    return f"Check! {who_en.capitalize()} to move — must get out of check."


def game_result(board: chess.Board, my_side: str | None = None) -> str:
    """Result of a finished game, told for the player when `my_side` ("w"/"b") is known.

    "Checkmate - you won" / "Checkmate - you lost" / "Stalemate - draw" / ... and "" while the
    game is still on.  `my_side` None keeps the neutral "Checkmate! White wins" wording.
    """
    if board.is_checkmate():
        winner_white = not board.turn
        if my_side in ("w", "b"):
            won = (my_side == "w") == winner_white
            return "Checkmate - you won" if won else "Checkmate - you lost"
        return f"Checkmate! {'White' if winner_white else 'Black'} wins"
    if board.is_stalemate():
        return "Stalemate - draw"
    if board.is_insufficient_material():
        return "Draw: insufficient material"
    if board.is_seventyfive_moves() or board.is_fivefold_repetition():
        return "Draw"
    return ""


def mate_in_one(board: chess.Board) -> chess.Move | None:
    """The mating move for the side to move, if there is one (v3.8).

    Used when the board is covered by the site's result window right after a move: the
    previous position said "mate in 1", the position after the move cannot be read - the
    game is over and the side to move delivered mate.
    """
    if board is None or board.is_game_over(claim_draw=False):
        return None
    try:
        for mv in list(board.legal_moves):
            board.push(mv)
            mate = board.is_checkmate()
            board.pop()
            if mate:
                return mv
    except Exception:  # noqa: BLE001
        return None
    return None


def game_over_text(board: chess.Board) -> str:
    """'Checkmate! White wins', 'Stalemate — draw' ... or '' while the game is still on."""
    if board.is_checkmate():
        winner_white = not board.turn
        return f"Checkmate! {'White' if winner_white else 'Black'} wins"
    if board.is_stalemate():
        return "Stalemate — draw"
    if board.is_insufficient_material():
        return "Draw: insufficient material"
    if board.is_seventyfive_moves() or board.is_fivefold_repetition():
        return "Draw"
    return ""


def explain_engine(board: chess.Board, info: dict, my_turn: bool | None = None) -> str:
    """What Stockfish is thinking: evaluation, best move, line."""
    if not info:
        return ""
    pv = info.get("pv") or []
    if not pv:
        return ""
    kind, val = score_to_white(info, info.get("_turn") or ("w" if board.turn else "b"))
    if kind == "mate":
        n = abs(int(val))
        ev = f"mate: {_side(val > 0).capitalize()} mates in {n}"
    else:
        p = val / 100.0
        ap = abs(p)
        side = "White" if p > 0 else "Black"
        if ap < 0.3:
            adj = "roughly equal position"
        elif ap < 0.8:
            adj = f"slight edge for {side}"
        elif ap < 1.5:
            adj = f"edge for {side}"
        elif ap < 3.0:
            adj = f"clear edge for {side}"
        else:
            adj = f"big advantage for {side}"
        ev = f"evaluation {p:+.2f} ({adj})"
    depth = info.get("depth", "?")
    human = bool(info.get("human"))     # v3.4: the human-like bot, not Stockfish

    best = pv[0]
    piece_txt = ""
    try:
        mv = chess.Move.from_uci(pv[0])
    except ValueError:
        mv = None
    if mv is not None and mv in board.legal_moves:
        best = ru_san(board.san(mv))
        pc = board.piece_at(mv.from_square)
        if pc is not None:
            piece_txt = (f" ({piece_ru(pc)} {chess.square_name(mv.from_square)}"
                         f"->{chess.square_name(mv.to_square)})")

    how = "human model (2300+ chess.com games)" if human else f"depth {depth}"
    lines = [f"Thinking: {how}, {ev}. Best move: {best}{piece_txt}."]
    var = variation_ru(board, pv, limit=6)
    if var:
        lines.append(f"Line: {var}.")
    if my_turn is True:
        lines.append("It is my turn — the arrow is blue.")
    elif my_turn is False:
        lines.append("It is the opponent's move — the arrow is light blue.")
    return "\n".join(lines)
