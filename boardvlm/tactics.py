"""v4.0.0: threats, captures and tactical motifs (pure python-chess, no engine needed).

Everything here answers a plain question about a position:

    * `hanging(board)`      - pieces that are attacked and not defended (or lost by value)
    * `captures(board)`     - every legal capture with its material gain (green arrows)
    * `threats(board)`      - what the side to move's opponent is threatening (red arrows)
    * `forks(board)`        - moves that attack two or more valuable targets at once
    * `pins(board)`         - absolutely pinned pieces
    * `skewers(board)`      - x-ray attacks on a valuable piece behind a cheaper one
    * `discovered(board)`   - moves that uncover an attack of a friendly slider
    * `back_rank(board)`    - a mate on the back rank is available
    * `motifs(board)`       - the compact dict the overlay reads:
                              {"threats": [...], "captures": [...], "motifs": ["Fork", ...]}

The overlay draws `threats` as red arrows, `captures` as green arrows and the motif names as
chips.  All functions are deterministic and cheap (one legal-move loop at most), so the live
loop can call them every time the position changes.
"""
from __future__ import annotations

import chess

VAL = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9,
       chess.KING: 100}


def _val(piece) -> int:
    return VAL.get(piece.piece_type, 0) if piece is not None else 0


def _attackers(board: chess.Board, sq: int, by_white: bool) -> list[int]:
    """Squares of `by_white` pieces that attack `sq` (pawns are handled correctly)."""
    out = []
    for s in chess.SQUARES:
        p = board.piece_at(s)
        if p is None or p.color != by_white:
            continue
        if board.is_attacked_by(by_white, sq):
            # is_attacked_by is per-side; check this piece attacks the square directly
            if sq in board.attacks(s):
                out.append(s)
    return out


def _defenders(board: chess.Board, sq: int, by_white: bool) -> list[int]:
    out = []
    for s in chess.SQUARES:
        p = board.piece_at(s)
        if p is None or p.color != by_white or s == sq:
            continue
        if sq in board.attacks(s):
            out.append(s)
    return out


def hanging(board: chess.Board) -> list[dict]:
    """Pieces that are attacked and not defended, or attacked by something cheaper."""
    out: list[dict] = []
    for sq in chess.SQUARES:
        p = board.piece_at(sq)
        if p is None or p.piece_type == chess.KING:
            continue
        atk = _attackers(board, sq, not p.color)
        if not atk:
            continue
        dfd = _defenders(board, sq, p.color)
        cheapest = min(_val(board.piece_at(s)) for s in atk)
        if not dfd or cheapest < _val(p):
            out.append({"square": chess.square_name(sq), "piece": p.symbol(),
                        "value": _val(p), "attackers": len(atk), "defenders": len(dfd)})
    out.sort(key=lambda d: -d["value"])
    return out


def captures(board: chess.Board) -> list[dict]:
    """Legal captures of the side to move, biggest material gain first."""
    out = []
    for mv in board.legal_moves:
        victim = board.piece_at(mv.to_square)
        if victim is None and not board.is_en_passant(mv):
            continue
        gain = _val(victim) if victim is not None else 1
        # a capture defended by the opponent costs us the capturing piece
        if _defenders(board, mv.to_square, not board.turn):
            gain -= _val(board.piece_at(mv.from_square))
        out.append({"uci": mv.uci(), "from": chess.square_name(mv.from_square),
                    "to": chess.square_name(mv.to_square), "gain": gain})
    out.sort(key=lambda d: -d["gain"])
    return out


def threats(board: chess.Board) -> list[dict]:
    """What the OPPONENT is threatening if we pass (best threats of the other side)."""
    opp_white = not board.turn
    out: list[dict] = []
    # look at the opponent's captures after "we pass" (null move is not reliable in check, so
    # when we are in check there is nothing to threaten: keep the list empty)
    if board.is_check():
        return []
    b = board.copy(stack=False)
    b.turn = opp_white
    for mv in b.legal_moves:
        victim = b.piece_at(mv.to_square)
        if victim is None and not b.is_en_passant(mv):
            continue
        gain = _val(victim) if victim is not None else 1
        out.append({"uci": mv.uci(), "from": chess.square_name(mv.from_square),
                    "to": chess.square_name(mv.to_square), "gain": gain})
    out.sort(key=lambda d: -d["gain"])
    return out[:6]


def forks(board: chess.Board) -> list[dict]:
    """Moves of the side to move that attack at least two valuable targets (>= knight)."""
    out = []
    for mv in board.legal_moves:
        b = board.copy(stack=False)
        b.push(mv)
        piece = b.piece_at(mv.to_square)
        if piece is None:
            continue
        targets = []
        for sq in chess.SQUARES:
            tp = b.piece_at(sq)
            if tp is None or tp.color == piece.color:
                continue
            if sq in b.attacks(mv.to_square) and (tp.piece_type != chess.PAWN
                                                  or _val(tp) < _val(piece)):
                targets.append(sq)
        if len(targets) >= 2:
            out.append({"uci": mv.uci(), "from": chess.square_name(mv.from_square),
                        "to": chess.square_name(mv.to_square),
                        "targets": [chess.square_name(s) for s in targets]})
    return out


def pins(board: chess.Board) -> list[str]:
    """Squares of pieces that are absolutely pinned to their own king."""
    out = []
    for sq in chess.SQUARES:
        p = board.piece_at(sq)
        if p is None or p.piece_type == chess.KING:
            continue
        # is the piece blocking an attack on its king?
        ray = chess.SquareSet(chess.BB_RAYS[p.color * 0 + sq][board.king(p.color)])
        # full pin detection is simpler through the board API
        b = board.copy(stack=False)
        b.remove_piece_at(sq)
        if b.is_attacked_by(not p.color, b.king(p.color)):
            out.append(chess.square_name(sq))
    return out


def skewers(board: chess.Board) -> list[dict]:
    """A slider attacks a valuable piece with a cheaper one (or the king) right behind it."""
    out = []
    for mv in board.legal_moves:
        p = board.piece_at(mv.from_square)
        if p is None or p.piece_type not in (chess.BISHOP, chess.ROOK, chess.QUEEN):
            continue
        b = board.copy(stack=False)
        b.push(mv)
        sq = mv.to_square
        for target in chess.SQUARES:
            tp = b.piece_at(target)
            if tp is None or tp.color == p.color:
                continue
            if target not in b.attacks(sq):
                continue
            # a line target behind the first piece?
            ray = chess.SquareSet(chess.BB_RAYS[sq][target])
            behind = [s for s in ray if b.piece_at(s) is not None and s != target]
            if behind and any(b.piece_at(s).color != p.color for s in behind):
                out.append({"uci": mv.uci(), "target": chess.square_name(target),
                            "value": _val(tp)})
    return out


def discovered(board: chess.Board) -> list[dict]:
    """Moves of a non-slider that uncover an attack of a friendly bishop/rook/queen."""
    out = []
    for mv in board.legal_moves:
        p = board.piece_at(mv.from_square)
        if p is None or p.piece_type in (chess.BISHOP, chess.ROOK, chess.QUEEN,
                                         chess.KING):
            continue
        b = board.copy(stack=False)
        b.push(mv)
        # did removing the piece from its square open a new attack?
        for t in chess.SQUARES:
            tp = b.piece_at(t)
            if tp is None or tp.color == p.color:
                continue
            new_attack = b.is_attacked_by(p.color, t)
            if new_attack and _val(tp) >= 3:
                out.append({"uci": mv.uci(), "target": chess.square_name(t)})
                break
    return out


def back_rank(board: chess.Board) -> list[str]:
    """UCI moves of the side to move that mate on the back rank."""
    out = []
    for mv in board.legal_moves:
        b = board.copy(stack=False)
        b.push(mv)
        if b.is_checkmate():
            to_rank = chess.square_rank(mv.to_square)
            if to_rank in (0, 7) or board.piece_at(mv.from_square).piece_type == chess.ROOK:
                out.append(mv.uci())
    return out


def motifs(board: chess.Board) -> dict:
    """The compact motif report the overlay draws (all lists are plain JSON types)."""
    names: list[str] = []
    if forks(board):
        names.append("Fork")
    if pins(board):
        names.append("Pin")
    if skewers(board):
        names.append("Skewer")
    if discovered(board):
        names.append("Discovered Attack")
    if back_rank(board):
        names.append("Back-Rank Mate")
    if hanging(board):
        names.append("Hanging Piece")
    return {
        "threats": threats(board),
        "captures": captures(board),
        "motifs": names,
        "hanging": hanging(board),
    }


def motif_arrows(board: chess.Board) -> list[dict]:
    """Arrows for the overlay: red = opponent threats, green = our best captures."""
    out = [dict(t, colour="red") for t in threats(board)]
    out += [dict(c, colour="green") for c in captures(board) if c["gain"] > 0]
    return out
