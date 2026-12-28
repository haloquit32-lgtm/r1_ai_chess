"""FEN extraction, validation and repair on top of python-chess."""
from __future__ import annotations

import re
import chess

PIECE_ALIASES = {
    # unicode chess glyphs -> FEN letters
    "\u2654": "K", "\u2655": "Q", "\u2656": "R", "\u2657": "B", "\u2658": "N", "\u2659": "P",
    "\u265a": "k", "\u265b": "q", "\u265c": "r", "\u265d": "b", "\u265e": "n", "\u265f": "p",
    # common look-alikes in model output
    "\u2653": "q", "X": "Q", "x": "q", "0": "0",
}
# 'n'/'N' is already valid FEN for knight.

_ROW = r"[rnbqkpRNBQKP1-8]{1,8}"
_FEN_RE = re.compile(rf"((?:{_ROW}/){{7}}{_ROW})")
_BARE_FEN_RE = re.compile(r"(?<![A-Za-z0-9])((?:[rnbqkpRNBQKP1-8]+/){7}[rnbqkpRNBQKP1-8]+)")


def normalize_text(text: str) -> str:
    for k, v in PIECE_ALIASES.items():
        if len(k) == 1 and k not in "0":
            text = text.replace(k, v)
    return text


def extract_fen_candidates(text: str) -> list[str]:
    """Pull every FEN-looking placement string out of arbitrary model output."""
    text = normalize_text(text)
    out: list[str] = []
    for rx in (_FEN_RE, _BARE_FEN_RE):
        for m in rx.finditer(text):
            cand = m.group(1)
            if cand not in out:
                out.append(cand)
    return out


def _rows_ok(placement: str) -> tuple[bool, str]:
    rows = placement.split("/")
    if len(rows) != 8:
        return False, f"expected 8 ranks, got {len(rows)}"
    for i, row in enumerate(rows):
        n = 0
        for ch in row:
            if ch.isdigit():
                n += int(ch)
            elif ch in "rnbqkpRNBQKP":
                n += 1
            else:
                return False, f"bad character {ch!r} in rank {8 - i}"
        if n != 8:
            return False, f"rank {8 - i} describes {n} files instead of 8"
    return True, ""


_STATUS_NAMES = {
    "STATUS_NO_WHITE_KING": "white has no king",
    "STATUS_NO_BLACK_KING": "black has no king",
    "STATUS_TOO_MANY_KINGS": "too many kings",
    "STATUS_TOO_MANY_WHITE_PAWNS": "too many white pawns",
    "STATUS_TOO_MANY_BLACK_PAWNS": "too many black pawns",
    "STATUS_PAWNS_ON_BACKRANK": "pawn on rank 1 or 8",
    "STATUS_TOO_MANY_WHITE_PIECES": "too many white pieces",
    "STATUS_TOO_MANY_BLACK_PIECES": "too many black pieces",
    "STATUS_BAD_CASTLING_RIGHTS": "bad castling rights",
    "STATUS_INVALID_EP_SQUARE": "invalid en-passant square",
    "STATUS_OPPOSITE_CHECK": "the side that just moved is in check",
    "STATUS_EMPTY": "empty board",
    "STATUS_TOO_MANY_CHECKERS": "too many checking pieces",
    "STATUS_IMPOSSIBLE_CHECK": "impossible check",
}


# python-chess 2.0 renamed most flags (missing king, too much material, castling rights ...)
_STATUS_NAMES_V2 = {
    "STATUS_MISSING_KING": "missing king",
    "STATUS_TOO_MANY_KINGS": "too many kings",
    "STATUS_TOO_MUCH_MATERIAL": "too much material",
    "STATUS_PAWNS_ON_BACKRANK": "pawn on rank 1 or 8",
    "STATUS_INVALID_CASTLING_RIGHTS": "bad castling rights",
    "STATUS_INVALID_EP_SQUARE": "invalid en-passant square",
    "STATUS_OPPOSITE_CHECK": "the side that just moved is in check",
    "STATUS_EMPTY_BOARD": "empty board",
    "STATUS_IMPOSSIBLE_CHECK": "impossible check",
    "STATUS_VARIANT": "invalid position for standard chess",
}


def status_flags(board: chess.Board) -> list[str]:
    """Names of the python-chess validity flags that are set (empty = valid).

    Works with both flag naming schemes: python-chess 1.x (STATUS_NO_BLACK_KING ...) and
    2.0 (STATUS_MISSING_KING, STATUS_TOO_MUCH_MATERIAL ...).
    """
    st = board.status()
    flags: list[str] = []
    seen: set[int] = set()
    for table in (_STATUS_NAMES, _STATUS_NAMES_V2):
        for name, label in table.items():
            bit = getattr(chess, name, 0)
            if bit and st & bit and bit not in seen:
                seen.add(bit)
                flags.append(label)
    return flags


def validate(placement: str, turn: str = "w", castling: str = "-", ep: str = "-") -> tuple[chess.Board | None, list[str]]:
    """Return (board, problems). board is None when the position is unusable."""
    ok, msg = _rows_ok(placement)
    if not ok:
        return None, [msg]

    fen = f"{placement} {turn} {castling} {ep} 0 1"
    try:
        board = chess.Board(fen)
    except ValueError as e:  # pragma: no cover
        return None, [f"python-chess rejected FEN: {e}"]

    if board.is_valid():
        return board, []

    problems = status_flags(board)

    # the most common VLM slip: right pieces, wrong side to move -> flip and retry
    flipped = board.copy()
    flipped.turn = not flipped.turn
    if flipped.is_valid():
        return flipped, ["side to move was flipped (the side that just moved was in check)"]

    # extra sanity checks that are useful hints for the self-correction prompt
    for color, name in ((chess.WHITE, "white"), (chess.BLACK, "black")):
        if len(board.pieces(chess.KING, color)) != 1 and "king" not in " ".join(problems):
            problems.append(f"{name} must have exactly one king")
    return None, problems or ["position is not legal"]


def repair(placement: str, turn: str = "w") -> tuple[chess.Board | None, list[str]]:
    """Best-effort fixes for common VLM mistakes. Returns (board, applied_fixes)."""
    fixes: list[str] = []
    rows = placement.split("/")
    if len(rows) != 8:
        return None, ["cannot repair: wrong number of ranks"]

    # 1. trim/pad each rank to exactly 8 files
    fixed_rows = []
    for i, row in enumerate(rows):
        n = 0
        buf = []
        for ch in row:
            if ch.isdigit():
                if n + int(ch) > 8:
                    continue  # drop overflowing empties
                n += int(ch)
                buf.append(ch)
            else:
                if n >= 8:
                    continue
                n += 1
                buf.append(ch)
        if n < 8:
            buf.append(str(8 - n))
            fixes.append(f"rank {8 - i}: padded with {8 - n} empty squares")
        fixed_rows.append("".join(buf))
    placement = "/".join(fixed_rows)

    # 2. drop pawns from rank 1/8 and surplus kings
    board = chess.Board(None)  # empty board, no validation
    board.set_fen(f"{placement} w - - 0 1")
    for sq in list(board.pieces(chess.PAWN, chess.WHITE)) + list(board.pieces(chess.PAWN, chess.BLACK)):
        if chess.square_rank(sq) in (0, 7):
            board.remove_piece_at(sq)
            fixes.append(f"removed pawn on {chess.square_name(sq)}")

    for color in (chess.WHITE, chess.BLACK):
        kings = list(board.pieces(chess.KING, color))
        while len(kings) > 1:
            board.remove_piece_at(kings.pop())
            fixes.append("removed duplicate king")
        while len(board.pieces(chess.PAWN, color)) > 8:
            board.remove_piece_at(list(board.pieces(chess.PAWN, color))[-1])
            fixes.append("removed surplus pawn")

    placement2 = board.board_fen()
    for t in (turn, "b" if turn == "w" else "w"):
        b, problems = validate(placement2, t)
        if b is not None:
            if fixes:
                fixes.append(f"side to move = {t}")
            return b, fixes
    return None, fixes + ["position still invalid after repair"]


def board_to_fen(board: chess.Board) -> str:
    return board.fen()
