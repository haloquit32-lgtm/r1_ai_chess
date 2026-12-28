"""«Поток мыслей» (русский / English): что нейросеть видит на доске и что из этого следует.

Все строки отсюда идут в консоль live-режима с пометкой [мысль] / [thought].
Язык переключается `set_lang("ru" | "en")` (в live: флаг `--lang ru|en`).
"""
from __future__ import annotations

import chess

from .engine import score_to_white

_LANG = "ru"


def set_lang(lang: str | None) -> str:
    """'ru' / 'en' (also ru-RU, en-US); anything else leaves the language unchanged."""
    global _LANG
    if lang:
        low = str(lang).lower()
        if low.startswith("en"):
            _LANG = "en"
        elif low.startswith("ru"):
            _LANG = "ru"
    return _LANG


def get_lang() -> str:
    return _LANG


def _en() -> bool:
    return _LANG == "en"


def _t(ru: str, en: str) -> str:
    return en if _en() else ru


PIECE_RU = {"P": "пешка", "N": "конь", "B": "слон", "R": "ладья", "Q": "ферзь", "K": "король",
            "p": "пешка", "n": "конь", "b": "слон", "r": "ладья", "q": "ферзь", "k": "король"}
PIECE_EN = {"P": "pawn", "N": "knight", "B": "bishop", "R": "rook", "Q": "queen", "K": "king",
            "p": "pawn", "n": "knight", "b": "bishop", "r": "rook", "q": "queen", "k": "king"}
SAN_RU = {"K": "Кр", "Q": "Ф", "R": "Л", "B": "С", "N": "К"}
VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


def _plural(n: int, one: str, few: str, many: str) -> str:
    n = abs(int(n))
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many


def _n_thing(n: int, ru_one: str, ru_few: str, ru_many: str, en_one: str, en_many: str) -> str:
    """«5 фигур» / «5 pieces»."""
    return f"{n} " + (_t(_plural(n, ru_one, ru_few, ru_many), en_one if n == 1 else en_many))


def ru_san(san: str | None) -> str:
    """Шахматная запись по-русски: Nf3 -> Кf3, Qxf7# -> Фxf7#, O-O -> 0-0 (короткая рокировка)."""
    if not san:
        return ""
    if san in ("O-O", "0-0"):
        return _t("0-0 (короткая рокировка)", "O-O (king-side castling)")
    if san in ("O-O-O", "0-0-0"):
        return _t("0-0-0 (длинная рокировка)", "O-O-O (queen-side castling)")
    if _en():
        return san
    if san[0] in SAN_RU:
        return SAN_RU[san[0]] + san[1:]
    return san


def piece_ru(piece: chess.Piece | None) -> str:
    """Localised piece name (kept the old name: Russian by default, English when lang='en')."""
    if piece is None:
        return ""
    return (PIECE_EN if _en() else PIECE_RU).get(piece.symbol(), "")


def material(board: chess.Board) -> int:
    """Материал: белые минус чёрные, в пешках."""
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
    """(san, move) хода, который переводит before в after; (None, None) если такого нет."""
    for mv in before.legal_moves:
        nb = before.copy()
        nb.push(mv)
        if nb.board_fen() == after.board_fen():
            return before.san(mv), mv
    # castling: the tracked board has no castling rights, so O-O is not in legal_moves
    for after_c, san, mv in castling_candidates(before):
        if after_c.board_fen() == after.board_fen():
            return san, mv
    return None, None


def variation_ru(board: chess.Board, pv_uci: list[str], limit: int = 6) -> str:
    """Главный вариант Stockfish: «Кg1-f3 Крg8-h8 ...» (ru) / «Ng1-f3 Kg8-h8 ...» (en)."""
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


def _side(color: bool) -> str:
    if _en():
        return "white" if color else "black"
    return "белые" if color else "чёрные"


def explain_position(board: chess.Board, rec=None, my_turn: bool | None = None) -> str:
    """Что видно на доске: сколько фигур, материал, последний ход по подсветке, чей ход."""
    pieces = board.piece_map()
    w = sum(1 for p in pieces.values() if p.color == chess.WHITE)
    b = len(pieces) - w
    mat = material(board)
    who = _side(board.turn)
    if _en():
        lines = [f"I see a position: {_n_thing(len(pieces), '', '', '', 'piece', 'pieces')} "
                 f"(white {w}, black {b}), material {mat:+d}."]
    else:
        lines = [f"Вижу позицию: {_n_thing(len(pieces), 'фигура', 'фигуры', 'фигур', '', '')} "
                 f"(белых {w}, чёрных {b}), материал {mat:+d}."]

    lm = getattr(rec, "last_move", None) if rec is not None else None
    if isinstance(lm, str) and len(lm) >= 4:
        try:
            to_sq = chess.parse_square(lm[2:4])
            pc = board.piece_at(to_sq)
            nm = piece_ru(pc)
            lines.append(_t(f"Подсветка показывает последний ход: {lm[:2]}-{lm[2:4]}" + (f" ({nm})." if nm else "."),
                            f"The highlight shows the last move: {lm[:2]}-{lm[2:4]}" + (f" ({nm})." if nm else ".")))
        except ValueError:
            pass

    conf = getattr(rec, "confidence", None) if rec is not None else None
    if conf:
        lines.append(_t(f"Уверенность чтения доски: {float(conf):.2f}.",
                        f"Board reading confidence: {float(conf):.2f}."))

    if rec is None:
        lines.append(_t(f"Ход: {who}.", f"Side to move: {who}."))
    elif getattr(rec, "turn_known", False):
        lines.append(_t(f"Чей ход — видно по подсветке: {who}.",
                        f"Side to move (from the highlight): {who}."))
    else:
        lines.append(_t(f"Чей ход по картинке не видно, беру по прошлой позиции: {who}.",
                        f"Side to move is not visible on the picture, taking it from the previous position: {who}."))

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
        lines.append(_t("Это мой ход — показываю мой лучший ход.",
                        "It is my turn — showing my best move."))
    elif my_turn is False:
        lines.append(_t("Ходит соперник — показываю его лучший ход.",
                        "It is the opponent's move — showing their best move."))
    return "\n".join(lines)


def explain_move(before: chess.Board, after: chess.Board) -> str:
    """Что это был за ход: «Понял ход: e2-e4 (пешка; e2 -> e4). Теперь ход чёрных.»"""
    san, mv = find_move(before, after)
    if san is None or mv is None:
        return ""
    pc = before.piece_at(mv.from_square)
    taken = before.piece_at(mv.to_square)
    what = piece_ru(pc) or _t("фигура", "piece")
    if taken is not None:
        what += _t(f", берёт {piece_ru(taken)}", f", captures the {piece_ru(taken)}")
    frm, to = chess.square_name(mv.from_square), chess.square_name(mv.to_square)
    turn_ru = "белых" if after.turn else "чёрных"
    turn_en = "white" if after.turn else "black"
    base = _t(f"Понял ход: {ru_san(san)} ({what}; {frm} -> {to}). Теперь ход {turn_ru}.",
              f"Got the move: {ru_san(san)} ({what}; {frm} -> {to}). Now it is {turn_en}'s turn.")
    # шах / мат / пат после этого хода (раньше не отмечалось вообще)
    over = game_over_text(after)
    if over:
        return base + " " + over
    chk = check_text(after)
    if chk:
        return base + " " + chk
    return base


def explain_rewind(before: chess.Board, after: chess.Board) -> str:
    """Позиция сменилась не одним ходом: откат партии или перестановка."""
    diff = sum(1 for sq in chess.SQUARES if before.piece_at(sq) != after.piece_at(sq))
    turn = ("белых" if after.turn else "чёрных") if not _en() else _side(after.turn)
    if _en():
        return (f"The position changed by more than one move: {_n_thing(diff, '', '', '', 'square', 'squares')} "
                f"differ. Looks like the game was rewound or the pieces were rearranged. "
                f"Re-reading the board; {turn} to move.")
    return (f"Позиция сменилась не одним ходом: отличаются {diff} "
            f"{_plural(diff, 'клетка', 'клетки', 'клеток')}. Похоже, партию отмотали или переставили. "
            f"Читаю доску заново; ход {turn}.")


def check_text(board: chess.Board) -> str:
    """«Шах! » — когда сторона, которая ходит, под шахом (и это не мат)."""
    if board.is_checkmate() or not board.is_check():
        return ""
    who_ru = "белые" if board.turn else "чёрные"
    who_en = "white" if board.turn else "black"
    return _t(f"Шах! Ходят {who_ru} — надо уйти из-под шаха.",
              f"Check! {who_en.capitalize()} to move — must get out of check.")


def game_over_text(board: chess.Board) -> str:
    """«Мат! Победили белые» / «Пат — ничья» или «», когда игра ещё идёт."""
    if board.is_checkmate():
        winner_white = not board.turn
        if _en():
            return f"Checkmate! {'White' if winner_white else 'Black'} wins"
        return "Мат! Победили " + ("белые" if winner_white else "чёрные")
    if board.is_stalemate():
        return _t("Пат — ничья", "Stalemate — draw")
    if board.is_insufficient_material():
        return _t("Ничья: недостаточно материала", "Draw: insufficient material")
    if board.is_seventyfive_moves() or board.is_fivefold_repetition():
        return _t("Ничья", "Draw")
    return ""


def explain_engine(board: chess.Board, info: dict, my_turn: bool | None = None) -> str:
    """Что думает Stockfish: оценка, лучший ход, вариант."""
    if not info:
        return ""
    pv = info.get("pv") or []
    if not pv:
        return ""
    kind, val = score_to_white(info, "w" if board.turn else "b")
    if kind == "mate":
        side = _side(val > 0)
        n = abs(int(val))
        ev = _t(f"мат: {side} дают мат через {_n_thing(n, 'ход', 'хода', 'ходов', '', '')}",
                f"mate: {_side(val > 0).capitalize()} mates in {n}")
    else:
        p = val / 100.0
        ap = abs(p)
        if _en():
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
        else:
            side = "белых" if p > 0 else "чёрных"
            if ap < 0.3:
                adj = "примерно равная позиция"
            elif ap < 0.8:
                adj = f"небольшой перевес {side}"
            elif ap < 1.5:
                adj = f"перевес {side}"
            elif ap < 3.0:
                adj = f"заметный перевес {side}"
            else:
                adj = f"большой перевес {side}"
            ev = f"оценка {p:+.2f} ({adj})"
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

    if _en():
        how = "human model (2300+ chess.com games)" if human else f"depth {depth}"
        lines = [f"Thinking: {how}, {ev}. Best move: {best}{piece_txt}."]
        var = variation_ru(board, pv, limit=6)
        if var:
            lines.append(f"Line: {var}.")
        if my_turn is True:
            lines.append("It is my turn — the arrow is green.")
        elif my_turn is False:
            lines.append("It is the opponent's move — the arrow is blue.")
        return "\n".join(lines)

    how = "как человек (модель 2300+)" if human else f"глубина {depth}"
    lines = [f"Думаю: {how}, {ev}. Лучший ход: {best}{piece_txt}."]
    var = variation_ru(board, pv, limit=6)
    if var:
        lines.append(f"Вариант: {var}.")
    if my_turn is True:
        lines.append("Это мой ход — стрелка зелёная.")
    elif my_turn is False:
        lines.append("Это ход соперника — стрелка синяя.")
    return "\n".join(lines)
