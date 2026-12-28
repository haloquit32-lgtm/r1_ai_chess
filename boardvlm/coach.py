"""v3.9: on-screen coach and threat map.

Two things that are drawn over the board in live mode:

* `coach_lines()`  - a short "coach" panel next to the board: the best move, the eval,
  the main line and the most important warning (a hanging piece / check).
* `threat_map()`   - what the opponent attacks right now: the attacked squares, our
  pieces that are in danger (hanging), and red arrows attacker -> target. It is shown
  while the user holds the threat key (default M).

Both functions are pure (a chess.Board in, plain lists/dicts out) -> easy to test.
"""
from __future__ import annotations

import chess

from . import think
from .engine import format_score, score_to_white

PIECE_VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
               chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


def _piece_value(pc: chess.Piece | None) -> int:
    return 0 if pc is None else PIECE_VALUE.get(pc.piece_type, 0)


def threat_map(board: chess.Board | None, my_color=None, limit: int = 6) -> dict:
    """Squares the opponent attacks, and which of our pieces are in danger.

    my_color: chess.WHITE / chess.BLACK (default: the side to move).
    Returns a dict:
      squares  - sorted list of EMPTY or OUR squares attacked by the opponent (the squares
                 where the opponent's own pieces stand are only defended, not threatened -
                 tinting them red just fills half the board with red)
      hanging  - [{square, piece, value, attackers: [sq], defended: bool}] for our pieces
                 that are attacked and either undefended or attacked by a cheaper piece;
                 the most valuable first
      arrows   - [(attacker_square, target_square)] for the hanging pieces (at most `limit`)
      text     - short overlay lines: "Под боем: конь f3, пешка e5"
    """
    if board is None:
        return {"squares": [], "hanging": [], "arrows": [], "text": []}
    if my_color is None:
        my_color = chess.WHITE if board.turn else chess.BLACK
    my_color = chess.WHITE if my_color else chess.BLACK
    opp = not my_color

    attacked: set[int] = set()
    for sq in chess.SQUARES:
        pc = board.piece_at(sq)
        if pc is not None and pc.color == opp:
            attacked.update(board.attacks(sq))
    # v3.10: a square occupied by the opponent's own piece is not threatened - it is defended.
    # Tinting those squares made the map a red carpet (14 of 28 squares in the Italian game).
    attacked = {s for s in attacked
                if not (board.piece_at(s) is not None and board.piece_at(s).color == opp)}

    hanging: list[dict] = []
    for sq in chess.SQUARES:
        pc = board.piece_at(sq)
        if pc is None or pc.color != my_color or sq not in attacked:
            continue
        if pc.piece_type == chess.KING:
            continue                  # v3.10: the king in check is reported as "Шах!", not "под боем"
        attackers = sorted(board.attackers(opp, sq))
        defenders = sorted(board.attackers(my_color, sq))
        value = _piece_value(pc)
        cheapest = min((_piece_value(board.piece_at(a)) for a in attackers), default=0)
        if defenders and cheapest >= value:
            continue              # defended and attacked only by an equal/more expensive piece
        hanging.append({
            "square": sq,
            "piece": pc.symbol(),
            "value": value,
            "attackers": attackers,
            "defended": bool(defenders),
        })
    hanging.sort(key=lambda h: (-h["value"], -len(h["attackers"]), h["square"]))

    arrows: list[tuple[int, int]] = []
    for h in hanging:
        for a in h["attackers"]:
            if (a, h["square"]) not in arrows:
                arrows.append((a, h["square"]))
    arrows = arrows[:limit]

    text: list[str] = []
    if hanging:
        names = ", ".join(
            f"{think.piece_ru(board.piece_at(h['square']))} {chess.square_name(h['square'])}"
            for h in hanging[:limit])
        text.append(think._t(f"Под боем: {names}", f"Under attack: {names}"))
    else:
        text.append(think._t("Под боем пусто", "Nothing is under attack"))
    return {"squares": sorted(attacked), "hanging": hanging, "arrows": arrows, "text": text}


def coach_lines(board: chess.Board | None, info: dict | None = None,
                my_color=None, limit: int = 4, opp_turn: bool = False) -> list[str]:
    """Short lines for the on-screen coach panel.

    info: the best Stockfish line (`{"pv": [...], "score_kind": "cp", "score": 20, "depth": 14}`).
    my_color: the user's colour (default: the side to move).
    opp_turn: True when it is the opponent's move (v3.10: the panel then says
              "Лучший ход соперника", so the user does not take the blue arrow for his own).
    """
    if board is None:
        return []
    over = think.game_over_text(board)
    if over:
        return [over]
    lines: list[str] = []
    pv = (info or {}).get("pv") or []
    if pv:
        best = pv[0]
        try:
            mv = chess.Move.from_uci(pv[0])
            if mv in board.legal_moves:
                best = think.ru_san(board.san(mv))
        except ValueError:
            pass
        kind, val = score_to_white(info, "w" if board.turn else "b")
        ev = format_score(kind, val)
        tag = think._t("чел.", "human") if info.get("human") else f"d{info.get('depth', '?')}"
        who = (think._t("Лучший ход соперника", "Opponent's best move") if opp_turn
               else think._t("Лучший ход", "Best move"))
        lines.append(f"{who}: {best}   ({ev}, {tag})")
        var = think.variation_ru(board, pv, limit=5)
        if var:
            lines.append(think._t("Вариант: ", "Line: ") + var)
    chk = think.check_text(board)
    if chk:
        lines.append(chk)
    if my_color is None:
        my_color = chess.WHITE if board.turn else chess.BLACK
    tm = threat_map(board, my_color=my_color)
    if tm["hanging"] and tm["text"]:
        lines.append(tm["text"][0])
    return lines[:limit]
