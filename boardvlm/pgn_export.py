"""v3.27: партия -> PGN по одной горячей клавише.

Сессия ведёт историю прочитанных позиций (какой ход, сколько думали, чей ход), а этот
модуль превращает историю в обычный PGN: заголовки, ходы в SAN, комментарии с временем.

    build_pgn(moves, start_fen=START, white="You", black="Opponent", result="*")

`moves`: [{"uci": "e2e4", "san": "e4", "time": 1.2, "side": "w"}, ...]
Если `san` нет — ход считается из доски (UCI -> SAN).  Время пишется комментарием
`{[%ct 1.2]}`, чтобы PGN открывался и в chess.com, и в lichess с «часами».
"""
from __future__ import annotations

import os
import re
import time
from pathlib import Path

import chess

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
DEFAULT_FOLDER = "pgn"
_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")


def default_dir(base: str | None = None) -> Path:
    """Куда сохраняем: <папка приложения>/pgn (или явная папка `base`)."""
    root = Path(base) if base else Path(os.path.expanduser("~")) / "ChessVLM"
    return root / DEFAULT_FOLDER


def _san(board: chess.Board, uci: str, san: str | None) -> str:
    if san:
        return str(san)
    try:
        mv = chess.Move.from_uci(str(uci))
        if mv in board.legal_moves:
            return board.san(mv)
    except Exception:  # noqa: BLE001
        pass
    return str(uci or "?")


def build_pgn(moves: list[dict], *, start_fen: str | None = None, white: str = "You",
              black: str = "Opponent", result: str = "*", event: str = "ChessVLM",
              date: str | None = None, tc: str = "-", app: str = "") -> str:
    """Собрать PGN из истории ходов (терпимо к битым и неполным ходам)."""
    fen = start_fen or START_FEN
    try:
        board = chess.Board(fen)
    except Exception:  # noqa: BLE001
        fen = START_FEN
        board = chess.Board()
    if not moves:
        return ""
    day = date or time.strftime("%Y.%m.%d")
    headers = [
        ("Event", event), ("Site", "ChessVLM"),
        ("Date", day), ("Round", "-"),
        ("White", white), ("Black", black), ("Result", result),
        ("TimeControl", tc),
    ]
    if app:
        headers.append(("App", app))
    if fen != START_FEN:
        headers.append(("SetUp", "1"))
        headers.append(("FEN", fen))
    out = [f'[{k} "{v}"]' for k, v in headers]

    tokens: list[str] = []
    num = board.fullmove_number
    ply_white = board.turn == chess.WHITE
    for i, rec in enumerate(moves):
        uci = str(rec.get("uci") or "")
        if not uci:
            continue
        san = _san(board, uci, rec.get("san"))
        t = rec.get("time")
        if t is not None and float(t) >= 0:
            san += f" {{[%ct {float(t):.1f}]}}"
        try:
            mv = chess.Move.from_uci(uci)
            if mv in board.legal_moves:
                board.push(mv)
        except Exception:  # noqa: BLE001
            pass
        if ply_white:
            tokens.append(f"{num}. {san}")
            ply_white = False
        else:
            tokens.append(san)
            num += 1
            ply_white = True
    if not tokens:
        return ""
    if result and result != "*":
        tokens.append(result)
    body = " ".join(tokens)
    return "\n".join(out) + "\n\n" + body + "\n"


def save_pgn(text: str, folder: str | Path | None = None, name: str | None = None) -> Path:
    """Сохранить PGN в файл и вернуть путь. Имя по умолчанию — дата-время."""
    if not text.strip():
        raise ValueError("empty pgn")
    out_dir = Path(folder) if folder else default_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    if not name:
        name = "game_" + time.strftime("%Y%m%d_%H%M%S") + ".pgn"
    safe = _SAFE.sub("_", str(name)) or "game.pgn"
    if not safe.lower().endswith(".pgn"):
        safe += ".pgn"
    path = out_dir / safe
    n = 1
    while path.exists():
        path = out_dir / f"{safe[:-4]}_{n}.pgn"
        n += 1
    path.write_text(text, encoding="utf-8")
    return path


def parse_pgn_moves(pgn: str) -> tuple[list[str], str | None, str]:
    """PGN -> (список UCI-ходов, стартовый FEN или None, результат).

    Принимает и PGN с комментариями (`{...}`), и просто список ходов SAN через пробел.
    """
    import io

    import chess.pgn
    try:
        game = chess.pgn.read_game(io.StringIO(pgn))
    except Exception:  # noqa: BLE001
        game = None
    if game is not None and game.headers:
        fen = game.headers.get("FEN") or None
        res = game.headers.get("Result") or "*"
        moves = [n.move.uci() for n in game.mainline() if n.move is not None]
        if moves:
            return moves, fen, res
    # простой список SAN/UCI
    board = chess.Board()
    res = "*"
    out: list[str] = []
    text = re.sub(r"\{[^}]*\}", " ", pgn)
    text = re.sub(r"\d+\.(\.\.)?", " ", text)
    for tok in text.split():
        if tok in ("1-0", "0-1", "1/2-1/2"):
            res = tok
            break
        try:
            mv = chess.Move.from_uci(tok)
            if mv not in board.legal_moves:
                mv = board.parse_san(tok)
        except Exception:  # noqa: BLE001
            continue
        board.push(mv)
        out.append(mv.uci())
    return out, None, res
