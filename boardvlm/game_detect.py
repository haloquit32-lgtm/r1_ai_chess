"""v3.27: детектор «это МОЯ партия» — чтобы не цеплять чужие доски, видео и анализ.

Проблема: на chess.com рядом с партией крутятся видеоролики партий, открыты анализ-доски,
задачи.  Движок видел «доску», читал её и рисовал стрелки/значки поверх чужой партии.

Решение — маленький конечный автомат, который следит за ПОСЛЕДОВАТЕЛЬНОСТЬЮ позиций:

    game      цепочка началась с начальной позиции, каждый следующий кадр — ровно один
              легальный ход из предыдущего, темп человеческий;
    puzzle    позиция появилась «прыжком» не из начала (так грузится задача);
    analysis  доска появилась прыжком (анализ, редактор) либо цепочка оборвалась;
    other     ходы идут быстрее, чем человек может (видео, демо, чужой разбор);
    unknown   пока ничего не понятно.

`observe(prev, board, status, now)` возвращает состояние; `is_game` — «можно рисовать
оценку и значки».  Всё чистое: время передаётся аргументом, тесты идут без экрана.
"""
from __future__ import annotations

import time

import chess

GAME = "game"
PUZZLE = "puzzle"
ANALYSIS = "analysis"
OTHER = "other"
UNKNOWN = "unknown"

START_PLACEMENT = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"

#: человек не может делать ход быстрее 0.8 с — 3 таких подряд = это видео/демо
FAST_MOVE_S = 0.8
FAST_STREAK = 3
MIN_PLIES = 3


def one_move_apart(prev: chess.Board | None, cur: chess.Board | None) -> bool:
    """`cur` — ровно одна легальная позиция после `prev`?"""
    if prev is None or cur is None:
        return False
    try:
        target = cur.board_fen()
        if prev.board_fen() == target:
            return False
        for mv in prev.legal_moves:
            b = prev.copy(stack=False)
            b.push(mv)
            if b.board_fen() == target:
                return True
    except Exception:  # noqa: BLE001 - битую доску никогда не считаем ходом
        return False
    return False


class GameDetector:
    """Автомат «своя партия / задача / анализ / чужое видео» (v3.27)."""

    def __init__(self, min_plies: int = MIN_PLIES, fast_move_s: float = FAST_MOVE_S,
                 fast_streak: int = FAST_STREAK):
        self.min_plies = int(min_plies)
        self.fast_move_s = float(fast_move_s)
        self.fast_streak = int(fast_streak)
        self.state: str = UNKNOWN
        self.ply: int = 0                 # сколько ходов подряд от начальной позиции
        self.from_start: bool = False
        self.reason: str = ""
        self._prev: chess.Board | None = None
        self._last_at: float = 0.0
        self._fast: int = 0
        self.changes: int = 0

    # ------------------------------------------------------------------ helpers
    def reset(self, state: str = UNKNOWN, reason: str = "") -> None:
        self.state = state
        self.reason = reason
        self.ply = 0
        self.from_start = False
        self._fast = 0

    def _set(self, state: str, reason: str) -> str:
        self.state = state
        self.reason = reason
        return state

    @property
    def is_game(self) -> bool:
        return self.state == GAME

    @property
    def is_puzzle(self) -> bool:
        return self.state == PUZZLE

    def as_dict(self) -> dict:
        return {"state": self.state, "ply": self.ply, "from_start": self.from_start,
                "reason": self.reason, "changes": self.changes}

    # ------------------------------------------------------------------ the machine
    def observe(self, prev_board: chess.Board | None, board: chess.Board | None,
                status: str = "", now: float | None = None) -> str:
        """Новая прочитанная позиция -> состояние (GAME / PUZZLE / ANALYSIS / OTHER / UNKNOWN)."""
        now = time.time() if now is None else float(now)
        if board is None:
            return self.state
        try:
            is_start = board.board_fen() == START_PLACEMENT
        except Exception:  # noqa: BLE001
            return self.state

        # 1) начальная позиция: новая партия
        if is_start:
            if self.state != GAME or self.ply:
                self.changes += 1
            self._prev = board.copy(stack=False)
            self._last_at = now
            self._fast = 0
            self.ply = 0
            self.from_start = True
            return self._set(GAME, "initial position")

        dt = now - self._last_at if self._last_at else None

        # 2) ровно один легальный ход из предыдущей позиции
        if self._prev is not None and one_move_apart(self._prev, board):
            self.ply += 1
            self.changes += 1
            if self.from_start:
                # темп: слишком быстро несколько раз подряд = видео/демо
                if dt is not None and 0.0 <= dt < self.fast_move_s:
                    self._fast += 1
                else:
                    self._fast = 0
                self._prev = board.copy(stack=False)
                self._last_at = now
                if self._fast >= self.fast_streak:
                    return self._set(OTHER, "moves too fast (video / demo?)")
                return self._set(GAME, "move chain")
            # цепочка не с начала (например, подхватили на середине партии): это не «моя
            # партия», пока не увидим начальную позицию
            self._prev = board.copy(stack=False)
            self._last_at = now
            if self.state in (UNKNOWN, ANALYSIS, OTHER):
                return self._set(ANALYSIS, "chain not from the start")
            return self.state

        # 3) позиция «прыгнула» (не один ход из предыдущей)
        reset_like = str(status or "").startswith("reset")
        if self._prev is None:
            # первое, что мы вообще увидели
            self._prev = board.copy(stack=False)
            self._last_at = now
            return self._set(UNKNOWN, "first position (not the start)")

        jumped_away = self.from_start and self.ply >= self.min_plies
        self._prev = board.copy(stack=False)
        self._last_at = now
        self.ply = 0
        self._fast = 0
        if reset_like:
            # задача грузится прыжком; новая партия — тоже прыжком, но с начальной позиции
            # (она обрабатывается в п.1), поэтому здесь это задача либо анализ
            return self._set(PUZZLE, "board jumped to a new position")
        if jumped_away:
            return self._set(ANALYSIS, "chain broke (another game / analysis)")
        return self._set(ANALYSIS, "board jumped (analysis?)")

    def on_puzzle(self) -> None:
        """Сессия сама признала задачу — фиксируем состояние."""
        self._set(PUZZLE, "puzzle detected by the session")
