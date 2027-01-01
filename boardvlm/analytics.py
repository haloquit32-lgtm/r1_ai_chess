"""v4.0.0: live analytics — eval graph, accuracy, mistake heatmap, spaced repetition.

All of it is plain data in, plain data out (JSON-ready), so the overlay and the launcher
share it and the tests need no display:

    EvalGraph      cp/ply series + running accuracy of both sides
    Heatmap        squares/files where the eval was lost the most
    SpacedRep      the "train your blunders again later" queue (SM-2 lite)
    OpponentModel  the opponent's style stats over past games
    export_report  JSON report (and PNG when Pillow is there)
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import move_marks as MM


# --------------------------------------------------------------------------- eval graph
@dataclass
class EvalGraph:
    """Series of the evaluation (white's view, cp) with the accuracy of both players."""

    points: list[dict] = field(default_factory=list)
    acc: dict = field(default_factory=lambda: {"w": [], "b": []})
    limit: int = 600

    def add(self, cp: float, ply: int | None = None, mark: str = "") -> None:
        cp = max(-10000.0, min(10000.0, float(cp)))
        self.points.append({"ply": int(ply if ply is not None else len(self.points) + 1),
                            "cp": round(cp, 1), "mark": str(mark or "")})
        if len(self.points) > self.limit:
            del self.points[:len(self.points) - self.limit]

    def add_move(self, side: str, win_before: float, win_after: float, cp_after: float,
                 ply: int | None = None, mark: str = "") -> float:
        """Record one played move: graph point + the move accuracy for that side."""
        acc = MM.accuracy(win_before, win_after)
        self.acc.setdefault(side, []).append(acc)
        self.add(cp_after, ply=ply, mark=mark)
        return acc

    def accuracy(self, side: str) -> float:
        vals = self.acc.get(side) or []
        return round(sum(vals) / len(vals), 1) if vals else 0.0

    def series(self) -> list[float]:
        return [p["cp"] for p in self.points]

    def summary(self) -> dict:
        return {"n": len(self.points), "white_accuracy": self.accuracy("w"),
                "black_accuracy": self.accuracy("b"),
                "last_cp": self.points[-1]["cp"] if self.points else 0.0}

    def to_dict(self) -> dict:
        return {"points": self.points, "acc": self.acc}


def sparkline(values: list[float], width: int = 120, height: int = 28) -> list[tuple[int, int]]:
    """Down-sample a cp series into canvas points (white-advantage = up)."""
    vals = [max(-800.0, min(800.0, float(v))) for v in (values or [])]
    if not vals:
        return []
    n = max(1, min(width, len(vals)))
    step = len(vals) / n
    pts = []
    for i in range(n):
        v = vals[int(i * step)]
        x = int(round(i * (width - 1) / max(1, n - 1)))
        y = int(round((height - 1) / 2 - (v / 800.0) * ((height - 1) / 2)))
        pts.append((x, max(0, min(height - 1, y))))
    return pts


# --------------------------------------------------------------------------- heatmap
class Heatmap:
    """Which squares/files lost the most eval (mistake heatmap)."""

    def __init__(self) -> None:
        self.squares: dict[str, float] = {}
        self.files: list[float] = [0.0] * 8
        self.total: float = 0.0
        self.count: int = 0

    def add(self, uci: str, loss_cp: float) -> None:
        loss = max(0.0, float(loss_cp))
        if not uci:
            return
        to_sq = str(uci)[2:4]
        if len(to_sq) == 2 and to_sq[0] in "abcdefgh" and to_sq[1] in "12345678":
            self.squares[to_sq] = self.squares.get(to_sq, 0.0) + loss
            self.files["abcdefgh".index(to_sq[0])] += loss
            self.total += loss
            self.count += 1

    def hottest(self, n: int = 5) -> list[tuple[str, float]]:
        return sorted(self.squares.items(), key=lambda kv: -kv[1])[:n]

    def hottest_file(self) -> str:
        if not any(self.files):
            return ""
        return "abcdefgh"[max(range(8), key=lambda i: self.files[i])]

    def to_dict(self) -> dict:
        return {"squares": {k: round(v, 1) for k, v in self.squares.items()},
                "files": [round(v, 1) for v in self.files], "total": round(self.total, 1),
                "count": self.count}


# --------------------------------------------------------------------------- spaced repetition
@dataclass
class Card:
    key: str
    due_at: float
    interval_s: float = 0.0
    reps: int = 0
    lapses: int = 0


class SpacedRep:
    """SM-2 lite: a blunder comes back after 10 min, then 1 day, then 3, 7, 21 days."""

    STEPS = (600.0, 86400.0, 3 * 86400.0, 7 * 86400.0, 21 * 86400.0)

    def __init__(self, cards: list[dict] | None = None):
        self.cards: dict[str, Card] = {}
        for row in cards or []:
            try:
                c = Card(str(row["key"]), float(row.get("due_at", 0.0)),
                         float(row.get("interval_s", 0.0)), int(row.get("reps", 0)),
                         int(row.get("lapses", 0)))
                self.cards[c.key] = c
            except Exception:  # noqa: BLE001
                continue

    def add(self, key: str, now: float | None = None) -> Card:
        now = time.time() if now is None else float(now)
        c = self.cards.get(key)
        if c is None:
            c = Card(str(key), now + self.STEPS[0], self.STEPS[0])
            self.cards[str(key)] = c
        return c

    def due(self, now: float | None = None) -> list[str]:
        now = time.time() if now is None else float(now)
        return [k for k, c in sorted(self.cards.items(), key=lambda kv: kv[1].due_at)
                if c.due_at <= now]

    def review(self, key: str, ok: bool = True, now: float | None = None) -> Card:
        now = time.time() if now is None else float(now)
        c = self.cards.get(key) or self.add(key, now)
        if ok:
            c.reps += 1
            c.interval_s = self.STEPS[min(c.reps, len(self.STEPS) - 1)]
        else:
            c.lapses += 1
            c.reps = 0
            c.interval_s = self.STEPS[0]
        c.due_at = now + c.interval_s
        return c

    def to_list(self) -> list[dict]:
        return [{"key": c.key, "due_at": c.due_at, "interval_s": c.interval_s,
                 "reps": c.reps, "lapses": c.lapses} for c in self.cards.values()]


# --------------------------------------------------------------------------- opponent model
@dataclass
class OpponentModel:
    """Style stats of an opponent (avg move time, blunder rate, opening choices)."""

    games: int = 0
    moves: int = 0
    blunders: int = 0
    mistakes: int = 0
    total_time_s: float = 0.0
    openings: dict = field(default_factory=dict)

    def add_game(self, moves: list[dict], opening: str = "") -> None:
        self.games += 1
        for mv in moves or []:
            self.moves += 1
            mark = str(mv.get("mark") or "")
            if mark == MM.BL:
                self.blunders += 1
            elif mark == MM.MI:
                self.mistakes += 1
            t = mv.get("time")
            if t is not None:
                self.total_time_s += float(t)
        if opening:
            self.openings[opening] = self.openings.get(opening, 0) + 1

    def avg_time(self) -> float:
        return round(self.total_time_s / self.moves, 2) if self.moves else 0.0

    def blunder_rate(self) -> float:
        return round(100.0 * self.blunders / self.moves, 1) if self.moves else 0.0

    def top_opening(self) -> str:
        return max(self.openings, key=self.openings.get) if self.openings else ""

    def to_dict(self) -> dict:
        return {"games": self.games, "moves": self.moves, "blunders": self.blunders,
                "mistakes": self.mistakes, "avg_time_s": self.avg_time(),
                "blunder_rate": self.blunder_rate(), "top_opening": self.top_opening(),
                "openings": dict(self.openings)}


# --------------------------------------------------------------------------- reports
def export_report_json(path: str | Path, review: dict | None = None, *,
                       pgn: str = "", extra: dict | None = None) -> Path:
    """Write the post-game report (review + pgn + extras) as JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"generated_at": time.time(), "pgn": pgn, "review": review or {},
               "extra": extra or {}}
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def accuracy_cp_loss(acc: float) -> float:
    """Average centipawn loss implied by an accuracy % (for the report card)."""
    acc = max(0.01, min(100.0, float(acc)))
    return round(-math.log(acc / 100.0) / 0.00368208, 1)
