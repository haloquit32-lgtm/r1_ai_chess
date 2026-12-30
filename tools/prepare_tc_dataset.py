#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v3.26: подготовка датасета для обучения времени с контролем (npz-кэш).

Зачем отдельный шаг
-------------------
Парсинг PGN — дорогой (chess.pgn читает ~200 партий/с на ядро). 100 тыс. партий
= ~8 минут.  Поэтому разбираем их ОДИН раз, параллельно, и складываем компактный
кэш: на позицию ~70 байт (pieces 64, flags 4, y 2, t 4, res 4, tc 16, gid 4).

Что попадает в кэш
------------------
  pieces int8[N,64], flags uint8[N,4]   позиция до хода (как в play_net.pack_board)
  y      int16[N]                        сыгранный ход (move_index)
  t      float32[N]                      log1p(секунды на ход), -1 = нет часов
  res    float32[N]                      результат для стороны, которая ходит: +1/-1/0
  tc     float32[N,4]                    контроль: [пуля, блиц, рапид, log1p(база)/log1p(900)]
  gid    int32[N]                        номер партии (для валидации по партиям)

Выборка: если партий больше, чем нужно позиций, работает резервуар (алгоритм R) —
равномерная случайная выборка по ВСЕМ партиям, а не «первые N».

Запуск
------
    python tools/prepare_tc_dataset.py \
        --data data/human/games_1800.jsonl data/human/games_1800_more.jsonl \
        --val-from data/human/games_1800_more.jsonl --val-frac 0.15 \
        --max-positions 400000 --workers 2 --out data/tc_cache.npz
"""
from __future__ import annotations

import argparse
import io
import json
import math
import random
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import chess.pgn
import numpy as np

HERE = Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from boardvlm import play_net as PN  # noqa: E402

VALID_RESULTS = ("1-0", "0-1", "1/2-1/2")
_CLK = re.compile(r"\[%clk\s+(\d+):(\d+):(\d+(?:\.\d+)?)\]")
_CLK2 = re.compile(r"\[%clk\s+(\d+):(\d+(?:\.\d+)?)\]")
MAX_TIME_S = 120.0


def parse_clock(comment: str | None) -> float | None:
    """Остаток на часах из `{[%clk h:mm:ss.s]}`."""
    if not comment:
        return None
    m = _CLK.search(comment)
    if m:
        return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))
    m = _CLK2.search(comment)
    if m:
        return int(m.group(1)) * 60 + float(m.group(2))
    return None


def time_control(headers) -> tuple[float, float]:
    """(база, инкремент) из `[TimeControl "180+2"]`."""
    tc = str(headers.get("TimeControl") or "").strip()
    m = re.match(r"^(\d+)(?:\+(\d+))?$", tc)
    if not m:
        return 0.0, 0.0
    return float(m.group(1)), float(m.group(2) or 0)


def class_of(time_class: str | None, base: float) -> str | None:
    """Класс контроля: из строки датасета, иначе по базе (пуля <3 мин, блиц <10, рапид)."""
    tc = (time_class or "").strip().lower()
    if tc in PN.TIME_CLASSES:
        return tc
    if base <= 0:
        return None
    if base < 180:
        return "bullet"
    if base < 600:
        return "blitz"
    return "rapid"


def parse_chunk(lines: list[str]) -> dict:
    """Разобрать пачку jsonl-строк в позиции (выполняется в воркере)."""
    pieces, flags, y, t, res, tc = [], [], [], [], [], []
    n_games = 0
    for line in lines:
        try:
            row = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        pgn = row.get("pgn") or ""
        if not pgn:
            continue
        try:
            game = chess.pgn.read_game(io.StringIO(pgn))
        except Exception:  # noqa: BLE001
            continue
        if game is None:
            continue
        result = (game.headers.get("Result") or "*").strip()
        if result not in VALID_RESULTS:
            continue
        winner = 1 if result == "1-0" else (-1 if result == "0-1" else 0)
        base, inc = time_control(game.headers)
        tc_vec = PN.encode_tc(class_of(row.get("time_class"), base), base)
        prev = [base, base]
        board = game.board()
        local = []
        for node in game.mainline():
            mv = node.move
            if mv is None or mv not in board.legal_moves:
                break
            color = 0 if board.turn == chess.WHITE else 1
            clk = parse_clock(" ".join(node.comments or []))
            if clk is None:
                tv = -1.0
            else:
                spent = prev[color] + inc - clk
                prev[color] = clk
                tv = math.log1p(min(MAX_TIME_S, max(0.0, spent)))
            pc, fl = PN.pack_board(board)
            side_white = board.turn == chess.WHITE
            local.append((pc, fl, PN.move_index(mv), tv,
                          0.0 if winner == 0 else (1.0 if ((winner == 1) == side_white) else -1.0),
                          tc_vec))
            board.push(mv)
        if not local:
            continue
        n_games += 1
        for pc, fl, mi, tv, rv, tcv in local:
            pieces.append(pc)
            flags.append(fl)
            y.append(mi)
            t.append(tv)
            res.append(rv)
            tc.append(tcv)
    if not y:
        return {"n": 0, "n_games": 0}
    return {"pieces": np.stack(pieces).astype(np.int8),
            "flags": np.stack(flags).astype(np.uint8),
            "y": np.asarray(y, np.int16), "t": np.asarray(t, np.float32),
            "res": np.asarray(res, np.float32), "tc": np.stack(tc).astype(np.float32),
            "n": len(y), "n_games": n_games}


class Reservoir:
    """Резервуар позиций (алгоритм R) в предвыделенных numpy-массивах.

    Память фиксированная: cap * (64 + 4 + 2 + 4 + 4 + 16) байт (~36 МБ на 400k позиций).
    Раньше позиции хранились как tuple из numpy-массивов — это ~800 МБ и OOM.
    """

    def __init__(self, cap: int, rng: random.Random):
        self.cap = max(1, int(cap))
        self.rng = rng
        self.n_seen = 0
        self.n = 0
        self.games = 0
        self.pieces = np.zeros((self.cap, 64), np.int8)
        self.flags = np.zeros((self.cap, 4), np.uint8)
        self.y = np.zeros(self.cap, np.int16)
        self.t = np.zeros(self.cap, np.float32)
        self.res = np.zeros(self.cap, np.float32)
        self.tc = np.zeros((self.cap, 4), np.float32)

    def add(self, part: dict) -> None:
        if not part or not part.get("n"):
            return
        self.games += int(part.get("n_games") or 0)
        for i in range(part["n"]):
            self.n_seen += 1
            if self.n < self.cap:
                j = self.n
                self.n += 1
            else:
                j = self.rng.randrange(self.n_seen)
                if j >= self.cap:
                    continue
            self.pieces[j] = part["pieces"][i]
            self.flags[j] = part["flags"][i]
            self.y[j] = part["y"][i]
            self.t[j] = part["t"][i]
            self.res[j] = part["res"][i]
            self.tc[j] = part["tc"][i]

    def to_dict(self) -> dict:
        if not self.n:
            return {"n": 0, "n_games": 0}
        return {
            "pieces": self.pieces[:self.n], "flags": self.flags[:self.n],
            "y": self.y[:self.n], "t": self.t[:self.n], "res": self.res[:self.n],
            "tc": self.tc[:self.n], "gid": np.arange(self.n, dtype=np.int32),
            "n": self.n, "n_games": self.games,
        }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="v3.26: PGN -> npz-кэш позиций с контролем времени")
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--val-from", nargs="*", default=[])
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--max-positions", type=int, default=400000, help="позиций в train-выборке")
    ap.add_argument("--max-val", type=int, default=30000, help="позиций в val-выборке")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--chunk", type=int, default=300, help="партий в пачке для воркера")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=str(HERE / "data" / "tc_cache.npz"))
    a = ap.parse_args(argv)

    rng = random.Random(a.seed)
    train = Reservoir(a.max_positions, rng)
    val = Reservoir(a.max_val, rng)
    val_names = set(a.val_from) | {Path(p).name for p in a.val_from}
    t0 = time.time()
    n_read = 0
    with ProcessPoolExecutor(max_workers=max(1, a.workers)) as ex:
        for path in a.data:
            p = Path(path)
            if not p.is_file():
                print(f"[prep] нет файла: {p}")
                continue
            is_val_src = str(p) in val_names or p.name in val_names
            lines: list[str] = []
            pending = []
            with open(p, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    lines.append(line)
                    if len(lines) >= a.chunk:
                        pending.append(ex.submit(parse_chunk, lines))
                        lines = []
                        if len(pending) >= max(1, a.workers) * 3:
                            for fut in pending[:1]:
                                _consume(fut.result(), train, val, is_val_src, a.val_frac, rng)
                            pending = pending[1:]
                        n_read += a.chunk
                        if n_read % 3000 == 0:
                            print(f"[prep] {p.name}: прочитано {n_read} строк, "
                                  f"позиций train {train.n} val {val.n}, "
                                  f"{time.time() - t0:.0f} с", flush=True)
            if lines:
                pending.append(ex.submit(parse_chunk, lines))
            for fut in pending:
                _consume(fut.result(), train, val, is_val_src, a.val_frac, rng)
            print(f"[prep] {p.name}: готово, train {train.n}, val {val.n}",
                  flush=True)

    tr, va = train.to_dict(), val.to_dict()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **{f"train_{k}": v for k, v in tr.items() if isinstance(v, np.ndarray)},
                        **{f"val_{k}": v for k, v in va.items() if isinstance(v, np.ndarray)},
                        meta=np.array(json.dumps({
                            "train_n": tr.get("n", 0), "train_games": tr.get("n_games", 0),
                            "val_n": va.get("n", 0), "val_games": va.get("n_games", 0),
                            "max_positions": a.max_positions, "seed": a.seed,
                            "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})))
    print(f"[prep] ГОТОВО: train {tr.get('n', 0)} позиций / {tr.get('n_games', 0)} игр, "
          f"val {va.get('n', 0)} / {va.get('n_games', 0)}, {time.time() - t0:.0f} с -> {out}")
    return 0


def _consume(part: dict, train: Reservoir, val: Reservoir, is_val_src: bool,
             val_frac: float, rng: random.Random) -> None:
    """Разложить разобранную пачку в train/val по вероятности val_frac."""
    if not part or not part.get("n"):
        return
    if not is_val_src:
        train.add(part)
        return
    # партии из val-источника: каждая с вероятностью val_frac идёт в val
    if rng.random() < val_frac:
        val.add(part)
    else:
        train.add(part)


if __name__ == "__main__":
    sys.exit(main())
