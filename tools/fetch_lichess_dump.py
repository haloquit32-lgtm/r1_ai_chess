#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v3.26: быстрый набор партий ~1800 Elo из открытого PGN-дампа Lichess.

Зачем
-----
Публичный API chess.com отдаёт ~4-10 партий/с (лимит запросов), поэтому 100 тыс.
партий через него — часы.  У Lichess открытые месячные PGN-дампы
(https://database.lichess.org/standard/), где в заголовках есть Elo обоих игроков,
контроль времени и (с 2018 года) комментарии `{[%clk ...]}` — то есть ровно то,
что нужно голове времени.

Скрипт читает дамп ПОТОКОМ (zstd -> текст), отбирает партии регулярками (без
chess.pgn — быстро) и останавливается, как только набрал --target партий:
файл целиком качать не нужно, обычно хватает первых процентов.

Фильтры (все применяются)
  * оба игрока в [--elo-lo, --elo-hi] (по умолчанию 1650..1950);
  * есть часы `%clk` (иначе время хода неизвестно);
  * результат 1-0 / 0-1 / 1/2-1/2;
  * контроль времени из --time-classes (bullet/blitz/rapid, классификация по базе);
  * не короче --min-plies полуходов.

Выход: JSONL, одна партия в строке:
    {"pgn": "...", "white_elo": 1812, "black_elo": 1790, "time_class": "blitz",
     "opening": "any", "src": "lichess-dump"}

Запуск
------
    python tools/fetch_lichess_dump.py --month 2018-01 \
        --out data/human/games_1800_lichess.jsonl --target 100000
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

BASE_URL = "https://database.lichess.org/standard/lichess_db_standard_rated_{month}.pgn.zst"
UA = "chess-vlm/3.26 (+human-games)"

_RE_WHITE = re.compile(r'\[WhiteElo "(\d+)"\]')
_RE_BLACK = re.compile(r'\[BlackElo "(\d+)"\]')
_RE_RESULT = re.compile(r'\[Result "([^"]+)"\]')
_RE_TC = re.compile(r'\[TimeControl "(\d+)(?:\+(\d+))?"\]')
_VALID = ("1-0", "0-1", "1/2-1/2")


def class_of_base(base: float) -> str:
    """Класс контроля по базе: пуля <3 мин, блиц <10 мин, иначе рапид."""
    if base < 180:
        return "bullet"
    if base < 600:
        return "blitz"
    return "rapid"


def iter_games_text(stream):
    """Поток строк PGN -> одна партия текстом (заголовки + ходы).

    В PGN заголовки и ходы разделены пустой строкой, поэтому блоки склеиваются:
    блок, начинающийся с `[`, — это заголовки, следующий блок — ходы.
    """
    buf: list[str] = []
    head: str | None = None
    for line in stream:
        if line.strip():
            buf.append(line)
            continue
        if not buf:
            continue
        block = "".join(buf)
        buf = []
        if block.lstrip().startswith("["):
            head = block                      # заголовки: ждём блок ходов
        else:
            yield (head or "") + block        # партия целиком
            head = None
    if buf:
        block = "".join(buf)
        if not block.lstrip().startswith("["):
            yield (head or "") + block


def filter_game(text: str, elo_lo: int, elo_hi: int, time_classes: tuple[str, ...],
                min_plies: int) -> dict | None:
    """Отобрать партию по заголовкам (регулярки, без парсинга)."""
    if "%clk" not in text:
        return None
    mw, mb = _RE_WHITE.search(text), _RE_BLACK.search(text)
    if not mw or not mb:
        return None
    w, b = int(mw.group(1)), int(mb.group(1))
    if not (elo_lo <= w <= elo_hi and elo_lo <= b <= elo_hi):
        return None
    mr = _RE_RESULT.search(text)
    if not mr or mr.group(1) not in _VALID:
        return None
    mt = _RE_TC.search(text)
    if not mt:
        return None
    base = float(mt.group(1))
    cls = class_of_base(base)
    if cls not in time_classes:
        return None
    # число ходов: считаем пробелы после блока заголовков (грубо, но дёшево)
    body = text.split("\n\n", 1)[-1]
    plies = body.count(" ") - body.count("{") // 2
    if plies < min_plies:
        return None
    return {"pgn": text.strip(), "white_elo": w, "black_elo": b,
            "time_class": cls, "opening": "any", "src": "lichess-dump"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="v3.26: PGN-дамп Lichess -> jsonl партий 1800")
    ap.add_argument("--month", default="2018-01", help="месяц дампа, например 2018-01")
    ap.add_argument("--url", default=None, help="свой URL (по умолчанию — дамп Lichess)")
    ap.add_argument("--out", default="data/human/games_1800_lichess.jsonl")
    ap.add_argument("--target", type=int, default=100000, help="сколько партий набрать")
    ap.add_argument("--elo-lo", type=int, default=1650)
    ap.add_argument("--elo-hi", type=int, default=1950)
    ap.add_argument("--min-plies", type=int, default=10)
    ap.add_argument("--time-classes", default="bullet,blitz,rapid")
    ap.add_argument("--max-bytes", type=int, default=0,
                    help="остановиться после стольких байт дампа (0 = без лимита)")
    a = ap.parse_args(argv)

    try:
        import zstandard  # noqa: PLC0415
    except ImportError:
        print("[lichess] нужен zstandard: pip install zstandard")
        return 1

    url = a.url or BASE_URL.format(month=a.month)
    tc = tuple(x.strip() for x in a.time_classes.split(",") if x.strip())
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    have = 0
    if out.is_file():
        have = sum(1 for _ in open(out, encoding="utf-8"))
        print(f"[lichess] продолжаю: {have} партий уже в {out}")

    req = urllib.request.Request(url, headers={"User-Agent": UA})
    dec = zstandard.ZstdDecompressor()
    t0 = time.time()
    read_bytes = 0
    written = 0
    with urllib.request.urlopen(req, timeout=120) as resp, open(out, "a", encoding="utf-8") as fh:
        raw = resp
        if a.max_bytes:
            raw = _LimitedReader(resp, a.max_bytes)
        with dec.stream_reader(raw) as zr:
            stream = io.TextIOWrapper(zr, encoding="utf-8", errors="replace")
            for text in iter_games_text(stream):
                row = filter_game(text, a.elo_lo, a.elo_hi, tc, a.min_plies)
                if row is None:
                    continue
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                written += 1
                have += 1
                if written % 5000 == 0:
                    fh.flush()
                    print(f"[lichess] +{written} (всего {have}), {time.time() - t0:.0f} с",
                          flush=True)
                if have >= a.target:
                    break
    print(f"[lichess] ГОТОВО: +{written} партий (всего {have}) за {time.time() - t0:.0f} с -> {out}")
    return 0


class _LimitedReader:
    """Обёртка над ответом: отдаёт не больше N байт (чтобы не качать дамп целиком)."""

    def __init__(self, resp, limit: int):
        self.resp = resp
        self.left = int(limit)

    def read(self, n: int = -1) -> bytes:
        if self.left <= 0:
            return b""
        if n is None or n < 0:
            n = self.left
        data = self.resp.read(min(n, self.left))
        self.left -= len(data)
        return data

    def readable(self) -> bool:  # нужно для io.TextIOWrapper
        return True

    def close(self) -> None:
        pass


if __name__ == "__main__":
    sys.exit(main())
