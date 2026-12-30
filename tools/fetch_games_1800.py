#!/usr/bin/env python3
"""Collect ~1800-Elo human games for the play network (v3.21).

Source: the public chess.com API (no key).  Nothing is taken from engines here - only real
human games with their clocks.

Filters (all applied):
  * rated standard chess, blitz / rapid (clocks exist), both players 1650..1950 Elo;
  * openings we want to learn (v3.21):
      white: 1.e4 / 1.d4 (the most popular)  and the Goering Gambit
             (1.e4 e5 2.Nf3 Nc6 3.d4 exd4 4.c3);
      black: Caro-Kann (1...c6), French (1...e6), Modern Defence (1...g6).

Output: JSONL, one game per line:
    {"pgn": "...", "white_elo": 1812, "black_elo": 1790, "time_class": "blitz",
     "opening": "caro" | "french" | "modern" | "goring" | "e4" | "d4"}

Usage:
    python tools/fetch_games_1800.py --out data/human/games_1800.jsonl --target 2500
    python tools/fetch_games_1800.py --months 2 --elo-lo 1650 --elo-hi 1950 --workers 4
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import chess
import chess.pgn

API = "https://api.chess.com/pub"
UA = "chess-vlm/3.21 (+human-games)"

# clubs whose member lists give a broad pool of usernames (slug -> /pub/club/<slug>/members)
CLUBS = ["team-usa", "team-russia", "team-ukraine", "team-india", "team-germany",
         "team-england", "team-france", "team-poland", "team-spain", "team-brazil",
         "chess-com", "world-chess", "team-italy", "team-canada", "team-australia"]

# first two plies of the openings we keep (white move -> allowed black replies)
_ALLOW = {
    "e4": {"e5", "c5", "e6", "c6", "g6", "d6", "Nf6"},
    "d4": {"d5", "Nf6", "g6", "e6", "d6", "f5"},
}
# the Goering Gambit: 1.e4 e5 2.Nf3 Nc6 3.d4 exd4 4.c3
GORING = ["e4", "e5", "Nf3", "Nc6", "d4", "exd4", "c3"]

_lock = threading.Lock()
_last_req = [0.0]
_seen: set[str] = set()          # game ids already saved (a game appears in both archives)


_MIN_GAP = [0.25]            # v3.26: настраиваемая пауза между запросами (--min-gap)


def _throttle(min_gap: float | None = None) -> None:
    """Global request pacing: chess.com is public, stay polite."""
    gap = _MIN_GAP[0] if min_gap is None else min_gap
    with _lock:
        wait = _last_req[0] + gap - time.time()
        if wait > 0:
            time.sleep(wait)
        _last_req[0] = time.time()


def get_json(url: str, retries: int = 3):
    for attempt in range(retries):
        _throttle()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA,
                                                       "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=25) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code in (429, 403, 500, 502, 503, 504) and attempt + 1 < retries:
                time.sleep(2.0 * (attempt + 1))
                continue
            return None
        except Exception:  # noqa: BLE001 - network hiccup, retry
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            return None
    return None


# --------------------------------------------------------------------------- openings
def _first_sans(pgn: str, upto: int = 8) -> list[str] | None:
    """SAN of the first `upto` plies of a PGN, or None when it cannot be parsed."""
    try:
        game = chess.pgn.read_game(io.StringIO(pgn))
    except Exception:  # noqa: BLE001
        return None
    if game is None:
        return None
    board = game.board()
    out: list[str] = []
    try:
        for mv in game.mainline_moves():
            out.append(board.san(mv))
            board.push(mv)
            if len(out) >= upto:
                break
    except Exception:  # noqa: BLE001
        return None
    return out


def opening_tag(sans: list[str] | None) -> str | None:
    """Which wanted opening this game shows ("caro"/"french"/"modern"/"goring"/"e4"/"d4")."""
    if not sans or len(sans) < 2:
        return None
    w1, b1 = sans[0], sans[1]
    if w1 not in _ALLOW or b1 not in _ALLOW[w1]:
        return None
    if sans[:len(GORING)] == GORING:
        return "goring"
    if w1 == "e4":
        return {"c6": "caro", "e6": "french", "g6": "modern"}.get(b1, "e4")
    if w1 == "d4" and b1 == "g6":
        return "modern"
    return "d4"


# --------------------------------------------------------------------------- games
def game_row(g: dict, elo_lo: int, elo_hi: int,
             time_classes: tuple[str, ...] = ("blitz", "rapid"),
             any_opening: bool = False) -> dict | None:
    """One saved game record, or None when the game does not pass the filters."""
    if not isinstance(g, dict):
        return None
    if not g.get("rated", True) or (g.get("rules") or "chess") != "chess":
        return None
    if g.get("time_class") not in time_classes:
        return None
    pgn = g.get("pgn") or ""
    if "%clk" not in pgn:                       # no clocks -> no thinking-time labels
        return None
    we = re.search(r'\[WhiteElo "(\d+)"\]', pgn)
    be = re.search(r'\[BlackElo "(\d+)"\]', pgn)
    if not we or not be:
        return None
    w_elo, b_elo = int(we.group(1)), int(be.group(1))
    if not (elo_lo <= w_elo <= elo_hi and elo_lo <= b_elo <= elo_hi):
        return None
    tag = opening_tag(_first_sans(pgn))
    if tag is None:
        if not any_opening:
            return None
        tag = "any"                     # v3.26: любые дебюты (для головы времени)
    return {"pgn": pgn, "white_elo": w_elo, "black_elo": b_elo,
            "time_class": g.get("time_class"), "opening": tag,
            "uuid": g.get("uuid") or g.get("url") or ""}


def player_rating(stats: dict, time_classes: tuple[str, ...] = ("blitz", "rapid")) -> int | None:
    """The rating closest to our band: blitz first, then rapid (bullet if asked)."""
    best = None
    keys = [k for k, name in (("chess_blitz", "blitz"), ("chess_rapid", "rapid"),
                              ("chess_bullet", "bullet")) if name in time_classes]
    for key in keys:
        r = ((stats.get(key) or {}).get("last") or {}).get("rating")
        if r:
            best = int(r) if best is None else best
            if key == "chess_blitz":
                return int(r)
    return best


def members_of(club: str) -> list[str]:
    d = get_json(f"{API}/club/{club}/members")
    if not isinstance(d, dict):
        return []
    out = [m.get("username") for m in (d.get("all_time") or []) if isinstance(m, dict)]
    return [u for u in out if u]


def archives_of(username: str, months: int) -> list[str]:
    d = get_json(f"{API}/player/{username.lower()}/games/archives")
    if not isinstance(d, dict):
        return []
    arch = [u for u in (d.get("archives") or []) if isinstance(u, str)]
    return arch[-months:] if months > 0 else arch


def worker(username: str, months: int, elo_lo: int, elo_hi: int,
           per_user: int = 60, time_classes: tuple[str, ...] = ("blitz", "rapid"),
           any_opening: bool = False) -> list[dict]:
    """All filtered games of one player (cheap rating check first)."""
    stats = get_json(f"{API}/player/{username.lower()}/stats")
    if not isinstance(stats, dict):
        return []
    rating = player_rating(stats, time_classes)
    if rating is None or not (elo_lo - 150 <= rating <= elo_hi + 150):
        return []                     # far from the band: skip the archives entirely
    rows: list[dict] = []
    for url in archives_of(username, months):
        d = get_json(url)
        if not isinstance(d, dict):
            continue
        for g in d.get("games") or []:
            row = game_row(g, elo_lo, elo_hi, time_classes, any_opening)
            if row is None:
                continue
            key = row.get("uuid") or ""
            if key:
                with _lock:
                    if key in _seen:
                        continue
                    _seen.add(key)
            rows.append(row)
    if per_user and len(rows) > per_user:
        # one active player can carry an archive of 300+ games: cap him, or a single
        # repertoire would dominate the dataset (deterministic per username)
        rnd = random.Random(username.lower())
        rows = rnd.sample(rows, per_user)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Collect ~1800-Elo human games (chess.com API)")
    ap.add_argument("--out", default="data/human/games_1800.jsonl")
    ap.add_argument("--target", type=int, default=2500, help="how many games to collect")
    ap.add_argument("--months", type=int, default=1, help="archived months per player")
    ap.add_argument("--elo-lo", type=int, default=1650)
    ap.add_argument("--elo-hi", type=int, default=1950)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--min-gap", type=float, default=0.25,
                    help="пауза между запросами к API, с (0.25 ~ 4 запроса/с; меньше = быстрее, "
                         "но риск 429)")
    ap.add_argument("--any-opening", action="store_true",
                    help="v3.26: брать любые дебюты (по умолчанию только репертуар)")
    ap.add_argument("--time-classes", default="blitz,rapid",
                    help="какие контроли брать: blitz,rapid,bullet (v3.26: пуля тоже)")
    ap.add_argument("--per-user", type=int, default=60,
                    help="max games taken from one player (default 60)")
    ap.add_argument("--max-users", type=int, default=0, help="0 = until the target is reached")
    a = ap.parse_args()
    _MIN_GAP[0] = max(0.02, float(a.min_gap))
    tc = tuple(x.strip() for x in a.time_classes.split(",") if x.strip())

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    state_path = a.out + ".state.json"
    saved = 0
    if os.path.isfile(a.out):
        saved = sum(1 for _ in open(a.out, encoding="utf-8"))
        print(f"[fetch] continuing: {saved} games already in {a.out}")
    if os.path.isfile(state_path):
        try:
            done = set(json.load(open(state_path, encoding="utf-8")).get("done") or [])
        except Exception:  # noqa: BLE001
            done = set()
    else:
        done = set()
    print(f"[fetch] {len(done)} players already tried")

    # ---- pool of usernames: member lists of the clubs
    pool: list[str] = []
    for club in CLUBS:
        names = members_of(club)
        print(f"[fetch] club {club}: {len(names)} members")
        pool.extend(names)
        if len(pool) >= 40000:
            break
    pool = [u for i, u in enumerate(dict.fromkeys(pool)) if u.lower() not in done]
    print(f"[fetch] {len(pool)} new candidate players")

    out = open(a.out, "a", encoding="utf-8")
    tried = 0
    t0 = time.time()
    try:
        with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
            it = iter(pool)
            inflight = []
            def submit_next():
                for u in it:
                    if u.lower() in done:
                        continue
                    done.add(u.lower())
                    return u, ex.submit(worker, u, a.months, a.elo_lo, a.elo_hi, a.per_user, tc, a.any_opening)
                return None
            for _ in range(max(1, a.workers) * 2):
                r = submit_next()
                if r is None:
                    break
                inflight.append(r)
            while inflight:
                u, fut = inflight.pop(0)
                tried += 1
                try:
                    rows = fut.result()
                except Exception as e:  # noqa: BLE001
                    print(f"[fetch] {u}: {e}")
                    rows = []
                for row in rows:
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                if rows:
                    out.flush()
                    saved += len(rows)
                    tags = {}
                    for row in rows:
                        tags[row["opening"]] = tags.get(row["opening"], 0) + 1
                    print(f"[fetch] {u}: +{len(rows)} games {tags} (total {saved}, "
                          f"{time.time() - t0:.0f}s)", flush=True)
                if tried % 25 == 0:
                    json.dump({"done": sorted(done)}, open(state_path, "w", encoding="utf-8"))
                    print(f"[fetch] ... {tried} players tried, {saved} games, "
                          f"{time.time() - t0:.0f}s", flush=True)
                if saved >= a.target or (a.max_users and tried >= a.max_users):
                    break
                r = submit_next()
                if r is not None:
                    inflight.append(r)
                while len(inflight) < max(1, a.workers) and r is not None:
                    r = submit_next()
                    if r is None:
                        break
                    inflight.append(r)
    finally:
        out.close()
        json.dump({"done": sorted(done)}, open(state_path, "w", encoding="utf-8"))

    print(f"[fetch] done: {saved} games in {a.out} ({tried} players tried, "
          f"{time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
