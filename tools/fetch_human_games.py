#!/usr/bin/env python3
"""Collect human games for the human-like engine (v3.4).

Source: the public chess.com API (no key needed).
Target: N games of ordinary 2300+ players (no GM / IM / WGM / WIM / BOT; FM and untitled are ok).

How it works
    1. Seeds: the chess.com leaderboards (rapid / blitz / bullet / daily / 960) -> players with
       rating >= 2300 and no strong title.
    2. BFS: for every player, download the last few monthly archives; keep only games where
       BOTH players had >= 2300 and neither is a strong title (checked through the profile,
       cached); the opponents from the kept games become new seeds.
    3. Stop when the target number of games is reached. Save JSONL (one game per line).

Usage:
    python tools/fetch_human_games.py --out data/human/games_2300.jsonl --target 10000
    python tools/fetch_human_games.py --months 3 --workers 2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

API = "https://api.chess.com/pub"
UA = "chess-vlm/3.3"
STRONG_TITLES = {"GM", "IM", "WGM", "WIM", "BOT"}
MIN_ELO = 2300
OK_CLASSES = {"bullet", "blitz", "rapid", "daily"}

_lock = threading.Lock()
_last_req = [0.0]


def _throttle(min_gap: float = 0.28) -> None:
    """Keep the global request rate polite (<= ~3.5 req/s across threads)."""
    with _lock:
        wait = _last_req[0] + min_gap - time.time()
        if wait > 0:
            time.sleep(wait)
        _last_req[0] = time.time()


def get_json(url: str, retries: int = 4):
    for attempt in range(retries):
        _throttle()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=25) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code in (429, 403, 500, 502, 503, 504) and attempt + 1 < retries:
                time.sleep(2.0 * (attempt + 1))
                continue
            return None
        except Exception:  # noqa: BLE001 - network hiccup: retry
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            return None
    return None


class TitleCache:
    """username -> title ('' = untitled). Cached on disk, so a re-run costs nothing."""

    def __init__(self, path: str):
        self.path = path
        self.data: dict[str, str] = {}
        if os.path.isfile(path):
            try:
                self.data = json.load(open(path, encoding="utf-8"))
            except Exception:  # noqa: BLE001
                self.data = {}

    def get(self, username: str) -> str | None:
        key = username.lower()
        if key in self.data:
            return self.data[key]
        prof = get_json(f"{API}/player/{key}")
        title = ""
        if isinstance(prof, dict):
            title = str(prof.get("title") or "")
            if not title and str(prof.get("name") or "").upper() == "(BOT)":
                title = "BOT"
        self.data[key] = title
        return title

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        tmp = self.path + ".tmp"
        json.dump(self.data, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
        os.replace(tmp, self.path)


def load_seeds() -> list[str]:
    lb = get_json(f"{API}/leaderboards") or {}
    seeds = set()
    for cat in ("live_rapid", "live_blitz", "live_bullet", "daily", "daily960", "live_blitz960"):
        for p in lb.get(cat) or []:
            name = p.get("username")
            if not name:
                continue
            title = str(p.get("title") or "")
            if title in STRONG_TITLES:
                continue
            if float(p.get("score") or 0) >= MIN_ELO:
                seeds.add(name)
    return sorted(seeds)


def archives_of(username: str, months: int) -> list[str]:
    d = get_json(f"{API}/player/{username.lower()}/games/archives")
    if not isinstance(d, dict):
        return []
    arch = [u for u in (d.get("archives") or []) if isinstance(u, str)]
    return arch[-months:] if months > 0 else arch


def game_row(g: dict) -> dict | None:
    """A compact game record, or None if it does not fit the filter (ratings, variant, rated)."""
    try:
        if not g.get("rated", True):
            return None
        if (g.get("rules") or "chess") != "chess":
            return None
        tc = g.get("time_class")
        if tc not in OK_CLASSES:
            return None
        w, b = g.get("white") or {}, g.get("black") or {}
        wr, br = int(w.get("rating") or 0), int(b.get("rating") or 0)
        if wr < MIN_ELO or br < MIN_ELO:
            return None
        pgn = g.get("pgn") or ""
        if not pgn:
            return None
        return {
            "url": g.get("url") or "",
            "end_time": int(g.get("end_time") or 0),
            "time_class": tc,
            "time_control": g.get("time_control") or "",
            "white": w.get("username") or "",
            "black": b.get("username") or "",
            "white_rating": wr,
            "black_rating": br,
            "result": f"{w.get('result', '')}/{b.get('result', '')}",
            "eco": g.get("eco") or "",
            "pgn": pgn,
        }
    except Exception:  # noqa: BLE001
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/human/games_2300.jsonl")
    ap.add_argument("--target", type=int, default=10000)
    ap.add_argument("--months", type=int, default=3, help="how many recent monthly archives per player")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-players", type=int, default=2500)
    ap.add_argument("--seed-file", default=None, help="optional extra seeds (one username per line)")
    a = ap.parse_args()

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    cache_path = os.path.join(os.path.dirname(a.out) or ".", "titles.json")
    titles = TitleCache(cache_path)

    # ---- existing output -> resume --------------------------------------------------------
    seen_urls: set[str] = set()
    n_kept = 0
    if os.path.isfile(a.out):
        for ln in open(a.out, encoding="utf-8"):
            try:
                r = json.loads(ln)
            except Exception:  # noqa: BLE001
                continue
            seen_urls.add(r.get("url", ""))
            n_kept += 1
    print(f"[start] already have {n_kept} games in {a.out}", flush=True)
    if n_kept >= a.target:
        print("[done] target already reached")
        return 0

    # ---- seeds ----------------------------------------------------------------------------
    seeds = load_seeds()
    if a.seed_file and os.path.isfile(a.seed_file):
        for ln in open(a.seed_file, encoding="utf-8"):
            s = ln.strip()
            if s and not s.startswith("#"):
                seeds.append(s)
    queue: list[str] = []
    queued: set[str] = set()
    for s in seeds:
        if s.lower() not in queued:
            queue.append(s)
            queued.add(s.lower())
    print(f"[seeds] {len(queue)} leaderboard players >= {MIN_ELO} without GM/IM title", flush=True)

    done_players: set[str] = set()
    out = open(a.out, "a", encoding="utf-8")
    started = time.time()
    processed_players = 0
    tried_players = 0

    def fetch_player(username: str) -> tuple[str, list[dict]]:
        """All filtered games of one player from the last `months` archives."""
        rows = []
        for url in archives_of(username, a.months):
            d = get_json(url)
            for g in (d or {}).get("games", []) if isinstance(d, dict) else []:
                row = game_row(g)
                if row is not None:
                    rows.append(row)
        return username, rows

    while queue and n_kept < a.target and tried_players < a.max_players:
        batch = []
        while queue and len(batch) < max(4, a.workers * 2) and tried_players + len(batch) < a.max_players:
            u = queue.pop(0)
            if u.lower() in done_players:
                continue
            batch.append(u)
            done_players.add(u.lower())
        if not batch:
            break
        tried_players += len(batch)
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            futs = [ex.submit(fetch_player, u) for u in batch]
            results = []
            for f in as_completed(futs):
                try:
                    results.append(f.result())
                except Exception as e:  # noqa: BLE001
                    print("[warn] fetch failed:", e, flush=True)
        for username, rows in results:
            processed_players += 1
            kept_here = 0
            for row in rows:
                url = row["url"]
                if url in seen_urls:
                    continue
                # title check for both players (cached; only for games that pass the rating filter)
                tw = titles.get(row["white"])
                tb = titles.get(row["black"])
                if tw in STRONG_TITLES or tb in STRONG_TITLES:
                    seen_urls.add(url)          # do not reconsider
                    continue
                seen_urls.add(url)
                row["white_title"] = tw or ""
                row["black_title"] = tb or ""
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                n_kept += 1
                kept_here += 1
                # BFS: every 2300+ player from a kept game becomes a new seed
                for side, t in (("white", tw), ("black", tb)):
                    nm = row[side]
                    if nm and t not in STRONG_TITLES and nm.lower() not in queued:
                        queued.add(nm.lower())
                        queue.append(nm)
                if n_kept >= a.target:
                    break
            if kept_here:
                out.flush()
                print(f"[{n_kept:5d}/{a.target}] {username}: +{kept_here} games "
                      f"(players done {processed_players}, queue {len(queue)}, "
                      f"{time.time() - started:.0f}s)", flush=True)
            if n_kept >= a.target:
                break
        if processed_players % 15 == 0:
            titles.save()

    out.close()
    titles.save()
    print(f"[done] {n_kept} games, {processed_players} players scanned, {time.time() - started:.0f}s, "
          f"{len(titles.data)} profiles cached", flush=True)
    return 0 if n_kept >= a.target else 1


if __name__ == "__main__":
    sys.exit(main())
