#!/usr/bin/env python3
"""Evaluate the human-like engine with Stockfish (v3.4).

    python tools/eval_human.py --games data/human/games_2300.jsonl --sample 200 --depth 12
    python tools/eval_human.py --match 6 --match-elo 1800 --match-depth 8

1) On held-out games (the same 5 % split as in training):
     * top-1 / top-2 agreement with the move a 2300+ human actually played (legal moves only)
     * Stockfish centipawn loss of: the human move, the model's top-1, and the best of its top-2
     * best-move rate (<= 20 cp), mistake rate (>= 100 cp), blunder rate (>= 300 cp)
2) Optional match against Stockfish limited by UCI_Elo: score, average cp loss of our moves.

Everything is reported honestly, including the time-class mix of the evaluated positions.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import chess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import cli  # noqa: E402
from boardvlm import human_engine as HE  # noqa: E402
from boardvlm.engine import Stockfish  # noqa: E402
import train_human as T  # noqa: E402


def score_cp(line: dict | None) -> float | None:
    """Stockfish score -> centipawns from the side-to-move point of view (mate = +/-10000)."""
    if not line:
        return None
    kind = line.get("score_kind")
    v = line.get("score")
    if v is None:
        return None
    if kind == "mate":
        return float(10000 - min(100, abs(int(v))) * 10) * (1 if int(v) > 0 else -1)
    return float(v)


def sf_eval(sf: Stockfish, board: chess.Board, depth: int) -> float:
    """Score in cp from the side-to-move perspective."""
    res = sf.analyze(board.fen(), depth=depth, multipv=1)
    lines = res.get("lines") or []
    return score_cp(lines[0]) if lines else 0.0


def cp_loss(before_cp: float, after_cp_opponent: float) -> float:
    return max(0.0, before_cp - (-after_cp_opponent))


def collect_positions(games_path: str, val_g0: int, n_sample: int, seed: int = 1):
    """Random held-out positions: (fen, human_uci, time_class)."""
    rng = np.random.default_rng(seed)
    out = []
    seen = 0
    for gid, row, game in T.iter_valid_games(games_path):
        if gid < val_g0:
            continue
        board = game.board()
        for mv in game.mainline_moves():
            if mv not in board.legal_moves:
                break
            # reservoir-like: keep every position with a small probability once the sample is full
            if len(out) < n_sample:
                out.append((board.fen(), mv.uci(), row.get("time_class", "")))
            else:
                j = int(rng.integers(0, seen + 1))
                if j < n_sample:
                    out[j] = (board.fen(), mv.uci(), row.get("time_class", ""))
            seen += 1
            board.push(mv)
    return out


def evaluate_positions(engine: HE.HumanPolicy, sf: Stockfish, positions, depth: int, log=print):
    stats = {k: [] for k in ("human", "top1", "top2", "best2")}
    hits1 = hits2 = 0
    classes = {}
    for i, (fen, human_uci, tc) in enumerate(positions):
        board = chess.Board(fen)
        res = engine.analyse(board, k=2)
        cand = [c["uci"] for c in res["candidates"]]
        if not cand:
            continue
        hits1 += int(cand[0] == human_uci)
        hits2 += int(human_uci in cand)
        classes[tc] = classes.get(tc, 0) + 1
        before = sf_eval(sf, board, depth)
        losses = {}
        for tag, uci in (("human", human_uci), ("top1", cand[0]), ("top2", cand[1] if len(cand) > 1 else cand[0])):
            try:
                mv = chess.Move.from_uci(uci)
            except ValueError:
                losses[tag] = 9999.0
                continue
            if mv not in board.legal_moves:
                losses[tag] = 9999.0
                continue
            b2 = board.copy(stack=False)
            b2.push(mv)
            after = sf_eval(sf, b2, depth)      # from the opponent's side to move
            losses[tag] = cp_loss(before, after)
        stats["human"].append(losses["human"])
        stats["top1"].append(losses["top1"])
        stats["top2"].append(losses["top2"])
        stats["best2"].append(min(losses["top1"], losses["top2"]))
        if (i + 1) % 25 == 0:
            log(f"  evaluated {i + 1}/{len(positions)} positions ({time.time():.0f})")
    n = max(1, len(stats["human"]))
    report = {
        "positions": n,
        "depth": depth,
        "top1_agreement": hits1 / n,
        "top2_agreement": hits2 / n,
        "time_classes": classes,
        "move_quality": {},
    }
    for k in ("human", "top1", "top2", "best2"):
        arr = np.array(stats[k], dtype=np.float64)
        report["move_quality"][k] = {
            "mean_cp_loss": round(float(arr.mean()), 1),
            "median_cp_loss": round(float(np.median(arr)), 1),
            "best_rate_20cp": round(float((arr <= 20).mean()), 3),
            "mistake_rate_100cp": round(float((arr >= 100).mean()), 3),
            "blunder_rate_300cp": round(float((arr >= 300).mean()), 3),
        }
    return report


def play_match(engine: HE.HumanPolicy, sf_path: str, n_games: int, elo: int, depth: int,
               movetime_ms: int, max_plies: int, log=print):
    """Our bot (top-1 human move) vs Stockfish limited by UCI_Elo. Returns score details."""
    openings = ["", "e4 e5", "d4 d5", "c4 e5", "Nf3 Nf6", "e4 c5", "d4 Nf6", "e4 e6"]
    sf_opp = Stockfish(sf_path, threads=1, hash_mb=32)
    sf_ref = Stockfish(sf_path, threads=1, hash_mb=32)
    results = []
    cp_losses = []
    try:
        sf_opp.set_option("UCI_LimitStrength", "true")
        sf_opp.set_option("UCI_Elo", int(elo))
        for gi in range(n_games):
            board = chess.Board()
            for san in (openings[gi % len(openings)].split() if gi % len(openings) < len(openings) else []):
                board.push_san(san)
            our_side = chess.WHITE if gi % 2 == 0 else chess.BLACK
            plies = 0
            while not board.is_game_over(claim_draw=False) and plies < max_plies:
                if board.turn == our_side:
                    before = sf_eval(sf_ref, board, max(8, depth))
                    res = engine.analyse(board, k=1)
                    if not res["candidates"]:
                        break
                    mv = chess.Move.from_uci(res["candidates"][0]["uci"])
                    board.push(mv)
                    after = sf_eval(sf_ref, board, max(8, depth))
                    cp_losses.append(cp_loss(before, after))
                else:
                    r = sf_opp.analyze(board.fen(), depth=depth, movetime_ms=movetime_ms, multipv=1)
                    bm = r.get("bestmove")
                    if not bm or bm == "(none)":
                        break
                    board.push(chess.Move.from_uci(bm))
                plies += 1
            if board.is_game_over(claim_draw=False):
                out = board.outcome(claim_draw=False)
                if out is None or out.winner is None:
                    res_txt = "1/2"
                else:
                    res_txt = "1-0" if out.winner == chess.WHITE else "0-1"
            else:
                sc = sf_eval(sf_ref, board, 12)     # side-to-move score
                white_sc = sc if board.turn == chess.WHITE else -sc
                res_txt = "1-0" if white_sc > 150 else ("0-1" if white_sc < -150 else "1/2")
            our_score = 1.0 if res_txt == ("1-0" if our_side == chess.WHITE else "0-1") else (
                0.5 if res_txt == "1/2" else 0.0)
            results.append({"game": gi + 1, "our_side": "white" if our_side else "black",
                            "result": res_txt, "plies": plies, "our_score": our_score})
            log(f"  game {gi + 1}/{n_games}: {res_txt} ({plies} plies), our score {our_score}")
    finally:
        sf_opp.quit()
        sf_ref.quit()
    n = len(results)
    return {
        "opponent": f"Stockfish UCI_Elo {elo}, depth {depth}, movetime {movetime_ms} ms",
        "games": n,
        "score": round(sum(r["our_score"] for r in results) / max(1, n), 3),
        "wins": sum(1 for r in results if r["our_score"] == 1.0),
        "draws": sum(1 for r in results if r["our_score"] == 0.5),
        "losses": sum(1 for r in results if r["our_score"] == 0.0),
        "avg_plies": round(sum(r["plies"] for r in results) / max(1, n), 1),
        "mean_cp_loss": round(float(np.mean(cp_losses)) if cp_losses else 0.0, 1),
        "games_detail": results,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", default="data/human/games_2300.jsonl")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--engine", default=None)
    ap.add_argument("--sample", type=int, default=200)
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--match", type=int, default=0, help="number of match games vs limited Stockfish (0 = skip)")
    ap.add_argument("--match-elo", type=int, default=1800)
    ap.add_argument("--match-depth", type=int, default=8)
    ap.add_argument("--match-movetime", type=int, default=80)
    ap.add_argument("--max-plies", type=int, default=140)
    ap.add_argument("--out", default="data/human/eval_report.json")
    a = ap.parse_args()
    sf_path = cli.find_engine(a.engine)
    if not sf_path:
        print("Stockfish not found", file=sys.stderr)
        return 2
    eng = HE.HumanPolicy(a.weights)
    meta = eng.meta
    n_games = int(meta.get("n_games") or 0)
    val_games = int(meta.get("val_games") or 0)
    val_g0 = n_games - val_games
    print(f"[eval] model: {meta}")
    print(f"[eval] held-out games: ids {val_g0}..{n_games - 1} of {a.games}")
    t0 = time.time()
    positions = collect_positions(a.games, val_g0, a.sample)
    print(f"[eval] {len(positions)} held-out positions collected")
    sf = Stockfish(sf_path, threads=2, hash_mb=64)
    try:
        report = evaluate_positions(eng, sf, positions, a.depth)
    finally:
        sf.quit()
    report["model"] = {k: meta.get(k) for k in ("version", "arch", "n_games", "n_positions",
                                                 "val_top1", "val_top2", "val_value_acc")}
    report["elapsed_s"] = round(time.time() - t0, 1)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    if a.match > 0:
        report["match"] = play_match(eng, sf_path, a.match, a.match_elo, a.match_depth,
                                     a.match_movetime, a.max_plies)
        print(json.dumps(report["match"], ensure_ascii=False, indent=1))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(report, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("saved", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
