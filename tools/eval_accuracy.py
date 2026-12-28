#!/usr/bin/env python3
"""Measure how accurately a real Qwen-VL reads random positions.

Generates random legal positions, renders them as screenshots, runs the
recognition pipeline and compares with ground truth.

  python tools/eval_accuracy.py --backend ollama --model qwen3-vl:8b --n 20 --tiles 2
  python tools/eval_accuracy.py --backend ollama --model qwen3-vl:8b --n 20 --tiles 1
  python tools/eval_accuracy.py --backend openai --base-url http://localhost:8080/v1 \
        --model qwen3-vl-8b-instruct --n 20 --tiles 2
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys

import chess
import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from boardvlm import cv_board
from boardvlm.pipeline import recognize
from boardvlm.render import render_board
from boardvlm.vision import MockVision, OllamaVision, OpenAIVision


def random_position(rng: random.Random) -> chess.Board:
    b = chess.Board()
    n = rng.randint(8, 70)
    for _ in range(n):
        moves = list(b.legal_moves)
        if not moves or b.is_game_over():
            break
        b.push(rng.choice(moves))
    if b.is_game_over() or not b.is_valid():
        return random_position(rng)
    b.clear_stack()
    return b


def screenshot(board: chess.Board, rng: random.Random) -> np.ndarray:
    board_img = render_board(board, size=640, margin=24)
    canvas = Image.new("RGB", (900, 820), (38, 40, 44))
    d = ImageDraw.Draw(canvas)
    d.rectangle([0, 0, 900, 44], fill=(24, 26, 30))
    d.rectangle([0, 764, 900, 820], fill=(24, 26, 30))
    canvas.paste(board_img, ((900 - 640) // 2, 70))
    return cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)


def square_accuracy(pred: chess.Board, truth: chess.Board) -> float:
    same = 0
    for sq in chess.SQUARES:
        a, b = pred.piece_at(sq), truth.piece_at(sq)
        if (a is None) == (b is None) and (a is None or (a.piece_type, a.color) == (b.piece_type, b.color)):
            same += 1
    return same / 64


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["ollama", "openai", "mock"], default="ollama")
    ap.add_argument("--model", default="qwen3-vl:8b")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--tiles", type=int, default=2, choices=[1, 2, 4])
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--save-shots", default=None, help="directory to keep the generated screenshots")
    a = ap.parse_args()

    rng = random.Random(a.seed)
    if a.backend == "ollama":
        vision = OllamaVision(model=a.model, host=a.base_url)
    elif a.backend == "openai":
        vision = OpenAIVision(model=a.model, base_url=a.base_url or "http://localhost:8080/v1", api_key=a.api_key)
    else:
        vision = None

    exact = 0
    sq_acc = []
    turn_ok = 0
    rows = []
    for i in range(a.n):
        truth = random_position(rng)
        img = screenshot(truth, rng)
        if a.save_shots:
            os.makedirs(a.save_shots, exist_ok=True)
            cv_board.imwrite(os.path.join(a.save_shots, f"pos_{i:03d}.png"), img)
        v = vision if vision is not None else MockVision(truth.fen())
        try:
            rec = recognize(img, v, tiles=a.tiles, log=lambda *x: None)
        except Exception as e:  # noqa: BLE001
            rows.append({"i": i, "truth": truth.fen(), "error": str(e)})
            print(f"[{i:02d}] ERROR {e}")
            continue
        acc = square_accuracy(rec.board, truth)
        ok = rec.board.board_fen() == truth.board_fen()
        tok = rec.turn == ("w" if truth.turn else "b")
        exact += ok
        turn_ok += tok
        sq_acc.append(acc)
        rows.append({"i": i, "truth": truth.fen(), "pred": rec.fen, "exact": ok, "square_acc": acc,
                     "turn_ok": tok, "method": rec.method, "warnings": rec.warnings})
        print(f"[{i:02d}] exact={int(ok)} squares={acc * 100:5.1f}% turn={'ok' if tok else 'WRONG'} "
              f"method={rec.method:<22} {'' if ok else 'truth=' + truth.board_fen()}")

    summary = {
        "model": a.model, "backend": a.backend, "tiles": a.tiles, "n": a.n,
        "exact_match": exact / max(1, a.n),
        "mean_square_accuracy": float(np.mean(sq_acc)) if sq_acc else 0.0,
        "turn_accuracy": turn_ok / max(1, a.n),
    }
    print("\n=== summary ===")
    print(json.dumps(summary, indent=2))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "rows": rows}, f, ensure_ascii=False, indent=2)
        print("written", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
