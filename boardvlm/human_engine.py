#!/usr/bin/env python3
"""Human-like chess engine (v3.4) -- behaviour cloning on ordinary 2300+ chess.com players.

The idea
    A small neural network (numpy only: no torch in the bundle) learns to predict the move a
    2300+ human player makes in a given position.  It is trained on real chess.com games of
    untitled / FM players (no GM / IM / WGM / WIM -- they are too strong), so its move choice
    is "human": good, but not perfect.  At inference it returns the top-2 candidate moves for
    the player to choose from (plus a win-probability estimate for the eval bar).

Board encoding (18 x 64 = 1152 features, 0/1):
    0..5   white pieces  P N B R Q K
    6..11  black pieces  P N B R Q K
    12     side to move is white (all ones)
    13..16 castling rights: white O-O, white O-O-O, black O-O, black O-O-O
    17     en-passant square (1 on that square)

Move encoding: from_square * 64 + to_square  (0..4095); promotion = the from-to index
(queen is assumed -- underpromotions are <0.1% of human moves).

Model: 1152 -> 256 (ReLU) -> 256 (ReLU) -> 4096 logits (policy)
                               \\-> 1 value (tanh; +1 = side to move wins)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import chess
import numpy as np

N_PLANES = 18
INPUT_DIM = N_PLANES * 64
HIDDEN = 256
OUTPUT_DIM = 4096
WEIGHTS_NAME = "human_policy.npz"

_PIECE_OFFSET = {
    chess.PAWN: 0, chess.KNIGHT: 1, chess.BISHOP: 2,
    chess.ROOK: 3, chess.QUEEN: 4, chess.KING: 5,
}


def encode_board(board: chess.Board) -> np.ndarray:
    """float32 vector (INPUT_DIM,) for one position."""
    x = np.zeros((N_PLANES, 64), dtype=np.float32)
    for sq, piece in board.piece_map().items():
        base = 0 if piece.color == chess.WHITE else 6
        x[base + _PIECE_OFFSET[piece.piece_type], sq] = 1.0
    if board.turn == chess.WHITE:
        x[12, :] = 1.0
    cr = board.castling_rights
    if cr & chess.BB_H1:
        x[13, :] = 1.0
    if cr & chess.BB_A1:
        x[14, :] = 1.0
    if cr & chess.BB_H8:
        x[15, :] = 1.0
    if cr & chess.BB_A8:
        x[16, :] = 1.0
    if board.ep_square is not None:
        x[17, board.ep_square] = 1.0
    return x.reshape(-1)


def encode_fen(fen: str) -> np.ndarray:
    return encode_board(chess.Board(fen))


def move_index(move: chess.Move) -> int:
    return move.from_square * 64 + move.to_square


def index_move(idx: int) -> tuple[int, int]:
    return idx // 64, idx % 64


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    e = np.exp(x)
    return e / e.sum()


class HumanPolicy:
    """Loads the trained weights and answers: top-k human-like moves + win probability."""

    def __init__(self, path: str | None = None):
        self.path = path or self.default_path()
        if not os.path.isfile(self.path):
            raise FileNotFoundError(
                f"human policy weights not found: {self.path}\n"
                "Train them:  python tools/train_human.py --games data/human/games_2300.jsonl")
        d = np.load(self.path, allow_pickle=False)
        self.W1 = d["W1"].astype(np.float32)
        self.b1 = d["b1"].astype(np.float32)
        self.W2 = d["W2"].astype(np.float32)
        self.b2 = d["b2"].astype(np.float32)
        self.W3 = d["W3"].astype(np.float32)
        self.b3 = d["b3"].astype(np.float32)
        self.Wv = d["Wv"].astype(np.float32)
        self.bv = d["bv"].astype(np.float32)
        self.meta = {}
        for k in d.files:
            if k.startswith("meta_"):
                try:
                    self.meta[k[5:]] = json.loads(str(d[k]))
                except Exception:  # noqa: BLE001
                    self.meta[k[5:]] = str(d[k])
        self.input_dim = int(self.W1.shape[0])
        if self.input_dim != INPUT_DIM:
            raise ValueError(f"weights expect {self.input_dim} features, code has {INPUT_DIM}")

    @staticmethod
    def default_path() -> str:
        here = os.path.dirname(os.path.abspath(__file__))
        for cand in (os.path.join(here, "data", WEIGHTS_NAME),
                     os.path.join(here, "..", "data", "human", WEIGHTS_NAME),
                     os.path.join(here, "..", "models", WEIGHTS_NAME)):
            if os.path.isfile(cand):
                return cand
        return os.path.join(here, "data", WEIGHTS_NAME)

    # ------------------------------------------------------------------ forward
    def forward(self, x: np.ndarray) -> tuple[np.ndarray, float]:
        """x: (N, INPUT_DIM) float32 -> (policy logits (N, 4096), value (N,) in [-1, 1])."""
        h1 = np.maximum(x @ self.W1 + self.b1, 0.0)
        h2 = np.maximum(h1 @ self.W2 + self.b2, 0.0)
        logits = h2 @ self.W3 + self.b3
        value = np.tanh(h2 @ self.Wv + self.bv).reshape(-1)
        return logits, value

    # ------------------------------------------------------------------ inference
    def analyse(self, board: chess.Board, k: int = 2, temperature: float = 1.0) -> dict:
        """Top-k legal moves by human policy + win probability for the side to move.

        Returns {"win": 0..1, "candidates": [{"uci", "san", "prob", "rank"}], "legal_count": n}
        where `prob` is the renormalised probability among legal moves (temperature applied).
        """
        legal = list(board.legal_moves)
        if not legal:
            return {"win": 0.5, "candidates": [], "legal_count": 0}
        x = encode_board(board)[None, :]
        logits, value = self.forward(x)
        logits = logits[0] / max(1e-3, float(temperature))
        # map legal moves -> index (queen promotion shares the from-to index)
        idxs: list[int] = []
        moves: list[chess.Move] = []
        seen: set[int] = set()
        for mv in legal:
            idx = move_index(mv)
            if idx in seen:
                continue                    # another promotion to the same square: keep the first
            seen.add(idx)
            idxs.append(idx)
            moves.append(mv)
        z = logits[idxs]
        probs = _softmax(z)
        order = np.argsort(-probs)
        out = []
        for rank, j in enumerate(order[:max(1, k)]):
            mv = moves[int(j)]
            out.append({
                "uci": mv.uci(),
                "san": board.san(mv),
                "prob": float(probs[int(j)]),
                "rank": rank + 1,
            })
        return {
            "win": float((value[0] + 1.0) / 2.0),
            "value": float(value[0]),
            "candidates": out,
            "legal_count": len(moves),
        }

    def candidates(self, board: chess.Board, k: int = 2) -> list[dict]:
        return self.analyse(board, k=k)["candidates"]

    def best_move(self, board: chess.Board, temperature: float = 1.0) -> chess.Move | None:
        c = self.candidates(board, k=1)
        if not c:
            return None
        return chess.Move.from_uci(c[0]["uci"])


def _line_cp(line: dict) -> float | None:
    """Score of a Stockfish info line in centipawns from the side-to-move perspective."""
    if not line:
        return None
    v = line.get("score")
    if v is None:
        return None
    if line.get("score_kind") == "mate":
        n = abs(int(v))
        return float(10000 - min(100, n) * 10) * (1 if int(v) > 0 else -1)
    return float(v)


def guard_candidates(sf, board: chess.Board, cands: list[dict], depth: int = 10,
                     cp_limit: int = 80, cp_side: int | None = None) -> tuple[list[dict], int | None]:
    """Sanity-check the policy's candidates with a shallow Stockfish (v3.4).

    The human policy alone blunders in ~24% of its top-1 moves: it has no search. Here each
    candidate is played on the board and the resulting position is evaluated by Stockfish at
    `depth`; candidates that lose more than `cp_limit` centipawns compared to the best of them
    are dropped ("2 decent moves" instead of "1 move + 1 blunder"). The policy's order is kept,
    so the choice still looks human. At least two candidates are returned when possible.

    `sf` is any object with analyze(fen, depth=..., multipv=1) -> {"lines": [info, ...]}.
    Returns (kept_candidates, best_cp_from_side_to_move) -- the second value replaces the
    value-head estimate on the eval bar.
    """
    scored: list[tuple[dict, float]] = []
    for c in cands:
        try:
            mv = chess.Move.from_uci(c["uci"])
        except Exception:  # noqa: BLE001
            continue
        if mv not in board.legal_moves:
            continue
        b2 = board.copy(stack=False)
        b2.push(mv)
        try:
            r = sf.analyze(b2.fen(), depth=depth, multipv=1)
        except Exception:  # noqa: BLE001
            return cands, cp_side
        lines = (r or {}).get("lines") or []
        cp_child = _line_cp(lines[0]) if lines else None
        if cp_child is None:
            continue
        scored.append((c, -cp_child))            # the child's side to move is the opponent
    if not scored:
        return cands, cp_side
    best = max(s for _, s in scored)
    order = {c["uci"]: i for i, c in enumerate(cands)}
    keep = [(c, s) for c, s in scored if best - s <= cp_limit]
    keep.sort(key=lambda t: order.get(t[0]["uci"], 99))
    if len(keep) < 2:
        keep = sorted(scored, key=lambda t: -t[1])[:2]
        keep.sort(key=lambda t: order.get(t[0]["uci"], 99))
    total = sum(max(1e-6, float(c.get("prob") or 0.0)) for c, _ in keep)
    out = [dict(c, prob=round(max(1e-6, float(c.get("prob") or 0.0)) / total, 4)) for c, _ in keep]
    return out, int(max(-1500, min(1500, best)))


def main() -> int:
    ap = argparse.ArgumentParser(description="Human-like engine: top-2 moves for a position")
    ap.add_argument("--fen", default=None, help="position (default: the starting position)")
    ap.add_argument("--moves", default=None, help="SAN moves from the start, e.g. 'e4 e5 Nf3'")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=1.0)
    a = ap.parse_args()
    b = chess.Board(a.fen) if a.fen else chess.Board()
    if a.moves:
        for san in a.moves.split():
            b.push_san(san)
    eng = HumanPolicy()
    res = eng.analyse(b, k=a.k, temperature=a.temperature)
    print(f"position: {b.fen()}")
    print(f"win probability for {'white' if b.turn else 'black'}: {res['win']:.2f}")
    for c in res["candidates"]:
        print(f"  {c['rank']}. {c['san']:8s} {c['uci']:6s} prob={c['prob']:.3f}")
    if eng.meta:
        print("model:", json.dumps(eng.meta, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
