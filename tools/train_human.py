#!/usr/bin/env python3
"""Train the human-like engine (v3.4) on real chess.com games of 2300+ players.

    python tools/train_human.py --games data/human/games_2300.jsonl --epochs 4

Pipeline
    1. PGN -> positions (dataset cache: X uint8 [N, 1152], y int16 [N], v int8 [N], game_id [N]).
    2. Split by game (last 5% of the games = validation).
    3. numpy MLP 1152 -> 256 -> 256 -> 4096 (policy) + 1 value head, Adam, cross-entropy.
    4. Save weights to boardvlm/data/human_policy.npz with honest metrics: top-1 / top-2 among
       LEGAL moves on held-out games, value accuracy, number of games/positions.

No torch: pure numpy, runs on a 2-core CPU.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time

import chess
import chess.pgn
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from boardvlm import human_engine as HE  # noqa: E402

VALID_RESULTS = ("1-0", "0-1", "1/2-1/2")


def iter_valid_games(games_path: str):
    """Yield (game_id, row, game) for every game that passes the dataset filters (in file order)."""
    gid = 0
    with open(games_path, encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            pgn = row.get("pgn") or ""
            try:
                game = chess.pgn.read_game(io.StringIO(pgn))
            except Exception:  # noqa: BLE001
                continue
            if game is None:
                continue
            res = (game.headers.get("Result") or "*").strip()
            if res not in VALID_RESULTS:
                continue
            try:
                moves = list(game.mainline_moves())
            except Exception:  # noqa: BLE001
                continue
            if len(moves) < 6:
                continue
            yield gid, row, game
            gid += 1


# --------------------------------------------------------------------------- dataset
def count_positions(games_path: str) -> int:
    """How many legal positions the valid games contain (one quick pass over the PGNs)."""
    n = 0
    for gid, row, game in iter_valid_games(games_path):
        board = game.board()
        for mv in game.mainline_moves():
            if mv not in board.legal_moves:
                break
            n += 1
            board.push(mv)
    return n


def build_dataset(games_path: str, cache_dir: str, max_positions: int = 0, log=print):
    """Encode every position of every game once; cached on disk as .npy files."""
    os.makedirs(cache_dir, exist_ok=True)
    meta_path = os.path.join(cache_dir, "dataset_meta.json")
    X_path = os.path.join(cache_dir, "X.npy")
    y_path = os.path.join(cache_dir, "y.npy")
    v_path = os.path.join(cache_dir, "v.npy")
    g_path = os.path.join(cache_dir, "game.npy")

    src_stat = os.stat(games_path)
    stamp = {"games_path": os.path.abspath(games_path), "size": src_stat.st_size,
             "mtime": int(src_stat.st_mtime), "max_positions": max_positions}
    if os.path.isfile(meta_path) and os.path.isfile(X_path):
        try:
            old = json.load(open(meta_path, encoding="utf-8"))
            if all(old.get(k) == stamp[k] for k in stamp) and old.get("n_positions"):
                log(f"[dataset] cache hit: {old['n_positions']} positions from {old['n_games']} games")
                return X_path, y_path, v_path, g_path, old
        except Exception:  # noqa: BLE001
            pass

    t0 = time.time()
    total = count_positions(games_path)
    cap = min(total, max_positions) if max_positions else total
    log(f"[dataset] {total} positions in {games_path}; encoding {cap} (exact allocation)")
    X = np.lib.format.open_memmap(X_path, mode="w+", dtype=np.uint8, shape=(cap, HE.INPUT_DIM))
    y = np.lib.format.open_memmap(y_path, mode="w+", dtype=np.int16, shape=(cap,))
    v = np.lib.format.open_memmap(v_path, mode="w+", dtype=np.int8, shape=(cap,))
    gid_arr = np.lib.format.open_memmap(g_path, mode="w+", dtype=np.int32, shape=(cap,))
    n_games = 0
    positions = 0
    for gid, row, game in iter_valid_games(games_path):
        res = (game.headers.get("Result") or "*").strip()
        winner = 1 if res == "1-0" else (-1 if res == "0-1" else 0)
        board = game.board()
        moves = list(game.mainline_moves())
        n_games += 1
        for mv in moves:
            if mv not in board.legal_moves or positions >= cap:
                break
            X[positions] = HE.encode_board(board).astype(np.uint8)
            y[positions] = HE.move_index(mv)
            if winner == 0:
                v[positions] = 0
            else:
                side_is_white = board.turn == chess.WHITE
                v[positions] = 1 if ((winner == 1) == side_is_white) else -1
            gid_arr[positions] = gid
            positions += 1
            board.push(mv)
        if n_games % 1000 == 0:
            log(f"[dataset] {n_games} games -> {positions} positions ({time.time() - t0:.0f}s)")
        if positions >= cap:
            break
    X.flush(); y.flush(); v.flush(); gid_arr.flush()
    if positions < cap:
        # rare: a corrupt PGN had fewer legal moves than counted -> keep the filled prefix only
        for path, arr in ((X_path, X), (y_path, y), (v_path, v), (g_path, gid_arr)):
            arr.flush()
            a = np.asarray(arr[:positions])
            np.save(path, a)
    del X, y, v, gid_arr
    meta = {"games_path": os.path.abspath(games_path), "size": src_stat.st_size,
            "mtime": int(src_stat.st_mtime), "max_positions": max_positions,
            "n_games": n_games, "n_positions": int(positions)}
    json.dump(meta, open(meta_path, "w", encoding="utf-8"))
    log(f"[dataset] {positions} positions from {n_games} games in {time.time() - t0:.0f}s")
    return X_path, y_path, v_path, g_path, meta


# --------------------------------------------------------------------------- evaluation
def evaluate_val(games_path: str, params, val_g0: int, n_sample: int = 3000, seed: int = 0,
                 log=print):
    """Honest metrics on held-out games: top-1/top-2 among LEGAL moves + value accuracy."""
    W1, b1, W2, b2, W3, b3, Wv, bv = params
    rng = np.random.default_rng(seed)
    top1 = top2 = n = 0
    v_ok = v_n = 0
    for gid, row, game in iter_valid_games(games_path):
        if gid < val_g0:
            continue
        res = (game.headers.get("Result") or "*").strip()
        winner = 1 if res == "1-0" else (-1 if res == "0-1" else 0)
        board = game.board()
        for mv in game.mainline_moves():
            if mv not in board.legal_moves:
                break
            if n < n_sample or rng.random() < 0.02:
                x = HE.encode_board(board)[None, :]
                h1 = np.maximum(x @ W1 + b1, 0.0)
                h2 = np.maximum(h1 @ W2 + b2, 0.0)
                logits = (h2 @ W3 + b3)[0]
                val = float(np.tanh((h2 @ Wv + bv)[0, 0]))
                idxs, seen = [], set()
                for lm in board.legal_moves:
                    i = HE.move_index(lm)
                    if i not in seen:
                        seen.add(i); idxs.append(i)
                order = np.argsort(-logits[idxs])
                best = idxs[int(order[0])]
                second = idxs[int(order[1])] if len(order) > 1 else -1
                yt = HE.move_index(mv)
                top1 += int(best == yt)
                top2 += int(best == yt or second == yt)
                n += 1
                if winner != 0:
                    side_is_white = board.turn == chess.WHITE
                    tgt = 1 if ((winner == 1) == side_is_white) else -1
                    v_ok += int((val > 0) == (tgt > 0))
                    v_n += 1
            board.push(mv)
            if n >= n_sample:
                break
        if n >= n_sample:
            break
    out = {"val_n": n, "val_top1": top1 / max(1, n), "val_top2": top2 / max(1, n),
           "val_value_acc": v_ok / max(1, v_n)}
    log(f"[val] {n} held-out positions: top-1 {out['val_top1']:.3f}, top-2 {out['val_top2']:.3f}, "
        f"value acc {out['val_value_acc']:.3f}")
    return out


# --------------------------------------------------------------------------- training
def train(X, y, v, gid, out_path, epochs=4, batch=512, lr=1e-3, val_frac=0.05, seed=42,
          hidden=HE.HIDDEN, log=print, on_epoch=None):
    rng = np.random.default_rng(seed)
    n = len(y)
    n_games = int(gid.max()) + 1
    val_games = max(1, int(round(n_games * val_frac)))
    val_g0 = n_games - val_games
    is_val = gid >= val_g0
    train_idx = np.where(~is_val)[0]
    val_idx = np.where(is_val)[0]
    log(f"[train] {n} positions, {n_games} games: train {len(train_idx)}, val {len(val_idx)} ({val_games} games)")

    W1 = rng.normal(0, np.sqrt(2.0 / HE.INPUT_DIM), (HE.INPUT_DIM, hidden)).astype(np.float32)
    b1 = np.zeros(hidden, np.float32)
    W2 = rng.normal(0, np.sqrt(2.0 / hidden), (hidden, hidden)).astype(np.float32)
    b2 = np.zeros(hidden, np.float32)
    W3 = rng.normal(0, np.sqrt(1.0 / hidden), (hidden, HE.OUTPUT_DIM)).astype(np.float32)
    b3 = np.zeros(HE.OUTPUT_DIM, np.float32)
    Wv = rng.normal(0, np.sqrt(1.0 / hidden), (hidden, 1)).astype(np.float32)
    bv = np.zeros(1, np.float32)
    params = [W1, b1, W2, b2, W3, b3, Wv, bv]
    m = [np.zeros_like(p) for p in params]
    s = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0
    t0 = time.time()

    for ep in range(1, epochs + 1):
        order = rng.permutation(train_idx)
        cur_lr = lr * (0.5 ** (ep - 1)) if ep > 1 else lr
        losses, accs = [], []
        for bi in range(0, len(order), batch):
            idx = order[bi:bi + batch]
            if len(idx) < 8:
                continue
            xb = X[idx].astype(np.float32)
            yb = y[idx].astype(np.int64)
            vb = v[idx].astype(np.float32)
            B = len(idx)
            z1 = xb @ W1 + b1
            h1 = np.maximum(z1, 0)
            z2 = h1 @ W2 + b2
            h2 = np.maximum(z2, 0)
            logits = h2 @ W3 + b3
            val = np.tanh(h2 @ Wv + bv).reshape(-1)
            mx = logits.max(axis=1, keepdims=True)
            e = np.exp(logits - mx)
            sm = e / e.sum(axis=1, keepdims=True)
            loss_p = -np.log(np.clip(sm[np.arange(B), yb], 1e-9, 1.0)).mean()
            dlogits = sm
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B
            dval = 0.25 * 2.0 * (val - vb) / B * (1.0 - val * val)
            loss_v = float((0.25 * (val - vb) ** 2).mean())
            losses.append(float(loss_p) + loss_v)
            accs.append(float((logits.argmax(axis=1) == yb).mean()))
            gW3 = h2.T @ dlogits
            gb3 = dlogits.sum(axis=0)
            gWv = h2.T @ dval.reshape(-1, 1)
            gbv = np.array([dval.sum()], np.float32)
            dh2 = dlogits @ W3.T + (dval.reshape(-1, 1) @ Wv.T)
            dz2 = dh2 * (z2 > 0)
            gW2 = h1.T @ dz2
            gb2 = dz2.sum(axis=0)
            dh1 = dz2 @ W2.T
            dz1 = dh1 * (z1 > 0)
            gW1 = xb.T @ dz1
            gb1 = dz1.sum(axis=0)
            grads = [gW1, gb1, gW2, gb2, gW3, gb3, gWv, gbv]
            step += 1
            bc1 = 1 - beta1 ** step
            bc2 = 1 - beta2 ** step
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                s[i] = beta2 * s[i] + (1 - beta2) * (g * g)
                p -= cur_lr * (m[i] / bc1) / (np.sqrt(s[i] / bc2) + eps)
        log(f"[epoch {ep}/{epochs}] loss={np.mean(losses):.3f} train_top1(all 4096)={np.mean(accs):.3f} "
            f"lr={cur_lr:.4g} ({time.time() - t0:.0f}s)")
        if on_epoch is not None:
            on_epoch(ep, params)
    return params, val_g0, n_games


def save_weights(out_path: str, params, meta: dict) -> None:
    W1, b1, W2, b2, W3, b3, Wv, bv = params
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    np.savez_compressed(out_path, W1=W1, b1=b1, W2=W2, b2=b2, W3=W3, b3=b3, Wv=Wv, bv=bv,
                        **{f"meta_{k}": json.dumps(v, ensure_ascii=False) for k, v in meta.items()})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", default="data/human/games_2300.jsonl")
    ap.add_argument("--cache", default="data/human/cache")
    ap.add_argument("--out", default=os.path.join(ROOT, "boardvlm", "data", HE.WEIGHTS_NAME))
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-positions", type=int, default=0)
    ap.add_argument("--hidden", type=int, default=HE.HIDDEN)
    ap.add_argument("--val-frac", type=float, default=0.05)
    a = ap.parse_args()
    Xp, yp, vp, gp, meta = build_dataset(a.games, a.cache, a.max_positions)
    X = np.load(Xp, mmap_mode="r")
    y = np.load(yp)
    v = np.load(vp)
    gid = np.load(gp)

    state = {}

    def on_epoch(ep, params):
        state["params"] = [p.copy() for p in params]

    params, val_g0, n_games = train(X, y, v, gid, a.out, epochs=a.epochs, batch=a.batch, lr=a.lr,
                                    hidden=a.hidden, val_frac=a.val_frac, on_epoch=on_epoch)
    metrics = evaluate_val(a.games, params, val_g0, n_sample=3000)
    full_meta = {
        "version": "human-policy-1",
        "arch": f"{HE.INPUT_DIM}-{a.hidden}-{a.hidden}-{HE.OUTPUT_DIM}",
        "n_games": int(n_games), "n_positions": int(len(y)),
        "val_games": int(n_games - val_g0),
        "epochs": int(a.epochs), "batch": int(a.batch), "lr": float(a.lr),
        "val_top1": round(metrics["val_top1"], 4), "val_top2": round(metrics["val_top2"], 4),
        "val_value_acc": round(metrics["val_value_acc"], 4),
        "data": os.path.basename(a.games), "min_elo": 2300,
        "source": "chess.com public API (rated standard chess, both players >= 2300, no GM/IM/WGM/WIM)",
    }
    save_weights(a.out, params, full_meta)
    print("saved", a.out)
    print(json.dumps(full_meta, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
