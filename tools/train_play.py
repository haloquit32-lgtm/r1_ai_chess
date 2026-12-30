#!/usr/bin/env python3
"""Train the play network (v3.21): human moves, Stockfish-teacher evaluation, human clocks.

    # full run on the collected 1800-Elo games (a few minutes on a 2-core CPU)
    python tools/train_play.py --games data/human/games_1800.jsonl --epochs 4

    # quick smoke run
    python tools/train_play.py --games data/human/games_1800.jsonl --max-positions 4000 --epochs 1

What is trained from what
    policy (4096 = from*64+to)  <- the move a real ~1800 human played (cross-entropy).
                                   NO Stockfish moves anywhere: the net must play like a person.
    value  (tanh, white win p)  <- Stockfish's score of the position (cp -> win probability),
                                   i.e. Stockfish is the TEACHER of the evaluation only.
    time   (4096, log1p sec)    <- the clock of those games ({%clk}): how long the player
                                   thought before the move he played.

Output: boardvlm/data/play_net.npz (float16 weights + honest metrics in meta_*).
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import re
import sys
import time

import chess
import chess.pgn
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from boardvlm import play_net as PN  # noqa: E402

VALID_RESULTS = ("1-0", "0-1", "1/2-1/2")
# how much a position of a game counts while sampling (v3.21: the openings asked for)
OPENING_WEIGHT = {"goring": 5.0, "caro": 2.0, "french": 2.0, "modern": 2.0}
_CLK = re.compile(r"\[%clk\s+(\d+):(\d+):(\d+(?:\.\d+)?)\]")
_CLK2 = re.compile(r"\[%clk\s+(\d+):(\d+(?:\.\d+)?)\]")


# --------------------------------------------------------------------------- time from the PGN
def parse_clock(comment: str | None) -> float | None:
    """Seconds left on the clock in a chess.com `{[%clk h:mm:ss.s]}` comment."""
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
    """(base seconds, increment seconds) from the `[TimeControl "120+1"]` header."""
    tc = str(headers.get("TimeControl") or "")
    m = re.match(r"^(\d+)(?:\+(\d+))?$", tc.strip())
    if not m:
        return 0.0, 0.0
    return float(m.group(1)), float(m.group(2) or 0)


def game_clock_times(game: chess.pgn.Game) -> list[float | None]:
    """Thinking time (s) of every ply of the game, from the clocks; None where unknown."""
    base, inc = time_control(game.headers)
    prev = [base, base]
    out: list[float | None] = []
    board = game.board()
    for node in game.mainline():
        mv = node.move
        if mv is None:
            break
        color = 0 if board.turn == chess.WHITE else 1
        clk = parse_clock(" ".join(node.comments or []))
        if clk is None or prev[color] is None:
            out.append(None)
        else:
            spent = prev[color] + inc - clk
            prev[color] = clk
            if spent < 0:
                spent = 0.0
            out.append(min(120.0, spent))
        board.push(mv)
    return out


# --------------------------------------------------------------------------- dataset
def iter_games(path: str):
    with open(path, encoding="utf-8") as f:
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
                n = len(list(game.mainline_moves()))
            except Exception:  # noqa: BLE001
                continue
            if n < 6:
                continue
            yield row, game


def build_dataset(path: str, max_positions: int = 0, log=print):
    """Parse the games into compact arrays: pieces, flags, y (move), t (log1p seconds), gid,
    result value (from the game).  Nothing is encoded to planes yet (done on the fly)."""
    pieces_l: list[np.ndarray] = []
    flags_l: list[np.ndarray] = []
    y_l: list[int] = []
    t_l: list[float] = []
    gid_l: list[int] = []
    res_l: list[float] = []           # +1 side-to-move won, -1 lost, 0 draw (per position)
    w_l: list[float] = []             # sampling weight (the wanted openings count more)
    gid = 0
    t0 = time.time()
    for row, game in iter_games(path):
        res = (game.headers.get("Result") or "*").strip()
        winner = 1 if res == "1-0" else (-1 if res == "0-1" else 0)
        board = game.board()
        times = game_clock_times(game)
        ok = True
        for i, mv in enumerate(game.mainline_moves()):
            if mv not in board.legal_moves:
                ok = False
                break
            pc, fl = PN.pack_board(board)
            pieces_l.append(pc)
            flags_l.append(fl)
            y_l.append(PN.move_index(mv))
            spent = times[i] if i < len(times) else None
            t_l.append(math.log1p(spent) if spent is not None else -1.0)
            gid_l.append(gid)
            w_l.append(OPENING_WEIGHT.get(str(row.get("opening") or ""), 1.0))
            if winner == 0:
                res_l.append(0.0)
            else:
                side_white = board.turn == chess.WHITE
                res_l.append(1.0 if ((winner == 1) == side_white) else -1.0)
            board.push(mv)
            if max_positions and len(y_l) >= max_positions:
                break
        if ok:
            gid += 1
        else:
            # a corrupt PGN: drop the positions of the broken game
            keep = sum(1 for g in gid_l if g != gid)
            del pieces_l[keep:], flags_l[keep:], y_l[keep:], t_l[keep:], gid_l[keep:]
            del res_l[keep:], w_l[keep:]
        if max_positions and len(y_l) >= max_positions:
            break
    ds = {
        "pieces": np.stack(pieces_l).astype(np.int8),
        "flags": np.stack(flags_l).astype(np.uint8),
        "y": np.asarray(y_l, np.int16),
        "t": np.asarray(t_l, np.float32),
        "gid": np.asarray(gid_l, np.int32),
        "res": np.asarray(res_l, np.float16),
        "w": np.asarray(w_l, np.float32),
        "n_games": gid,
    }
    log(f"[dataset] {ds['pieces'].shape[0]} positions from {gid} games "
        f"({time.time() - t0:.0f}s); with clocks: {int((ds['t'] >= 0).sum())}")
    return ds


# --------------------------------------------------------------------------- Stockfish teacher
def stockfish_value(sf_path: str, fens: list[str], depth: int = 8, threads: int = 1,
                    log=print) -> np.ndarray:
    """White win-probability target in [-1, 1] for every FEN (Stockfish = evaluation teacher).

    Stockfish's score is converted with the eval-bar curve: cp -> share of white (0..1) -> 2s-1.
    Only the EVALUATION comes from Stockfish - the moves come from the human games.
    """
    import subprocess
    out = np.zeros(len(fens), np.float16)
    if not fens:
        return out
    p = subprocess.Popen([sf_path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         text=True, bufsize=1)
    try:
        def send(c):
            p.stdin.write(c + "\n")
            p.stdin.flush()
        send("uci")
        while True:
            line = p.stdout.readline().strip()
            if line == "uciok":
                break
        send(f"setoption name Threads value {int(threads)}")
        send("setoption name Hash value 64")
        send("isready")
        while True:
            if p.stdout.readline().strip() == "readyok":
                break
        send("ucinewgame")
        t0 = time.time()
        for i, fen in enumerate(fens):
            send(f"position fen {fen}")
            send(f"go depth {int(depth)}")
            kind, val = "cp", 0
            while True:
                line = p.stdout.readline()
                if not line:
                    break
                if line.startswith("info") and " score " in line:
                    m = re.search(r"score (cp|mate) (-?\d+)", line)
                    if m and " upperbound" not in line and " lowerbound" not in line:
                        kind, val = m.group(1), int(m.group(2))
                elif line.startswith("bestmove"):
                    break
            a = 0.0
            if kind == "mate":
                a = 8000.0 if val > 0 else -8000.0
            else:
                a = float(val)
            share = 1.0 / (1.0 + math.exp(-PN.WIN_K * max(-8000.0, min(8000.0, a))))
            out[i] = 2.0 * share - 1.0
            if (i + 1) % 2000 == 0:
                log(f"[sf] {i + 1}/{len(fens)} labelled ({time.time() - t0:.0f}s)")
        send("quit")
    finally:
        try:
            p.wait(timeout=5)
        except Exception:  # noqa: BLE001
            p.kill()
    log(f"[sf] {len(fens)} positions labelled at depth {depth}")
    return out


# --------------------------------------------------------------------------- training
def _adam_step(params, grads, state, lr, b1=0.9, b2=0.999, eps=1e-8, step=1):
    for name, p in params.items():
        g = grads[name]
        m, v = state[name]
        m *= b1
        m += (1 - b1) * g
        v *= b2
        v += (1 - b2) * (g * g)
        mh = m / (1 - b1 ** step)
        vh = v / (1 - b2 ** step)
        p -= lr * mh / (np.sqrt(vh) + eps)


def init_params(rng, hidden: int = PN.HIDDEN, bottleneck: int = PN.TIME_BOTTLENECK):
    return {
        "W1": rng.normal(0, math.sqrt(2 / PN.INPUT_DIM), (PN.INPUT_DIM, hidden)).astype(np.float32),
        "b1": np.zeros(hidden, np.float32),
        "W2": rng.normal(0, math.sqrt(2 / hidden), (hidden, hidden)).astype(np.float32),
        "b2": np.zeros(hidden, np.float32),
        "W3": rng.normal(0, math.sqrt(1 / hidden), (hidden, PN.OUTPUT_DIM)).astype(np.float32),
        "b3": np.zeros(PN.OUTPUT_DIM, np.float32),
        "Wv": rng.normal(0, math.sqrt(1 / hidden), (hidden, 1)).astype(np.float32),
        "bv": np.zeros(1, np.float32),
        "Wt0": rng.normal(0, math.sqrt(2 / hidden), (hidden, bottleneck)).astype(np.float32),
        "bt0": np.zeros(bottleneck, np.float32),
        "Wt1": rng.normal(0, math.sqrt(1 / bottleneck), (bottleneck, PN.OUTPUT_DIM)).astype(np.float32),
        "bt1": np.zeros(PN.OUTPUT_DIM, np.float32),
    }


def loss_and_grads(params, x, y, v_tgt, t_tgt, lam_v=0.5, lam_t=0.25):
    """One batch: cross-entropy (policy) + MSE (value, where labelled) + MSE (time, played move)."""
    B = x.shape[0]
    p = params
    h1 = np.maximum(x @ p["W1"] + p["b1"], 0.0)
    h2 = np.maximum(h1 @ p["W2"] + p["b2"], 0.0)
    logits = h2 @ p["W3"] + p["b3"]
    vpre = (h2 @ p["Wv"] + p["bv"]).reshape(-1)
    value = np.tanh(vpre)
    tpre = h2 @ p["Wt0"] + p["bt0"]
    th = np.maximum(tpre, 0.0)
    tlog = th @ p["Wt1"] + p["bt1"]

    # ---- policy
    mx = logits.max(axis=1, keepdims=True)
    e = np.exp(logits - mx)
    sm = e / e.sum(axis=1, keepdims=True)
    rows = np.arange(B)
    ce = float(-np.mean(np.log(np.maximum(sm[rows, y], 1e-9))))
    dlogits = sm.copy()
    dlogits[rows, y] -= 1.0
    dlogits /= B

    # ---- value (masked: only positions with a Stockfish label)
    vm = ~np.isnan(v_tgt)
    nv = max(1, int(vm.sum()))
    dv_err = np.where(vm, value - np.nan_to_num(v_tgt), 0.0)
    vloss = float(np.sum(dv_err ** 2) / nv)
    dvpre = (2.0 * dv_err * (1.0 - value ** 2) / nv) * lam_v

    # ---- time (only the move that was played, where a clock exists)
    tm = (t_tgt >= 0)
    nt = max(1, int(tm.sum()))
    tpred = tlog[rows, y]
    dt_err = np.where(tm, tpred - np.where(tm, t_tgt, 0.0), 0.0)
    tloss = float(np.sum(dt_err ** 2) / nt)
    dtlog = np.zeros_like(tlog)
    dtlog[rows, y] = (2.0 * dt_err / nt) * lam_t

    # ---- backprop
    g = {}
    g["W3"] = h2.T @ dlogits
    g["b3"] = dlogits.sum(0)
    dh2 = dlogits @ p["W3"].T

    g["Wt1"] = th.T @ dtlog
    g["bt1"] = dtlog.sum(0)
    dth = dtlog @ p["Wt1"].T
    dpre = dth * (tpre > 0)
    g["Wt0"] = h2.T @ dpre
    g["bt0"] = dpre.sum(0)
    dh2 = dh2 + dpre @ p["Wt0"].T

    g["Wv"] = h2.T @ dvpre[:, None]
    g["bv"] = np.array([dvpre.sum()], np.float32)
    dh2 = dh2 + dvpre[:, None] @ p["Wv"].T

    dh2 = dh2 * (h2 > 0)
    g["W2"] = h1.T @ dh2
    g["b2"] = dh2.sum(0)
    dh1 = dh2 @ p["W2"].T
    dh1 = dh1 * (h1 > 0)
    g["W1"] = x.T @ dh1
    g["b1"] = dh1.sum(0)
    return (ce + lam_v * vloss + lam_t * tloss), ce, vloss, tloss, g


def eval_split(params, ds, idx, sample: int = 3000, seed: int = 0, log=print) -> dict:
    """Honest metrics on held-out games: top-1/top-3 among LEGAL moves, value sign, time MAE."""
    rng = np.random.default_rng(seed)
    idx = np.asarray(idx)
    if len(idx) > sample:
        idx = rng.choice(idx, size=sample, replace=False)
    x = PN.encode_packed(ds["pieces"][idx], ds["flags"][idx])
    p = params
    h1 = np.maximum(x @ p["W1"] + p["b1"], 0.0)
    h2 = np.maximum(h1 @ p["W2"] + p["b2"], 0.0)
    logits = h2 @ p["W3"] + p["b3"]
    value = np.tanh((h2 @ p["Wv"] + p["bv"]).reshape(-1))
    th = np.maximum(h2 @ p["Wt0"] + p["bt0"], 0.0)
    tlog = th @ p["Wt1"] + p["bt1"]

    top1 = top3 = n = 0
    v_ok = v_n = 0
    t_err: list[float] = []
    for j, i in enumerate(idx):
        board = unpack_board(ds["pieces"][i], ds["flags"][i])
        legal = [PN.move_index(m) for m in board.legal_moves]
        if not legal:
            continue
        lg = logits[j][legal]
        order = np.argsort(-lg)
        yt = int(ds["y"][i])
        top1 += int(legal[int(order[0])] == yt)
        top3 += int(yt in [legal[int(k)] for k in order[:3]])
        n += 1
        vt = ds["v"][i] if "v" in ds else np.float16(np.nan)
        if not np.isnan(vt):
            v_ok += int((value[j] > 0) == (vt > 0))
            v_n += 1
        tt = float(ds["t"][i])
        if tt >= 0:
            pred = float(tlog[j][yt])
            t_err.append(abs(math.expm1(max(0.0, pred)) - math.expm1(tt)))
    out = {"n": n, "top1": top1 / max(1, n), "top3": top3 / max(1, n),
           "value_acc": v_ok / max(1, v_n) if v_n else None,
           "time_mae_s": float(np.median(t_err)) if t_err else None}
    log(f"[val] {n} positions: top-1 {out['top1']:.3f}  top-3 {out['top3']:.3f}  "
        f"value sign {out['value_acc']}  time median |err| {out['time_mae_s']}")
    return out


def unpack_board(pieces: np.ndarray, flags: np.ndarray) -> chess.Board:
    """The board of a packed position (used by the validation: the legal move list)."""
    board = chess.Board(None)
    for sq in range(64):
        code = int(pieces[sq])
        if code == 0:
            continue
        # code 1..6 = white P N B R Q K; 7..12 = black P N B R Q K
        color = chess.WHITE if code <= 6 else chess.BLACK
        piece_type = code if code <= 6 else code - 6
        board.set_piece_at(sq, chess.Piece(piece_type, color))
    board.turn = chess.WHITE if int(flags[0]) else chess.BLACK
    bits = int(flags[1])
    rights = 0
    if bits & 1:
        rights |= chess.BB_H1
    if bits & 2:
        rights |= chess.BB_A1
    if bits & 4:
        rights |= chess.BB_H8
    if bits & 8:
        rights |= chess.BB_A8
    board.castling_rights = rights
    ep = int(flags[2]) - 1
    board.ep_square = ep if ep >= 0 else None
    return board


def train(ds, out_path: str, epochs: int = 4, batch: int = 256, lr: float = 1.5e-3,
          val_frac: float = 0.05, seed: int = 42, hidden: int = PN.HIDDEN,
          log=print) -> dict:
    rng = np.random.default_rng(seed)
    n = len(ds["y"])
    n_games = int(ds["gid"].max()) + 1 if n else 0
    val_games = max(1, int(round(n_games * val_frac)))
    val_g0 = n_games - val_games
    is_val = ds["gid"] >= val_g0
    train_idx = np.where(~is_val)[0]
    val_idx = np.where(is_val)[0]
    log(f"[train] {n} positions / {n_games} games: train {len(train_idx)}, val {len(val_idx)}")
    params = init_params(rng, hidden=hidden)
    state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in params.items()}
    step = 0
    v_tgt_all = ds.get("v", np.full(n, np.nan, np.float16))
    w_all = ds.get("w")
    p_sample = None
    if w_all is not None and len(w_all) == n:
        p_sample = w_all[train_idx].astype(np.float64)
        p_sample /= p_sample.sum()
    for ep in range(epochs):
        order = rng.permutation(train_idx)
        t0 = time.time()
        tot = ce_s = v_s = t_s = 0.0
        nb = 0
        # v3.21.1: the learning rate eases down over the epochs (1.0 -> 0.3 of --lr)
        cur_lr = lr * (1.0 - 0.7 * (ep / max(1, epochs - 1)))
        for s in range(0, len(order) - batch + 1, batch):
            if p_sample is not None:
                # weighted draw with replacement: a Goering/Caro-Kann position is seen more often
                bi = rng.choice(train_idx, size=batch, replace=True, p=p_sample)
            else:
                bi = order[s:s + batch]
            x = PN.encode_packed(ds["pieces"][bi], ds["flags"][bi])
            y = ds["y"][bi].astype(np.int64)
            v_tgt = v_tgt_all[bi].astype(np.float32)
            t_tgt = ds["t"][bi].astype(np.float32)
            loss, ce, vloss, tloss, grads = loss_and_grads(params, x, y, v_tgt, t_tgt)
            step += 1
            _adam_step(params, grads, state, cur_lr, step=step)
            tot += loss; ce_s += ce; v_s += vloss; t_s += tloss; nb += 1
            if nb % 100 == 0:
                log(f"[train] epoch {ep + 1}/{epochs} batch {nb}: loss {tot / nb:.3f} "
                    f"(ce {ce_s / nb:.3f} value {v_s / nb:.3f} time {t_s / nb:.3f}) "
                    f"{time.time() - t0:.0f}s")
        log(f"[train] epoch {ep + 1} done in {time.time() - t0:.0f}s: loss {tot / max(1, nb):.3f}")
        eval_split(params, ds, val_idx, log=log)
    metrics = eval_split(params, ds, val_idx, log=log)
    save_weights(params, out_path, metrics, n_games=n_games, n_positions=n)
    return metrics


def save_weights(params, out_path: str, metrics: dict, n_games: int, n_positions: int) -> None:
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    npz = {k: v.astype(np.float16) for k, v in params.items()}
    npz["meta_version"] = np.array(json.dumps("play-net-1"))
    npz["meta_arch"] = np.array(json.dumps(f"{PN.INPUT_DIM}-{params['W1'].shape[1]}-"
                                           f"{params['W2'].shape[1]}-{PN.OUTPUT_DIM}"))
    npz["meta_n_games"] = np.array(json.dumps(n_games))
    npz["meta_n_positions"] = np.array(json.dumps(n_positions))
    npz["meta_val_top1"] = np.array(json.dumps(round(metrics.get("top1", 0.0), 4)))
    npz["meta_val_top3"] = np.array(json.dumps(round(metrics.get("top3", 0.0), 4)))
    npz["meta_val_value_acc"] = np.array(json.dumps(metrics.get("value_acc")))
    npz["meta_val_time_mae_s"] = np.array(json.dumps(metrics.get("time_mae_s")))
    np.savez_compressed(out_path, **npz)
    print(f"[save] {out_path} ({os.path.getsize(out_path) / 1e6:.1f} MB)")
    print(json.dumps({"top1": metrics.get("top1"), "top3": metrics.get("top3"),
                      "value_acc": metrics.get("value_acc"),
                      "time_mae_s": metrics.get("time_mae_s")}, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser(description="Train the play network (human moves + eval + time)")
    ap.add_argument("--games", default="data/human/games_1800.jsonl")
    ap.add_argument("--out", default=os.path.join(ROOT, "boardvlm", "data", PN.WEIGHTS_NAME))
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--hidden", type=int, default=PN.HIDDEN)
    ap.add_argument("--max-positions", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--sf", default=os.path.join(ROOT, "bin", "stockfish",
                                                 "stockfish-ubuntu-x86-64-avx2"))
    ap.add_argument("--sf-depth", type=int, default=8)
    ap.add_argument("--sf-every", type=int, default=3,
                    help="Stockfish labels every N-th position (the eval teacher)")
    ap.add_argument("--no-sf", action="store_true", help="value from the game result only")
    a = ap.parse_args()

    ds = build_dataset(a.games, max_positions=a.max_positions)
    n = len(ds["y"])
    ds["v"] = np.full(n, np.nan, np.float16)
    if not a.no_sf and os.path.isfile(a.sf):
        # label the EVALUATION of every N-th position with Stockfish (the teacher for the bar)
        pick = np.arange(0, n, max(1, a.sf_every))
        fens: list[str] = []
        keep: list[int] = []
        for i in pick:
            board = unpack_board(ds["pieces"][i], ds["flags"][i])
            try:
                fens.append(board.fen())
                keep.append(int(i))
            except Exception:  # noqa: BLE001
                pass
        vals = stockfish_value(a.sf, fens, depth=a.sf_depth)
        ds["v"][np.asarray(keep, np.int64)] = vals
    else:
        # no Stockfish: the game result is a coarse value teacher
        ds["v"] = ds["res"].astype(np.float16)
        print("[sf] skipped: value targets from the game result")

    train(ds, a.out, epochs=a.epochs, batch=a.batch, lr=a.lr, val_frac=a.val_frac,
          hidden=a.hidden)
    return 0


if __name__ == "__main__":
    sys.exit(main())
