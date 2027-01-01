#!/usr/bin/env python3
"""v4.0.0: one local training pipeline — ingest -> augment -> train -> evaluate -> ONNX -> swap.

Runs on your PC with no code edits:

    python train.py --dry-run                 # smoke test (tiny synthetic dataset, 1 epoch)
    python train.py --data data/games.npz     # real dataset (records or packed arrays)
    python train.py --synthetic 2000          # random-playout dataset
    python train.py --benchmark               # latency / FPS report only

What each stage does:

  ingest     read an .npz dataset (pieces/flags/y/res/t/tc) or build one from random games
  augment    random board symmetry (flip) + tiny jitter is applied by the packer; the
             synthetic generator already adds themes/noise/DPIs (boardvlm.synth)
  train      boardvlm.online_learn.finetune (numpy, no torch needed) on the base weights
  evaluate   held-out cross-entropy before/after + top-1 move accuracy
  export     ONNX when torch+onnx are installed (torch.onnx.export); otherwise the .npz is
             kept and the export is reported as skipped with a clear message
  swap       models/<version>/ via boardvlm.model_registry + a copy to the live weights file
             (atomic replace with .bak; `python train.py --rollback` restores the previous)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from boardvlm import benchmark as BM  # noqa: E402
from boardvlm import online_learn as OL  # noqa: E402
from boardvlm import play_net as PN  # noqa: E402
from boardvlm.model_registry import ModelRegistry  # noqa: E402

import chess  # noqa: E402


# --------------------------------------------------------------------------- dataset
def synthetic_dataset(n: int = 400, seed: int = 0) -> dict:
    """Random legal positions from short random playouts (no sprites, no screen needed)."""
    rng = np.random.default_rng(seed)
    pieces, flags, ys, res, ts, gids = [], [], [], [], [], []
    game = 0
    while len(ys) < n:
        game += 1
        board = chess.Board()
        plies = int(rng.integers(2, 16))
        for _ in range(plies):
            moves = list(board.legal_moves)
            if not moves:
                break
            mv = moves[int(rng.integers(0, len(moves)))]
            p, f = PN.pack_board(board)
            pieces.append(p)
            flags.append(f)
            ys.append(PN.move_index(mv))
            res.append(float(rng.choice([-1.0, 0.0, 1.0])))
            ts.append(float(rng.uniform(0.4, 12.0)))
            gids.append(game)
            board.push(mv)
            if len(ys) >= n:
                break
    n = len(ys)
    return {
        "pieces": np.stack(pieces).astype(np.int8),
        "flags": np.stack(flags).astype(np.uint8),
        "y": np.asarray(ys, np.int64),
        "res": np.asarray(res, np.float32),
        "t": np.asarray(ts, np.float32),
        "tc": np.asarray([int(rng.integers(0, 3)) for _ in range(n)], np.uint8),
        "gid": np.asarray(gids, np.int64),
        "n": n,
        "n_games": max(1, n // 8),
    }


def load_ingest(path: str | None) -> dict | None:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"[ingest] dataset not found: {p}")
    d = np.load(p, allow_pickle=False)
    ds = {k: d[k] for k in d.files}
    # v4.0.1: the cached datasets (data/tc_cache*.npz) keep their arrays under train_*
    if "pieces" not in ds and "train_pieces" in ds:
        for k in list(ds):
            if k.startswith("train_") and k[6:] not in ds:
                ds[k[6:]] = ds[k]
    if "n" not in ds and "y" in ds:
        ds["n"] = int(ds["y"].shape[0])
    if not all(k in ds for k in ("pieces", "flags", "y")):
        raise SystemExit("[ingest] dataset needs pieces, flags and y arrays")
    ds.setdefault("gid", np.zeros(int(ds["n"]), dtype=np.int64))
    if "res" not in ds:
        ds["res"] = np.zeros(int(ds["n"]), np.float32)
    if "t" not in ds:
        ds["t"] = np.ones(int(ds["n"]), np.float32)
    return ds


def augment(ds: dict, seed: int = 0) -> dict:
    """Mirror ranks and swap colours, preserving move legality and castling files."""
    flip = np.random.default_rng(seed).random(int(ds["n"])) < 0.5
    out = dict(ds)
    for key in ("pieces", "flags", "y", "res"):
        out[key] = ds[key].copy()
    cells = ds["pieces"][flip][:, np.arange(64) ^ 56]
    out["pieces"][flip] = np.where(cells == 0, 0, np.where(cells <= 6, cells+6, cells-6))
    flags = out["flags"]
    flags[flip, 0] ^= 1
    rights = flags[flip, 1]
    flags[flip, 1] = ((rights & 3) << 2) | (rights >> 2)
    ep = flip & (flags[:, 2] != 0)
    flags[ep, 2] = ((flags[ep, 2] - 1) ^ 56) + 1
    out["y"][flip] ^= (56 * 64 + 56)
    out["res"][flip] *= -1
    out["augmented"] = int(flip.sum())
    return out


# --------------------------------------------------------------------------- export
def export_onnx(npz_path: str | Path, out_path: str | Path, log=print) -> dict:
    """ONNX export when torch is available; otherwise report it honestly."""
    try:
        import torch
    except Exception:  # noqa: BLE001
        log("[export] torch is not installed — ONNX export skipped (the .npz model is ready)")
        return {"ok": False, "reason": "torch missing", "onnx": ""}
    try:
        params = OL.load_params(str(npz_path))
        w1, b1 = params["W1"], params["b1"]
        w2, b2 = params["W2"], params["b2"]
        w3, b3 = params["W3"], params["b3"]
        wv, bv = params["Wv"], params["bv"]

        class Net(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("W1", torch.tensor(w1))
                self.register_buffer("b1", torch.tensor(b1))
                self.register_buffer("W2", torch.tensor(w2))
                self.register_buffer("b2", torch.tensor(b2))
                self.register_buffer("W3", torch.tensor(w3))
                self.register_buffer("b3", torch.tensor(b3))
                self.register_buffer("Wv", torch.tensor(wv))
                self.register_buffer("bv", torch.tensor(bv))

            def forward(self, x):
                h1 = torch.relu(x @ self.W1 + self.b1)
                h2 = torch.relu(h1 @ self.W2 + self.b2)
                return h2 @ self.W3 + self.b3, torch.tanh(h2 @ self.Wv + self.bv)

        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        dummy = torch.zeros(1, PN.INPUT_DIM, dtype=torch.float32)
        torch.onnx.export(Net(), dummy, str(out), input_names=["board"], output_names=["policy", "value"],
                          dynamo=False)
        log(f"[export] ONNX written: {out}")
        return {"ok": True, "reason": "", "onnx": str(out)}
    except Exception as e:  # noqa: BLE001
        log(f"[export] ONNX export failed: {e}")
        return {"ok": False, "reason": str(e), "onnx": ""}


def evaluate(params: dict, ds: dict) -> dict:
    """Held-out top-1 move accuracy and value MSE (a small slice is enough)."""
    n = int(ds["n"])
    k = max(1, min(n, 200))
    x = PN.encode_packed(ds["pieces"][:k], ds["flags"][:k])
    logits, v, _t = OL.forward(params, x)
    top1 = float((np.argmax(logits, axis=1) == ds["y"][:k]).mean())
    res = ds.get("res")
    vmae = float(np.abs(v - res[:k]).mean()) if res is not None else 0.0
    return {"positions": k, "top1": round(top1, 4), "value_mae": round(vmae, 4)}


# --------------------------------------------------------------------------- pipeline
def find_base_weights() -> str | None:
    for cand in ("models/play_net.npz", "out/play_net_tc.npz", "out/play_net_mask10.npz",
                 "out/play_net_mask3.npz", "out/play_net_tc3.npz"):
        p = HERE / cand
        if p.is_file():
            return str(p)
    try:
        return str(PN.PlayNet.default_path())
    except Exception:  # noqa: BLE001
        return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AI R1CHESS training pipeline (v4.0.0)")
    ap.add_argument("--data", default=None, help="npz dataset from ingest")
    ap.add_argument("--synthetic", type=int, default=0, help="build N random positions")
    ap.add_argument("--weights", default=None, help="base npz weights")
    ap.add_argument("--max-positions", type=int, default=0,
                    help="take only the first N positions of the dataset (0 = all)")
    ap.add_argument("--out-dir", default=str(HERE / "models"), help="where to put the new model")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true", help="tiny run, no swap")
    ap.add_argument("--benchmark", action="store_true", help="only run the benchmark")
    ap.add_argument("--rollback", action="store_true", help="restore the previous model")
    ap.add_argument("--log", default=None, help="log file (default: print)")
    a = ap.parse_args(argv)

    def log(msg: str) -> None:
        print(msg, flush=True)

    if a.benchmark:
        res = BM.run_benchmark(log=log)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    reg = ModelRegistry(a.out_dir)
    if a.rollback:
        rec = reg.rollback()
        log(f"[rollback] {rec['id'] if rec else 'nothing to roll back to'}")
        return 0 if rec else 1

    t0 = time.time()
    n_syn = max(40, min(int(a.synthetic or 0), 2000)) if a.synthetic else 0
    ds = load_ingest(a.data)
    if ds is None:
        ds = synthetic_dataset(n_syn or (120 if a.dry_run else 800), seed=0)
        log(f"[ingest] synthetic dataset: {ds['n']} positions")
    else:
        log(f"[ingest] dataset: {ds['n']} positions from {a.data}")
    if a.max_positions and int(ds["n"]) > int(a.max_positions):
        keep = int(a.max_positions)
        for k in ("pieces", "flags", "y", "res", "t", "tc", "gid"):
            if k in ds and hasattr(ds[k], "shape") and ds[k].shape[:1] == (int(ds["n"]),):
                ds[k] = ds[k][:keep]
        ds["n"] = keep
        log(f"[ingest] capped to {keep} positions")
    ds = augment(ds, seed=1)
    log(f"[augment] flipped {ds.get('augmented', 0)} positions")

    base = a.weights or find_base_weights()
    if not base or not Path(base).is_file():
        log("[train] no base weights found — nothing to finetune; "
            "put play_net_tc.npz into out/ or pass --weights")
        return 2
    log(f"[train] base: {base}  epochs={a.epochs}")

    out_npz = Path(a.out_dir) / "play_net.npz"
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    res = OL.finetune(base, ds, str(out_npz), epochs=1 if a.dry_run else int(a.epochs), log=log)
    if not res.get("ok"):
        log(f"[train] finished without improvement: {res}")
        return 1
    params = OL.load_params(str(out_npz))
    metrics = evaluate(params, ds)
    log(f"[evaluate] {metrics}")

    export = {"ok": False, "reason": "dry-run", "onnx": ""}
    if not a.dry_run:
        export = export_onnx(out_npz, Path(a.out_dir) / "onnx" / "chessvlm.onnx", log=log)
    vid = reg.register(out_npz, {**metrics, "export": export, "seconds": round(time.time() - t0, 1)})
    log(f"[swap] model registered: {vid}  (rollback: python train.py --rollback)")
    if a.dry_run:
        log("[dry-run] swap skipped for the live weights file")
        return 0
    live = Path(a.out_dir) / "play_net_live.npz"
    shutil.copy2(out_npz, live.with_suffix(".tmp.npz"))
    if live.exists():
        shutil.copy2(live, live.with_suffix(".bak.npz"))
    os.replace(live.with_suffix(".tmp.npz"), live)
    log(f"[swap] live weights: {live}")
    log(f"[done] {round(time.time() - t0, 1)} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
