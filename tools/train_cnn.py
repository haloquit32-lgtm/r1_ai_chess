"""Train the tiny board CNN (pure numpy, CPU) on synthetic boards.

    python tools/train_cnn.py                 # ~2-4 min, writes boardvlm/data/cnn.npz
    python tools/train_cnn.py --boards 800 --epochs 12 --size 24

The network sees ONE square at a time: 24x24 RGB crop -> 13 classes
(empty, P N B R Q K, p n b r q k). 64 squares per board are classified in one batch.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from boardvlm import synth  # noqa: E402

from numpy.lib.stride_tricks import sliding_window_view as _swv


# ------------------------------------------------------------------ conv/pool
def conv_fwd(x, W, b):
    N, C, H, Wd = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    win = _swv(xp, (3, 3), axis=(2, 3))                         # (N,C,H,W,3,3)
    col = np.ascontiguousarray(win.transpose(0, 2, 3, 1, 4, 5)).reshape(N * H * Wd, C * 9)
    F = W.shape[0]
    out = (col @ W.reshape(F, -1).T + b).reshape(N, H, Wd, F).transpose(0, 3, 1, 2)
    return np.ascontiguousarray(out), col


def conv_bwd(dout, col, x_shape, W):
    N, C, H, Wd = x_shape
    F = W.shape[0]
    do = np.ascontiguousarray(dout.transpose(0, 2, 3, 1)).reshape(N * H * Wd, F)
    dW = (do.T @ col).reshape(W.shape)
    db = do.sum(axis=0)
    dcol = (do @ W.reshape(F, -1)).reshape(N, H, Wd, C, 3, 3).transpose(0, 3, 1, 2, 4, 5)
    dxp = np.zeros((N, C, H + 2, Wd + 2), np.float32)
    for i in range(3):
        for j in range(3):
            dxp[:, :, i:i + H, j:j + Wd] += dcol[:, :, :, :, i, j]
    return dxp[:, :, 1:-1, 1:-1], dW, db


def pool_fwd(x):
    N, C, H, Wd = x.shape
    r = x.reshape(N, C, H // 2, 2, Wd // 2, 2)
    out = r.max(axis=(3, 5))
    return out, r


def pool_bwd(dout, r):
    m = (r == r.max(axis=(3, 5), keepdims=True))
    cnt = m.sum(axis=(3, 5), keepdims=True)
    g = dout[:, :, :, None, :, None] * m / cnt
    return g.reshape(r.shape[0], r.shape[1], r.shape[2] * 2, r.shape[4] * 2)


# ------------------------------------------------------------------ net
HL_WEIGHT = 0.6   # weight of the highlight (tinted square) head in the loss


class Net:
    def __init__(self, rng, size=24, c1=12, c2=24, hidden=64):
        self.size = size
        s = size // 4
        self.p = {
            "W1": (rng.normal(0, np.sqrt(2 / (3 * 9)), (c1, 3, 3, 3))).astype(np.float32),
            "b1": np.zeros(c1, np.float32),
            "W2": (rng.normal(0, np.sqrt(2 / (c1 * 9)), (c2, c1, 3, 3))).astype(np.float32),
            "b2": np.zeros(c2, np.float32),
            "W3": (rng.normal(0, np.sqrt(2 / (c2 * s * s)), (c2 * s * s, hidden))).astype(np.float32),
            "b3": np.zeros(hidden, np.float32),
            "W4": (rng.normal(0, np.sqrt(2 / hidden), (hidden, synth.N_CLASSES))).astype(np.float32),
            "b4": np.zeros(synth.N_CLASSES, np.float32),
            # second head: is this square tinted as the site's last-move highlight? (0/1)
            "W4h": (rng.normal(0, np.sqrt(2 / hidden), (hidden, 1))).astype(np.float32),
            "b4h": np.zeros(1, np.float32),
        }
        self.cache = None

    def forward(self, x):
        p = self.p
        o1, col1 = conv_fwd(x, p["W1"], p["b1"])
        a1 = np.maximum(o1, 0)
        p1, r1 = pool_fwd(a1)
        o2, col2 = conv_fwd(p1, p["W2"], p["b2"])
        a2 = np.maximum(o2, 0)
        p2, r2 = pool_fwd(a2)
        flat = p2.reshape(p2.shape[0], -1)
        h = flat @ p["W3"] + p["b3"]
        h = np.maximum(h, 0)
        logits = h @ p["W4"] + p["b4"]
        hlogit = (h @ p["W4h"] + p["b4h"]).reshape(-1)
        self.cache = (x.shape, col1, o1, r1, p1.shape, col2, o2, r2, flat, h)
        return logits, hlogit

    def backward(self, dlogits, dhlogit):
        p = self.p
        (xshape, col1, o1, r1, p1shape, col2, o2, r2, flat, h) = self.cache
        g = {}
        g["W4"] = h.T @ dlogits
        g["b4"] = dlogits.sum(axis=0)
        g["W4h"] = h.T @ dhlogit.reshape(-1, 1)
        g["b4h"] = np.array([dhlogit.sum()], np.float32)
        dh = dlogits @ p["W4"].T + dhlogit.reshape(-1, 1) @ p["W4h"].T
        dh = dh * (h > 0)
        g["W3"] = flat.T @ dh
        g["b3"] = dh.sum(axis=0)
        dflat = dh @ p["W3"].T
        dp2 = dflat.reshape(p1shape[0], p["W2"].shape[0], p1shape[2] // 2, p1shape[3] // 2)
        da2 = pool_bwd(dp2, r2)
        do2 = da2 * (o2 > 0)
        dp1, g["W2"], g["b2"] = conv_bwd(do2, col2, p1shape, p["W2"])
        da1 = pool_bwd(dp1, r1)
        do1 = da1 * (o1 > 0)
        _, g["W1"], g["b1"] = conv_bwd(do1, col1, xshape, p["W1"])
        return g


def bce_logit(z, y, pos_weight: float = 1.0):
    """Binary cross-entropy on a logit vector; returns (loss, dz).

    `pos_weight` > 1 weights the positive class: only ~2% of squares carry the last-move
    highlight, and without it the head collapses to "never highlighted" (recall 0).
    """
    z = np.clip(z, -30, 30)
    p = 1.0 / (1.0 + np.exp(-z))
    w = 1.0 + (float(pos_weight) - 1.0) * y
    loss = -(w * (y * np.log(p + 1e-9) + (1 - y) * np.log(1 - p + 1e-9))).mean()
    d = w * (p - y) / len(y)
    return float(loss), d.astype(np.float32)


def softmax_xent(logits, y):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    p = e / e.sum(axis=1, keepdims=True)
    n = len(y)
    loss = -np.log(p[np.arange(n), y] + 1e-9).mean()
    d = p.copy()
    d[np.arange(n), y] -= 1
    d /= n
    return loss, d


# ------------------------------------------------------------------ data
def make_dataset(rng, renderer, n_boards, size):
    """X crops, Y piece class, H highlight flag per square (the site's last-move tint)."""
    X = np.empty((n_boards * 64, size, size, 3), np.uint8)
    Y = np.empty(n_boards * 64, np.int64)
    H = np.zeros(n_boards * 64, np.float32)
    for i in range(n_boards):
        labels = synth.random_labels(rng)
        hl: list[tuple[int, int]] = []
        if rng.random() < 0.65:                      # most boards show a last-move highlight pair
            idx = rng.choice(64, size=2, replace=False)
            hl = [(int(k) // 8, int(k) % 8) for k in idx]
        img = renderer.render(labels, rng, hl=hl)
        X[i * 64:(i + 1) * 64] = synth.cells_from_board(img, size)
        Y[i * 64:(i + 1) * 64] = labels.reshape(-1)
        for r, c in hl:
            H[i * 64 + r * 8 + c] = 1.0
    return X, Y, H


def load_dataset(path: str):
    """(Xtr, Ytr, Htr, Xva, Yva, Hva) from an .npz with these arrays, or from a directory of
    Xtr.npy / Ytr.npy / ... files loaded with mmap_mode="r" (almost no RAM: the dataset stays
    on disk and only the batches being trained are paged in)."""
    if os.path.isdir(path):
        keys = ("Xtr", "Ytr", "Htr", "Xva", "Yva", "Hva")
        if not all(os.path.isfile(os.path.join(path, k + ".npy")) for k in keys):
            return None
        return tuple(np.load(os.path.join(path, k + ".npy"), mmap_mode="r") for k in keys)
    if not os.path.isfile(path) or not path.endswith(".npz"):
        return None
    d = np.load(path)
    if "Htr" not in d.files:
        return None
    return d["Xtr"], d["Ytr"], d["Htr"], d["Xva"], d["Yva"], d["Hva"]


def to_net(x_uint8):
    x = x_uint8.astype(np.float32).transpose(0, 3, 1, 2) / 127.5 - 1.0
    return np.ascontiguousarray(x)


def accuracy(net, X, Y, H, batch=256):
    """(piece accuracy, highlight accuracy, highlight recall: TP / all highlighted squares).

    Highlight accuracy alone is misleading (only ~2% of squares are highlighted: always
    answering "no" gives 98%) - the recall tells whether the head really finds them.
    """
    right, hr, tp, pos = 0, 0, 0, 0
    for i in range(0, len(Y), batch):
        logits, hlogit = net.forward(to_net(X[i:i + batch]))
        right += int((logits.argmax(1) == Y[i:i + batch]).sum())
        hp = hlogit > 0
        ha = H[i:i + batch] > 0.5
        hr += int((hp == ha).sum())
        tp += int((hp & ha).sum())
        pos += int(ha.sum())
    return right / len(Y), hr / len(H), tp / max(1, pos)


def per_class_accuracy(net, X, Y, batch=256):
    """[(class name, accuracy, n)] and the worst class - an honest view of the val result."""
    cm = np.zeros((synth.N_CLASSES, synth.N_CLASSES), np.int64)
    for i in range(0, len(Y), batch):
        logits, _ = net.forward(to_net(X[i:i + batch]))
        pred = logits.argmax(1)
        for t, p_ in zip(Y[i:i + batch], pred):
            cm[int(t), int(p_)] += 1
    rows = []
    for c, name in enumerate(synth.CLASSES):
        n = int(cm[c].sum())
        acc = float(cm[c, c]) / n if n else 0.0
        rows.append((name, acc, n))
    worst = min(rows, key=lambda r: r[1]) if rows else ("", 0.0, 0)
    return rows, worst, cm


def real_screenshots_report(weights_path: str):
    """Accuracy on the real screenshots shipped in tests/data (if the folder is present).

    These are real themes (chess.com, RoChess), not synthetic: the most honest number we have.
    Returns [(file, squares right, 64, confidence)] or None when the folder is missing.
    """
    import chess
    data = os.path.join(HERE, "tests", "data")
    if not os.path.isdir(data) or not os.path.isfile(weights_path):
        return None
    from boardvlm import cv_board
    from boardvlm.cnn_vision import CnnVision
    truth = {
        "chesscom_start.jpg": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR",
        "rochess_e4.jpg": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR",
        "rochess_e4_e5.jpg": "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR",
        "demo_e4.png": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR",
        "demo_e5.png": "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR",
    }
    out = []
    v = CnnVision(weights=weights_path)
    for name, fen in truth.items():
        path = os.path.join(data, name)
        if not os.path.isfile(path):
            continue
        img = cv_board.imread(path)
        det = cv_board.find_board(img)
        if det.get("warped") is None:
            continue
        try:
            got, conf = v.read_fen(det["warped"])
        except Exception:  # noqa: BLE001
            continue
        b_truth, b_got = chess.Board(fen), chess.BaseBoard(got)
        right = sum(1 for sq in chess.SQUARES
                    if b_truth.piece_at(sq) == b_got.piece_at(sq))
        out.append((name, right, 64, float(conf)))
    return out or None


# ------------------------------------------------------------------ train
def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--boards", type=int, default=500, help="training boards (64 crops each)")
    p.add_argument("--val-boards", type=int, default=40)
    p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--size", type=int, default=24)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--out", default=os.path.join(HERE, "boardvlm", "data", "cnn.npz"))
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--data", default=None, help="cache file for the generated dataset (reused on a second run)")
    p.add_argument("--resume", default=None, help="start from these weights (e.g. boardvlm/data/cnn.npz)")
    p.add_argument("--init-epoch", type=int, default=0, help="epoch counter for the LR schedule when resuming")
    p.add_argument("--report", default=None,
                   help="where to write the honest validation report (default: next to --out, "
                        "cnn_report.json)")
    p.add_argument("--hl-pos-weight", type=float, default=12.0,
                   help="weight of highlighted squares in the highlight head loss (default 12: "
                        "only ~2%% of squares are highlighted, without it the head collapses)")
    a = p.parse_args()

    rng = np.random.default_rng(a.seed)
    renderer = synth.Renderer()
    t0 = time.time()
    loaded = False
    if a.data and os.path.exists(a.data):
        ds = load_dataset(a.data)
        if ds is not None:
            Xtr, Ytr, Htr, Xva, Yva, Hva = ds
            loaded = True
            print(f"loaded dataset {a.data}: {len(Ytr)} crops")
        else:
            print(f"cache {a.data} has no highlight labels; regenerating")
            a.data = None
    if not loaded:
        print(f"generating {a.boards} boards + {a.val_boards} validation boards ...")
        Xtr, Ytr, Htr = make_dataset(rng, renderer, a.boards, a.size)
        Xva, Yva, Hva = make_dataset(rng, renderer, a.val_boards, a.size)
        print(f"  {len(Ytr)} crops in {time.time() - t0:.0f}s; class counts: "
              + " ".join(f"{c}:{(Ytr == i).sum()}" for i, c in enumerate(synth.CLASSES))
              + f"; highlight squares: {int(Htr.sum())}")
        if a.data:
            np.savez(a.data, Xtr=Xtr, Ytr=Ytr, Htr=Htr, Xva=Xva, Yva=Yva, Hva=Hva)
            print(f"  dataset cached: {a.data}")

    net = Net(rng, size=a.size)
    n_params = sum(v.size for v in net.p.values())
    print(f"network: {n_params} parameters, {a.size}x{a.size} input")
    if a.resume and os.path.exists(a.resume):
        d = np.load(a.resume)
        for k in net.p:
            if k in d.files:
                net.p[k] = d[k].astype(np.float32)
        missing = [k for k in ("W4h", "b4h") if k not in d.files]
        if missing:
            print(f"resumed from {a.resume} (highlight head starts from scratch: {missing})")
        else:
            print(f"resumed from {a.resume}")

    adam = {k: {"m": np.zeros_like(v), "v": np.zeros_like(v)} for k, v in net.p.items()}
    b1, b2, eps = 0.9, 0.999, 1e-8
    best = -1.0
    baseline = None
    if a.resume and os.path.exists(a.resume):
        # the resume weights are the baseline to beat (reported at the end; the best epoch
        # of this run is always saved so --out exists even when nothing improves)
        vb, vhb, vtb = accuracy(net, Xva, Yva, Hva)
        baseline = vb + 0.25 * vtb
        print(f"  resume baseline: val {vb:.4f}  hl {vhb:.4f}  hl-recall {vtb:.2f}")
    step = 0
    order = np.arange(len(Ytr))
    for ep in range(1, a.epochs + 1):
        rng.shuffle(order)
        t = time.time()
        tot_loss, tot_right = 0.0, 0
        for i in range(0, len(order), a.batch):
            idx = order[i:i + a.batch]
            xb = to_net(Xtr[idx])
            yb = Ytr[idx]
            hb = Htr[idx]
            logits, hlogit = net.forward(xb)
            loss, dlog = softmax_xent(logits, yb)
            hloss, dhlog = bce_logit(hlogit, hb, pos_weight=a.hl_pos_weight)
            hplain, _ = bce_logit(hlogit, hb)        # unweighted, for the printed loss
            loss = loss + HL_WEIGHT * hloss
            grads = net.backward(dlog, HL_WEIGHT * dhlog)
            step += 1
            lr = a.lr * (0.5 * (1 + np.cos(np.pi * (ep - 1 + i / len(order)) / a.epochs)))
            for k in net.p:
                m, v = adam[k]["m"], adam[k]["v"]
                m[:] = b1 * m + (1 - b1) * grads[k]
                v[:] = b2 * v + (1 - b2) * grads[k] ** 2
                mh = m / (1 - b1 ** step)
                vh = v / (1 - b2 ** step)
                net.p[k] -= lr * mh / (np.sqrt(vh) + eps)
            tot_loss += float(loss - HL_WEIGHT * hloss + HL_WEIGHT * hplain) * len(yb)
            tot_right += int((logits.argmax(1) == yb).sum())
        va, vh, vt = accuracy(net, Xva, Yva, Hva)
        print(f"  epoch {ep:2d}  loss {tot_loss / len(order):.5f}  train {tot_right / len(order):.3f}"
              f"  val {va:.4f}  hl {vh:.4f}  hl-recall {vt:.2f}  ({time.time() - t:.0f}s)")
        score = va + 0.25 * vt          # pieces matter most, the highlight head must not die
        if score > best:
            best = score
            np.savez_compressed(a.out, size=np.array(a.size), **net.p)
    extra = f" (resume baseline {baseline:.4f})" if baseline is not None else ""
    print(f"best score {best:.4f}{extra}; saved {a.out} ({os.path.getsize(a.out) / 1024:.0f} KB),"
          f" total {time.time() - t0:.0f}s")

    # ---- honest validation report: per-class accuracy, the worst class, real screenshots ----
    best_rng = np.random.default_rng(a.seed)
    saved = np.load(a.out)
    report_net = Net(best_rng, size=a.size)
    for k in report_net.p:
        if k in saved.files:
            report_net.p[k] = saved[k].astype(np.float32)
    va, vh, vt = accuracy(report_net, Xva, Yva, Hva)
    rows, worst, cm = per_class_accuracy(report_net, Xva, Yva)
    print(f"\n  final val: pieces {va:.4f}  highlight {vh:.4f}  highlight-recall {vt:.2f}"
          f"  ({len(Yva)} crops from {a.val_boards} boards)")
    print("  per class: " + "  ".join(f"{n}:{acc * 100:.2f}%" for n, acc, _ in rows))
    print(f"  worst class: {worst[0]} {worst[1] * 100:.2f}% ({worst[2]} crops)")
    wrong = [(synth.CLASSES[int(t)], synth.CLASSES[int(p_)], int(cm[t, p_]))
             for t in range(synth.N_CLASSES) for p_ in range(synth.N_CLASSES)
             if t != p_ and cm[t, p_] > 0]
    wrong.sort(key=lambda x: -x[2])
    if wrong:
        print("  most frequent mistakes: " + ", ".join(f"{t}->{p_} x{c}" for t, p_, c in wrong[:5]))
    rep = {"val_pieces": round(va, 5), "val_highlight": round(vh, 5),
           "val_highlight_recall": round(vt, 5), "val_crops": int(len(Yva)),
           "train_boards": int(a.boards), "val_boards": int(a.val_boards),
           "epochs": int(a.epochs), "size": int(a.size),
           "per_class": {n: round(acc, 5) for n, acc, _ in rows},
           "worst_class": {"name": worst[0], "acc": round(worst[1], 5)},
           "mistakes": [{"true": t, "pred": p_, "n": c} for t, p_, c in wrong[:10]]}
    real = real_screenshots_report(a.out)
    if real:
        print("  real screenshots: " + "  ".join(f"{n}: {r}/64" for n, r, _, _ in real))
        rep["real_screenshots"] = [{"file": n, "right": r, "of": o, "conf": round(c, 3)}
                                   for n, r, o, c in real]
    rp = a.report or os.path.join(os.path.dirname(os.path.abspath(a.out)), "cnn_report.json")
    try:
        import json
        with open(rp, "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=2)
        print(f"  report: {rp}")
    except OSError:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
