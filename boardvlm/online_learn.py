"""v3.22.0-lite: teach the local copy of the play network on the games this device has seen.

The bundled network (`boardvlm/data/play_net.npz`) was trained on the shared dataset.  What a
device can add on top of it are ITS OWN games:

    policy (the move)   the moves people actually played   -> closer to human moves
    value  (the bar)    the RESULT of the game              -> a more honest evaluation
    time   (blitz/rapid) the seconds people really spent   -> better time management

How it is done: one pass of Adam on the new positions (the same loss the full trainer uses:
cross-entropy + value MSE + time MSE), compared on a held-out part of the new games.  The
new weights are kept only when the held-out loss did not get worse; otherwise the old ones
stay.  The result is `play_net_user.npz` in the user's folder - `LiteBrain` prefers it over
the bundled file, and a new app update replaces the bundled base as usual.

No torch, no scipy: numpy + python-chess, the same layout `boardvlm/play_net.py` reads.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Callable

import chess
import numpy as np

from . import play_net as PN
from .contrib import user_home

PARAM_NAMES = ("W1", "b1", "W2", "b2", "W3", "b3", "Wv", "bv", "Wt0", "bt0", "Wt1", "bt1")
# v3.26: контроль времени (bullet/blitz/rapid) — отдельные массивы, форма старых не меняется
TC_PARAM_NAMES = ("Wg", "Wc")
ALL_PARAM_NAMES = PARAM_NAMES + TC_PARAM_NAMES      # v3.26: веса + контроль времени
USER_WEIGHTS = "play_net_user.npz"
MIN_POSITIONS = 24               # fewer than this is not a dataset, it is noise


# --------------------------------------------------------------------------- paths
def user_weights_path(home=None) -> Path:
    """Where the locally adapted weights live."""
    return Path(home) / USER_WEIGHTS if home else user_home() / USER_WEIGHTS


def shared_weights_path(home=None) -> Path | None:
    """v3.25: the weights published on GitHub (engine_sync), when this PC has them."""
    try:
        from .engine_sync import shared_path
        p = shared_path(home)
        if not p.is_file():
            return None
        d = np.load(p, allow_pickle=False)
        try:
            ok = "W1" in d.files
        finally:
            d.close()
        return p if ok else None
    except Exception:  # noqa: BLE001 - a broken/absent shared file is simply "no shared"
        return None


def resolve_weights(explicit: str | None = None, home=None) -> str:
    """--weights > the published shared model > the locally adapted one > the bundled one.

    v3.25: the shared weights (engine_sync.check_and_fetch writes them to user_home) come
    before the local fine-tune: a newly published model reaches every PC without an app
    update, and it was trained on everything that was collected.
    """
    if explicit:
        return str(explicit)
    shared = shared_weights_path(home)
    if shared is not None:
        return str(shared)
    up = user_weights_path(home)
    if up.is_file():
        try:
            d = np.load(up, allow_pickle=False)
            meta = _meta_from(d)
            d.close()
            if int(meta.get("local_positions") or 0) > 0:
                return str(up)
        except Exception:  # noqa: BLE001 - a broken user file falls back to the bundled one
            pass
    return PN.PlayNet.default_path()


# --------------------------------------------------------------------------- params io
def _meta_from(npz) -> dict:
    meta: dict = {}
    for k in npz.files:
        if k.startswith("meta_"):
            try:
                meta[k[5:]] = json.loads(str(npz[k]))
            except Exception:  # noqa: BLE001
                meta[k[5:]] = str(npz[k])
    return meta


def load_params(path) -> dict:
    d = np.load(path, allow_pickle=False)
    params = {k: d[k].astype(np.float32) for k in PARAM_NAMES}
    names = set(d.files)
    # v3.26: старые веса (без Wg/Wc) -> нули: контроль не влияет, поведение как раньше
    for k in TC_PARAM_NAMES:
        params[k] = (d[k].astype(np.float32) if k in names
                     else np.zeros(tc_shape(k), np.float32))
    return params


def tc_shape(name: str) -> tuple[int, ...]:
    """Форма массива контроля времени (v3.26): Wg -> (TC_DIM, bottleneck), Wc -> (TC_DIM, 4096)."""
    if name == "Wg":
        return (PN.TC_DIM, PN.TIME_BOTTLENECK)
    return (PN.TC_DIM, PN.OUTPUT_DIM)


def load_meta(path) -> dict:
    d = np.load(path, allow_pickle=False)
    try:
        return _meta_from(d)
    finally:
        d.close()


def save_params(params: dict, path, meta: dict | None = None) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {k: params[k] for k in ALL_PARAM_NAMES if k in params}
    for k, v in (meta or {}).items():
        payload[f"meta_{k}"] = np.array(json.dumps(v, ensure_ascii=False))
    tmp = p.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **payload)
    tmp.replace(p)


# --------------------------------------------------------------------------- the samples
def records_to_samples(records, *, max_positions: int = 4000,
                       log: Callable[[str], None] | None = None) -> dict:
    """Replay the records into training arrays: board, played move, time, game result."""
    pieces: list[np.ndarray] = []
    flags: list[np.ndarray] = []
    y: list[int] = []
    t: list[float] = []
    res: list[float] = []
    gid: list[int] = []
    g = 0
    for rec in records:
        rows = rec.replay()
        if not rows:
            continue
        for board, uci, secs, r in rows:
            try:
                mv = chess.Move.from_uci(uci)
            except ValueError:
                continue
            pc, fl = PN.pack_board(board)
            pieces.append(pc)
            flags.append(fl)
            y.append(PN.move_index(mv))
            t.append(math.log1p(max(0.0, float(secs))) if secs is not None and secs >= 0 else -1.0)
            res.append(float(r))
            gid.append(g)
            if max_positions and len(y) >= max_positions:
                break
        g += 1
        if max_positions and len(y) >= max_positions:
            break
    if not y:
        return {"n": 0, "n_games": 0}
    ds = {
        "pieces": np.stack(pieces).astype(np.int8),
        "flags": np.stack(flags).astype(np.uint8),
        "y": np.asarray(y, np.int16),
        "t": np.asarray(t, np.float32),
        "res": np.asarray(res, np.float32),
        "gid": np.asarray(gid, np.int32),
        "n": len(y),
        "n_games": g,
    }
    if log:
        log(f"[learn] {ds['n']} positions from {g} games "
            f"(with times: {int((ds['t'] >= 0).sum())})")
    return ds


# --------------------------------------------------------------------------- forward / loss
def _tc_mat(tc, n: int) -> np.ndarray:
    """(N, TC_DIM) контроль времени; None = неизвестен (нули, как у старых весов)."""
    if tc is None:
        return np.zeros((n, PN.TC_DIM), np.float32)
    tc = np.asarray(tc, np.float32)
    if tc.ndim == 1:
        tc = tc[None, :]
    return tc


def _tc_weights(p: dict) -> tuple[np.ndarray, np.ndarray]:
    """Wg / Wc с нулями по умолчанию (для словарей без контроля, v3.26)."""
    wg = p.get("Wg")
    if wg is None:
        wg = np.zeros((PN.TC_DIM, PN.TIME_BOTTLENECK), np.float32)
    wc = p.get("Wc")
    if wc is None:
        wc = np.zeros((PN.TC_DIM, PN.OUTPUT_DIM), np.float32)
    return wg, wc


def forward(params: dict, x: np.ndarray, tc=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h1 = np.maximum(x @ params["W1"] + params["b1"], 0.0)
    h2 = np.maximum(h1 @ params["W2"] + params["b2"], 0.0)
    logits = h2 @ params["W3"] + params["b3"]
    value = np.tanh((h2 @ params["Wv"] + params["bv"]).reshape(-1))
    tcm = _tc_mat(tc, x.shape[0])
    wg, wc = _tc_weights(params)
    th = np.maximum(h2 @ params["Wt0"] + params["bt0"] + tcm @ wg, 0.0)
    tlog = th @ params["Wt1"] + params["bt1"] + tcm @ wc
    return logits, value, tlog


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    mx = logits.max(axis=1, keepdims=True)
    e = np.exp(logits - mx)
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy(params: dict, x: np.ndarray, y: np.ndarray) -> float:
    logits, _, _ = forward(params, x)
    sm = _softmax_rows(logits)
    rows = np.arange(x.shape[0])
    return float(-np.mean(np.log(np.maximum(sm[rows, y], 1e-9))))


def loss_and_grads(params: dict, x: np.ndarray, y: np.ndarray, v_tgt: np.ndarray,
                   t_tgt: np.ndarray, lam_v: float = 0.5, lam_t: float = 0.15, tc=None,
                   legal: np.ndarray | None = None):
    """The same loss the full trainer uses: CE (policy) + MSE (value) + MSE (time).

    legal: (B, 4096) bool — маска ЛЕГАЛЬНЫХ ходов (v3.26.1).  None = как раньше: CE по всем
    4096 выходам (и тогда треть массы уходит на невозможные ходы).
    """
    B = x.shape[0]
    p = params
    h1 = np.maximum(x @ p["W1"] + p["b1"], 0.0)
    h2 = np.maximum(h1 @ p["W2"] + p["b2"], 0.0)
    logits = h2 @ p["W3"] + p["b3"]
    if legal is not None:
        logits = np.where(legal, logits, -1e9)      # v3.26.1: только легальные ходы
    vpre = (h2 @ p["Wv"] + p["bv"]).reshape(-1)
    value = np.tanh(vpre)
    tcm = _tc_mat(tc, B)
    wg, wc = _tc_weights(p)
    tpre = h2 @ p["Wt0"] + p["bt0"] + tcm @ wg
    th = np.maximum(tpre, 0.0)
    tlog = th @ p["Wt1"] + p["bt1"] + tcm @ wc

    # ---- policy
    sm = _softmax_rows(logits)
    rows = np.arange(B)
    ce = float(-np.mean(np.log(np.maximum(sm[rows, y], 1e-9))))
    dlogits = sm.copy()
    dlogits[rows, y] -= 1.0
    dlogits /= B

    # ---- value (every position has the game's result as a soft target)
    vm = ~np.isnan(v_tgt)
    nv = max(1, int(vm.sum()))
    dv_err = np.where(vm, value - np.nan_to_num(v_tgt), 0.0)
    vloss = float(np.sum(dv_err ** 2) / nv)
    dvpre = (2.0 * dv_err * (1.0 - value ** 2) / nv) * lam_v

    # ---- time (only the moves with a known thinking time)
    tm = (t_tgt >= 0)
    nt = max(1, int(tm.sum()))
    tpred = tlog[rows, y]
    dt_err = np.where(tm, tpred - np.where(tm, t_tgt, 0.0), 0.0)
    tloss = float(np.sum(dt_err ** 2) / nt)
    dtlog = np.zeros_like(tlog)
    dtlog[rows, y] = (2.0 * dt_err / nt) * lam_t

    # ---- backprop
    g: dict[str, np.ndarray] = {}
    g["W3"] = h2.T @ dlogits
    g["b3"] = dlogits.sum(0)
    dh2 = dlogits @ p["W3"].T

    g["Wt1"] = th.T @ dtlog
    g["bt1"] = dtlog.sum(0)
    dth = dtlog @ p["Wt1"].T
    dpre = dth * (tpre > 0)
    g["Wt0"] = h2.T @ dpre
    g["bt0"] = dpre.sum(0)
    g["Wg"] = tcm.T @ dpre                # v3.26: контроль -> сдвиг узкого слоя
    g["Wc"] = tcm.T @ dtlog               # v3.26: контроль -> сдвиг log1p(секунд)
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


def _adam_step(params: dict, grads: dict, state: dict, lr: float, step: int,
               b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8) -> None:
    for name in ALL_PARAM_NAMES:
        if name not in grads or name not in params:
            continue
        p = params[name]
        g = grads[name]
        if name not in state:
            state[name] = (np.zeros_like(p), np.zeros_like(p))
        m, v = state[name]
        m *= b1
        m += (1 - b1) * g
        v *= b2
        v += (1 - b2) * (g * g)
        mh = m / (1 - b1 ** step)
        vh = v / (1 - b2 ** step)
        p -= lr * mh / (np.sqrt(vh) + eps)


def _split(ds: dict, val_frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Train/val masks: hold out whole games when there are several, else positions."""
    rng = np.random.default_rng(seed)
    gids = np.unique(ds["gid"])
    n = int(len(ds["y"]))
    if len(gids) >= 2:
        perm = gids.copy()
        rng.shuffle(perm)
        n_val = max(1, int(len(perm) * val_frac))
        val_g = set(perm[:n_val].tolist())
        val_mask = np.array([int(g) in val_g for g in ds["gid"]], dtype=bool)
    else:
        idx = np.arange(n)
        rng.shuffle(idx)
        n_val = max(1, int(n * val_frac))
        val_mask = np.zeros(n, dtype=bool)
        val_mask[idx[:n_val]] = True
    return ~val_mask, val_mask


# --------------------------------------------------------------------------- fine-tune
def finetune(base_path, ds: dict, out_path, *, epochs: int = 2, lr: float = 3e-4,
             batch: int = 64, lam_v: float = 0.5, lam_t: float = 0.15, val_frac: float = 0.2,
             seed: int = 0, mix: float = 0.5, log: Callable[[str], None] = print) -> dict:
    """One short training pass on `ds`; keeps the result only if the held-out CE improves.

    `mix` blends the game's result with the network's own value (a bootstrapped target): with
    a handful of games the pure result is too noisy to be a good teacher.
    """
    if int(ds.get("n") or 0) < MIN_POSITIONS:
        return {"ok": False, "reason": "too few positions"}
    params = load_params(base_path)
    base_params = {k: params[k].copy() for k in PARAM_NAMES}
    meta = load_meta(base_path)
    train_mask, val_mask = _split(ds, val_frac, seed)
    if not train_mask.any() or not val_mask.any():
        return {"ok": False, "reason": "cannot split the games"}

    x_all = PN.encode_packed(ds["pieces"], ds["flags"])
    y_all = ds["y"].astype(np.int64)
    # v4.0.1: the value pass in chunks — a full logits tensor for 100k+ positions is ~1.6 GB
    v_all = np.empty(int(x_all.shape[0]), np.float32)
    for i0 in range(0, int(x_all.shape[0]), 2048):
        _, v_chunk, _ = forward(params, x_all[i0:i0 + 2048])
        v_all[i0:i0 + 2048] = v_chunk
    v_target = np.where(np.isnan(ds["res"]), np.nan, mix * ds["res"] + (1.0 - mix) * v_all)

    x_tr, y_tr = x_all[train_mask], y_all[train_mask]
    v_tr, t_tr = v_target[train_mask], ds["t"][train_mask]
    x_val, y_val = x_all[val_mask], y_all[val_mask]
    val_before = cross_entropy(params, x_val, y_val)

    state = {k: (np.zeros_like(params[k]), np.zeros_like(params[k])) for k in PARAM_NAMES}
    rng = np.random.default_rng(seed)
    n = int(x_tr.shape[0])
    step = 0
    t0 = time.time()
    for ep in range(max(1, int(epochs))):
        order = rng.permutation(n)
        for i in range(0, n, max(1, int(batch))):
            idx = order[i:i + max(1, int(batch))]
            loss, ce, vloss, tloss, grads = loss_and_grads(
                params, x_tr[idx], y_tr[idx], v_tr[idx], t_tr[idx], lam_v=lam_v, lam_t=lam_t)
            step += 1
            _adam_step(params, grads, state, lr, step)
        if log:
            log(f"[learn] epoch {ep + 1}/{epochs}: ce {ce:.3f} value {vloss:.3f} time {tloss:.3f}")

    val_after = cross_entropy(params, x_val, y_val)
    improved = val_after <= val_before + 1e-4
    res = {"ok": bool(improved), "val_before": float(val_before), "val_after": float(val_after),
           "positions": int(ds["n"]), "games": int(ds.get("n_games") or 0),
           "seconds": float(time.time() - t0)}
    if not improved:
        if log:
            log(f"[learn] kept the old weights (val {val_before:.3f} -> {val_after:.3f})")
        return res

    new_meta = dict(meta)
    new_meta["local_positions"] = int(meta.get("local_positions") or 0) + int(ds["n"])
    new_meta["local_games"] = int(meta.get("local_games") or 0) + int(ds.get("n_games") or 0)
    new_meta["local_val_before"] = float(val_before)
    new_meta["local_val_after"] = float(val_after)
    new_meta["local_updated"] = float(time.time())
    save_params(params, out_path, new_meta)
    if log:
        log(f"[learn] saved {out_path} (val {val_before:.3f} -> {val_after:.3f}, "
            f"{ds['n']} positions from {ds.get('n_games', 0)} games)")
    return res


class LocalLearner:
    """Glue for `contrib.Contribution`: records -> samples -> finetune -> user weights."""

    def __init__(self, home=None, *, base_path=None, log: Callable[[str], None] = print,
                 epochs: int = 2, lr: float = 3e-4, max_positions: int = 4000):
        self.home = Path(home) if home else user_home()
        self.base_path = base_path
        self.log = log
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.max_positions = int(max_positions)

    def train(self, records) -> dict:
        ds = records_to_samples(records, max_positions=self.max_positions, log=self.log)
        if int(ds.get("n") or 0) < MIN_POSITIONS:
            return {"ok": False, "reason": "too few positions", "games": int(ds.get("n_games") or 0)}
        base = self.base_path or resolve_weights(None, home=self.home)
        out = user_weights_path(self.home)
        res = finetune(base, ds, out, epochs=self.epochs, lr=self.lr, log=self.log)
        res["games"] = int(ds.get("n_games") or 0)
        return res
