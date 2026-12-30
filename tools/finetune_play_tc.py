#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v3.26: дообучение play-сети, где время хода ЗАВИСИТ от контроля времени.

Зачем
-----
Раньше голова времени предсказывала «сколько думает человек» без знания контроля:
одна и та же позиция в пуле (1+0) и в рапиде (10+0) получала одно и то же время.
Теперь у головы времени есть 4 входа контроля (play_net.encode_tc):
    [is_bullet, is_blitz, is_rapid, log1p(база_секунд) / log1p(900)]
Они подмешиваются ТОЛЬКО к голове времени (tpre = [h2, tc] @ Wt0 + bt0):
ход и оценка позиции от контроля не зависят.

Обратная совместимость: у опубликованных весов Wt0 имеет 256 строк (без контроля).
load_params добивает их нулями -> старая модель ведёт себя ровно как раньше.

Что делает скрипт
-----------------
  1. читает PGN-датасеты chess.com ({"pgn": ..., "time_class": ...});
  2. строит позиции: доска (pieces/flags), сыгранный ход (y), время хода из %clk (t),
     результат партии (res), контроль времени (tc);
  3. берёт опубликованные веса и дообучает: CE(policy) + MSE(value) + MSE(time | tc);
  4. валидация — на НОВЫХ партиях (--val-from), которых не видели старые веса;
  5. печатает среднее предсказанное время по классам (пуля/блиц/рапид) — оно должно
     заметно различаться, это и есть проверка задачи;
  6. сохраняет npz, готовый для tools/publish_weights.py.

Запуск
------
    python tools/finetune_play_tc.py \
        --data data/human/games_1800.jsonl data/human/games_1800_more.jsonl \
        --val-from data/human/games_1800_more.jsonl --val-frac 0.15 \
        --epochs 2 --lr 3e-4 --batch 256 --max-positions 250000 \
        --out out/play_net_tc.npz
"""
from __future__ import annotations

import argparse
import io
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import chess
import chess.pgn
import numpy as np

HERE = Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from boardvlm import online_learn as OL  # noqa: E402
from boardvlm import play_net as PN      # noqa: E402

VALID_RESULTS = ("1-0", "0-1", "1/2-1/2")
_CLK = re.compile(r"\[%clk\s+(\d+):(\d+):(\d+(?:\.\d+)?)\]")
_CLK2 = re.compile(r"\[%clk\s+(\d+):(\d+(?:\.\d+)?)\]")
MAX_TIME_S = 120.0
MIN_PLIES = 8


# --------------------------------------------------------------------------- PGN helpers
def parse_clock(comment: str | None) -> float | None:
    """Остаток на часах из `{[%clk h:mm:ss.s]}`."""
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
    """(база, инкремент) из `[TimeControl "180+2"]`."""
    tc = str(headers.get("TimeControl") or "").strip()
    m = re.match(r"^(\d+)(?:\+(\d+))?$", tc)
    if not m:
        return 0.0, 0.0
    return float(m.group(1)), float(m.group(2) or 0)


def class_of(time_class: str | None, base: float) -> str | None:
    """Класс контроля: из строки датасета, иначе по базе (пуля <3 мин, блиц <10, рапид)."""
    tc = (time_class or "").strip().lower()
    if tc in PN.TIME_CLASSES:
        return tc
    if base <= 0:
        return None
    if base < 180:
        return "bullet"
    if base < 600:
        return "blitz"
    return "rapid"


# --------------------------------------------------------------------------- dataset
def _new_bucket() -> dict:
    return {"pieces": [], "flags": [], "y": [], "t": [], "res": [], "tc": [],
            "gid": [], "games": 0}


def _add_game(bucket: dict, game: chess.pgn.Game, tc_name: str | None, base: float,
              max_positions: int) -> bool:
    """Разложить партию по позициям. True — если что-то добавили."""
    res = (game.headers.get("Result") or "*").strip()
    if res not in VALID_RESULTS:
        return False
    winner = 1 if res == "1-0" else (-1 if res == "0-1" else 0)
    tc_vec = PN.encode_tc(tc_name, base)
    inc = 0.0
    _, inc = time_control(game.headers)
    prev = [base, base]
    board = game.board()
    n = 0
    for node in game.mainline():
        mv = node.move
        if mv is None or mv not in board.legal_moves:
            break
        if max_positions and len(bucket["y"]) >= max_positions:
            break
        color = 0 if board.turn == chess.WHITE else 1
        clk = parse_clock(" ".join(node.comments or []))
        if clk is None:
            t_val = -1.0
        else:
            spent = prev[color] + inc - clk
            prev[color] = clk
            t_val = math.log1p(min(MAX_TIME_S, max(0.0, spent)))
        pieces, flags = PN.pack_board(board)
        bucket["pieces"].append(pieces)
        bucket["flags"].append(flags)
        bucket["y"].append(PN.move_index(mv))
        bucket["t"].append(t_val)
        side_white = board.turn == chess.WHITE
        bucket["res"].append(0.0 if winner == 0 else (1.0 if ((winner == 1) == side_white) else -1.0))
        bucket["tc"].append(tc_vec)
        bucket["gid"].append(bucket["games"])
        board.push(mv)
        n += 1
    if n == 0:
        return False
    bucket["games"] += 1
    return True


def _finalize(bucket: dict) -> dict:
    if not bucket["y"]:
        return {"n": 0, "n_games": 0}
    return {
        "pieces": np.stack(bucket["pieces"]).astype(np.int8),
        "flags": np.stack(bucket["flags"]).astype(np.uint8),
        "y": np.asarray(bucket["y"], np.int16),
        "t": np.asarray(bucket["t"], np.float32),
        "res": np.asarray(bucket["res"], np.float32),
        "tc": np.stack(bucket["tc"]).astype(np.float32),
        "gid": np.asarray(bucket["gid"], np.int32),
        "n": len(bucket["y"]),
        "n_games": bucket["games"],
    }


def load_cache(path: str, log=print) -> tuple[dict, dict]:
    """v3.26: готовый кэш из tools/prepare_tc_dataset.py -> (train_ds, val_ds)."""
    d = np.load(path, allow_pickle=False)
    out = []
    for tag in ("train", "val"):
        keys = [k for k in d.files if k.startswith(f"{tag}_")]
        ds = {k[len(tag) + 1:]: d[k] for k in keys}
        ds["n"] = int(ds["y"].shape[0]) if "y" in ds else 0
        ds["n_games"] = 0
        out.append(ds)
    try:
        meta = json.loads(str(d["meta"]))
        out[0]["n_games"] = int(meta.get("train_games") or 0)
        out[1]["n_games"] = int(meta.get("val_games") or 0)
        log(f"[cache] {path}: train {out[0]['n']} поз / {out[0]['n_games']} игр, "
            f"val {out[1]['n']} поз / {out[1]['n_games']} игр")
    except Exception:  # noqa: BLE001
        log(f"[cache] {path}: train {out[0]['n']}, val {out[1]['n']}")
    return out[0], out[1]


def load_datasets(files: list[str], val_from: set[str], val_frac: float, seed: int,
                  max_positions: int, log=print) -> tuple[dict, dict]:
    """train/val: val берётся только из `val_from` (новые партии), остальное — train."""
    rng = random.Random(seed)
    train, val = _new_bucket(), _new_bucket()
    max_train = int(max_positions or 0)
    max_val = max(2000, int(max_train * max(0.05, val_frac))) if max_train else 0
    t0 = time.time()
    n_games = n_bad = 0
    for path in files:
        p = Path(path)
        if not p.is_file():
            log(f"[data] нет файла: {p}")
            continue
        is_val_src = str(p) in val_from or p.name in val_from
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
                pgn = row.get("pgn") or ""
                if not pgn:
                    continue
                try:
                    game = chess.pgn.read_game(io.StringIO(pgn))
                except Exception:  # noqa: BLE001
                    n_bad += 1
                    continue
                if game is None:
                    n_bad += 1
                    continue
                base, _ = time_control(game.headers)
                tc_name = class_of(row.get("time_class"), base)
                to_val = is_val_src and rng.random() < val_frac
                bucket = val if to_val else train
                cap = max_val if to_val else max_train
                if cap and len(bucket["y"]) >= cap:
                    continue
                if _add_game(bucket, game, tc_name, base, cap):
                    n_games += 1
        log(f"[data] {p.name}: игр всего {n_games}, позиций train {len(train['y'])}, "
            f"val {len(val['y'])} ({time.time() - t0:.0f} с)")
    tr, va = _finalize(train), _finalize(val)
    log(f"[data] ИТОГО: train {tr.get('n', 0)} позиций / {tr.get('n_games', 0)} игр, "
        f"val {va.get('n', 0)} позиций / {va.get('n_games', 0)} игр, битых PGN {n_bad}")
    return tr, va


# --------------------------------------------------------------------------- evaluation
def _chunks(params: dict, ds: dict, idx: np.ndarray, chunk: int = 2048):
    """Прогон по чанкам: (j, logits, value, tlog) — без хранения полных массивов.

    Полные логиты 20k x 4096 float32 — это 330 МБ на массив (и 660 МБ на пару),
    поэтому всё считается потоково и копится только сводка.
    """
    for s in range(0, len(idx), chunk):
        j = idx[s:s + chunk]
        x = PN.encode_packed(ds["pieces"][j], ds["flags"][j])
        lg, v, tl = OL.forward(params, x, ds["tc"][j])
        yield j, lg, v, tl


def predict_value(params: dict, ds: dict, chunk: int = 4096) -> np.ndarray:
    """Только value-голова по всем позициям (нужна для bootstrapped-таргета)."""
    n = int(ds["n"])
    out = np.zeros(n, np.float32)
    for s in range(0, n, chunk):
        j = np.arange(s, min(n, s + chunk))
        x = PN.encode_packed(ds["pieces"][j], ds["flags"][j])
        _, v, _ = OL.forward(params, x, ds["tc"][j])
        out[j] = v
    return out


def evaluate(params: dict, ds: dict, log=print, tag: str = "val") -> dict:
    """CE политики, top-1/top-3, ошибка времени и среднее время по классам контроля."""
    n = int(ds.get("n") or 0)
    if not n:
        return {}
    idx = np.arange(n)
    ce_sum = 0.0
    top1 = top3 = 0
    errs: list[np.ndarray] = []
    pred_by_class: dict[str, list[np.ndarray]] = {c: [] for c in PN.TIME_CLASSES}
    t_lim = math.log1p(MAX_TIME_S)

    for j, lg, _v, tl in _chunks(params, ds, idx):
        y = ds["y"][j].astype(np.int64)
        rows = np.arange(len(j))
        mx = lg.max(axis=1, keepdims=True)
        lse = np.log(np.exp(lg - mx).sum(axis=1, keepdims=True))
        ce_sum += float(-(lg[rows, y] - mx[:, 0] - lse[:, 0]).sum())
        top1 += int((lg.argmax(axis=1) == y).sum())
        part = np.argpartition(-lg, 2, axis=1)[:, :3]      # top-3 без полной сортировки
        top3 += int((part == y[:, None]).any(axis=1).sum())

        tpred = np.clip(tl[rows, y], 0.0, t_lim)
        ttrue = ds["t"][j]
        known = ttrue >= 0
        pred_s = np.expm1(tpred)
        if known.any():
            errs.append(np.abs(pred_s - np.expm1(ttrue))[known])
        tc = ds["tc"][j]
        for i, name in enumerate(PN.TIME_CLASSES):
            m = known & (tc[:, i] > 0.5)
            if m.any():
                pred_by_class[name].append(pred_s[m])

    ce = ce_sum / n
    top1f, top3f = top1 / n, top3 / n
    mae = float(np.median(np.concatenate(errs))) if errs else float("nan")
    by_class = {c: float(np.mean(np.concatenate(v))) for c, v in pred_by_class.items() if v}
    log(f"[{tag}] ce {ce:.4f}  top-1 {top1f:.3f}  top-3 {top3f:.3f}  "
        f"time median|err| {mae:.2f}s  "
        + "  ".join(f"{k}: {v:.2f}s" for k, v in by_class.items()))
    return {"ce": ce, "top1": top1f, "top3": top3f, "time_mae_s": mae, "by_class": by_class}


def tc_sensitivity(params: dict, ds: dict, log=print, limit: int = 4000) -> dict:
    """Одни и те же позиции, но контроль подставлен разный: время должно РАЗЛИЧАТЬСЯ."""
    n = int(ds.get("n") or 0)
    if not n:
        return {}
    idx = np.arange(min(n, limit))
    acc: dict[str, list[np.ndarray]] = {c: [] for c in PN.TIME_CLASSES}
    t_lim = math.log1p(MAX_TIME_S)
    # базовое время для класса: пуля 60с, блиц 300с, рапид 600с (реальные базы ~1+0/5+0/10+0)
    base_of = {"bullet": 60.0, "blitz": 300.0, "rapid": 600.0}
    for s in range(0, len(idx), 2048):
        j = idx[s:s + 2048]
        x = PN.encode_packed(ds["pieces"][j], ds["flags"][j])
        y = ds["y"][j].astype(np.int64)
        rows = np.arange(len(j))
        for name in PN.TIME_CLASSES:
            tc = np.tile(PN.encode_tc(name, base_of[name]), (len(j), 1))
            _, _, tl = OL.forward(params, x, tc)
            acc[name].append(np.expm1(np.clip(tl[rows, y], 0.0, t_lim)))
    out = {c: float(np.mean(np.concatenate(v))) for c, v in acc.items() if v}
    log("[tc] одно и то же положение, разный контроль -> среднее время: "
        + "  ".join(f"{k} {v:.2f}s" for k, v in out.items()))
    return out


def fit_time_scale(params: dict, ds: dict, lo: float = 0.5, hi: float = 2.0,
                   log=print) -> dict:
    """v3.26: множитель на класс, чтобы СРЕДНЕЕ предсказанное время = среднему реальному.

    Голова времени учится MSE в log1p-пространстве, поэтому expm1(прогноз) — это
    скорее медиана, чем среднее (всегда чуть ниже).  Масштаб считается на валидации
    (новые партии) и кладётся в meta.time_scale; игра применяет его к time_s.
    """
    n = int(ds.get("n") or 0)
    if not n:
        return {}
    t_lim = math.log1p(MAX_TIME_S)
    pred_sums = {c: 0.0 for c in PN.TIME_CLASSES}
    true_sums = {c: 0.0 for c in PN.TIME_CLASSES}
    counts = {c: 0 for c in PN.TIME_CLASSES}
    for j, _lg, _v, tl in _chunks(params, ds, np.arange(n)):
        y = ds["y"][j].astype(np.int64)
        rows = np.arange(len(j))
        pred = np.expm1(np.clip(tl[rows, y], 0.0, t_lim))
        true = np.expm1(ds["t"][j])
        tc = ds["tc"][j]
        for i, name in enumerate(PN.TIME_CLASSES):
            m = tc[:, i] > 0.5
            if m.any():
                pred_sums[name] += float(pred[m].sum())
                true_sums[name] += float(true[m].sum())
                counts[name] += int(m.sum())
    out: dict[str, float] = {}
    for name in PN.TIME_CLASSES:
        if counts[name] and pred_sums[name] > 0:
            out[name] = round(float(np.clip(true_sums[name] / pred_sums[name], lo, hi)), 3)
    log("[scale] множители времени по контролю: "
        + "  ".join(f"{k} x{v:.2f}" for k, v in out.items()))
    return out


# --------------------------------------------------------------------------- training
def train_tc(params: dict, ds: dict, *, epochs: int, lr: float, batch: int, lam_v: float,
             lam_t: float, mix: float, seed: int, log=print) -> dict:
    """Дообучение: policy CE + value MSE + time MSE (вход головы времени зависит от tc)."""
    rng = np.random.default_rng(seed)
    n = int(ds["n"])
    # value target = mix * результат + (1 - mix) * собственная оценка сети (bootstrapping)
    v_net = predict_value(params, ds)
    v_tgt = (mix * ds["res"] + (1.0 - mix) * v_net).astype(np.float32)
    state = {k: (np.zeros_like(params[k]), np.zeros_like(params[k]))
             for k in OL.ALL_PARAM_NAMES if k in params}
    step = 0
    t0 = time.time()
    for ep in range(max(1, int(epochs))):
        order = rng.permutation(n)
        ce_s = tl_s = vl_s = 0.0
        nb = 0
        for i in range(0, n, batch):
            j = order[i:i + batch]
            x = PN.encode_packed(ds["pieces"][j], ds["flags"][j])
            loss, ce, vloss, tloss, grads = OL.loss_and_grads(
                params, x, ds["y"][j].astype(np.int64), v_tgt[j], ds["t"][j],
                lam_v=lam_v, lam_t=lam_t, tc=ds["tc"][j])
            step += 1
            OL._adam_step(params, grads, state, lr, step)
            ce_s += ce
            tl_s += tloss
            vl_s += vloss
            nb += 1
        log(f"[learn] эпоха {ep + 1}/{epochs}: ce {ce_s / max(1, nb):.3f} "
            f"value {vl_s / max(1, nb):.3f} time {tl_s / max(1, nb):.3f} "
            f"({time.time() - t0:.0f} с)")
    return {"seconds": time.time() - t0, "steps": step}


# --------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="v3.26: дообучение с контролем времени")
    ap.add_argument("--data", nargs="*", default=[], help="jsonl с PGN")
    ap.add_argument("--cache", default=None,
                    help="npz-кэш из tools/prepare_tc_dataset.py (быстрее, чем PGN)")
    ap.add_argument("--val-from", nargs="*", default=[],
                    help="файлы, из которых берётся валидация (новые партии)")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--base", default=str(HERE / "boardvlm" / "data" / "play_net.npz"),
                    help="веса, от которых дообучаем")
    ap.add_argument("--out", default=str(HERE / "out" / "play_net_tc.npz"))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lam-v", type=float, default=0.5)
    ap.add_argument("--lam-t", type=float, default=0.25)
    ap.add_argument("--mix", type=float, default=0.5)
    ap.add_argument("--max-positions", type=int, default=250000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-train", action="store_true", help="только замерить метрики")
    a = ap.parse_args(argv)

    log = print
    if a.cache:
        train_ds, val_ds = load_cache(a.cache, log=log)
    else:
        train_ds, val_ds = load_datasets(a.data, set(a.val_from), a.val_frac, a.seed,
                                         a.max_positions, log=log)
    if not train_ds.get("n"):
        log("[!] нет данных для обучения")
        return 1
    params = OL.load_params(a.base)
    has_tc = ("Wg" in params and "Wc" in params
              and float(np.abs(params["Wc"]).max()) > 0.0)
    log(f"[base] {a.base}: Wt0 {tuple(params['Wt0'].shape)}, "
        f"Wg {tuple(params['Wg'].shape)}, Wc {tuple(params['Wc'].shape)}, "
        f"контроль обучен: {'да' if has_tc else 'нет'}")

    before = evaluate(params, val_ds, log=log, tag="val до")
    sens_before = tc_sensitivity(params, val_ds, log=log)

    if a.no_train:
        return 0

    info = train_tc(params, train_ds, epochs=a.epochs, lr=a.lr, batch=a.batch,
                    lam_v=a.lam_v, lam_t=a.lam_t, mix=a.mix, seed=a.seed, log=log)
    after = evaluate(params, val_ds, log=log, tag="val после")
    sens_after = tc_sensitivity(params, val_ds, log=log)
    scale = fit_time_scale(params, val_ds, log=log)

    meta = {
        "version": "play-net-2",
        "n_games": int(train_ds.get("n_games") or 0) + int(val_ds.get("n_games") or 0),
        "val_top1": round(float(after.get("top1", 0.0)), 4),
        "val_top3": round(float(after.get("top3", 0.0)), 4),
        "val_ce": round(float(after.get("ce", 0.0)), 4),
        "val_ce_before": round(float(before.get("ce", 0.0)), 4),
        "time_mae_s": round(float(after.get("time_mae_s", 0.0)), 3),
        "tc_time": {k: round(v, 2) for k, v in sens_after.items()},
        "time_scale": scale,
        "tc_dim": PN.TC_DIM,
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "train_seconds": round(float(info.get("seconds", 0.0)), 1),
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    OL.save_params(params, out, meta)
    log(f"[saved] {out} ({out.stat().st_size // 1024} КБ)")
    log(f"[meta] {json.dumps(meta, ensure_ascii=False)}")
    log(f"[сравнение] ce {before.get('ce', 0):.4f} -> {after.get('ce', 0):.4f} | "
        f"top1 {before.get('top1', 0):.3f} -> {after.get('top1', 0):.3f} | "
        f"время по классам до {sens_before} после {sens_after}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
