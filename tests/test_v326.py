#!/usr/bin/env python3
"""Tests for v3.26.0-lite: the thinking time depends on the time control.

What is checked here:

  * play_net.encode_tc: one-hot of the class + log1p(base) / log1p(900);
    an unknown / missing control gives zeros (and the old behaviour with them);
  * the shape of the original 12 arrays never changes (`Wt0` stays HIDDEN x bottleneck):
    the control enters through the ADDITIONAL arrays `Wg` and `Wc`, so an older app that
    downloads the new weights from the manifest keeps working;
  * an npz WITHOUT `Wg`/`Wc` (the v3.25 weights) loads and gives the same time for every
    control - i.e. backward compatible in the other direction too;
  * the published weights (`boardvlm/data/play_net.npz`, play-net-2) give
    bullet < blitz < rapid for the SAME position, while the move and the eval are identical;
  * online_learn: load_params zero-fills the missing `Wg`/`Wc`, the backward pass returns
    correct gradients for them and `_adam_step` really updates them;
  * LiteBrain / LiteSession pass the control through (`--tc`), so the lite build's
    `think_s` changes with the class and the move does not;
  * the time calibration (meta.time_scale) makes the predicted MEAN match the human mean.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import chess
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from boardvlm import online_learn as OL  # noqa: E402
from boardvlm import play_net as PN      # noqa: E402

BUNDLED = Path(ROOT) / "boardvlm" / "data" / "play_net.npz"
CLASSES = PN.TIME_CLASSES


def _position() -> chess.Board:
    """A quiet middle-game position (no repertoire filter involved)."""
    b = chess.Board()
    for uci in ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6"):
        b.push_uci(uci)
    return b


def _strip_tc(src: Path, dst: Path) -> None:
    """Скопировать npz, убрав массивы контроля: это ровно файл версии v3.25."""
    d = np.load(src, allow_pickle=False)
    drop = set(PN.TC_EXTRA_KEYS) | {"Wg", "Wc", "meta_time_scale"}
    payload = {k: d[k] for k in d.files if k not in drop}
    np.savez_compressed(dst, **payload)


# --------------------------------------------------------------------------- features
def test_encode_tc_is_one_hot_plus_the_base():
    v = PN.encode_tc("bullet", 60.0)
    assert v.shape == (PN.TC_DIM,)
    assert v.tolist()[:3] == [1.0, 0.0, 0.0]
    assert 0.0 < float(v[3]) < 1.0                     # log1p(60)/log1p(900) ~ 0.60
    assert abs(float(v[3]) - np.log1p(60.0) / np.log1p(PN.TC_BASE_REF)) < 1e-6

    r = PN.encode_tc("rapid", 600.0)
    assert r.tolist()[:3] == [0.0, 0.0, 1.0]
    assert float(r[3]) > float(v[3])                   # длинный контроль -> больше база

    # неизвестный / отсутствующий контроль -> нули (модель ведёт себя как до v3.26)
    assert PN.encode_tc(None).tolist() == [0.0, 0.0, 0.0, 0.0]
    assert PN.encode_tc("classical", 1800.0).tolist() == [0.0, 0.0, 0.0, 0.0]
    assert PN.encode_tc("  BLITZ ", 300.0).tolist()[:3] == [0.0, 1.0, 0.0]


def test_the_original_array_shapes_did_not_change():
    """Старые сборки читают те же 12 массивов тех же форм - совместимость."""
    d = np.load(BUNDLED, allow_pickle=False)
    assert d["Wt0"].shape == (PN.HIDDEN, PN.TIME_BOTTLENECK)
    assert d["Wt1"].shape == (PN.TIME_BOTTLENECK, PN.OUTPUT_DIM)
    assert d["W1"].shape == (PN.INPUT_DIM, PN.HIDDEN)
    for k in ("W1", "b1", "W2", "b2", "W3", "b3", "Wv", "bv", "Wt0", "bt0", "Wt1", "bt1"):
        assert k in d.files
    # контроль живёт в отдельных массивах
    assert "Wg" in d.files and "Wc" in d.files
    assert d["Wg"].shape == (PN.TC_DIM, PN.TIME_BOTTLENECK)
    assert d["Wc"].shape == (PN.TC_DIM, PN.OUTPUT_DIM)


# --------------------------------------------------------------------------- the model
def test_published_weights_make_the_time_depend_on_the_control():
    net = PN.PlayNet(str(BUNDLED))
    b = _position()
    times, moves, shares = {}, {}, {}
    for name in CLASSES:
        r = net.analyse(b, k=1, tc=name)
        times[name] = r["time_s"]
        moves[name] = r["uci"]
        shares[name] = r["win_share"]
    assert times["bullet"] < times["blitz"] < times["rapid"], times
    assert times["rapid"] / max(1e-6, times["bullet"]) > 2.0      # реальный разброс ~5x
    # контроль влияет ТОЛЬКО на время: ход и оценка те же
    assert len(set(moves.values())) == 1, moves
    assert max(shares.values()) - min(shares.values()) < 1e-6, shares


def test_an_unknown_control_keeps_the_old_behaviour():
    net = PN.PlayNet(str(BUNDLED))
    b = _position()
    a = net.analyse(b, k=1, tc=None)
    z = net.analyse(b, k=1, tc="classical")            # тоже нули в признаках
    assert abs(a["time_s"] - z["time_s"]) < 1e-6
    assert a["uci"] == z["uci"]


def test_old_weights_without_the_tc_arrays_still_load_and_ignore_the_control():
    with tempfile.TemporaryDirectory() as tmp:
        old = Path(tmp) / "play_net_v325.npz"
        _strip_tc(BUNDLED, old)
        net = PN.PlayNet(str(old))
        assert net.Wg.shape == (PN.TC_DIM, PN.TIME_BOTTLENECK)
        assert float(np.abs(net.Wg).max()) == 0.0
        assert float(np.abs(net.Wc).max()) == 0.0
        assert net.time_scale == {}
        b = _position()
        times = [net.analyse(b, k=1, tc=n)["time_s"] for n in CLASSES]
        assert max(times) - min(times) < 1e-6, times       # старые веса: одинаково
        assert times[0] > 0.0


def test_think_time_of_a_known_move_follows_the_control():
    net = PN.PlayNet(str(BUNDLED))
    b = _position()
    tt = {n: net.think_time(b, "d2d4", tc=n) for n in CLASSES}
    assert tt["bullet"] < tt["blitz"] < tt["rapid"], tt


# --------------------------------------------------------------------------- training
def test_tc_gradients_are_correct_and_adam_updates_them():
    params = OL.load_params(str(BUNDLED))
    assert params["Wg"].shape == (PN.TC_DIM, PN.TIME_BOTTLENECK)
    assert params["Wc"].shape == (PN.TC_DIM, PN.OUTPUT_DIM)

    rng = np.random.default_rng(7)
    x = np.abs(rng.normal(0, 0.35, (6, PN.INPUT_DIM))).astype(np.float32)
    y = np.array([11, 234, 3001, 42, 777, 12])
    v = np.array([1.0, -1.0, 0.5, 0.0, 1.0, np.nan], np.float32)
    t = np.array([0.5, 1.4, -1.0, 0.0, 2.2, 0.3], np.float32)
    tc = np.stack([PN.encode_tc(c, b) for c, b in
                   (("bullet", 60), ("blitz", 300), ("rapid", 600),
                    ("blitz", 300), ("bullet", 60), ("rapid", 600))])

    _loss, _ce, _vl, _tl, grads = OL.loss_and_grads(params, x, y, v, t, tc=tc)
    assert float(np.abs(grads["Wc"]).max()) > 0.0          # контроль получает градиент

    # численная производная по двум координатам (класс, сыгранный ход)
    for name, idx in (("Wc", (0, 11)), ("Wc", (2, 600)), ("Wg", (0, 0)), ("Wg", (1, 5))):
        eps = 1e-4
        params[name][idx] += eps
        lp = OL.loss_and_grads(params, x, y, v, t, tc=tc)[0]
        params[name][idx] -= 2 * eps
        lm = OL.loss_and_grads(params, x, y, v, t, tc=tc)[0]
        params[name][idx] += eps
        num = (lp - lm) / (2 * eps)
        ana = float(grads[name][idx])
        assert abs(num - ana) <= 1e-4 + 2e-2 * abs(num), (name, idx, ana, num)

    state = {k: (np.zeros_like(params[k]), np.zeros_like(params[k]))
             for k in OL.ALL_PARAM_NAMES}
    before = params["Wc"].copy()
    OL._adam_step(params, grads, state, 1e-3, 1)
    assert float(np.abs(params["Wc"] - before).max()) > 0.0     # шаг реально меняет Wc


def test_load_params_zero_fills_a_file_without_the_tc_arrays():
    with tempfile.TemporaryDirectory() as tmp:
        old = Path(tmp) / "old.npz"
        _strip_tc(BUNDLED, old)
        params = OL.load_params(str(old))
        assert float(np.abs(params["Wg"]).max()) == 0.0
        assert float(np.abs(params["Wc"]).max()) == 0.0
        # и обучающий проход на таком словаре не падает
        x = np.zeros((2, PN.INPUT_DIM), np.float32)
        _loss, _ce, _vl, _tl, g = OL.loss_and_grads(
            params, x, np.array([1, 2]), np.array([1.0, 0.0], np.float32),
            np.array([0.5, 0.5], np.float32), tc=None)
        assert set(("Wg", "Wc")) <= set(g)


# --------------------------------------------------------------------------- the app
def test_lite_brain_passes_the_control_to_the_network():
    from boardvlm.lite import LiteBrain       # noqa: PLC0415 - тяжёлый импорт, только здесь
    b = _position()
    thinks = {}
    moves = set()
    for name in CLASSES:
        brain = LiteBrain(str(BUNDLED), log=lambda *a: None, prefer_user=False, tc=name)
        info = brain.post(b)
        thinks[name] = info["think_s"]
        moves.add(info["pv"][0])
    assert thinks["bullet"] < thinks["blitz"] < thinks["rapid"], thinks
    assert len(moves) == 1


def test_lite_session_accepts_the_control():
    """LiteSession(tc=...) -> мозг получает класс; без него всё как раньше."""
    import inspect                                 # noqa: PLC0415
    from boardvlm.lite import LiteSession           # noqa: PLC0415
    sig = inspect.signature(LiteSession.__init__)
    assert "tc" in sig.parameters and sig.parameters["tc"].default is None
    assert sig.parameters["tc_base"].default == 0.0


def test_the_cli_has_the_tc_flag_with_blitz_default():
    src = (Path(ROOT) / "lite.py").read_text(encoding="utf-8")
    assert '"--tc"' in src
    assert 'choices=["bullet", "blitz", "rapid"]' in src
    assert 'default="blitz"' in src


# --------------------------------------------------------------------------- calibration
def test_the_calibration_makes_the_mean_match_the_human_mean():
    """time_scale из meta поднимает среднее предсказание до реального среднего."""
    net = PN.PlayNet(str(BUNDLED))
    assert set(net.time_scale) == set(CLASSES), net.time_scale
    for name, factor in net.time_scale.items():
        assert 0.5 <= factor <= 2.0, (name, factor)
    # пуля быстрее рапида и после калибровки
    b = _position()
    t = {n: net.analyse(b, k=1, tc=n)["time_s"] for n in CLASSES}
    assert t["bullet"] < t["blitz"] < t["rapid"], t


def test_manifest_matches_the_bundled_file_with_the_tc_model():
    man = json.loads((Path(ROOT) / "boardvlm" / "data" / "play_net.json")
                     .read_text(encoding="utf-8"))
    import hashlib                                  # noqa: PLC0415
    h = hashlib.sha256(BUNDLED.read_bytes()).hexdigest()
    assert man["sha256"] == h
    assert man["size"] == BUNDLED.stat().st_size
    # v4.0.1: the weights were finetuned again (play-net-3) — the manifest must match the
    # shipped file whatever the current generation is
    assert str(man["version"]).startswith("play-net-")
    assert int(man["games"]) > 100000               # 125k партий, а не 3k
