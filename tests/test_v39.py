#!/usr/bin/env python3
"""Tests for v3.9 -- the coach on screen and the threat map (hold M).

    * threat_map: squares attacked by the opponent, hanging pieces (undefended or attacked
      by a cheaper piece), the arrows attacker -> target and the text line
    * coach_lines: best move + eval + main line from the engine info, the check warning,
      "under attack" warning; no "nothing is under attack" noise
    * hotkeys.key_down: never raises; False on non-Windows / for 'off' / a bad key
    * LiveSession.state() carries "coach" and "threats" (threats only while the key is held)
    * the Tk overlay draws the coach panel and the threat tint/frames; the cv2 overlay
      tints the attacked squares
    * live.py --help lists --coach and --threat-key
"""
from __future__ import annotations

import os
import subprocess
import sys

import chess
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from boardvlm import coach, hotkeys, live  # noqa: E402
from boardvlm.cnn_vision import CnnVision  # noqa: E402
from test_pipeline import ENGINE  # noqa: E402

QUAD = np.array([[100, 50], [900, 50], [900, 850], [100, 850]], np.float32)
AFTER_E4_D5 = "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"


class Rec:
    def __init__(self):
        self.states = []
        self.closed = False

    def update(self, st):
        self.states.append(dict(st))

    def close(self):
        self.closed = True


def _session(**kw):
    kw.setdefault("tiles", 1)
    kw.setdefault("multipv", 1)
    kw.setdefault("movetime_ms", 100)
    kw.setdefault("poll_ms", 10)
    kw.setdefault("overlay", Rec())
    kw.setdefault("log", lambda *a: None)
    g = live.SequenceGrabber([np.zeros((64, 64, 3), np.uint8)])
    return live.LiveSession(g, CnnVision(), ENGINE, **kw)


def _info(pv, score=20, depth=14):
    return {"multipv": 1, "depth": depth, "pv": pv, "score_kind": "cp", "score": score}


# --------------------------------------------------------------------------- 1. threat map
def test_threat_map():
    print("\n[v3.9] карта угроз: клетки под атакой соперника, висящие фигуры, стрелки, текст")
    b = chess.Board(AFTER_E4_D5)
    tm = coach.threat_map(b, chess.WHITE)
    assert chess.E4 in tm["squares"] and chess.C4 in tm["squares"]      # d5 pawn attacks both
    assert chess.E4 in tm["squares"] and chess.A1 not in tm["squares"]  # a1 is not attacked
    hang = {h["square"]: h for h in tm["hanging"]}
    assert chess.E4 in hang, tm["hanging"]
    assert hang[chess.E4]["piece"] == "P" and hang[chess.E4]["defended"] is False
    assert hang[chess.E4]["attackers"] == [chess.D5]
    assert (chess.D5, chess.E4) in tm["arrows"]
    assert any("пешка e4" in line for line in tm["text"]), tm["text"]

    # a defended pawn attacked by a bishop is NOT hanging
    b2 = chess.Board("8/1b6/8/8/4P3/3P4/8/4K1k1 w - - 0 1")
    tm2 = coach.threat_map(b2, chess.WHITE)
    assert chess.E4 in tm2["squares"]
    assert all(h["square"] != chess.E4 for h in tm2["hanging"]), tm2["hanging"]
    # ... and an undefended one is
    b3 = chess.Board("8/1b6/8/8/4P3/8/8/4K1k1 w - - 0 1")
    hang3 = [h["square"] for h in coach.threat_map(b3, chess.WHITE)["hanging"]]
    assert chess.E4 in hang3

    # the most valuable piece comes first, the arrows are limited
    b4 = chess.Board("4k3/8/8/3p4/4N3/2P5/8/4K3 w - - 0 1")
    tm4 = coach.threat_map(b4, chess.WHITE, limit=1)
    assert tm4["hanging"] and tm4["hanging"][0]["square"] == chess.E4      # knight before pawn
    assert len(tm4["arrows"]) <= 1
    assert coach.threat_map(None)["squares"] == []
    print("   under attack:", len(tm["squares"]), "squares; hanging:",
          [(chess.square_name(h["square"]), h["piece"]) for h in tm["hanging"]])


# --------------------------------------------------------------------------- 2. coach lines
def test_coach_lines():
    print("\n[v3.9] тренер: лучший ход + оценка + вариант, шах, «под боем»")
    b = chess.Board(AFTER_E4_D5)
    lines = coach.coach_lines(b, _info(["e4d5", "d8d5"]), my_color=chess.WHITE)
    assert lines and "Лучший ход: exd5" in lines[0] and "+0.20" in lines[0] and "d14" in lines[0], lines
    assert any(l.startswith("Вариант:") and "Фxd5" in l for l in lines), lines
    assert any("Под боем: пешка e4" in l for l in lines), lines

    # no engine info -> no "best move" line, but the warnings still work
    b2 = chess.Board("4k3/8/8/8/8/8/4r3/4K3 w - - 0 1")
    l2 = coach.coach_lines(b2, None, my_color=chess.WHITE)
    assert l2 and "Шах" in l2[0], l2
    # v3.10: the king in check is reported once ("Шах!"), not twice as "под боем: король"
    assert not any("король" in x for x in l2), l2

    # nothing hangs and there is no info -> nothing to say about threats
    b3 = chess.Board("4k3/8/8/8/8/8/8/4K3 w - - 0 1")
    l3 = coach.coach_lines(b3, None, my_color=chess.WHITE)
    assert not any("Под боем" in x for x in l3), l3

    # mate: the panel says so
    b4 = chess.Board("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1")
    l4 = coach.coach_lines(b4, None, my_color=chess.BLACK)
    assert l4 and "Мат" in l4[0], l4
    assert coach.coach_lines(None) == []
    print("   ", lines[:3])


# --------------------------------------------------------------------------- 3. key probe
def test_key_down():
    print("\n[v3.9] key_down: не падает; вне Windows всегда False")
    assert hotkeys.key_down("M") in (True, False)
    assert hotkeys.key_down("off") is False
    assert hotkeys.key_down("bogus") is False
    assert hotkeys.key_down(None) is False
    if sys.platform != "win32":
        assert hotkeys.key_down("M") is False
        assert hotkeys.key_down("ctrl+m") is False


# --------------------------------------------------------------------------- 4. session state
def test_session_state():
    print("\n[v3.9] state(): coach всегда, threats только пока клавиша зажата")
    sess = _session()
    try:
        b = chess.Board(AFTER_E4_D5)
        sess.board = b
        sess.engine = {1: _info(["e4d5", "d8d5"])}
        sess.threat_probe = lambda key: False
        st = sess.state()
        assert st["coach"] and any("exd5" in x for x in st["coach"]), st["coach"]
        assert st["threats"] is None
        sess.threat_probe = lambda key: True
        st = sess.state()
        assert st["threats"] and chess.E4 in st["threats"]["squares"]
        assert st["threats"]["arrows"] and (chess.D5, chess.E4) in st["threats"]["arrows"]
        # coach=off hides the panel; threat key "off" disables the map
        sess2 = _session(coach=False, threat_key="off", threat_probe=lambda k: True)
        try:
            sess2.board = b
            st2 = sess2.state()
            assert st2["coach"] == [] and st2["threats"] is None
        finally:
            sess2.close()
        # the starting position is not a game: nothing is drawn
        sess.board = chess.Board()
        sess.threat_probe = lambda key: True
        st3 = sess.state()
        assert st3["coach"] == [] and st3["threats"] is None
    finally:
        sess.close()


# --------------------------------------------------------------------------- 5. overlays
class FakeCanvas:
    def __init__(self):
        self.items = []

    def create_polygon(self, *a, **k):
        self.items.append(("poly", k))

    def create_oval(self, *a, **k):
        self.items.append(("oval", k))

    def create_rectangle(self, *a, **k):
        self.items.append(("rect", k))

    def create_text(self, *a, **k):
        self.items.append(("text", k.get("text", "")))
        return len(self.items)

    def bbox(self, item):
        return (0, 0, 200, 100)

    def delete(self, *a):
        pass

    def tag_lower(self, *a):
        pass


def test_tk_overlay_draws():
    print("\n[v3.9] Tk-оверлей: панель тренера + красная карта угроз + стрелки угроз")
    ov = object.__new__(live.TkOverlay)
    ov.sw, ov.sh = 1920, 1080
    ov.canvas = FakeCanvas()
    ov._sig = None
    b = chess.Board(AFTER_E4_D5)
    tm = coach.threat_map(b, chess.WHITE)
    st = {"quad": QUAD, "origin": (0, 0), "flipped": False, "boxes": [],
          "label": "", "arrow_scale": 0.70, "eval_bar": None,
          "coach": ["Лучший ход: exd5   (+0.20, d14)"], "threats": tm}
    ov.update(st)
    kinds = [k for k, _ in ov.canvas.items]
    texts = [t for k, t in ov.canvas.items if k == "text"]
    assert "text" in kinds and any("ТРЕНЕР" in t for t in texts), texts
    assert any("Лучший ход: exd5" in t for t in texts), texts
    # v3.10: with the coach panel on, the threat caption is not drawn (its "Под боем" line
    # is in the panel); with the panel off the caption appears under the board
    assert not any("Под боем" in t for t in texts), texts
    ov3 = object.__new__(live.TkOverlay)
    ov3.sw, ov3.sh = 1920, 1080
    ov3.canvas = FakeCanvas()
    ov3._sig = None
    ov3.update(dict(st, coach=[]))
    texts3 = [t for k, t in ov3.canvas.items if k == "text"]
    assert any("Под боем" in t for t in texts3), texts3
    assert any(k == "poly" and d.get("stipple") == "gray25" for k, d in ov.canvas.items)
    assert any(k == "poly" and d.get("outline") == "#ff3c3c" for k, d in ov.canvas.items)
    # the same state again: the canvas is not redrawn
    n = len(ov.canvas.items)
    ov.update(dict(st))
    assert len(ov.canvas.items) == n
    # no threats -> no tint
    ov2 = object.__new__(live.TkOverlay)
    ov2.sw, ov2.sh = 1920, 1080
    ov2.canvas = FakeCanvas()
    ov2._sig = None
    ov2.update(dict(st, threats=None))
    assert not any(k == "poly" and d.get("stipple") == "gray25" for k, d in ov2.canvas.items)
    assert any(k == "text" and "ТРЕНЕР" in t for k, t in ov2.canvas.items)


def test_cv2_overlay_tints():
    print("\n[v3.9] cv2-оверлей: атакованные клетки краснеют")
    frame = np.full((900, 1400, 3), 60, np.uint8)
    b = chess.Board(AFTER_E4_D5)
    tm = coach.threat_map(b, chess.WHITE)
    out = live.Cv2Overlay._draw_threats(frame, tm, QUAD, False)
    cx, cy = live.square_center_screen(chess.E4, QUAD)
    px = out[int(cy), int(cx)]
    assert int(px[2]) > int(px[0]) + 40, px     # red channel (BGR) is clearly higher
    cx2, cy2 = live.square_center_screen(chess.A1, QUAD)
    px2 = out[int(cy2), int(cx2)]
    assert abs(int(px2[0]) - 60) < 10 and abs(int(px2[2]) - 60) < 10, px2
    # untouched input
    assert int(frame[int(cy), int(cx)][2]) == 60


# --------------------------------------------------------------------------- 6. CLI
def test_cli_flags():
    print("\n[v3.9] live.py --help: --coach и --threat-key")
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"      # the help text has Russian; Windows pipes are cp1252
    env["PYTHONUTF8"] = "1"
    out = subprocess.run([sys.executable, os.path.join(ROOT, "live.py"), "--help"],
                         capture_output=True, text=True, encoding="utf-8", errors="replace",
                         timeout=120, env=env).stdout
    assert "--coach" in out and "--threat-key" in out
    assert "M" in out and "threat map" in out


if __name__ == "__main__":
    test_threat_map()
    test_coach_lines()
    test_key_down()
    test_session_state()
    test_tk_overlay_draws()
    test_cv2_overlay_tints()
    test_cli_flags()
    print("\nV3.9 TESTS PASSED")
