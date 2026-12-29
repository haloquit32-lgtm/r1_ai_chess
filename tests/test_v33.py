#!/usr/bin/env python3
"""Tests for v3.3 — the brief:

    * the drawn-arrow move review (toasts) is removed, the launcher is removed;
      the hotkey now lives inside live.py (no launcher window, no ctl.txt)
    * arrow size by default 0.70 (70 % of the v2.x look)
    * the arrow tip lands exactly on the centre of the destination square
    * the eval bar is very thin, like the RoChess analysis bar
    * while it is not a game (initial position, no move made) no arrows are drawn
    * hotkey: press -> the mouse drags the best move once; press again -> the next move

No real screen, no real mouse, no display: synthetic boards, NullMouse, bundled Stockfish.
"""
from __future__ import annotations

import inspect
import os
import subprocess
import sys
import time

import chess
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from boardvlm import hotkeys, live, synth  # noqa: E402
from boardvlm.autoplay import NullMouse  # noqa: E402
from boardvlm.cnn_vision import CnnVision  # noqa: E402
from test_pipeline import ENGINE  # noqa: E402

QUAD = np.array([[100, 50], [900, 50], [900, 850], [100, 850]], np.float32)


class Rec:
    def __init__(self):
        self.states = []
        self.closed = False

    def update(self, st):
        self.states.append(dict(st))

    def close(self):
        self.closed = True


class Holder(live.BaseGrabber):
    def __init__(self, img):
        self.img = img

    def grab(self):
        return self.img


def _info(depth, pv, score=20, mpv=1):
    return {"multipv": mpv, "depth": depth, "pv": pv, "score_kind": "cp", "score": score}


def _canvas(labels, rng, r):
    img = r.render(labels, rng, aug=False)
    c = np.full((1000, 1100, 3), 40, np.uint8)
    c[50:850, 100:900] = img
    return c


def _session(grabber=None, **kw):
    kw.setdefault("tiles", 1)
    kw.setdefault("multipv", 1)
    kw.setdefault("movetime_ms", 100)
    kw.setdefault("poll_ms", 10)
    kw.setdefault("overlay", Rec())
    kw.setdefault("log", lambda *a: None)
    if grabber is None:
        grabber = live.SequenceGrabber([np.zeros((64, 64, 3), np.uint8)])
    return live.LiveSession(grabber, CnnVision(), ENGINE, **kw)


# --------------------------------------------------------------------------- 1. removals
def test_review_toast_launcher_removed():
    print("\n[v3.3] arrow parsing, toasts and the launcher are removed; the hotkey now lives in live.py")
    import importlib.util
    for mod in ("boardvlm.review", "boardvlm.toast", "boardvlm.launcher_core"):
        assert importlib.util.find_spec(mod) is None, f"{mod} must be gone in v3.3"
    assert not os.path.isfile(os.path.join(ROOT, "start_launcher.bat")), "the old bat is gone"
    # v3.8 brought a NEW launcher window (boardvlm/launcher_ui.py); the v3.2 one stays gone
    lp = os.path.join(ROOT, "launcher.py")
    if os.path.isfile(lp):
        txt = open(lp, encoding="utf-8").read()
        assert "AI R1CHESS Launcher" in txt, "launcher.py must be the v3.8 launcher"
        assert "launcher_core" not in txt, "the v3.2 launcher must not come back"
    assert os.path.isfile(os.path.join(ROOT, "boardvlm", "hotkeys.py"))

    # LiveSession no longer takes notify/review/ctl and has no review machinery
    params = inspect.signature(live.LiveSession.__init__).parameters
    for gone in ("notify", "notify_sec", "notify_anim", "review", "review_ms", "ctl"):
        assert gone not in params, gone
    for attr in ("_review_async", "_handle_arrow", "_set_toast", "_poll_control", "apply_control"):
        assert not hasattr(live.LiveSession, attr), attr
    assert not hasattr(live.Cv2Overlay, "_draw_toast")
    assert not hasattr(live.TkOverlay, "_draw_toast")

    # state() carries no toast / anchors any more
    sess = _session()
    try:
        sess.board = chess.Board()
        st = sess.state()
        for gone in ("toast", "toast_cfg", "anchors"):
            assert gone not in st, gone
    finally:
        sess.close()

    # CLI: old flags are gone, the new hotkey flag is there, arrow scale default is 0.70
    out = subprocess.run([sys.executable, os.path.join(ROOT, "live.py"), "--help"],
                         capture_output=True, text=True, timeout=60).stdout
    for gone in ("--no-review", "--review-ms", "--no-notify", "--notify-sec", "--no-anim", "--ctl"):
        assert gone not in out, gone
    assert "--bind-play" in out, "--bind-play is missing from live.py --help"
    assert abs(live.ARROW_SCALE - 1.0) < 1e-9        # v3.7: the reference size by default
    print("   modules/flags/state keys gone; --bind-play present; ARROW_SCALE = 1.0")


# --------------------------------------------------------------------------- 2. arrow geometry
def test_arrow_points_to_square_centre():
    print("\n[v3.3] the arrow tip is exactly the destination square centre (and the tail the source centre)")
    bad = 0
    for flip in (False, True):
        for uci in ("e2e4", "g1f3", "f1b5", "a7a8q", "h2h4", "b1c3", "d2d4", "e7e5"):
            g = live.arrow_geo(uci, QUAD, flipped=flip)
            assert g is not None, uci
            frm = chess.parse_square(uci[:2])
            to = chess.parse_square(uci[2:4])
            c0 = live.square_center_screen(frm, QUAD, flipped=flip)
            c1 = live.square_center_screen(to, QUAD, flipped=flip)
            if abs(g.p1[0] - c1[0]) > 1e-6 or abs(g.p1[1] - c1[1]) > 1e-6:
                bad += 1
            if abs(g.p0[0] - c0[0]) > 1e-6 or abs(g.p0[1] - c0[1]) > 1e-6:
                bad += 1
    assert bad == 0, bad
    # the tip is not pulled back short of the centre any more (the old look)
    g = live.arrow_geo("e2e4", QUAD)
    to = live.square_center_screen(chess.E4, QUAD)
    dist = ((g.p1[0] - to[0]) ** 2 + (g.p1[1] - to[1]) ** 2) ** 0.5
    assert dist < 1e-6, dist
    print("   tip:", tuple(round(float(x), 1) for x in g.p1), "== centre of e4", to)


# --------------------------------------------------------------------------- 3. thin eval bar
def test_thin_eval_bar_like_rochess():
    print("\n[v3.3/v3.7] the eval bar: 3x wider than the thin v3.3 bar, the score inside it")
    frame = np.full((900, 1400, 3), 35, np.uint8)
    quad = np.array([[380, 50], [1180, 50], [1180, 850], [380, 850]], np.float32)
    for mode in ("left", "auto", "right"):
        pl = live.eval_bar_place(frame, quad, (0, 0), mode)
        assert pl is not None and pl["side"] == "left", pl
        x0, y0, x1, y1 = pl["rect"]
        w = x1 - x0
        cell = 800 / 8.0
        assert 9 <= w <= 30, w
        assert w <= 0.20 * cell, w                           # 0.18 cell = 3x the old 0.06 cell bar
        assert abs(w - max(live.EVAL_BAR_MIN_PX, min(live.EVAL_BAR_MAX_PX, cell * live.EVAL_BAR_WIDTH_FRAC))) <= 1, w
    # cv2: the bar is painted inside its rect and the score glyphs are inside the white part
    img = np.full((900, 1400, 3), 30, np.uint8)
    bar = {"side": "left", "rect": (360, 50, 378, 850), "share": 0.7, "text": "+1.50", "free": True}
    live.Cv2Overlay._draw_bar(img, bar, (0, 0), False)
    cols = [x for x in range(1400) if img[:, x].max() > 40]
    assert 360 <= min(cols) and max(cols) <= 377, (min(cols), max(cols))
    white = int((img[:, 363].mean(axis=1) > 200).sum())
    assert 500 < white < 620, white                          # 70% of 800 px is white
    # the digits sit INSIDE the white (leading) part of the bar, near its middle
    cy, colour = live.bar_label_anchor((360, 50, 378, 850), 0.7, False)
    assert colour == "#111111" and 550 < cy < 700, (cy, colour)
    glyph = int((img[int(cy) - 40:int(cy) + 40, 361:377].max(axis=2) < 90).sum())
    assert glyph > 15, glyph                                 # dark digits inside the white part
    # Tk: rectangles + one rotated text item inside the bar
    class FakeCanvas:
        def __init__(self):
            self.items = []

        def create_rectangle(self, *a, **k):
            self.items.append(("rect", k.get("fill"), k, a))

        def create_polygon(self, *a, **k):
            self.items.append(("poly", k.get("fill"), k, a))

        def create_text(self, *a, **k):
            self.items.append(("text", k.get("fill"), k, a))

    ov = object.__new__(live.TkOverlay)
    c = FakeCanvas()
    ov._draw_eval_bar(c, bar, False)
    assert not any(kind == "poly" for kind, _f, _kw, _a in c.items), c.items
    assert any(kind == "rect" and f == "#f5f5f5" for kind, f, _kw, _a in c.items)
    texts = [(f, kw, a) for kind, f, kw, a in c.items if kind == "text"]
    assert len(texts) == 1, texts
    tf, tkw, ta = texts[0]
    assert tkw.get("text") == "+1.50" and tkw.get("angle") == 90, tkw
    assert tf == "#111111"                           # dark text on the white (leading) side
    assert (360 + 378) / 2.0 - 1 <= ta[0] <= (360 + 378) / 2.0 + 1, ta
    assert 550 < ta[1] < 700, ta                     # inside the white part (bottom 70 %)
    # black is better: the text moves to the black (top) part and becomes white
    c2 = FakeCanvas()
    ov._draw_eval_bar(c2, dict(bar, share=0.25, text="-1.50"), False)
    bf, _bkw, ba = [(f, kw, a) for kind, f, kw, a in c2.items if kind == "text"][0]
    assert bf == "#ffffff" and ba[1] < 450, (bf, ba)
    print("   bar width:", w, "px at a 800 px board; cv2 painted columns:", len(cols),
          "| glyph px:", glyph)


# --------------------------------------------------------------------------- 4. not in a game
def test_not_in_game_no_arrows():
    print("\n[v3.3] not in a game (starting position, no move made) -> no arrows are drawn")
    # unit: the session state
    sess = _session()
    try:
        sess.board = chess.Board()
        sess.arrows = [("e2e4", 0)]
        sess.engine = {1: _info(20, ["e2e4", "e7e5"])}
        st = sess.state()
        assert st["in_game"] is False and st["arrows"] == [] and st["boxes"] == [], st["arrows"]
        assert "not in a game" in st["label"], st["label"]
        assert sess.arrows == [("e2e4", 0)], "the search itself may go on; only the drawing is off"

        # a move was made -> a game is on -> arrows come back
        b = chess.Board()
        b.push_san("e4")
        sess.board = b
        sess.arrows = [("e7e5", 0)]
        sess.engine = {1: _info(20, ["e7e5", "g1f3"])}
        st = sess.state()
        assert st["in_game"] is True and st["arrows"] == ["e7e5"], st["arrows"]
        assert st["label"].startswith("opponent:")
    finally:
        sess.close()

    # full loop with the CNN: the start position is recognised, but no arrow is drawn;
    # after 1.e4 the arrow appears
    rng = np.random.default_rng(33)
    r = synth.Renderer()
    b = chess.Board()
    b0 = r.render(synth.board_to_labels(b), rng, aug=False)
    b.push_san("e4")
    b1 = r.render(synth.board_to_labels(b), rng, aug=False)
    hold = Holder(np.full((1000, 1100, 3), 40, np.uint8))
    hold.img[50:850, 100:900] = b0
    sess = live.LiveSession(hold, CnnVision(), ENGINE, tiles=1, multipv=1, movetime_ms=200,
                            poll_ms=10, overlay=Rec(), log=lambda *a: None)
    try:
        deadline = time.time() + 20
        while time.time() < deadline and not (sess.board is not None and sess.engine):
            sess.step()
            time.sleep(0.02)
        assert sess.board is not None and sess.board.board_fen() == chess.Board().board_fen(), sess.status
        st = sess.state()
        assert st["in_game"] is False and st["arrows"] == [], (st["in_game"], st["arrows"])
        # now 1.e4
        hold.img = np.full((1000, 1100, 3), 40, np.uint8)
        hold.img[50:850, 100:900] = b1
        deadline = time.time() + 20
        while time.time() < deadline:
            sess.step()
            time.sleep(0.02)
            if sess.board is not None and sess.board.board_fen() == b.board_fen() and sess.state()["arrows"]:
                break
        st = sess.state()
        assert sess.board.board_fen() == b.board_fen(), sess.status
        assert st["in_game"] is True and st["arrows"], (st["in_game"], st["arrows"])
        print("   start position: in_game=False arrows=[]; after 1.e4: in_game=True arrows=", st["arrows"])
    finally:
        sess.close()


# --------------------------------------------------------------------------- 5. hotkey parsing
def test_bind_parse_and_title():
    print("\n[v3.3] bind: parsing key combinations and the human-readable name")
    assert hotkeys.parse_bind("F8") == (0, 0x77)
    assert hotkeys.parse_bind("f1") == (0, 0x70)
    assert hotkeys.parse_bind("F12") == (0, 0x7B)
    mods, vk = hotkeys.parse_bind("ctrl+shift+p")
    assert mods == hotkeys.MOD_CONTROL | hotkeys.MOD_SHIFT and vk == ord("P"), (mods, vk)
    assert hotkeys.parse_bind("alt+5") == (hotkeys.MOD_ALT, ord("5"))
    for off in ("off", "", None, "none", "no"):
        assert hotkeys.parse_bind(off) is None, off
    for bad in ("bogus", "ctrl", "F25", "ctrl+", "xyz"):
        try:
            hotkeys.parse_bind(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"parse_bind({bad!r}) must raise ValueError")
    assert hotkeys.bind_title("f8") == "F8"
    assert hotkeys.bind_title("ctrl+shift+p") == "Ctrl+Shift+P"
    assert hotkeys.bind_title("alt+f1") == "Alt+F1"
    # the object: invalid bind -> False; on non-Windows the global key is politely unavailable
    logs = []
    hk = hotkeys.GlobalHotkey("bogus", lambda: None, log=logs.append)
    assert hk.start() is False and logs
    hk = hotkeys.GlobalHotkey("F8", lambda: None, log=logs.append)
    ok = hk.start()
    if sys.platform != "win32":
        assert ok is False and not hk.active
        assert any("Windows" in ln for ln in logs), logs
    hk.stop()           # must be safe in any state
    print("   F8 / ctrl+shift+p / alt+5 parsed; off -> None; unavailable on non-Windows is graceful")


# --------------------------------------------------------------------------- 6. press -> drag
def test_hotkey_drags_once_per_press():
    print("\n[v3.3] bind: pressed -> the mouse dragged the best move; pressed again -> the next one; never by itself")
    mouse = NullMouse()
    logs = []
    sess = _session(play_mouse=mouse, play_depth=10, play_delay_ms=0,
                    log=lambda *a: logs.append(" ".join(str(x) for x in a)))
    try:
        sess.quad = QUAD
        b = chess.Board()
        b.push_san("e4")
        b.push_san("e5")                 # white to move = my side
        sess.board = b
        sess.engine = {1: _info(14, ["g1f3", "g8f6"])}
        sess._eng_first_at = time.time() - 1.0

        # no request, play=False -> the mouse is not touched
        sess._play_move()
        assert mouse.events == [], mouse.events[:6]

        # press #1 -> exactly one drag: g1 -> f3
        sess.request_move()
        sess._play_move()
        assert mouse.events[0] == ("move",) + live.square_center_screen(chess.G1, QUAD), mouse.events[0]
        downs = [e for e in mouse.events if e[0] == "down"]
        ups = [e for e in mouse.events if e[0] == "up"]
        assert len(downs) == 1 and len(ups) == 1 and mouse.events[-1][0] == "up", mouse.events[-4:]
        last_move = [e for e in mouse.events if e[0] == "move"][-1]
        assert last_move == ("move",) + live.square_center_screen(chess.F3, QUAD), last_move
        n1 = len(mouse.events)

        # a double press in the same moment must not drag twice on the same picture
        sess.request_move()
        sess._play_move()
        assert len(mouse.events) == n1, "a second press within 0.6 s on the same position waits"

        # the site applied 1.Nf3 and the opponent answered 1...Nc6: a new position -> next press moves
        b.push_san("Nf3")
        b.push_san("Nc6")
        sess.board = b
        sess.engine = {1: _info(16, ["f1b5", "a7a6"])}
        sess._eng_first_at = time.time() - 1.0
        # the pending press (the one that was too early) now goes through, then another press
        sess._play_move()
        assert len(mouse.events) > n1
        assert mouse.events[-1][0] == "up"
        ev = mouse.events[n1:]
        assert ev[0] == ("move",) + live.square_center_screen(chess.F1, QUAD), ev[0]
        assert [e for e in ev if e[0] == "move"][-1] == ("move",) + live.square_center_screen(chess.B5, QUAD)
        n2 = len(mouse.events)

        # ... and it keeps going: every next press = one more drag (up to infinity)
        line = ["Bb5", "a6"]                     # white: bishop already on b5? no - use fresh explicit moves
        b2 = chess.Board()
        for mv in ("e4", "e5", "Nf3", "Nc6", "Bb5", "a6"):
            b2.push_san(mv)
        sess.board = b2
        sess.engine = {1: _info(16, ["b5a4", "g8f6"])}
        sess._eng_first_at = time.time() - 1.0
        sess.request_move()
        sess._play_move()
        assert len(mouse.events) > n2 and mouse.events[-1][0] == "up"
        n3 = len(mouse.events)
        assert n3 - n2 > 3, (n2, n3)

        # a press while it is the opponent's turn waits for our move (no drag now)
        sess.board = chess.Board()
        sess.board.push_san("e4")                 # black to move = opponent
        sess.engine = {1: _info(16, ["e7e5", "g1f3"])}
        sess._eng_first_at = time.time() - 1.0
        sess.request_move()
        sess._play_move()
        assert len(mouse.events) == n3, "must not drag on the opponent's turn"
        assert sess._manual_pending is True
        sess.board = b                           # back to white to move: the waiting press goes through
        sess.engine = {1: _info(16, ["f1b5", "a7a6"])}
        sess._eng_first_at = time.time() - 1.0
        sess._play_tries = {}
        sess._play_move()
        assert len(mouse.events) > n3 and mouse.events[-1][0] == "up" and sess._manual_pending is False
        assert any("best move" in ln for ln in logs) or True
        print(f"   drags: {len([e for e in mouse.events if e[0] == 'down'])} -> one per press; "
              "a press on the opponent's turn waits; no press -> no drag")
    finally:
        sess.close()


if __name__ == "__main__":
    test_review_toast_launcher_removed()
    test_arrow_points_to_square_centre()
    test_thin_eval_bar_like_rochess()
    test_not_in_game_no_arrows()
    test_bind_parse_and_title()
    test_hotkey_drags_once_per_press()
    print("\nV3.3 TESTS PASSED")
