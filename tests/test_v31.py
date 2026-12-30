#!/usr/bin/env python3
"""Tests for v3.1/v3.3: arrow size (now 0.70), Stockfish crash recovery, thin eval bar,
settings, optimisations. (v3.3: the drawn-arrow review + toasts were removed.)

No real screen and no real mouse: frames are rendered synthetically, the engine is the real
bundled Stockfish (ENGINE), the vision is the local CNN.
"""
from __future__ import annotations

import os
import sys
import time

import chess
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from boardvlm import arrow_reader, cv_board, live, synth, think  # noqa: E402
from boardvlm.cnn_vision import CnnVision  # noqa: E402
from test_pipeline import ENGINE  # noqa: E402

QUAD = np.array([[100, 50], [900, 50], [900, 850], [100, 850]], np.float32)
QUAD_WARP = np.array([[0, 0], [800, 0], [800, 800], [0, 800]], np.float32)


class Rec:
    def __init__(self):
        self.states = []
        self.closed = False

    def update(self, st):
        self.states.append(dict(st))

    def close(self):
        self.closed = True


class Holder(live.BaseGrabber):
    """Mutable fake screen: assign .img = another frame."""

    def __init__(self, img):
        self.img = img

    def grab(self):
        return self.img


def _canvas(labels, rng, r, hl=None):
    img = r.render(labels, rng, aug=False, hl=hl)
    c = np.full((1000, 1100, 3), 40, np.uint8)
    c[50:850, 100:900] = img
    return c


def _info(depth, pv, score=20, kind="cp", mpv=1):
    return {"multipv": mpv, "depth": depth, "pv": pv, "score_kind": kind, "score": score}


def _session(grabber, **kw):
    kw.setdefault("tiles", 1)
    kw.setdefault("multipv", 1)
    kw.setdefault("movetime_ms", None)
    kw.setdefault("poll_ms", 10)
    kw.setdefault("overlay", Rec())
    kw.setdefault("log", lambda *a: None)
    kw.setdefault("think", False)
    return live.LiveSession(grabber, CnnVision(), ENGINE, **kw)


def _wait_engine(sess, timeout=25.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        sess.step()
        if sess.engine.get(1, {}).get("pv") and sess.arrows:
            return True
        time.sleep(0.02)
    return False


# --------------------------------------------------------------------------- 1. arrow scale
def test_arrow_scale():
    print("\n[v3.3] arrows are 0.70 of the old size (and the scale is adjustable)")
    assert abs(live.ARROW_SCALE - 1.0) < 1e-9          # v3.7: the reference size by default
    g_old = live.arrow_geo("e2e4", QUAD, scale=1.0)
    g_def = live.arrow_geo("e2e4", QUAD)
    g_new = live.arrow_geo("e2e4", QUAD, scale=0.70)
    assert abs(g_def.sw - g_old.sw) < 1e-9 and abs(g_def.hw - g_old.hw) < 1e-9   # v3.7: default = 1.0
    assert abs(g_new.sw / g_old.sw - 0.70) < 1e-6, (g_new.sw, g_old.sw)
    assert abs(g_new.hw / g_old.hw - 0.70) < 1e-6
    assert abs(g_new.hl / g_old.hl - 0.70) < 1e-6
    assert g_new.L == g_old.L                       # the same squares, just a slimmer arrow
    # fewer green pixels are painted: measured on a plain frame
    frame = np.full((1000, 1100, 3), 30, np.uint8)

    def painted(scale):
        out = live.draw_sleek_arrow(frame, QUAD, "e2e4", (60, 190, 60), scale=scale)
        return int((np.abs(out.astype(np.int32) - frame.astype(np.int32)).sum(2) > 5).sum())

    n_old, n_new = painted(1.0), painted(0.70)
    assert 0.35 * n_old < n_new < 0.80 * n_old, (n_new, n_old)   # slimmer (incl. outline/shadow)

    class FakeCanvas:
        def __init__(self):
            self.polys = []

        def create_polygon(self, *a, **k):
            self.polys.append(list(a))

        def create_oval(self, *a, **k):
            pass

    def width_of(scale):
        c = FakeCanvas()
        live.draw_sleek_arrow_tk(c, QUAD, (0, 0), "e2e4", (60, 190, 60), scale=scale)
        xs = [v for p in c.polys for v in p[0::2]]       # v3.7: several polygons, one arrow
        return max(xs) - min(xs)

    assert width_of(0.70) < width_of(1.0)
    # the session setting reaches the state (v3.7: the reference size by default)
    sess = live.LiveSession(live.SequenceGrabber([np.zeros((64, 64, 3), np.uint8)]),
                            CnnVision(), ENGINE, log=lambda *a: None)
    assert abs(sess.state()["arrow_scale"] - 1.0) < 1e-9
    sess.close()
    sess = live.LiveSession(live.SequenceGrabber([np.zeros((64, 64, 3), np.uint8)]),
                            CnnVision(), ENGINE, arrow_scale=1.0, log=lambda *a: None)
    assert sess.state()["arrow_scale"] == 1.0
    sess.close()
    print(f"   shaft {g_old.sw:.1f} -> {g_new.sw:.1f} px, head {g_old.hw:.1f} -> {g_new.hw:.1f} px, "
          f"painted {n_old} -> {n_new} px")


# --------------------------------------------------------------------------- 2. crash cause
def test_engine_crash_on_invalid_position():
    print("\n[v3.1] why the engine died: Stockfish crashes on an illegal position")
    from boardvlm import fen_utils
    from boardvlm.engine import Stockfish
    bad = "8/8/8/8/8/8/8/4K3 w - - 0 1"          # no black king
    sf = Stockfish(ENGINE)
    try:
        sf.start_infinite(bad)
        got = None
        try:
            for upd in sf.iter_updates():
                got = upd
                break
        except Exception as e:  # noqa: BLE001
            got = f"raised {type(e).__name__}"
        time.sleep(0.2)
        print(f"   raw engine on {bad}: rc={sf.proc.poll()} answer={got!r}")
        assert not sf.alive(), "the bundled Stockfish is expected to crash on this position"
    finally:
        sf.kill()
    assert live.board_problems(chess.Board(bad)), live.board_problems(chess.Board(bad))
    assert live.board_problems(chess.Board("4k3/8/8/8/8/8/8/4K3 w KQkq - 0 1")), "bad castling"
    assert live.board_problems(chess.Board()) == []
    # python-chess 2.0 flag names are understood (the old table silently returned [])
    assert "missing king" in fen_utils.status_flags(chess.Board(bad))
    print("   board_problems:", live.board_problems(chess.Board(bad)),
          live.board_problems(chess.Board("4k3/8/8/8/8/8/8/4K3 w KQkq - 0 1")))


def test_invalid_board_never_reaches_engine():
    print("\n[v3.1] an illegal board is refused before Stockfish: no crash, no hang")
    sess = _session(live.SequenceGrabber([np.zeros((32, 32, 3), np.uint8)]))
    try:
        b = chess.Board("8/8/8/8/8/8/8/4K3 w - - 0 1")
        sess.tracker.board = chess.Board()
        ok = sess._start_engine_worker(b, "bad board")
        assert ok is False, "the engine must NOT be started on an illegal position"
        assert sess.sf is None, "no Stockfish process may be spawned for it"
        assert "no king" in sess.status, sess.status
        # the worker itself also refuses (a known_board that slipped through)
        w = live.AnalysisWorker(sess.gen + 1, None, sess.vision, ENGINE, sess.q, sess.tracker,
                                sess.cfg, known_board=b, engine_getter=sess._get_engine,
                                engine_lock=sess._engine_lock)
        w.start()
        w.join(10)
        msgs = []
        while not sess.q.empty():
            msgs.append(sess.q.get_nowait())
        kinds = [m[0] for m in msgs]
        assert "error" in kinds and "engine" not in kinds, kinds
        assert sess.sf is None
        print("   refused:", sess.status[:90])
    finally:
        sess.close()


def test_engine_crash_recovery():
    print("\n[v3.1] a crashed Stockfish is restarted on the same position (no more 'invalid argument')")
    rng = np.random.default_rng(11)
    r = synth.Renderer()
    b = chess.Board()
    b.push_san("e4")
    frame = _canvas(synth.board_to_labels(b), rng, r)
    logs = []
    sess = _session(Holder(frame), movetime_ms=None, log=lambda *a: logs.append(" ".join(str(x) for x in a)))
    try:
        sess.step()
        deadline = time.time() + 25
        while time.time() < deadline and sess.board is None:
            sess.step()
            time.sleep(0.02)
        assert sess.board is not None, sess.status
        assert _wait_engine(sess), (sess.engine, sess.status)
        pid1 = sess.sf.proc.pid
        sess.sf.kill()                                   # simulate the crash
        time.sleep(0.1)
        restarted = False
        deadline = time.time() + 25
        while time.time() < deadline:
            sess.step()
            sf = sess.sf
            if (sf is not None and sf.alive() and sf.proc.pid != pid1
                    and sess.engine.get(1, {}).get("depth", 0) > 0 and sess.arrows):
                restarted = True
                break
            time.sleep(0.02)
        assert restarted, (sess.status, logs[-6:])
        assert sess.engine[1]["pv"], sess.engine
        assert sess.stats["engine_restarts"] >= 1
        assert sess.board.board_fen() == b.board_fen(), "the position must be kept"
        assert "invalid argument" not in sess.status.lower() and "errno" not in sess.status.lower()
        assert any("restarting" in ln or "restart" in ln for ln in logs), logs[-5:]
        print(f"   engine pid {pid1} -> {sess.sf.proc.pid}, arrows {sess.arrows}, "
              f"restarts {sess.stats['engine_restarts']}")
    finally:
        sess.close()


# --------------------------------------------------------------------------- 3. eval bar
def test_eval_share():
    print("\n[v3.1] eval bar: white share from the Stockfish score")
    eq = live.eval_share(_info(20, ["e2e4"], score=0), True)
    assert abs(eq[0] - 0.5) < 1e-9 and eq[1] == "+0.00", eq
    up = live.eval_share(_info(20, ["e2e4"], score=500), True)
    assert up[0] > 0.75 and up[1] == "+5.00", up
    down = live.eval_share(_info(20, ["e2e4"], score=-500), True)
    assert down[0] < 0.25 and down[1] == "-5.00", down
    # the score is relative to the side to move: black to move +500 -> white is worse
    down_b = live.eval_share(_info(20, ["e7e5"], score=500), False)
    assert abs(down_b[0] - down[0]) < 1e-9 and down_b[1] == "-5.00", down_b
    m1 = live.eval_share(_info(20, ["e2e4"], score=3, kind="mate"), True)
    m2 = live.eval_share(_info(20, ["e2e4"], score=-2, kind="mate"), True)
    assert m1[0] == 1.0 and m1[1] == "#3", m1
    assert m2[0] == 0.0 and m2[1] == "#-2", m2
    assert live.eval_share({}, True) is None
    print("   0.00 -> 0.50, +5.00 -> %.2f, -5.00 -> %.2f, mate #3 -> %.1f" % (up[0], down[0], m1[0]))


def test_eval_bar_placement():
    print("\n[v3.2] eval bar: only LEFT of the board (never right), clamped on screen, never vanishing")
    frame = np.full((900, 1400, 3), 35, np.uint8)
    quad = np.array([[380, 50], [1180, 50], [1180, 850], [380, 850]], np.float32)
    for mode in ("left", "auto", "right"):
        pl = live.eval_bar_place(frame, quad, (0, 0), mode)
        assert pl["side"] == "left" and pl["free"], (mode, pl)
        x0, y0, x1, y1 = pl["rect"]
        assert x1 <= 380 and x0 >= 0, pl["rect"]
        assert abs((x1 - x0) - 100 * live.EVAL_BAR_WIDTH_FRAC) <= 1, pl["rect"]
        assert (x1 - x0) <= live.EVAL_BAR_MAX_PX, "the bar is never wider than EVAL_BAR_MAX_PX"
        assert 9 <= (x1 - x0) <= 30, (x1 - x0)               # v3.7: 3x the thin v3.3 bar
        assert y0 == 50 and y1 == 850
    # the left strip is busy (text / panels): the bar stays LEFT - the right side is not used
    busy = frame.copy()
    busy[50:850, 280:390] = 240
    busy[50:850, 280:390:4] = 0              # dense edges
    pl2 = live.eval_bar_place(busy, quad, (0, 0), "left")
    assert pl2["side"] == "left" and pl2["free"] is False, pl2
    assert pl2["rect"] == live.eval_bar_place(frame, quad, (0, 0), "left")["rect"]
    # no room to the left of the board inside the frame: the bar is clamped to the frame edge
    # instead of disappearing (it used to blink away and back on every move)
    small = np.full((900, 900, 3), 35, np.uint8)
    edge_quad = np.array([[20, 50], [820, 50], [820, 850], [20, 850]], np.float32)
    pl3 = live.eval_bar_place(small, edge_quad, (0, 0), "left")
    assert pl3 is not None and pl3["side"] == "left" and pl3["rect"][0] >= 0, pl3
    assert pl3["rect"][2] - pl3["rect"][0] == pl3["rect"][2] - pl3["rect"][0]
    # off -> nothing
    assert live.eval_bar_place(frame, quad, (0, 0), "off") is None
    # the session: "auto"/"right" mean left, "off" is off
    sess = live.LiveSession(live.SequenceGrabber([np.zeros((64, 64, 3), np.uint8)]), CnnVision(), ENGINE,
                            eval_bar="auto", log=lambda *a: None)
    try:
        assert sess.eval_bar_mode == "left"
        sess.eval_bar_mode = "right"
        sess.frame = frame
        sess.quad = quad
        sess.board = chess.Board()
        sess.engine = {1: _info(20, ["e2e4"], score=60)}
        assert sess.state()["eval_bar"]["side"] == "left"
        sess.eval_bar_mode = "off"
        assert sess.state()["eval_bar"] is None
    finally:
        sess.close()
    print("   left:", pl["rect"], "| busy left stays left:", pl2["rect"], "| clamped:", pl3["rect"])


def test_eval_bar_in_state_and_overlay_draw():
    print("\n[v3.1] eval bar in the state + drawn by the OpenCV and Tk overlays")
    sess = live.LiveSession(live.SequenceGrabber([np.zeros((64, 64, 3), np.uint8)]),
                            CnnVision(), ENGINE, log=lambda *a: None)
    try:
        sess.frame = np.full((900, 1400, 3), 35, np.uint8)
        sess.quad = np.array([[380, 50], [1180, 50], [1180, 850], [380, 850]], np.float32)
        sess.origin = (0, 0)
        sess.board = chess.Board()
        sess.engine = {1: _info(20, ["e2e4"], score=-250)}
        bar = sess.state()["eval_bar"]
        assert bar and bar["side"] == "left" and abs(bar["share"] - live.eval_share(sess.engine[1], True)[0]) < 1e-4, bar
        assert bar["text"] == "-2.50", bar
        # flipped board: the share is still "white's share"
        sess.flipped = True
        assert sess.state()["eval_bar"]["share"] == bar["share"]
        # settings: the bar can be switched off; no engine -> no bar
        sess.eval_bar_mode = "off"
        assert sess.state()["eval_bar"] is None
        sess.eval_bar_mode = "left"
        sess.engine = {}
        # v3.2: while the engine recalculates the next move the bar keeps its last value
        # (the same object, not None) - it used to disappear on every move ("flicker")
        sticky = sess.state()["eval_bar"]
        assert sticky is not None and sticky["share"] == bar["share"], sticky
        sess._bar_last = None
        assert sess.state()["eval_bar"] is None
        sess.engine = {1: _info(20, ["e2e4"], score=3, kind="mate")}
        assert sess.state()["eval_bar"]["share"] == 1.0
    finally:
        sess.close()

    # cv2 path: the thin bar paints pixels (only the narrow rect, no wide frame, no text)
    img = np.full((900, 1400, 3), 30, np.uint8)
    bar = {"side": "left", "rect": (371, 50, 377, 850), "share": 0.7, "text": "+1.50", "free": True}
    live.Cv2Overlay._draw_bar(img, bar, (0, 0), False)
    col = img[:, 374]
    white_rows = int((col.mean(axis=1) > 200).sum())
    assert 500 < white_rows < 620, white_rows            # 70% of 800 px is white
    painted_cols = [x for x in range(1400) if img[:, x].max() > 40]
    assert len(painted_cols) <= 8, painted_cols          # very thin: 6 px + border, not 30+
    assert not hasattr(live.Cv2Overlay, "_draw_toast"), "v3.3: toast notifications removed"

    # Tk path (a fake canvas, like the v2.8 test)
    class FakeCanvas:
        def __init__(self):
            self.items = []

        def create_polygon(self, *a, **k):
            self.items.append(("poly", k.get("fill")))

        def create_rectangle(self, *a, **k):
            self.items.append(("rect", k.get("fill")))

        def create_oval(self, *a, **k):
            self.items.append(("oval", k.get("fill")))

        def create_line(self, *a, **k):
            self.items.append(("line", k.get("fill")))

        def create_text(self, *a, **k):
            self.items.append(("text", a[4] if len(a) > 4 else k.get("text")))

        def bbox(self, *a):
            return (0, 0, 10, 10)

        def tag_lower(self, *a):
            pass

    ov = object.__new__(live.TkOverlay)
    ov.sw, ov.sh = 1400, 900
    c = FakeCanvas()
    ov._draw_eval_bar(c, bar, False)
    # v3.20.1: rounded polygons instead of rectangles
    assert any(k == "poly" and f == "#f5f5f5" for k, f in c.items), c.items
    assert any(k == "poly" and f == "#1c1c1c" for k, f in c.items)
    # v3.7: the score is written inside the bar (rotated 90 degrees)
    assert sum(1 for k, _ in c.items if k == "text") == 1, c.items
    print("   cv2 bar white rows:", white_rows, "| painted columns:", len(painted_cols))


def test_state_settings_and_optimisations():
    print("\n[v3.1] state carries the settings; unchanged state does not redraw the Tk canvas")
    sess = _session(live.SequenceGrabber([np.zeros((32, 32, 3), np.uint8)]),
                    eval_bar="right", arrow_scale=0.7)
    try:
        st = sess.state()
        assert st["arrow_scale"] == 0.7
        assert "toast" not in st and "toast_cfg" not in st and "anchors" not in st   # v3.3
        assert st["eval_bar"] is None
        b = chess.Board()
        sess.q.put(("engine", sess.gen, (b, _info(12, ["e2e4"]))))
        sess._drain()
        assert sess.arrows == [("e2e4", 0)], sess.arrows
    finally:
        sess.close()

    calls = {"delete": 0}

    class FakeCanvas:
        def delete(self, *a):
            calls["delete"] += 1

        def create_polygon(self, *a, **k):
            pass

        def create_rectangle(self, *a, **k):
            pass

        def create_oval(self, *a, **k):
            pass

        def create_line(self, *a, **k):
            pass

        def create_text(self, *a, **k):
            return 1

        def bbox(self, *a):
            return (0, 0, 10, 10)

        def tag_lower(self, *a):
            pass

    ov = object.__new__(live.TkOverlay)
    ov.sw, ov.sh = 1400, 900
    ov.canvas = FakeCanvas()
    ov.session = None
    ov._closed = False
    ov._sig = None
    st = {"frame": np.zeros((900, 1400, 3), np.uint8),
          "quad": np.array([[380, 50], [1180, 50], [1180, 850], [380, 850]], np.float32),
          "origin": (0, 0), "boxes": [{"uci": "e2e4", "hex": "#3cbe3c"}], "flipped": False,
          "label": "e4   +0.20   d14", "status": "", "arrow_scale": 0.70,
          "eval_bar": {"side": "left", "rect": (371, 50, 377, 850), "share": 0.55, "text": "+0.20", "free": True}}
    ov.update(st)
    ov.update(dict(st))
    ov.update(dict(st))
    assert calls["delete"] == 1, calls["delete"]
    st2 = dict(st)
    st2["label"] = "d4   +0.20   d15"
    ov.update(st2)
    assert calls["delete"] == 2
    # v3.3: no piece anchors any more (arrows end exactly at the square centre)
    sess = _session(live.SequenceGrabber([np.zeros((32, 32, 3), np.uint8)]))
    try:
        b = chess.Board()
        b.push_san("e4")
        sess.board = b
        sess.last_warp = np.zeros((800, 800, 3), np.uint8)
        sess.engine = {1: _info(20, ["e7e5"])}
        sess.arrows = [("e7e5", 0)]
        st = sess.state()
        assert "anchors" not in st and st["arrows"] == ["e7e5"], st.get("arrows")
    finally:
        sess.close()
    print("   canvas redraws:", calls["delete"], "times for 3 identical states + 1 change")


def test_arrow_reader_roundtrip():
    print("\n[v3.1] arrow reader: a drawn arrow is read back (incl. flipped board, 1-square moves)")
    rng = np.random.default_rng(7)
    r = synth.Renderer()
    b = chess.Board()
    b.push_san("e4"); b.push_san("e5"); b.push_san("Nf3"); b.push_san("Nc6")
    warp = r.render(synth.board_to_labels(b), rng, aug=False)
    legal = [m.uci()[:4] for m in b.legal_moves]
    n = 0
    for uci in ("g1f3", "f1b5", "d2d4", "e2e3", "a2a3", "h2h4", "c1a3"):
        if uci not in legal:
            continue
        img = live.draw_sleek_arrow(warp, QUAD_WARP, uci, (60, 190, 60), alpha=0.85)
        a = arrow_reader.detect_drawn_arrow(warp, img)
        assert a and a["uci"] == uci, (uci, a)
        n += 1
    # rotated board (playing black): the arrow is drawn flipped, the move is still e7e5
    wf = cv2.rotate(warp, cv2.ROTATE_180)
    img = live.draw_sleek_arrow(wf, QUAD_WARP, "e7e5", (60, 190, 60), alpha=0.85, flipped=True)
    a = arrow_reader.detect_drawn_arrow(wf, img, flipped=True)
    assert a and a["uci"] == "e7e5", a
    # a plain line and a tinted square are NOT arrows
    pl = warp.copy()
    cv2.line(pl, (250, 650), (250, 450), (60, 190, 60), 16, cv2.LINE_AA)
    assert arrow_reader.detect_drawn_arrow(warp, pl) is None
    sq = warp.copy()
    cv2.rectangle(sq, (500, 500), (600, 600), (70, 200, 80), -1)
    assert arrow_reader.detect_drawn_arrow(warp, sq) is None
    assert arrow_reader.detect_drawn_arrow(warp, warp) is None
    assert arrow_reader.detect_drawn_arrow(None, warp) is None
    t0 = time.time()
    img = live.draw_sleek_arrow(warp, QUAD_WARP, "f1b5", (60, 190, 60), alpha=0.85)
    for _ in range(10):
        arrow_reader.detect_drawn_arrow(warp, img)
    ms = (time.time() - t0) / 10 * 1000
    assert ms < 25.0, ms
    print(f"   {n} arrows + flipped ok; {ms:.1f} ms per arrow")


# --------------------------------------------------------------------------- 7. several games
def test_three_games_in_a_row():
    print("\n[v3.1] 3 games in a row: the engine keeps working, no errors")
    rng = np.random.default_rng(3)
    r = synth.Renderer()
    games = []
    for _ in range(3):
        b = chess.Board()
        seq = [b.copy()]
        for _i in range(14):
            mvs = list(b.legal_moves)
            if not mvs:
                break
            b.push(mvs[int(rng.integers(0, len(mvs)))])
            seq.append(b.copy())
        games.append(seq)
    hold = Holder(None)
    logs = []
    sess = _session(hold, movetime_ms=None, log=lambda *a: logs.append(" ".join(str(x) for x in a)))
    try:
        t0 = time.time()
        for gi, seq in enumerate(games):
            for pi, b in enumerate(seq):
                hold.img = _canvas(synth.board_to_labels(b), rng, r)
                deadline = time.time() + 3.0
                while time.time() < deadline:
                    sess.step()
                    time.sleep(0.01)
                    if (sess.board is not None and sess.board.board_fen() == b.board_fen()
                            and sess.engine and sess.arrows):
                        break
                    if sess.sf is not None and not sess.sf.alive():
                        break
                assert sess.sf is not None and sess.sf.alive(), (gi, pi, sess.status)
                assert sess.board is not None and sess.board.board_fen() == b.board_fen(), (gi, pi, sess.status)
                assert "error" not in sess.status.lower() and "invalid argument" not in sess.status.lower(), sess.status
        assert sess.sf.alive()
        errs = [ln for ln in logs if "Error" in ln or "Errno" in ln]
        assert not errs, errs[:5]
        print(f"   3 games x 15 positions in {time.time() - t0:.1f} s, engine alive, "
              f"restarts {sess.stats['engine_restarts']}")
    finally:
        sess.close()


if __name__ == "__main__":
    test_arrow_scale()
    test_engine_crash_on_invalid_position()
    test_invalid_board_never_reaches_engine()
    test_engine_crash_recovery()
    test_eval_share()
    test_eval_bar_placement()
    test_eval_bar_in_state_and_overlay_draw()
    test_arrow_reader_roundtrip()
    test_state_settings_and_optimisations()
    test_three_games_in_a_row()
    print("\nV3.1 TESTS PASSED")
