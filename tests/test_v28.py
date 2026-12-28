#!/usr/bin/env python3
"""Tests for v2.8: one sleek arrow for the best move, min-depth, CNN board sync, auto-play drag.

No real screen, no real mouse: the mouse is a recorder (`NullMouse`) and the frames are
synthetic or the bundled screenshots.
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

from boardvlm import cv_board, live, synth  # noqa: E402
from boardvlm.autoplay import NullMouse, drag_move  # noqa: E402
from boardvlm.cnn_vision import CnnVision  # noqa: E402
from test_pipeline import ENGINE  # noqa: E402

# the board occupies 800x800 at (100, 50) on a 1100x1000 screen
QUAD = np.array([[100, 50], [900, 50], [900, 850], [100, 850]], np.float32)
AFTER_E4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR"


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
    return live.LiveSession(live.SequenceGrabber([np.zeros((64, 64, 3), np.uint8)]),
                            CnnVision(), ENGINE, **kw)


def _info(depth, pv, mpv=1):
    return {"multipv": mpv, "depth": depth, "pv": pv, "score_kind": "cp", "score": 20}


def test_one_arrow_best_only():
    print("\n[v28] only ONE arrow - the best move - and it changes at once when the best move changes")
    sess = _session()
    b = chess.Board()
    try:
        sess.q.put(("engine", sess.gen, (b, _info(8, ["e2e4", "e7e5"]))))
        sess._drain()
        assert sess.arrows == [("e2e4", 0)], sess.arrows
        sess.q.put(("engine", sess.gen, (b, _info(9, ["d2d4", "d7d5"]))))
        sess._drain()
        assert sess.arrows == [("d2d4", 0)], sess.arrows
        st = sess.state()
        assert len(st["boxes"]) == 1 and st["boxes"][0]["uci"] == "d2d4", st["boxes"]
        assert st["arrows"] == ["d2d4"]
        print("   arrows = [e2e4] -> [d2d4], one box in the state")
    finally:
        sess.close()


def test_min_depth():
    print("\n[v28] --min-depth: a shallow best move is not shown; the first arrow is already reliable")
    sess = _session(min_depth=10)
    b = chess.Board()
    try:
        sess.q.put(("engine", sess.gen, (b, _info(5, ["e2e4"]))))
        sess._drain()
        assert sess.arrows == [] and not sess.engine, (sess.arrows, sess.engine)
        sess.q.put(("engine", sess.gen, (b, _info(10, ["g1f3"]))))
        sess._drain()
        assert sess.arrows == [("g1f3", 0)], sess.arrows
        # deeper is fine and replaces the move
        sess.q.put(("engine", sess.gen, (b, _info(14, ["e2e4"]))))
        sess._drain()
        assert sess.arrows == [("e2e4", 0)], sess.arrows
        print("   depth 5 hidden, depth 10 shown, depth 14 replaces it")
    finally:
        sess.close()


def test_sleek_arrow():
    print("\n[v28] the arrow: rounded tail, barbed head, gradient, dark outline, soft shadow")
    frame = np.full((1000, 1100, 3), 30, np.uint8)
    out = live.draw_sleek_arrow(frame, QUAD, "e2e4", (60, 190, 60))
    diff = np.abs(out.astype(np.int32) - frame.astype(np.int32)).sum(2) > 5
    n = int(diff.sum())
    assert 1500 < n < 80000, n
    g = live.arrow_geo("e2e4", QUAD)
    assert g is not None and g.L > 100 and g.hw > g.sw > 0
    c_from = live.square_center_screen(chess.E2, QUAD)
    c_to = live.square_center_screen(chess.E4, QUAD)
    # the tail is the centre of the from-square, the tip stops a little short of the to-square
    assert abs(g.p0[0] - c_from[0]) <= 1 and abs(g.p0[1] - c_from[1]) <= 1, (g.p0, c_from)
    assert abs(g.p1[0] - c_to[0]) <= 15 and abs(g.p1[1] - c_to[1]) <= 15, (g.p1, c_to)
    # gradient: the tip is lighter than the tail
    t0 = live.arrow_colours((60, 190, 60), 0.0)
    t1 = live.arrow_colours((60, 190, 60), 1.0)
    assert sum(t1) > sum(t0) and t1[1] > 190, (t0, t1)
    # nothing is drawn outside the board area (no stray pixels)
    ys, xs = np.nonzero(diff)
    assert xs.min() > 150 and xs.max() < 900 and ys.min() > 50 and ys.max() < 850, \
        (xs.min(), xs.max(), ys.min(), ys.max())
    # the tip is wide (the head), the shaft is narrow
    mid = live.arrow_geo("e2e4", QUAD).shaft_end + (g.p0 - live.arrow_geo("e2e4", QUAD).shaft_end) * 0.5
    row = out[int(mid[1]), :, :].astype(np.int32)
    green = (row[:, 1] - np.maximum(row[:, 0], row[:, 2])) > 25
    assert 8 <= int(green.sum()) <= 3 * int(2 * g.sw) + 12, int(green.sum())

    # the Tk path: a fake canvas records the shaft polygon, the tail circle and the head
    # (v3.7: the arrow is a flat solid shape - one colour, no gradient slices)
    class FakeCanvas:
        def __init__(self):
            self.items = []

        def create_polygon(self, *a, **k):
            self.items.append(("poly", len(a), k.get("fill")))

        def create_oval(self, *a, **k):
            self.items.append(("oval", len(a), k.get("fill")))

    c = FakeCanvas()
    live.draw_sleek_arrow_tk(c, QUAD, (0, 0), "e2e4", (60, 190, 60))
    assert [it[0] for it in c.items] == ["poly", "oval", "poly"], c.items
    fills = [it[2] for it in c.items if it[2]]
    assert set(fills) == {"#3cbe3c"}, fills               # one flat colour
    print(f"   {n} px drawn, tail at {tuple(int(v) for v in g.p0)}, tip at {tuple(int(v) for v in g.p1)}, "
          f"{len(c.items)} Tk items")


def test_drag_move_events():
    print("\n[v28] auto-play mouse: move -> press -> smooth drag -> release")
    m = NullMouse()
    ok = drag_move(m, (100, 200), (300, 400), steps=8, step_ms=0, hold_ms=0, pre_ms=0)
    assert ok
    ev = m.events
    assert ev[0] == ("move", 100, 200) and ev[1] == ("down",) and ev[-1] == ("up",), ev[:3] + ev[-2:]
    moves = [e for e in ev if e[0] == "move"]
    assert len(moves) == 1 + 8 and moves[-1] == ("move", 300, 400), moves[-1]
    downs = [i for i, e in enumerate(ev) if e[0] == "down"]
    ups = [i for i, e in enumerate(ev) if e[0] == "up"]
    assert len(downs) == 1 and len(ups) == 1 and downs[0] < ups[0]
    assert drag_move(None, (0, 0), (1, 1)) is False

    # the button is released even when the drag fails in the middle
    class Boom(NullMouse):
        def move_to(self, x, y):
            if x > 150:
                raise RuntimeError("cursor blocked")
            super().move_to(x, y)

    b = Boom()
    try:
        drag_move(b, (100, 100), (200, 200), steps=4, step_ms=0, hold_ms=0, pre_ms=0)
    except RuntimeError:
        pass
    assert b.events[-1] == ("up",), b.events[-3:]
    print(f"   {len(ev)} events, button released on error")


def test_play_drag_best_move():
    print("\n[v28] --play: the mouse drags the best move on the player's turn, once per position")
    m = NullMouse()
    logs = []
    sess = _session(play=True, play_mouse=m, play_depth=10, play_delay_ms=0,
                    log=lambda *a: logs.append(" ".join(str(x) for x in a)))
    try:
        sess.board = chess.Board()
        sess.quad = QUAD
        sess.origin = (0, 0)
        sess.engine = {1: _info(14, ["g1f3", "g8f6"])}
        sess._eng_first_at = time.time() - 1.0
        sess._play_move()
        assert any(e[0] == "down" for e in m.events) and m.events[-1] == ("up",), m.events
        assert m.events[0] == ("move",) + live.square_center_screen(chess.G1, QUAD), m.events[0]
        last_move = [e for e in m.events if e[0] == "move"][-1]
        assert last_move == ("move",) + live.square_center_screen(chess.F3, QUAD), last_move
        # the same position is not dragged twice
        n = len(m.events)
        sess._play_move()
        assert len(m.events) == n
        # too shallow -> no drag
        sess2 = _session(play=True, play_mouse=NullMouse(), play_depth=18, play_delay_ms=0)
        sess2.board = chess.Board()
        sess2.quad = QUAD
        sess2.engine = {1: _info(12, ["e2e4"])}
        sess2._eng_first_at = time.time() - 1.0
        sess2._play_move()
        assert sess2.play_mouse.events == []
        # opponent's turn -> no drag
        sess2.board.push_san("e4")
        sess2.engine = {1: _info(20, ["e7e5"])}
        sess2._play_move()
        assert sess2.play_mouse.events == []
        sess2.close()
        # dry run: logged, but the mouse is not touched
        m2 = NullMouse()
        sess3 = _session(play=True, play_mouse=m2, play_depth=10, play_delay_ms=0, play_dry_run=True,
                         log=lambda *a: logs.append(" ".join(str(x) for x in a)))
        sess3.board = chess.Board()
        sess3.quad = QUAD
        sess3.engine = {1: _info(14, ["d2d4"])}
        sess3._eng_first_at = time.time() - 1.0
        sess3._play_move()
        assert m2.events == []
        sess3.close()
        assert any("would drag d4" in ln for ln in logs), logs[-3:]
        print("   dragged g1->f3, once; shallow/opponent/dry-run do not move the mouse")
    finally:
        sess.close()


def _canvas(labels, rng, r, hl=None):
    img = r.render(labels, rng, aug=False, hl=hl)
    c = np.full((1000, 1100, 3), 40, np.uint8)
    c[50:850, 100:900] = img
    return c


def test_cnn_sync_ignores_highlight_only_change():
    print("\n[v28] CNN sync: a highlight-only change is NOT a move (board stays, no restart)")
    rng = np.random.default_rng(5)
    r = synth.Renderer()
    b = chess.Board()
    b.push_san("e4")
    lab = synth.board_to_labels(b)
    plain = r.render(lab, rng, aug=False)
    tinted = r.render(lab, rng, aug=False, hl=[(6, 4), (4, 4)])
    assert not np.array_equal(plain, tinted)
    sess = _session()
    started = []
    sess._start_engine_worker = lambda board, status="": started.append(status)
    try:
        sess.tracker.board = b.copy()
        handled, moved = sess._cnn_sync(tinted, allow_reset=False)
        assert handled and not moved and started == [], (handled, moved, started)
        assert sess.tracker.board.board_fen() == b.board_fen()
        print("   same pieces, new highlight -> handled=True, moved=False, engine not restarted")
    finally:
        sess.close()


def test_cnn_sync_real_move():
    print("\n[v28] CNN sync: a real move in a real screenshot is applied without a VLM/worker")
    img = cv2.imread(os.path.join(HERE, "data", "rochess_e4.jpg"))
    warp = cv_board.find_board(img)["warped"]
    sess = _session()
    started = []
    sess._start_engine_worker = lambda board, status="": started.append((board.fen(), status))
    try:
        sess.tracker.board = chess.Board()
        handled, moved = sess._cnn_sync(warp, allow_reset=False)
        assert handled and moved and len(started) == 1, (handled, moved, started)
        assert sess.tracker.board.board_fen() == AFTER_E4, sess.tracker.board.fen()
        assert sess.tracker.board.turn == chess.BLACK
        handled, moved = sess._cnn_sync(warp, allow_reset=False)
        assert handled and not moved and len(started) == 1
        print(f"   e2e4 applied: {started[0][1]}")
    finally:
        sess.close()


def test_live_highlight_only_no_restart():
    print("\n[v28] live step: highlight moved, pieces did not -> no recognition, no arrow reset")
    rng = np.random.default_rng(9)
    r = synth.Renderer()
    b = chess.Board()
    b.push_san("e4")
    lab = synth.board_to_labels(b)
    f1 = _canvas(lab, rng, r, hl=[(6, 4), (4, 4)])
    f2 = _canvas(lab, rng, r, hl=[(6, 0), (4, 0)])      # the highlight jumped to a2/a4, no piece moved
    sess = _session(settle_ms=0)
    try:
        sess.grabber.frames = [f1]
        sess.grabber.i = 0
        sess.step()                 # first frame: recognised once
        assert sess.wait_idle(30)
        assert sess.board is not None and sess.board.board_fen() == AFTER_E4, sess.board.fen() if sess.board else None
        n0 = sess.stats["recognitions"]
        sess.grabber.frames = [f2, f2]
        sess.grabber.i = 0
        sess.step()                 # the highlight changed
        sess.step()
        assert sess.stats["recognitions"] == n0, (sess.stats, "a highlight change started a worker")
        assert sess.board.board_fen() == AFTER_E4, sess.board.fen()
        print("   recognition not restarted, board unchanged")
    finally:
        sess.close()


def main() -> int:
    for fn in (test_one_arrow_best_only, test_min_depth, test_sleek_arrow, test_drag_move_events,
               test_play_drag_best_move, test_cnn_sync_ignores_highlight_only_change,
               test_cnn_sync_real_move, test_live_highlight_only_no_restart):
        fn()
    print("\nV2.8 TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
