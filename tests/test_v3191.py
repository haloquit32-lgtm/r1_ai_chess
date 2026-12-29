#!/usr/bin/env python3
"""Tests for v3.19.1 -- the idle loop costs nothing even when the screen is not frozen.

After v3.19 the engine stops and the polling backs off, but two things still burned CPU on a
board that was waiting for a move:

  * **any changed pixel was a change.**  `np.array_equal` compared 1.9 MB (0.43 ms a tick) and
    a cursor over the board or a clock ticking inside the crop sent the loop through
    `warp_board` (1.3 ms) + the checkerboard test + the square diff on EVERY poll.  A frame is
    now compared on a 1/8 grid (0.13 ms): a cursor is ~0.04 mean |difference|, a selection
    highlight ~0.4, a real move ~0.6 -- below `FRAME_NOISE` the picture is "the same";
  * **the periodic CNN check ran every 800 ms** whenever the frame differed at all (30 ms of
    CNN per call, 4 % of a core for a board that had not changed).  It is skipped when the
    straightened board is the picture the CNN read last time, and the interval doubles
    (800 -> 1600 -> 3200 -> 6400 ms) while it keeps finding nothing; a real move resets it.
  * the third idle tier: a board silent for 40 s is polled at 120 ms (was 60 ms for ever);
  * `state()` builds the FEN once a tick (`in_game` and the eval bar's "same position" key
    used to build it again).
"""
from __future__ import annotations

import os
import sys
import time

import chess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from boardvlm import live, synth  # noqa: E402
from test_pipeline import ENGINE  # noqa: E402
from test_v311 import QUAD, _info, _labels, _session  # noqa: E402

FEN_AFTER_E4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"


def _frame(fen=FEN_AFTER_E4, seed=3191):
    rng = np.random.default_rng(seed)
    return synth.Renderer().render(_labels(chess.Board(fen)), rng, aug=False)


def _noisy(frame: np.ndarray, size: int = 24) -> np.ndarray:
    """A cursor moved over the board: a few pixels really changed, the position did not."""
    out = frame.copy()
    out[400:400 + size, 400:400 + size] = 255
    return out


# --------------------------------------------------------------------------- 1. the noise gate
def test_frame_quiet_separates_noise_from_a_move():
    print("\n[v3.19.1] a cursor is not a change; a moved piece is")
    a = _frame()
    b = _frame(seed=7)                                     # a different render of the same board
    moved = _frame("rnbqkbnr/pppppppp/8/8/8/4P3/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
    other = _frame(chess.STARTING_FEN, seed=9)

    assert live.LiveSession._frame_quiet(a, a) is True
    assert live.LiveSession._frame_quiet(None, a) is False
    assert live.LiveSession._frame_quiet(a, np.zeros((10, 10, 3), np.uint8)) is False

    # noise: a cursor (a few pixels, even a bright one) is the same picture
    for size in (8, 24, 40):
        n = _noisy(a, size)
        assert live.LiveSession._frame_quiet(a, n) is True, size
    # ... and so is the same board rendered twice (antialiasing / compression noise)
    assert live.LiveSession._frame_quiet(a, b) is True

    # a real move (a piece on another square) is NOT quiet
    assert live.LiveSession._frame_quiet(a, moved) is False
    assert live.LiveSession._frame_quiet(a, other) is False

    # the numbers behind the threshold (v3.20: changed SAMPLES, not the mean over the frame)
    def changed(x, y):
        d = x[::8, ::8].astype(np.int16) - y[::8, ::8].astype(np.int16)
        return int((np.abs(d).max(axis=2) > live.LiveSession.FRAME_QUIET_DIFF).sum())

    cur, mv = changed(a, _noisy(a)), changed(a, other)
    assert cur < live.LiveSession.FRAME_QUIET_BLOCKS < mv, (cur, mv)
    print(f"   cursor {cur} < blocks {live.LiveSession.FRAME_QUIET_BLOCKS} < move {mv}")
    print("   identical / noise -> same picture; a moved piece -> a change")


def test_a_noise_frame_does_not_warp_the_board():
    print("\n[v3.19.1] step(): a noise frame skips the warp, the checkerboard test and the diff")
    a = _frame()
    sess = _session(a)
    sess.quad = np.array([[0, 0], [800, 0], [800, 800], [0, 800]], np.float32)
    sess.origin = (0, 0)
    sess.flipped = False
    sess._start_engine_worker = lambda board, status="": None
    try:
        sess.step()                                        # first frame
        warps = []
        orig = live.cv_board.warp_board

        def counting(*args, **kwargs):
            warps.append(1)
            return orig(*args, **kwargs)

        live.cv_board.warp_board = counting
        try:
            sess.grabber = live.SequenceGrabber([_noisy(a, 24), _noisy(a, 32)])
            sess.step()
            sess.step()
        finally:
            live.cv_board.warp_board = orig
        assert warps == [], f"a noise frame must not be warped ({len(warps)} warps)"

        # a real move IS warped
        live.cv_board.warp_board = counting
        try:
            sess.grabber = live.SequenceGrabber([_frame(chess.STARTING_FEN, seed=9)])
            sess.step()
        finally:
            live.cv_board.warp_board = orig
        assert warps, "a real change must still go through the warp"
    finally:
        sess.close()
    print("   noise: 0 warps; a moved piece: warped")


# --------------------------------------------------------------------------- 2. the CNN check
def test_cnn_check_backs_off_and_is_skipped_for_the_same_picture():
    print("\n[v3.19.1] the periodic CNN check: backoff x2, skipped when nothing changed")
    sess = _session(_frame())
    sess.quad = QUAD
    sess.last_warp = np.zeros((live.WARP, live.WARP, 3), np.uint8)
    sess.tracker.board = chess.Board(FEN_AFTER_E4)
    sess.cnn_check_ms = 800
    sess._cnn_iv_ms = 800.0
    sess._last_cnn_check = 0.0
    sess._cnn_check_warp = None
    try:
        warp = np.full((live.WARP, live.WARP, 3), 30, np.uint8)
        assert sess._cnn_check_due(warp) is True, "the first check is due"
        # the CNN read this picture and found nothing: the interval doubles
        sess._cnn_check_warp = warp
        sess._cnn_check_done(moved=False)
        assert sess._cnn_iv_ms == 1600.0, sess._cnn_iv_ms
        assert sess._cnn_check_due(warp) is False, "not due yet"
        sess._last_cnn_check = 0.0
        assert sess._cnn_check_due(warp) is False, "the same picture is never asked again"
        assert sess._last_cnn_check > 0.0, "the check was skipped and re-timed"

        # backoff stops at 8x
        for _ in range(5):
            sess._cnn_check_done(moved=False)
        assert sess._cnn_iv_ms == 6400.0, sess._cnn_iv_ms

        # a different picture: asked at once
        other = np.full((live.WARP, live.WARP, 3), 30, np.uint8)
        other[100:200, 100:200] = 200
        sess._last_cnn_check = 0.0
        assert sess._cnn_check_due(other) is True

        # the CNN found a move: the fast interval is back
        sess._cnn_check_done(moved=True)
        assert sess._cnn_iv_ms == 800.0, sess._cnn_iv_ms

        # a real position change resets the backoff too
        sess._cnn_iv_ms = 6400.0
        sess._note_board_change()
        assert sess._cnn_iv_ms == 800.0, sess._cnn_iv_ms
    finally:
        sess.close()
    print("   800 -> 1600 -> 3200 -> 6400 ms; the same picture is never re-read; a move -> 800 ms")


def test_cnn_check_disabled_stays_disabled():
    print("\n[v3.19.1] --cnn-check-ms 0: the periodic check is off, as before")
    sess = _session(_frame())
    sess.quad = QUAD
    sess.last_warp = np.zeros((live.WARP, live.WARP, 3), np.uint8)
    sess.tracker.board = chess.Board(FEN_AFTER_E4)
    sess.cnn_check_ms = 0
    sess._cnn_iv_ms = 0.0
    sess._last_cnn_check = 0.0
    try:
        assert sess._cnn_check_due(np.full((live.WARP, live.WARP, 3), 30, np.uint8)) is False
    finally:
        sess.close()
    print("   off stays off")


# --------------------------------------------------------------------------- 3. polling
def test_third_idle_tier():
    print("\n[v3.19.1] a board silent for 40 s is polled at 120 ms")
    sess = _session(_frame())
    sess.poll_ms = 20
    try:
        sess._idle_since = time.time() - 2.0
        assert sess.poll_delay_ms() == 35, sess.poll_delay_ms()
        sess._idle_since = time.time() - 10.0
        assert sess.poll_delay_ms() == 60, sess.poll_delay_ms()
        sess._idle_since = time.time() - 50.0
        assert sess.poll_delay_ms() == 120, sess.poll_delay_ms()
        # a custom --poll is never made faster than asked, and never slower than 8x it
        sess.poll_ms = 40
        sess._idle_since = time.time() - 50.0
        assert sess.poll_delay_ms() == 120, sess.poll_delay_ms()
        # --no-idle-poll: the fixed rate
        sess.idle_poll = False
        assert sess.poll_delay_ms() == 40, sess.poll_delay_ms()
    finally:
        sess.close()
    print("   20 -> 35 -> 60 -> 120 ms")


# --------------------------------------------------------------------------- 4. state()
def test_state_builds_the_fen_once():
    print("\n[v3.19.1] state(): one fen() a tick, the eval bar reuses it")
    rng = np.random.default_rng(3191)
    b = chess.Board(FEN_AFTER_E4)
    frame = synth.Renderer().render(_labels(b), rng, aug=False)
    sess = _session(frame)
    sess.frame = frame
    sess.board = b.copy()
    sess.tracker.board = b.copy()
    sess.quad = QUAD
    sess.origin = (0, 0)
    sess.flipped = False
    sess._start_engine_worker = lambda board, status="": None
    sess.gen = 1
    sess.q.put(("engine", 1, (b.copy(), _info(16, ["e7e5"], mpv=1))))
    sess._drain()
    try:
        fens, bfens = [], []
        orig, orig_bf = chess.Board.fen, chess.Board.board_fen

        def counting(self, *a, **k):
            fens.append(1)
            return orig(self, *a, **k)

        def counting_bf(self, *a, **k):
            bfens.append(1)
            return orig_bf(self, *a, **k)

        chess.Board.fen = counting
        chess.Board.board_fen = counting_bf
        try:
            st = sess.state()
        finally:
            chess.Board.fen = orig
            chess.Board.board_fen = orig_bf
        assert st["fen"] == b.fen(), st["fen"]
        assert st["in_game"] is True
        assert len(fens) == 1, f"state() built the FEN {len(fens)} times a tick"
        # fen() itself calls board_fen() once: a second call would be the old duplicate work
        assert len(bfens) <= 1, f"board_fen() was called {len(bfens)} times a tick"
        assert st["eval_bar"] is not None, st.get("eval_bar")

        # the initial position: not a game (no arrows), exactly as before
        sess.board = chess.Board()
        sess.tracker.board = sess.board.copy()
        st0 = sess.state()
        assert st0["in_game"] is False, st0["in_game"]
    finally:
        sess.close()
    print("   1 fen() a tick; the initial position is still 'not in a game'")


def test_cv2_overlay_skips_the_same_picture():
    print("\n[v3.19.1] the OpenCV overlay: the same picture is not copied and shown again")
    ov = object.__new__(live.Cv2Overlay)
    ov.title, ov.max_width, ov._sig, ov.closed = "t", 1100, None, False
    calls = []
    orig_show, orig_wait = live.cv2.imshow, live.cv2.waitKey
    live.cv2.imshow = lambda *a, **k: calls.append("show")
    live.cv2.waitKey = lambda *a, **k: -1
    try:
        frame = np.zeros((40, 40, 3), np.uint8)
        st = {"frame": frame, "quad": None, "origin": (0, 0), "boxes": [], "label": "your move: e4",
              "eval_bar": None, "flipped": False}
        ov.update(dict(st))
        ov.update(dict(st))
        ov.update(dict(st))
        assert calls == ["show"], calls
        st2 = dict(st)
        st2["label"] = "your move: Nf3"
        ov.update(st2)
        assert calls == ["show", "show"], calls
    finally:
        live.cv2.imshow, live.cv2.waitKey = orig_show, orig_wait
    print("   3 ticks of the same state -> 1 imshow; a new label -> shown again")


def _main() -> int:
    test_frame_quiet_separates_noise_from_a_move()
    test_a_noise_frame_does_not_warp_the_board()
    test_cnn_check_backs_off_and_is_skipped_for_the_same_picture()
    test_cnn_check_disabled_stays_disabled()
    test_third_idle_tier()
    test_state_builds_the_fen_once()
    test_cv2_overlay_skips_the_same_picture()
    print("\nV3.19.1 TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
