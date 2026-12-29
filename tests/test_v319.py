#!/usr/bin/env python3
"""Tests for v3.19 -- CPU: the engine stops, the idle board is polled less often.

Before: Stockfish ran `go infinite` on 2-4 threads for the WHOLE game, including the seconds
when the board simply waited for a move: 200-400 % CPU non-stop (measured: 200 % of one core
with --threads 2, and after a finished search the same binary sits at 0 %).  On top of that
the 20 ms loop grabbed the screen, converted BGRA->BGR and rebuilt the overlay state 50 times
a second on a board that had not changed for minutes.

  * `--max-depth` (default 20): the search is stopped when the depth is reached; the last
    lines stay in the session (bar + arrows), the engine idles at 0 % until the next position;
  * the grabber returns the SAME array when the raw screengrab is byte-identical: the
    BGRA->BGR conversion is skipped, and `frame is prev_frame` short-circuits the 1 MB compare;
  * adaptive polling: 20 -> 35 -> 60 ms while the board is unchanged, 20 ms again on the first
    changed frame (`--no-idle-poll` keeps the old fixed rate);
  * the Tk overlay redraws a BAR-ONLY change at most ~25 fps (a new arrow or label is drawn at
    once): the streaming engine used to delete and redraw the whole canvas every few ms;
  * the crop rectangle for the board grab is computed once per detection, not every tick;
  * `premove.decide` (the UI-thread stutter on the opponent's turn): the decision is cached for
    the same position + the same engine lines, `_same_move` no longer builds the whole move
    list, `quick_eval` asks the board once instead of three times.
"""
from __future__ import annotations

import os
import sys
import threading
import time
import queue

import chess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from boardvlm import live, premove as pm, synth  # noqa: E402
from boardvlm.engine import Stockfish  # noqa: E402
from test_pipeline import ENGINE  # noqa: E402
from test_v311 import QUAD, _info, _labels, _session  # noqa: E402

FEN_AFTER_E4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"


# --------------------------------------------------------------------------- 1. the engine
def test_engine_stops_at_max_depth():
    print("\n[v3.19] the search stops at --max-depth: the worker ends, the engine is idle")
    b = chess.Board(FEN_AFTER_E4)
    q: queue.Queue = queue.Queue()
    sf = Stockfish(ENGINE, threads=1, hash_mb=16)
    lock = threading.Lock()
    cfg = live.WorkerCfg(multipv=1, threads=1, hash_mb=16, max_depth=8, log=lambda *a: None)
    w = live.AnalysisWorker(1, None, None, ENGINE, q, live.BoardTracker(), cfg,
                            known_board=b.copy(), known_status="move Nf6",
                            engine_getter=lambda: sf, engine_lock=lock)
    try:
        w.start()
        w.join(timeout=30)
        assert not w.is_alive(), "the worker must end when the depth is reached"
        depths = []
        while True:
            try:
                kind, _gen, payload = q.get_nowait()
            except queue.Empty:
                break
            if kind == "engine":
                depths.append(int(payload[1].get("depth", 0) or 0))
        assert depths, "no engine lines reached the session"
        # `stop` is a pipe write: the engine may print one more depth before it reads it
        assert 8 <= max(depths) <= 10, (max(depths), depths[-5:])
        # the engine is not searching any more: `isready` is answered at once, a `go infinite`
        # is NOT running behind our back
        assert sf.alive()
        sf._send("isready")
        lines = sf._read_until("readyok")
        assert lines[-1].startswith("readyok")
    finally:
        sf.quit()
    print(f"   depth capped at 8, the worker ended after {len(depths)} lines (engine idle)")


def test_unlimited_when_max_depth_is_zero():
    print("\n[v3.19] --max-depth 0 keeps the old behaviour (the search keeps going)")
    cfg = live.WorkerCfg(max_depth=0, log=lambda *a: None)
    assert cfg.max_depth == 0
    # a session without the flag defaults to 20 (not unlimited)
    sess = _session(np.zeros((32, 32, 3), np.uint8))
    try:
        assert sess.cfg.max_depth == 20, sess.cfg.max_depth
    finally:
        sess.close()
    print("   default 20, 0 = never stop")


# --------------------------------------------------------------------------- 2. polling
def test_adaptive_polling():
    print("\n[v3.19] polling slows down while the board is unchanged, snaps back on a change")
    rng = np.random.default_rng(319)
    r = synth.Renderer()
    frame_a = r.render(_labels(chess.Board(FEN_AFTER_E4)), rng, aug=False)
    sess = _session(frame_a)
    sess.poll_ms = 20
    try:
        assert sess.poll_delay_ms() == 20, sess.poll_delay_ms()
        sess._idle_since = time.time() - 2.0
        assert sess.poll_delay_ms() == 35, sess.poll_delay_ms()
        sess._idle_since = time.time() - 10.0
        assert sess.poll_delay_ms() == 60, sess.poll_delay_ms()
        # a custom --poll is never made FASTER than asked
        sess.poll_ms = 100
        assert sess.poll_delay_ms() == 100, sess.poll_delay_ms()
        sess.poll_ms = 20
        # off: the old fixed rate
        sess.idle_poll = False
        assert sess.poll_delay_ms() == 20, sess.poll_delay_ms()
        sess.idle_poll = True
        # a changed frame resets the timer to the fast rate
        frame_b = r.render(_labels(chess.Board()), rng, aug=False)
        sess.grabber = live.SequenceGrabber([frame_a, frame_b])
        sess.step()
        assert sess.poll_delay_ms() == 20, sess.poll_delay_ms()
        sess.step()                                   # frame_b: different pixels
        assert sess.poll_delay_ms() == 20, sess.poll_delay_ms()

        # a NOISE frame (a cursor moved over the board: pixels differ, the position does
        # not) must NOT reset the timer - the loop stays slow instead of warping an unchanged
        # board every 20 ms for ever
        noisy = frame_b.copy()
        noisy[400:420, 400:420] = 255
        sess.grabber = live.SequenceGrabber([frame_b, noisy])
        sess.step()
        sess._idle_since = time.time() - 10.0
        sess.step()
        assert sess.poll_delay_ms() == 60, sess.poll_delay_ms()
    finally:
        sess.close()
    print("   20 ms -> 35 ms -> 60 ms while silent; the first change goes back to 20 ms")


# --------------------------------------------------------------------------- 3. the grabber
class _Shot:
    """A fake mss screenshot: `.raw` bytes + numpy view (what `_to_bgr` reads)."""

    def __init__(self, arr: np.ndarray):
        self._arr = arr
        self.raw = arr.tobytes()

    def __array__(self, dtype=None):
        return self._arr if dtype is None else self._arr.astype(dtype)


class _Sct:
    def __init__(self, arr: np.ndarray):
        self.arr = arr
        self.grabs = 0

    def grab(self, mon):
        self.grabs += 1
        return _Shot(self.arr)


def _fake_grabber(arr: np.ndarray) -> live.MssGrabber:
    g = object.__new__(live.MssGrabber)
    g._sct = _Sct(arr)
    g._mon = {"left": 0, "top": 0, "width": arr.shape[1], "height": arr.shape[0]}
    g._left, g._top = 0, 0
    g._last_raw, g._last_bgr = None, None
    return g


def test_grabber_returns_the_same_frame_when_nothing_changed():
    print("\n[v3.19] the grabber: identical pixels -> the SAME array (no BGRA->BGR conversion)")
    arr = np.zeros((60, 40, 4), np.uint8)
    arr[10:20, 10:20] = (10, 20, 30, 255)
    g = _fake_grabber(arr)
    a = g.grab_rect((0, 0, 40, 60))
    b = g.grab_rect((0, 0, 40, 60))
    assert a is b, "the same picture must come back as the same array"
    arr[5, 5] = (200, 0, 0, 255)                 # the screen changed
    c = g.grab_rect((0, 0, 40, 60))
    assert c is not a, "a changed picture is a new array"
    assert not np.array_equal(c, a)
    print("   same bytes -> same object; changed bytes -> a new frame")


def test_step_skips_the_compare_for_the_same_array():
    print("\n[v3.19] step(): `frame is prev_frame` short-circuits the 1 MB compare")
    rng = np.random.default_rng(319)
    r = synth.Renderer()
    frame = r.render(_labels(chess.Board(FEN_AFTER_E4)), rng, aug=False)
    full = np.array([[0, 0], [800, 0], [800, 800], [0, 800]], np.float32)

    class Cached(live.BaseGrabber):
        """What MssGrabber does on an unchanged screen: the very same array object."""

        def grab(self):
            return frame

        def grab_rect(self, rect):
            return frame

    sess = _session(frame)
    sess.grabber = Cached()
    sess.quad = full
    sess.origin = (0, 0)
    sess._start_engine_worker = lambda board, status="": None
    try:
        sess.step()                               # first frame: sets _grab_prev
        assert sess._grab_prev is frame
        orig = live.np.array_equal

        def boom(*a, **k):                        # the compare must NOT be reached
            raise AssertionError("np.array_equal called for the same frame object")

        live.np.array_equal = boom
        try:
            sess.step()
            sess.step()
        finally:
            live.np.array_equal = orig
    finally:
        sess.close()
    print("   no pixel compare on an unchanged frame")


def test_crop_rect_is_memoised():
    print("\n[v3.19] the crop rectangle is computed once per detection")
    rng = np.random.default_rng(319)
    r = synth.Renderer()
    frame = r.render(_labels(chess.Board(FEN_AFTER_E4)), rng, aug=False)
    sess = _session(frame)
    try:
        sess.quad = QUAD
        sess.origin = (0, 0)
        got = []

        class G(live.BaseGrabber):
            def grab(self):
                got.append("full")
                return frame

            def grab_rect(self, rect):
                got.append(tuple(rect))
                return frame

        sess.grabber = G()
        sess._grab()
        memo = sess._crop_memo
        assert memo is not None and memo[0] is QUAD
        sess._grab()
        assert sess._crop_memo is memo, "the memo must be reused while the quad is the same"
        sess.quad = QUAD.copy()                   # a new detection: a new array object
        sess._grab()
        assert sess._crop_memo is not memo
    finally:
        sess.close()
    print("   same quad -> cached rect; new quad -> recomputed")


# --------------------------------------------------------------------------- 4. the overlay
class _FakeCanvas:
    def __init__(self):
        self.deletes = 0

    def delete(self, *a):
        self.deletes += 1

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


def _fake_overlay():
    ov = object.__new__(live.TkOverlay)
    ov.sw, ov.sh = 1400, 900
    ov.canvas = _FakeCanvas()
    ov.session = None
    ov._closed = False
    ov._sig = None
    return ov


def _ov_state(share=0.55, text="+0.20", label="e4   +0.20   d14", uci="e2e4"):
    return {"frame": np.zeros((900, 1400, 3), np.uint8),
            "quad": np.array([[380, 50], [1180, 50], [1180, 850], [380, 850]], np.float32),
            "origin": (0, 0), "boxes": [{"uci": uci, "hex": "#3cbe3c"}], "flipped": False,
            "label": label, "status": "", "arrow_scale": 0.70,
            "eval_bar": {"side": "left", "rect": (371, 50, 377, 850), "share": share,
                         "text": text, "free": True}}


def test_overlay_throttles_bar_only_redraws():
    print("\n[v3.19] the overlay: a bar-only change is redrawn ~25 fps, an arrow at once")
    ov = _fake_overlay()
    c = ov.canvas
    ov.update(_ov_state(0.55))
    assert c.deletes == 1, c.deletes
    ov.update(_ov_state(0.56, "+0.30"))          # the bar moved a moment later
    assert c.deletes == 1, "a bar-only change inside 40 ms must not redraw"
    ov.update(_ov_state(0.56, "+0.30", uci="e2e4", label="Nf3   +0.30   d15"))
    assert c.deletes == 2, "a new label is drawn at once"
    ov.update(_ov_state(0.57, "+0.40", uci="g1f3", label="Nf3   +0.30   d15"))
    assert c.deletes == 3, "a new arrow is drawn at once"
    ov._drawn_at -= 1.0                          # the frame is due
    ov.update(_ov_state(0.60, "+0.50", uci="g1f3", label="Nf3   +0.30   d15"))
    assert c.deletes == 4, "after the pause the bar is redrawn"
    print("   bar-only throttled, new arrow/label immediate, then the bar catches up")


# --------------------------------------------------------------------------- 5. the premove
def test_premove_decision_is_cached_and_correct():
    print("\n[v3.19] the premove decision is cached for the same lines; the moves stay right")
    b = chess.Board()
    for san in ("e4", "c5", "Nf3", "Nc6", "Bb5"):
        b.push_san(san)
    # castling and en passant are still found (the masked generation leaves them out)
    after_a6 = b.copy()
    after_a6.push(chess.Move.from_uci("a7a6"))          # now it is White's move
    assert pm._same_move(after_a6, chess.Move.from_uci("e1g1")) is not None
    ep = chess.Board("rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3")
    assert pm._same_move(ep, chess.Move.from_uci("e5d6")) is not None
    # 3...a6! still costs the castle its bishop
    place = b.copy()
    place.push(chess.Move.from_uci("a7a6"))
    quiet = pm.quick_eval(place, "w")
    mm = pm._same_move(place, chess.Move.from_uci("e1g1"))
    place.push(mm)
    assert quiet - pm._answer_score(place, "w", pm.quick_eval) >= 300

    # the session: the same position + the same lines -> the decision is not recomputed
    rng = np.random.default_rng(319)
    r = synth.Renderer()
    frame = r.render(_labels(b), rng, aug=False)
    sess = _session(frame, play=True, play_mouse=None, play_dry_run=True, premove=True,
                    premove_slack_cp=60)
    try:
        sess.board = b.copy()
        sess.tracker.board = b.copy()
        sess.quad = QUAD
        sess.origin = (0, 0)
        sess.flipped = False
        sess._start_engine_worker = lambda board, status="": None
        calls = []
        orig_decide = pm.decide

        def counted(*a, **k):
            calls.append(1)
            return orig_decide(*a, **k)

        pm.decide = counted
        try:
            infos = {i + 1: _info(14, [u, r2]) for i, (u, r2) in
                     enumerate([("g8f6", "b5a4"), ("d7d6", "b5a4"), ("a7a6", "b5a4")])}
            # three cooldown rounds with the SAME lines: one decide, two cache hits
            for _ in range(3):
                sess._eng_fast = dict(infos)
                sess.engine = dict(infos)
                sess._eng_fast_at = time.time() - 5.0
                sess._premove_at = 0.0
                sess._premove_key = ""
                sess._play_tries.clear()
                sess._premove_now()
            assert len(calls) == 1, calls
        finally:
            pm.decide = orig_decide
    finally:
        sess.close()
    print("   _same_move finds castling/ep; the castle is still refused; decide cached")


def _main() -> int:
    test_engine_stops_at_max_depth()
    test_unlimited_when_max_depth_is_zero()
    test_adaptive_polling()
    test_grabber_returns_the_same_frame_when_nothing_changed()
    test_step_skips_the_compare_for_the_same_array()
    test_crop_rect_is_memoised()
    test_overlay_throttles_bar_only_redraws()
    test_premove_decision_is_cached_and_correct()
    print("\nV3.19 TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
