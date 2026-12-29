#!/usr/bin/env python3
"""Tests for v3.13 -- auto-play never gives up after two drags, and the drag is 1.5x faster.

    * the drag timing: 390 ms -> 254 ms (1.5x), same 16 steps path, pauses cut from 90/70 ms
      to 60/45 ms, the step from 10 ms to6.5 ms;
    * the retry budget: auto-play used to drag twice per position and then stop for good
      (`tries >= 2`) - if the site swallowed both drags (an unfocused browser eats the first
      click) the game simply stalled.  Now: PLAY_MAX_TRIES (5) attempts with a growing pause,
      and after PLAY_RESET_S (6 s) the budget is restored;
    * the same budget for premoves, and the log names the attempt number;
    * the old positions are pruned from `_play_tries` (a long game does not grow the dict).
"""
from __future__ import annotations

import inspect
import os
import sys
import time

import chess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from boardvlm import live  # noqa: E402
from boardvlm.autoplay import NullMouse, drag_move  # noqa: E402
from test_v311 import QUAD, _info, _session  # noqa: E402


class _Clock:
    """A hand-driven clock: patch time.time with it and step by hand."""

    def __init__(self, t: float = 100000.0):
        self.t = float(t)

    def __call__(self) -> float:
        return self.t

    def step(self, seconds: float) -> None:
        self.t += float(seconds)


class _Patched:
    """time.time -> clock, and the real drag reduced to a fast one (no sleeps) in the session."""

    def __enter__(self):
        self.clk = _Clock()
        self._time = time.time
        time.time = self.clk
        self._drag = live.drag_move
        live.drag_move = lambda m, a, b: self._drag(m, a, b, steps=2, step_ms=0, hold_ms=0,
                                                    pre_ms=0)
        return self

    def __exit__(self, *exc):
        time.time = self._time
        live.drag_move = self._drag
        return False


def _drags(mouse) -> int:
    return sum(1 for e in mouse.events if e[0] == "down")


# --------------------------------------------------------------------------- 1. the timing
def test_drag_is_1_5x_faster():
    print("\n[v3.13] the drag gesture is 1.5x faster: 390 ms -> 254 ms")
    p = inspect.signature(drag_move).parameters
    pre, hold = p["pre_ms"].default, p["hold_ms"].default
    steps, step = p["steps"].default, p["step_ms"].default
    total = pre + hold + steps * step + hold          # down-pause, path, settle-pause
    old = 90.0 + 70.0 + 16 * 10.0 + 70.0             # v3.11.1 defaults
    assert abs(old - 390.0) < 1e-9
    speedup = old / total
    assert 1.45 <= speedup <= 1.75, f"{speedup:.2f}x ({total} ms)"
    assert steps == 16, "the path must stay 16 steps: the browser needs a real move path"
    assert step >= 5.0 and hold >= 35.0, "an instant path / instant hold breaks the drag"

    # for real: the default drag takes about 254 ms now, not 390
    t0 = time.time()
    m = NullMouse()
    ok = drag_move(m, (100, 100), (300, 400))
    elapsed = (time.time() - t0) * 1000.0
    assert ok and m.events[-1] == ("up",)
    assert 180.0 <= elapsed <= 380.0, elapsed
    print(f"   {total:.0f} ms planned (was 390), {elapsed:.0f} ms measured, {speedup:.2f}x faster")


# --------------------------------------------------------------------------- 2. the retry budget
def test_autoplay_retries_beyond_two():
    print("\n[v3.13] a swallowed drag is retried: 5 attempts instead of 2")
    mouse = NullMouse()
    with _Patched() as pt:
        sess = _session(np.zeros((100, 100, 3), np.uint8), play=True, play_mouse=mouse,
                        play_depth=12, play_delay_ms=0, premove=False, auto_budget_ms=1)
        try:
            sess.board = chess.Board()                  # our turn (white)
            sess.quad = QUAD
            sess.origin = (0, 0)
            sess.flipped = False
            sess.gen = 1
            sess.q.put(("engine", 1, (sess.board.copy(), _info(14, ["g1f3"], mpv=1))))
            sess._drain()
            sess._eng_first_at = time.time() - 1.0
            # the site ignores every drag: the board never changes, so the position stays
            for _ in range(12):
                sess._play_move()
                pt.clk.step(1.0)
            n = _drags(mouse)
            assert n >= 5, f"only {n} drags in 12 s: the budget is still 2"
            assert n <= 8, f"{n} drags in 12 s: the pauses are too short"
            print(f"   {n} drags on the same position in 12 s (was 2), the pause grows each time")
        finally:
            sess.close()


def test_autoplay_never_stalls_for_good():
    print("\n[v3.13] after PLAY_RESET_S the budget is restored: auto-play never stalls")
    mouse = NullMouse()
    with _Patched() as pt:
        sess = _session(np.zeros((100, 100, 3), np.uint8), play=True, play_mouse=mouse,
                        play_depth=12, play_delay_ms=0, premove=False, auto_budget_ms=1)
        try:
            sess.board = chess.Board()
            sess.quad = QUAD
            sess.origin = (0, 0)
            sess.flipped = False
            sess.gen = 1
            sess.q.put(("engine", 1, (sess.board.copy(), _info(14, ["g1f3"], mpv=1))))
            sess._drain()
            sess._eng_first_at = time.time() - 1.0
            for _ in range(90):                         # 90 s of a position that never changes
                sess._play_move()
                pt.clk.step(1.0)
            n = _drags(mouse)
            # 5 attempts, then 6 s wait, 5 more, ... -> several cycles, never a dead stop
            assert n >= 9, f"{n} drags in 90 s: the position is dead after 5 tries"
            assert n <= 40, f"{n} drags in 90 s: it spams the mouse"
            print(f"   {n} drags in 90 s = repeated cycles of {live.PLAY_MAX_TRIES} attempts, "
                  f"never a dead stop")
        finally:
            sess.close()


def test_premove_retries_beyond_two():
    print("\n[v3.13] a premove that the site dropped is put again, 5 attempts instead of 2")
    mouse = NullMouse()
    with _Patched() as pt:
        sess = _session(np.zeros((100, 100, 3), np.uint8), play=True, play_mouse=mouse,
                        play_depth=12, play_delay_ms=0, premove=True, premove_slack_cp=200,
                        auto_budget_ms=1)
        try:
            b = chess.Board()
            b.push_san("e4")                            # Black to move, we are White
            sess.board = b.copy()
            sess.quad = QUAD
            sess.origin = (0, 0)
            sess.flipped = False
            sess.gen = 1
            sess.q.put(("engine", 1, (b.copy(), _info(8, ["e7e5", "g1f3"], mpv=1))))
            sess._drain()
            sess._eng_first_at = sess._eng_fast_at = time.time() - 1.0
            for _ in range(20):                         # the pause grows: 1.2, 2.4, 3.6, 4.8 s
                sess.premove = None                     # the site keeps dropping it
                sess._premove_now()
                pt.clk.step(1.0)
            n = _drags(mouse)
            assert n >= 5, f"only {n} premove drags in 20 s (budget 2?)"
            assert n <= 7, f"{n} premove drags in 20 s: too eager"
            print(f"   {n} premove drags on the same position in 20 s (was 2)")
        finally:
            sess.close()


def test_tries_log_names_the_attempt():
    print("\n[v3.13] the log says which attempt it is")
    mouse = NullMouse()
    logs: list[str] = []
    with _Patched() as pt:
        sess = _session(np.zeros((100, 100, 3), np.uint8), play=True, play_mouse=mouse,
                        play_depth=12, play_delay_ms=0, premove=False, auto_budget_ms=1,
                        log=lambda *a: logs.append(" ".join(str(x) for x in a)))
        try:
            sess.board = chess.Board()
            sess.quad = QUAD
            sess.origin = (0, 0)
            sess.flipped = False
            sess.gen = 1
            sess.q.put(("engine", 1, (sess.board.copy(), _info(14, ["g1f3"], mpv=1))))
            sess._drain()
            sess._eng_first_at = time.time() - 1.0
            for _ in range(3):
                sess._play_move()
                pt.clk.step(1.0)
            line = [ln for ln in logs if ln.startswith("[play] dragged")]
            assert line and "(attempt 1/" in line[0], logs
            assert any("(attempt 2/" in ln for ln in line), logs
            print("   " + line[0])
        finally:
            sess.close()


def test_tries_dict_is_pruned():
    print("\n[v3.13] the old positions are forgotten: the dict does not grow with the game")
    mouse = NullMouse()
    with _Patched() as pt:
        sess = _session(np.zeros((100, 100, 3), np.uint8), play=True, play_mouse=mouse,
                        play_depth=12, play_delay_ms=0, premove=False, auto_budget_ms=1)
        try:
            sess.board = chess.Board()
            sess.quad = QUAD
            sess.origin = (0, 0)
            sess.flipped = False
            sess.gen = 1
            sess.q.put(("engine", 1, (sess.board.copy(), _info(14, ["g1f3"], mpv=1))))
            sess._drain()
            sess._eng_first_at = time.time() - 1.0
            sess._play_tries = {f"old{i}": (1, 1.0) for i in range(200)}
            sess._play_move()
            assert len(sess._play_tries) <= 2, len(sess._play_tries)
            assert sess._play_tries, "the current position must survive the prune"
            print(f"   200 old positions -> {len(sess._play_tries)} kept")
        finally:
            sess.close()


def main() -> int:
    test_drag_is_1_5x_faster()
    test_autoplay_retries_beyond_two()
    test_autoplay_never_stalls_for_good()
    test_premove_retries_beyond_two()
    test_tries_log_names_the_attempt()
    test_tries_dict_is_pruned()
    print("\nV3.13 TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
