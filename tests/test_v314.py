#!/usr/bin/env python3
"""Tests for v3.14 -- the right piece is picked up, the board does not turn over, no replayed move.

Three symptoms from one game:
    * after a castling drag the cursor rests on the king; the next drag ("Nc6") picked the KING
      up - "the king flies to c6 instead of the knight".  The button went down before the page
      had a mouse-move event on the source square (the cursor had been teleported there);
    * the arrows pointed the other way and the app tried to play the opponent's move - the
      orientation was re-decided on a frame that showed HIS move + OUR premove at once;
    * a stale engine line could name the move that was just applied.

 1. `drag_move` waits until the cursor is really on the source square, then nudges (a 1-px real
    move there and back) and only then presses the button;
 2. `WinMouse.move_to` measures the cursor error and corrects the absolute coordinates with a
    real move event instead of teleporting (`SetCursorPos` only when injection is blocked);
 3. `CnnVision.lock_orient`: while a premove is on the board the orientation is not re-decided;
 4. a move that was just applied to the tracked board is never dragged or premoved again.
"""
from __future__ import annotations

import ctypes
import os
import sys
import time

import chess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from boardvlm import autoplay as ap, live, synth  # noqa: E402
from boardvlm.autoplay import NullMouse, drag_move  # noqa: E402
from boardvlm.cnn_vision import CnnVision  # noqa: E402
from test_v311 import QUAD, _info, _session  # noqa: E402


# --------------------------------------------------------------------------- 1. cursor first
class _LagMouse(NullMouse):
    """The cursor arrives a few reads after move_to (a busy OS): the drag must wait for it."""

    def __init__(self, lag: int = 3):
        super().__init__()
        self.pos = (5, 5)
        self.lag = lag
        self._target = None
        self._reads = 0
        self.down_at = None
        self.nudges: list[tuple] = []

    def move_to(self, x, y):
        self._target = (int(round(float(x))), int(round(float(y))))
        self._reads = 0
        super().move_to(x, y)

    def cursor_pos(self):
        if self._target is not None:
            self._reads += 1
            if self._reads >= self.lag:
                self.pos = self._target
                self._target = None
        return self.pos

    def nudge(self, x=None, y=None):
        self.nudges.append(((x, y), self.pos))
        return None

    def button_down(self):
        self.down_at = self.pos
        super().button_down()


def test_drag_waits_for_the_cursor_before_pressing():
    print("\n[v3.14] the button goes down only when the cursor is proven on the source square")
    m = _LagMouse(lag=3)
    ok = drag_move(m, (200, 300), (400, 300), steps=4, step_ms=0, hold_ms=0, pre_ms=0)
    assert ok
    assert m.down_at == (200, 300), f"pressed at {m.down_at}: the previous square was still under the cursor"
    assert m.nudges and m.nudges[0][1] == (200, 300), m.nudges
    # the nudge comes BEFORE the press: the page has a move event on the source square
    kinds = [e[0] for e in m.events]
    assert kinds[0] == "move" and kinds[1] == "down", kinds[:4]
    # a mouse that cannot tell where the cursor is (NullMouse) still works exactly as before
    plain = NullMouse()
    drag_move(plain, (10, 10), (50, 50), steps=2, step_ms=0, hold_ms=0, pre_ms=0)
    assert plain.events[0] == ("move", 10, 10) and plain.events[1] == ("down",)
    assert plain.events[-1] == ("up",)
    print("   waited, nudged, pressed on (200, 300); NullMouse unchanged")


# --------------------------------------------------------------------------- 2. WinMouse mapping
class _P(ctypes.Structure):
    _fields_ = [("x", ctypes.c_int32), ("y", ctypes.c_int32)]


class _FakeUser32:
    """Absolute mouse_event with a constant offset: a wrong virtual-desktop origin (or DPI)."""

    def __init__(self, err: int = 7, blocked: bool = False):
        self.calls: list[tuple] = []
        self.err = err
        self.blocked = blocked
        self.x = self.y = 0

    def GetSystemMetrics(self, i):
        return {76: 0, 77: 0, 78: 1920, 79: 1080}[i]

    def mouse_event(self, flags, dx, dy, data, extra):
        self.calls.append((flags, dx, dy))
        if self.blocked:
            return
        if flags & ap.WinMouse.MOUSEEVENTF_MOVE:
            if flags & ap.WinMouse.MOUSEEVENTF_ABSOLUTE:
                self.x = round(dx * 1919 / 65535) + self.err
                self.y = round(dy * 1079 / 65535) + self.err
            else:                                   # relative (the nudge)
                self.x += dx
                self.y += dy

    def GetCursorPos(self, ref):
        ref._obj.x, ref._obj.y = self.x, self.y
        return 1

    def SetCursorPos(self, x, y):
        self.calls.append(("SetCursorPos", x, y))
        self.x, self.y = x, y
        return 1


def _win_mouse(u: _FakeUser32) -> ap.WinMouse:
    wm = ap.WinMouse.__new__(ap.WinMouse)
    wm._ct = ctypes
    wm._POINT = _P
    wm._u = u
    wm._warned = True
    return wm


def test_win_mouse_corrects_the_mapping_with_a_move_event():
    print("\n[v3.14] an off-by-a-few-pixels mapping is corrected with a real move event")
    u = _FakeUser32(err=7)
    wm = _win_mouse(u)
    wm.move_to(960, 540)
    assert abs(u.x - 960) <= 2 and abs(u.y - 540) <= 2, (u.x, u.y)
    assert not any(c[0] == "SetCursorPos" for c in u.calls), "SetCursorPos must stay the last resort"
    n_abs = sum(1 for c in u.calls
                if isinstance(c[0], int) and c[0] & ap.WinMouse.MOUSEEVENTF_ABSOLUTE)
    assert n_abs >= 2, "the correction must be another absolute MOVE event"
    # the nudge is two relative moves: the cursor comes back to where it was
    x0, y0 = u.x, u.y
    wm.nudge(960, 540)
    assert (u.x, u.y) == (x0, y0), ((u.x, u.y), (x0, y0))
    # injection blocked (an elevated game window): SetCursorPos keeps the cursor on the path
    u2 = _FakeUser32(err=0, blocked=True)
    wm2 = _win_mouse(u2)
    wm2.move_to(300, 200)
    assert ("SetCursorPos", 300, 200) in u2.calls, u2.calls
    print("   the cursor lands on the target within 2 px via MOVE events; blocked -> SetCursorPos")


# --------------------------------------------------------------------------- 3. orientation lock
def test_orientation_is_not_redecided_while_a_premove_is_on_the_board():
    print("\n[v3.14] a premove frame (his move + our premove) never turns the board over")
    end = chess.Board("8/8/4K3/8/8/8/8/4k3 b - - 0 1")      # a weak, sparse position
    raw = synth.board_to_labels(end)
    other = synth.board_to_labels(chess.Board())              # a completely different picture

    v = CnnVision()
    v._orient, v._prev_raw, v._fresh = False, other, False
    assert v._decide_flipped(raw, last_turn="b", hl_reliable=True) is True, \
        "without the lock the highlight rule flips the board (the bug)"

    v2 = CnnVision()
    v2._orient, v2._prev_raw, v2._fresh, v2.lock_orient = False, other, False, True
    assert v2._decide_flipped(raw, last_turn="b", hl_reliable=True) is False, \
        "with a premove on the board the orientation must stay as it is"
    # and the lock is off by default: a new puzzle still flips
    assert CnnVision().lock_orient is False
    print("   no lock -> flipped; lock_orient -> kept")


# --------------------------------------------------------------------------- 4. no replayed move
def test_the_last_played_move_is_never_played_again():
    print("\n[v3.14] a stale engine line naming the move just played is never dragged")
    m = NullMouse()
    sess = _session(np.zeros((100, 100, 3), np.uint8), play=True, play_mouse=m,
                    play_depth=12, play_delay_ms=0, premove=False, auto_budget_ms=1)
    try:
        b = chess.Board()
        b.push_san("g1f3")
        sess.board = b.copy()
        assert sess._is_last_played("g1f3") is True
        assert sess._is_last_played("e7e5") is False
        # no move stack at all -> nothing is "last played"
        sess.board = chess.Board()
        assert sess._is_last_played("g1f3") is False

        # the engine hands a line that names the move that was just applied: no drag at all
        sess.quad = QUAD
        sess.origin = (0, 0)
        sess.flipped = False
        sess.gen = 1
        sess.q.put(("engine", 1, (sess.board.copy(), _info(14, ["g1f3"], mpv=1))))
        sess._drain()
        sess._eng_first_at = time.time() - 1.0
        sess._is_last_played = lambda uci: True
        sess._play_move()
        assert not [e for e in m.events if e[0] == "down"], f"dragged a replayed move: {m.events[:4]}"
        # with the guard off the very same call drags the move
        sess._is_last_played = lambda uci: False
        sess._play_move()
        assert [e for e in m.events if e[0] == "down"], "the setup is wrong: nothing was dragged"
    finally:
        sess.close()
    print("   the guard refuses the replay; without it the same line is dragged")


def main() -> int:
    test_drag_waits_for_the_cursor_before_pressing()
    test_win_mouse_corrects_the_mapping_with_a_move_event()
    test_orientation_is_not_redecided_while_a_premove_is_on_the_board()
    test_the_last_played_move_is_never_played_again()
    print("\nV3.14 TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
