"""Auto-play: drag a piece from one square to another with the mouse.

Live mode with ``--play`` writes Stockfish's best move on the board itself: the cursor goes to
the piece, the left button goes down, the cursor travels to the target square and the button
is released - the same thing a human does.

Windows: ``ctypes`` + ``SetCursorPos`` / ``mouse_event`` (no extra packages).
Other systems: ``pyautogui`` if it is installed.  ``NullMouse`` only records the events
(``--play-dry-run`` and the tests).
"""
from __future__ import annotations

import sys
import time


class MouseBase:
    def move_to(self, x, y):  # pragma: no cover - interface
        raise NotImplementedError

    def button_down(self):  # pragma: no cover - interface
        raise NotImplementedError

    def button_up(self):  # pragma: no cover - interface
        raise NotImplementedError


class NullMouse(MouseBase):
    """Records what would be done instead of moving the real cursor (tests, --play-dry-run)."""

    def __init__(self):
        self.events: list[tuple] = []

    def move_to(self, x, y):
        self.events.append(("move", int(round(float(x))), int(round(float(y)))))

    def button_down(self):
        self.events.append(("down",))

    def button_up(self):
        self.events.append(("up",))


class WinMouse(MouseBase):
    """Windows: the real cursor through ctypes (SetCursorPos + mouse_event)."""

    MOUSEEVENTF_LEFTDOWN = 0x0002
    MOUSEEVENTF_LEFTUP = 0x0004

    def __init__(self):
        import ctypes
        self._u = ctypes.windll.user32

    def move_to(self, x, y):
        self._u.SetCursorPos(int(round(float(x))), int(round(float(y))))

    def button_down(self):
        self._u.mouse_event(self.MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)

    def button_up(self):
        self._u.mouse_event(self.MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)


class PyAutoGuiMouse(MouseBase):
    """Fallback for Linux/macOS: pyautogui."""

    def __init__(self):
        import pyautogui
        self._pg = pyautogui
        pyautogui.FAILSAFE = True

    def move_to(self, x, y):
        self._pg.moveTo(int(round(float(x))), int(round(float(y))))

    def button_down(self):
        self._pg.mouseDown()

    def button_up(self):
        self._pg.mouseUp()


def left_button_down() -> bool:
    """Is the left mouse button held right now.

    Needed by live mode: while the button is held the piece is still being dragged and a
    frame with the piece on the new square is NOT a finished move yet. Windows: GetAsyncKeyState;
    on other systems (and in tests) we assume the button is not pressed.
    """
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        return bool(ctypes.windll.user32.GetAsyncKeyState(0x01) & 0x8000)
    except Exception:  # noqa: BLE001
        return False


def make_mouse(dry_run: bool = False):
    """The mouse for auto-play: NullMouse on dry-run, the real one otherwise (None = no backend)."""
    if dry_run:
        return NullMouse()
    if sys.platform == "win32":
        try:
            return WinMouse()
        except Exception:  # noqa: BLE001
            pass
    try:
        return PyAutoGuiMouse()
    except Exception:  # noqa: BLE001
        return None


def drag_move(mouse, p_from, p_to, steps: int = 12, step_ms: float = 9.0,
              hold_ms: float = 55.0, pre_ms: float = 70.0) -> bool:
    """Press the button on `p_from`, drag to `p_to`, release. True when the events were sent.

    The cursor moves with a smooth start/stop (a hand-like path), the button is held a little
    before and after the drag, and is always released in `finally` - a stuck button is worse
    than a failed drag.
    """
    if mouse is None:
        return False
    x0, y0 = float(p_from[0]), float(p_from[1])
    x1, y1 = float(p_to[0]), float(p_to[1])
    pressed = False
    try:
        mouse.move_to(x0, y0)
        time.sleep(max(0.0, pre_ms / 1000.0))
        mouse.button_down()
        pressed = True
        time.sleep(max(0.0, hold_ms / 1000.0))
        for i in range(1, steps + 1):
            t = i / steps
            e = t * t * (3 - 2 * t)                 # smoothstep: slow start, slow finish
            mouse.move_to(x0 + (x1 - x0) * e, y0 + (y1 - y0) * e)
            time.sleep(max(0.0, step_ms / 1000.0))
        time.sleep(max(0.0, hold_ms / 1000.0))
        return True
    finally:
        if pressed:
            try:
                mouse.button_up()
            except Exception:  # noqa: BLE001
                pass
