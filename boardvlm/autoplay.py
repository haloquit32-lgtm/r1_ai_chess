"""Auto-play: drag a piece from one square to another with the mouse.

Live mode with ``--play`` writes Stockfish's best move on the board itself: the cursor goes to
the piece, the left button goes down, the cursor travels to the target square and the button
is released - the same thing a human does.

Windows: ``ctypes`` + ``mouse_event`` (no extra packages).  Every move is a real mouse
INPUT event (MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE): ``SetCursorPos`` only teleports the
cursor, the browser gets no mouse-move messages, so the page saw a click (down on the piece,
up on the target square, nothing in between) instead of a drag.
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

    def cursor_pos(self):  # pragma: no cover - interface
        """Where the cursor really is now, or None when the backend cannot tell (v3.14)."""
        return None

    def nudge(self, x=None, y=None):  # pragma: no cover - interface
        """A 1-px wiggle at the current spot: real move events on the square we stand on."""
        return None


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


def win_normalize(x, y, vx=0, vy=0, vw=1920, vh=1080) -> tuple[int, int]:
    """Screen pixels -> mouse_event absolute units (0..65535) over the virtual desktop.

    Windows maps 0 and 65535 to the first and the last pixel of the desktop rectangle
    (vx, vy, vw, vh = SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN, SM_CXVIRTUALSCREEN,
    SM_CYVIRTUALSCREEN).  Kept as a pure function so it can be tested off Windows.
    """
    vw = max(2, int(vw))
    vh = max(2, int(vh))
    nx = int(round((float(x) - float(vx)) * 65535.0 / (vw - 1)))
    ny = int(round((float(y) - float(vy)) * 65535.0 / (vh - 1)))
    return max(0, min(65535, nx)), max(0, min(65535, ny))


class WinMouse(MouseBase):
    """Windows: the real cursor and real input events through ctypes (mouse_event).

    v3.11.1: movement is a mouse INPUT event, not SetCursorPos.  The page has to receive
    mouse-move messages while the button is held - otherwise the browser reports "pointer
    down" and "pointer up" with no motion between them and the site takes it for a click,
    so the piece is never picked up.  MOUSEEVENTF_VIRTUALDESK maps the coordinates over the
    whole virtual desktop (multi-monitor, DPI-aware process: physical pixels, same as mss).
    """

    MOUSEEVENTF_MOVE = 0x0001
    MOUSEEVENTF_LEFTDOWN = 0x0002
    MOUSEEVENTF_LEFTUP = 0x0004
    MOUSEEVENTF_VIRTUALDESK = 0x4000
    MOUSEEVENTF_ABSOLUTE = 0x8000

    SM_XVIRTUALSCREEN = 76
    SM_YVIRTUALSCREEN = 77
    SM_CXVIRTUALSCREEN = 78
    SM_CYVIRTUALSCREEN = 79

    def __init__(self):
        import ctypes
        self._ct = ctypes

        class _POINT(ctypes.Structure):         # Win32 POINT (LONG x, LONG y)
            _fields_ = [("x", ctypes.c_int32), ("y", ctypes.c_int32)]
        self._POINT = _POINT
        self._u = ctypes.windll.user32
        self._warned = False

    def desk_rect(self) -> tuple[int, int, int, int]:
        """The virtual desktop rectangle in physical pixels: (x, y, width, height)."""
        u = self._u
        return (int(u.GetSystemMetrics(self.SM_XVIRTUALSCREEN)),
                int(u.GetSystemMetrics(self.SM_YVIRTUALSCREEN)),
                int(u.GetSystemMetrics(self.SM_CXVIRTUALSCREEN)),
                int(u.GetSystemMetrics(self.SM_CYVIRTUALSCREEN)))

    def cursor_pos(self):
        """(x, y) of the real cursor in screen pixels, or None when the call failed."""
        pt = self._POINT()
        if not self._u.GetCursorPos(self._ct.byref(pt)):
            return None
        return int(pt.x), int(pt.y)

    def nudge(self, x=None, y=None):
        """A 1-px relative move there and back (v3.14).

        The page tracks the square under the cursor from mouse-move messages.  After a
        SetCursorPos teleport (or a frame that coalesced the moves) it may still believe the
        cursor is on the PREVIOUS square - the button then goes down on the wrong piece (after
        castling the cursor sits on the king: "the king flies to c6 instead of the knight").
        Two relative moves give the page fresh move events on the square we are really on.
        """
        self._u.mouse_event(self.MOUSEEVENTF_MOVE, 1, 0, 0, 0)
        self._u.mouse_event(self.MOUSEEVENTF_MOVE, -1, 0, 0, 0)

    def move_to(self, x, y):
        px, py = int(round(float(x))), int(round(float(y)))
        vx, vy, vw, vh = self.desk_rect()
        nx, ny = win_normalize(px, py, vx, vy, vw, vh)
        self._u.mouse_event(self.MOUSEEVENTF_MOVE | self.MOUSEEVENTF_ABSOLUTE
                            | self.MOUSEEVENTF_VIRTUALDESK, nx, ny, 0, 0)
        # v3.14: the normalisation can be off (an unusual desktop layout, DPI scaling).  Measure
        # the error, correct the absolute coordinates and send a REAL move event again: a
        # SetCursorPos teleport leaves the page with the previous square under the cursor, and
        # then the button goes down on whatever piece stands there (after a castling drag the
        # cursor rests on the king - "the king flies to c6 instead of the knight").
        for _ in range(3):
            got = self.cursor_pos()
            if got is None or (abs(got[0] - px) <= 2 and abs(got[1] - py) <= 2):
                return
            nx = max(0, min(65535, nx + int(round((px - got[0]) * 65535.0 / max(1, vw - 1)))))
            ny = max(0, min(65535, ny + int(round((py - got[1]) * 65535.0 / max(1, vh - 1)))))
            self._u.mouse_event(self.MOUSEEVENTF_MOVE | self.MOUSEEVENTF_ABSOLUTE
                                | self.MOUSEEVENTF_VIRTUALDESK, nx, ny, 0, 0)
        got = self.cursor_pos()
        if got is not None and (abs(got[0] - px) > 2 or abs(got[1] - py) > 2):
            # input injection is blocked when the target window runs elevated (UIPI) - then
            # the cursor did not move at all.  SetCursorPos is never blocked, so the cursor
            # still follows the path instead of freezing in one spot; the nudge (see below)
            # keeps the page informed about where the cursor really is.
            self._u.SetCursorPos(px, py)
            if not getattr(self, "_warned", False):
                self._warned = True
                print("[mouse] mouse input is blocked (the game window runs as "
                      "administrator?) - the cursor moves, but the page may not see the "
                      "drag. Start this app as administrator too.", flush=True)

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

    def cursor_pos(self):
        try:
            p = self._pg.position()
            return int(p[0]), int(p[1])
        except Exception:  # noqa: BLE001
            return None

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


def _wait_cursor(mouse, x: float, y: float, tol: float = 2.0,
                 timeout_s: float = 0.25) -> bool:
    """True once the real cursor is at (x, y); True at once when the backend cannot tell (v3.14)."""
    pos = getattr(mouse, "cursor_pos", None)
    if not callable(pos):
        return True
    deadline = time.time() + max(0.0, float(timeout_s))
    while True:
        try:
            p = pos()
        except Exception:  # noqa: BLE001
            return True
        if p is None:
            return True
        if abs(float(p[0]) - x) <= tol and abs(float(p[1]) - y) <= tol:
            return True
        if time.time() >= deadline:
            return False
        time.sleep(0.004)


def _nudge(mouse, x: float, y: float) -> None:
    """A tiny real move at (x, y) so the page knows which square the cursor is on (v3.14)."""
    n = getattr(mouse, "nudge", None)
    if callable(n):
        try:
            n(x, y)
        except Exception:  # noqa: BLE001 - a nicety, never a reason to fail a drag
            pass


def click_at(mouse, x, y, hold_ms: float = 45.0, pre_ms: float = 40.0) -> bool:
    """Move the cursor to (x, y) and click there: a real move, button down, button up.

    v3.18: the puzzle "Next" button on rochess (Roblox).  The cursor is put on the point with
    a real move event and the button is always released in `finally` - a stuck button is worse
    than a missed click.
    """
    if mouse is None:
        return False
    x, y = float(x), float(y)
    pressed = False
    try:
        mouse.move_to(x, y)
        if not _wait_cursor(mouse, x, y):
            mouse.move_to(x, y)               # the first move was lost: one more
            _wait_cursor(mouse, x, y, timeout_s=0.15)
        _nudge(mouse, x, y)                   # a real move event on the point itself
        time.sleep(max(0.0, pre_ms / 1000.0))
        mouse.button_down()
        pressed = True
        time.sleep(max(0.0, hold_ms / 1000.0))
        return True
    finally:
        if pressed:
            try:
                mouse.button_up()
            except Exception:  # noqa: BLE001
                pass


def drag_move(mouse, p_from, p_to, steps: int = 16, step_ms: float = 6.5,
              hold_ms: float = 45.0, pre_ms: float = 60.0, grab_px: float = 4.0) -> bool:
    """Press the button on `p_from`, drag to `p_to`, release. True when the events were sent.

    The same thing a hand does: cursor on the piece, button DOWN, a short pause, a grab move
    of a few pixels towards the target (the site starts the drag on the first mouse move with
    the button held - a move of 0 px never starts it), the smooth path, a short hold on the
    target, button UP.  The button is always released in `finally` - a stuck button is worse
    than a failed drag.

    v3.13: the whole gesture takes 254 ms instead of 390 ms (1.5x faster): the same 16 steps
    (the browser needs a real path of move events), the pauses cut from 90/70 ms to 60/45 ms
    and the step from 10 ms to 6.5 ms.

    v3.14: the button is pressed only after the cursor is PROVEN to be on the source square
    (`_wait_cursor` + a 1-px `nudge`, both real move events).  Without that the page could
    still hold the previous square under the cursor - after a castling drag the cursor rests
    on the king, and the next drag picked the king up instead of the knight.
    """
    if mouse is None:
        return False
    x0, y0 = float(p_from[0]), float(p_from[1])
    x1, y1 = float(p_to[0]), float(p_to[1])
    dx, dy = x1 - x0, y1 - y0
    dist = (dx * dx + dy * dy) ** 0.5
    pressed = False
    try:
        mouse.move_to(x0, y0)
        if not _wait_cursor(mouse, x0, y0):
            mouse.move_to(x0, y0)                 # the first move was lost: one more
            _wait_cursor(mouse, x0, y0, timeout_s=0.15)
        _nudge(mouse, x0, y0)                     # a real move event on the source square
        time.sleep(max(0.0, pre_ms / 1000.0))
        if not _wait_cursor(mouse, x0, y0, timeout_s=0.0):
            mouse.move_to(x0, y0)                 # the cursor drifted during the pause
            _nudge(mouse, x0, y0)
            time.sleep(0.02)
            _wait_cursor(mouse, x0, y0, timeout_s=0.15)
        mouse.button_down()
        pressed = True
        time.sleep(max(0.0, hold_ms / 1000.0))
        for i in range(1, steps + 1):
            t = i / steps
            e = t * t * (3 - 2 * t)                 # smoothstep: slow start, slow finish
            if i == 1 and dist > 1.0:
                # the grab: the first move with the button held is at least `grab_px` long.
                # A tiny first step (smoothstep starts at ~1% of the path) can stay below
                # the browser's drag start, and then the whole path is a "click and hover".
                e = max(e, min(1.0, grab_px / dist))
            mouse.move_to(x0 + dx * e, y0 + dy * e)
            time.sleep(max(0.0, step_ms / 1000.0))
        time.sleep(max(0.0, hold_ms / 1000.0))      # settle on the target before the drop
        return True
    finally:
        if pressed:
            try:
                mouse.button_up()
            except Exception:  # noqa: BLE001
                pass
