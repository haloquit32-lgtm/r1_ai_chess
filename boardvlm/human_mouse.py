"""v3.21: a mouse that moves like a person (the lite build's auto-play).

The lite build now plays its own moves with the mouse, but like a human would:

  * the cursor does NOT go in a straight line: the path is a quadratic Bezier curve with a
    random sideways bend, plus a small hand tremor along the way;
  * the speed is not constant: the path is eased (slow start, fast middle, slow end) and every
    step gets its own duration (log-normal jitter), with an occasional micro-pause;
  * a long move overshoots a little and comes back;
  * the cursor lands exactly on the centre of the target square (the site needs the square);
  * the approach to the piece and the drag itself are two separate human moves, with a small
    dwell before pressing and before releasing.

Nothing from `boardvlm.autoplay` is imported here: the lite import graph stays small.
"""
from __future__ import annotations

import math
import time

import numpy as np


# --------------------------------------------------------------------------- path
def human_points(p_from, p_to, rng: np.random.Generator | None = None,
                 min_steps: int = 12, max_steps: int = 64) -> list[tuple[int, int, float]]:
    """A human-like path: [(x, y, dt_ms), ...] from `p_from` to `p_to` (last point = p_to).

    `dt_ms` is how long the step takes: the sum is the total time of the move (roughly
    0.25 s for a short move, ~0.7 s for a full-board drag), jittered by `rng`.
    """
    rng = rng or np.random.default_rng()
    x0, y0 = float(p_from[0]), float(p_from[1])
    x1, y1 = float(p_to[0]), float(p_to[1])
    dx, dy = x1 - x0, y1 - y0
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        return [(int(round(x1)), int(round(y1)), float(rng.uniform(15.0, 45.0)))]
    ux, uy = dx / dist, dy / dist
    nx, ny = -uy, ux                                  # the sideways direction of the curve

    # --- the curve: a quadratic Bezier with a bend of 5..19 % of the distance
    bend = float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.05, 0.19)) * min(dist, 700.0)
    cx = x0 + dx * float(rng.uniform(0.42, 0.58)) + nx * bend
    cy = y0 + dy * float(rng.uniform(0.42, 0.58)) + ny * bend

    n = int(round(dist / float(rng.uniform(9.0, 18.0))))
    n = max(min_steps, min(max_steps, n))
    t = np.arange(1, n + 1, dtype=np.float64) / n
    ease = t * t * (3.0 - 2.0 * t)                    # slow start, fast middle, slow end
    ease = np.clip(ease + rng.normal(0.0, 0.018, n), 1e-4, 1.0)
    ease = np.sort(ease)
    ease[-1] = 1.0
    s = 1.0 - ease
    bx = s * s * x0 + 2.0 * s * ease * cx + ease * ease * x1
    by = s * s * y0 + 2.0 * s * ease * cy + ease * ease * y1

    # --- hand tremor: stronger in the middle of the move
    amp = float(rng.uniform(0.5, 1.6))
    trem = rng.normal(0.0, 1.0, n) * amp * (0.4 + np.sin(np.pi * t))
    bx = bx + nx * trem
    by = by + ny * trem

    # --- a long move overshoots the target by a few pixels, then corrects
    if dist > 90.0 and float(rng.random()) < 0.55:
        over = float(rng.uniform(2.0, 7.0))
        bx[-1] = x1 + ux * over
        by[-1] = y1 + uy * over
        bx = np.append(bx, x1)
        by = np.append(by, y1)
    bx[-1], by[-1] = x1, y1

    # --- timing: each step its own duration, proportional to the distance it covers
    px = np.concatenate([[x0], bx])
    py = np.concatenate([[y0], by])
    seg = np.maximum(np.hypot(np.diff(px), np.diff(py)), 0.35)
    w = seg ** 0.85 * rng.lognormal(0.0, 0.22, len(seg))
    base_ms = float(rng.uniform(120.0, 220.0)) + dist * float(rng.uniform(0.35, 0.70))
    dts = w / w.sum() * base_ms
    if len(dts) > 6 and float(rng.random()) < 0.35:
        k = int(rng.integers(max(0, len(dts) // 3), max(1, 2 * len(dts) // 3)))
        dts[k] += float(rng.uniform(30.0, 110.0))     # the hand hesitates
    dts = np.round(dts, 1)

    out: list[tuple[int, int, float]] = []
    for i in range(len(bx)):
        out.append((int(round(float(bx[i]))), int(round(float(by[i]))), float(dts[i])))
    out[-1] = (int(round(x1)), int(round(y1)), out[-1][2])
    return out


# --------------------------------------------------------------------------- the mouse
class NullMouse:
    """A mouse that only records what it was asked to do (dry run, tests)."""

    def __init__(self):
        self.log: list[tuple] = []
        self.x = 0
        self.y = 0
        self.down = False

    def move_to(self, x, y):
        self.x, self.y = int(round(float(x))), int(round(float(y)))
        self.log.append(("move", self.x, self.y))

    def button_down(self):
        self.down = True
        self.log.append(("down", self.x, self.y))

    def button_up(self):
        self.down = False
        self.log.append(("up", self.x, self.y))

    def cursor_pos(self):
        return self.x, self.y


class WinMouse:
    """Windows mouse via user32 (SetCursorPos / mouse_event), DPI aware."""

    def __init__(self):
        import ctypes
        self._ct = ctypes.windll.user32
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:  # noqa: BLE001
            pass

    def move_to(self, x, y):
        self._ct.SetCursorPos(int(round(float(x))), int(round(float(y))))

    def cursor_pos(self):
        import ctypes

        class POINT(ctypes.Structure):
            _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

        p = POINT()
        self._ct.GetCursorPos(ctypes.byref(p))
        return int(p.x), int(p.y)

    def button_down(self):
        self._ct.mouse_event(0x0002, 0, 0, 0, 0)      # LEFTDOWN

    def button_up(self):
        self._ct.mouse_event(0x0004, 0, 0, 0, 0)      # LEFTUP


def make_mouse(dry_run: bool = False):
    """The real mouse on Windows, a recording one in a dry run / on other systems."""
    if dry_run:
        return NullMouse()
    try:
        import sys
        if sys.platform == "win32":
            return WinMouse()
    except Exception:  # noqa: BLE001
        pass
    return NullMouse()


# --------------------------------------------------------------------------- drag
def drag_move_human(mouse, p_from, p_to, rng: np.random.Generator | None = None,
                    sleep=time.sleep, hold_ms: tuple[float, float] = (35.0, 85.0)) -> dict:
    """Drag a piece from `p_from` to `p_to` the way a person does.

    The cursor travels to the piece along a curve, pauses a little, presses, drags along
    another curve (its own speed profile), holds briefly and releases on the centre of the
    target square.  Returns {"points", "duration_ms", "from", "to"} - the tests use it.
    """
    rng = rng or np.random.default_rng()
    cur = mouse.cursor_pos()
    if math.hypot(p_from[0] - cur[0], p_from[1] - cur[1]) > 24.0:
        for x, y, dt in human_points(cur, p_from, rng):
            mouse.move_to(x, y)
            sleep(dt / 1000.0)
    # press on the piece: a person does not press instantly after arriving
    sleep(float(rng.uniform(*hold_ms)) / 1000.0)
    mouse.button_down()
    try:
        sleep(float(rng.uniform(25.0, 60.0)) / 1000.0)
        pts = human_points(p_from, p_to, rng)
        total = 0.0
        for x, y, dt in pts:
            mouse.move_to(x, y)
            sleep(dt / 1000.0)
            total += dt
        # the piece is on the target square but the button is still held for a moment
        sleep(float(rng.uniform(30.0, 90.0)) / 1000.0)
    finally:
        mouse.button_up()
    return {"points": pts, "duration_ms": round(total, 1),
            "from": (int(round(p_from[0])), int(round(p_from[1]))),
            "to": (int(round(p_to[0])), int(round(p_to[1])))}
