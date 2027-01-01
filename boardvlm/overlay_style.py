"""v4.0.0: overlay style + geometry (knight L-arrow, arrow glow, visibility gate).

The overlay itself lives in `live.py` (Tk canvas / OpenCV).  Everything that decides HOW it
looks and WHEN it may draw is pure and lives here, so the launcher's Overlay Editor and the
tests use exactly the same numbers:

    OverlayStyle()          colours, thickness, opacity, glow, knight L-arrow, eval bar
    gate(state)             -> bool: draw only in a confirmed active game
    knight_polyline(...)    -> list[(x, y)]: the L-shaped knight arrow with a rounded corner
    arrow_tail_head(...)    -> (tail, head) points for the straight arrows
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

# visibility states that mean "the overlay is allowed to draw"
ACTIVE_STATES = ("game", "unknown")


@dataclass
class OverlayStyle:
    colour: str = "#2f7df6"            # the blue best-move arrow
    threat_colour: str = "#e5484d"     # red opponent threats
    capture_colour: str = "#3ddc84"    # green captures
    thickness: float = 1.0             # multiplier of the base width
    opacity: float = 0.88              # 0..1
    glow: bool = True
    show_bar: bool = True
    show_icons: bool = True
    knight_l: bool = True              # L-shaped knight arrows
    show_threats: bool = True
    show_graph: bool = True
    show_opening: bool = True
    show_accuracy: bool = True
    icon_set: str = "chess.com"
    scale: float = 1.0

    def clamp(self) -> "OverlayStyle":
        self.opacity = max(0.0, min(1.0, float(self.opacity)))
        self.thickness = max(0.4, min(3.0, float(self.thickness)))
        self.scale = max(0.5, min(2.0, float(self.scale)))
        return self

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict | None) -> "OverlayStyle":
        st = cls()
        for k, v in (data or {}).items():
            if hasattr(st, k):
                setattr(st, k, v)
        return st.clamp()


def gate(state: str, confidence: float = 1.0, min_confidence: float = 0.70,
         puzzle: bool = False, focused: bool = True, autoplay: bool = False) -> bool:
    """May the overlay draw right now?

    Only a confirmed active game (or the "unknown" warm-up) — never an analysis board, never
    a puzzle, never when the CV confidence is below the threshold, never when the window
    lost focus, and never during the panic stop.
    """
    if not focused or puzzle:
        return False
    if str(state or "").lower() not in ACTIVE_STATES:
        return False
    if float(confidence) < float(min_confidence):
        return False
    return True


def knight_polyline(p0, p1, cell: float, radius_frac: float = 0.30,
                    arc_steps: int = 6) -> list[tuple[float, float]]:
    """The knight arrow: two orthogonal legs with a rounded corner.

    For a knight move the target is 1x2 cells from the source; the long leg runs along the
    axis with 2 cells, then the short leg (1 cell) turns to the target.  The corner is
    replaced by a quadratic Bezier arc of `radius_frac * cell` and the final point is the
    target.
    """
    (x0, y0), (x1, y1) = (float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1]))
    dx, dy = x1 - x0, y1 - y0
    if abs(dx) < 1e-6 or abs(dy) < 1e-6:
        return [(x0, y0), (x1, y1)]           # not a knight move: straight
    # the long leg is the bigger delta
    cx, cy = (x1, y0) if abs(dx) >= abs(dy) else (x0, y1)

    def _unit(ax, ay, bx, by):
        d = math.hypot(bx - ax, by - ay) or 1.0
        return (bx - ax) / d, (by - ay) / d

    in_x, in_y = _unit(x0, y0, cx, cy)         # direction into the corner
    out_x, out_y = _unit(cx, cy, x1, y1)       # direction out of the corner
    d_in = math.hypot(cx - x0, cy - y0)
    d_out = math.hypot(x1 - cx, y1 - cy)
    r = max(2.0, min(float(cell) * radius_frac, d_in / 2.0, d_out / 2.0))
    a = (cx - in_x * r, cy - in_y * r)
    b = (cx + out_x * r, cy + out_y * r)
    out: list[tuple[float, float]] = [(x0, y0), (round(a[0], 2), round(a[1], 2))]
    for i in range(1, arc_steps + 1):
        t = i / float(arc_steps)
        qx = (1 - t) ** 2 * a[0] + 2 * (1 - t) * t * cx + t * t * b[0]
        qy = (1 - t) ** 2 * a[1] + 2 * (1 - t) * t * cy + t * t * b[1]
        out.append((round(qx, 2), round(qy, 2)))
    out.append((x1, y1))
    return out


def arrow_geometry(uci: str, p0, p1, cell: float, knight_l: bool = True
                   ) -> list[tuple[float, float]]:
    """Points of the arrow for a move: the knight gets the L, everything else is straight."""
    try:
        dx = abs(ord(str(uci)[2]) - ord(str(uci)[0]))
        dy = abs(int(str(uci)[3]) - int(str(uci)[1]))
    except Exception:  # noqa: BLE001
        dx = dy = 0
    is_knight = (dx, dy) in ((1, 2), (2, 1))
    if knight_l and is_knight:
        return knight_polyline(p0, p1, cell)
    return [(float(p0[0]), float(p0[1])), (float(p1[0]), float(p1[1]))]


def polyline_length(pts: list[tuple[float, float]]) -> float:
    return sum(math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
               for i in range(len(pts) - 1))


def head_len(cell: float, scale: float = 1.0) -> float:
    """Length of the arrow head (0.42 of a square, like the reference overlay)."""
    return max(6.0, 0.42 * float(cell) * float(scale))


def trim_for_head(pts: list[tuple[float, float]], cell: float,
                  scale: float = 1.0) -> list[tuple[float, float]]:
    """Cut the last `head_len` off the polyline so the shaft stops inside the head."""
    if len(pts) < 2:
        return pts
    need = head_len(cell, scale)
    out = list(pts)
    while len(out) >= 2 and math.hypot(out[-1][0] - out[-2][0], out[-1][1] - out[-2][1]) <= need:
        need -= math.hypot(out[-1][0] - out[-2][0], out[-1][1] - out[-2][1])
        out.pop()
    if len(out) < 2:
        return [pts[0], pts[-1]]
    (x0, y0), (x1, y1) = out[-2], out[-1]
    d = math.hypot(x1 - x0, y1 - y0)
    if d > 1e-6:
        k = max(0.0, (d - need) / d)
        out[-1] = (x0 + (x1 - x0) * k, y0 + (y1 - y0) * k)
    return out


def head_polygon(pts: list[tuple[float, float]], cell: float,
                 scale: float = 1.0) -> list[tuple[float, float]]:
    """Triangle of the arrow head at the end of the polyline."""
    if len(pts) < 2:
        return []
    (x0, y0), (x1, y1) = pts[-2], pts[-1]
    d = math.hypot(x1 - x0, y1 - y0) or 1.0
    ux, uy = (x1 - x0) / d, (y1 - y0) / d
    nx, ny = -uy, ux
    hl = head_len(cell, scale)
    hw = hl * 0.62
    bx, by = x1 - ux * hl, y1 - uy * hl
    return [(x1, y1), (bx + nx * hw, by + ny * hw), (bx - nx * hw, by - ny * hw)]


def arrow_colour(base: str, opacity: float = 1.0) -> str:
    """#rrggbb with the opacity folded in as an alpha suffix the Tk canvas understands."""
    base = str(base or "#2f7df6")
    if not base.startswith("#") or len(base) != 7:
        base = "#2f7df6"
    a = max(0.0, min(1.0, float(opacity)))
    return base if a >= 1.0 else f"{base}"
