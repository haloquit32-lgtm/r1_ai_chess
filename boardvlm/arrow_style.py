"""v3.7 arrows: solid flat arrows that match the RoChess reference look, in blue.

Measured on the reference screenshot (sizes are fractions of a board square):
    * the shaft has a constant width: 0.21 squares (half-width 0.105);
    * the head is a plain triangle: base 0.63 squares wide (half-width 0.315), 0.47 long;
    * the tail is a round cap (radius = shaft half-width); the cap centre sits 0.315 squares
      after the centre of the from-square and the tip stops 0.085 squares before the centre
      of the to-square, so the piece on the target square stays visible;
    * a knight move is an L: the long leg first, the corner is a sharp 90-degree joint that
      sits exactly on the centre of the corner square (no fillet);
    * a flat colour at ~80% opacity: no gradient, no glow, no outline.

Geometry lives here. live.py keeps the old `arrow_geo` / `arrow_outline` helpers (tests and
diagnostics use them); `draw_sleek_arrow` and `draw_sleek_arrow_tk` call this module.
"""
from __future__ import annotations

import math

import chess
import cv2
import numpy as np

from . import cv_board

WARP = 800
DEFAULT_SCALE = 1.0            # 1.0 = the reference size

# Reference proportions, in squares (board cell = 1.0)
SHAFT_HALF = 0.105             # half-width of the shaft
HEAD_HALF = 0.315              # half-width of the head base
HEAD_LEN = 0.470               # length of the head (tip -> base)
TAIL_INSET = 0.315             # the tail cap centre sits this far after the from-square centre
TIP_INSET = 0.085              # the tip stops this far before the to-square centre
ARROW_ALPHA = 0.80             # opacity of the flat fill


# --------------------------------------------------------------------------- geometry
def _cell_size(quad_screen) -> float:
    q = np.asarray(quad_screen, dtype=np.float64).reshape(4, 2)
    side = float(np.mean([np.hypot(*(q[(i + 1) % 4] - q[i])) for i in range(4)]))
    return side / 8.0


def _square_center_warped(square: int, warped_size: int = WARP, flipped: bool = False):
    f, r = chess.square_file(square), chess.square_rank(square)
    if flipped:
        f, r = 7 - f, 7 - r
    cell = warped_size / 8.0
    return (f + 0.5) * cell, (7 - r + 0.5) * cell


def _homography(quad_screen, warped_size: int = WARP) -> np.ndarray:
    src = np.array([[0, 0], [warped_size, 0], [warped_size, warped_size], [0, warped_size]],
                   dtype=np.float32)
    dst = cv_board.order_points(np.asarray(quad_screen, dtype=np.float32))
    return cv2.getPerspectiveTransform(src, dst)


def knight_bend_square(from_sq: int, to_sq: int) -> int | None:
    """The corner square of the L path for a knight move, or None for any other move.

    The long leg goes first (like the reference: knight g1 -> f3 goes g1 -> g3 -> f3).
    """
    ff, fr = chess.square_file(from_sq), chess.square_rank(from_sq)
    tf, tr = chess.square_file(to_sq), chess.square_rank(to_sq)
    df, dr = abs(tf - ff), abs(tr - fr)
    if sorted((df, dr)) != [1, 2]:
        return None
    return chess.square(ff, tr) if dr > df else chess.square(tf, fr)


def arrow_path_screen(uci: str, quad_screen, origin=(0, 0), warped_size: int = WARP,
                      flipped: bool = False, anchors=None):
    """Screen polyline of the arrow: [tail, tip] or [tail, corner, tip] for a knight move.

    The points are the centres of the from-square / corner-square / to-square (or the piece
    anchors). `arrow_shape` trims the ends and expands the polyline into the arrow itself.
    """
    try:
        a = chess.parse_square(uci[:2])
        b = chess.parse_square(uci[2:4])
    except (ValueError, TypeError, IndexError):
        return None
    bend = knight_bend_square(a, b)
    squares = [a, bend, b] if bend is not None else [a, b]
    warp_pts = []
    for k, sq in enumerate(squares):
        p = _square_center_warped(sq, warped_size, flipped)
        if anchors:
            try:
                anc = anchors[0] if k == 0 else (anchors[1] if k == len(squares) - 1 else None)
                if anc is not None:
                    p = (float(anc[0]), float(anc[1]))
            except (TypeError, IndexError):
                pass
        warp_pts.append(p)
    h = _homography(quad_screen, warped_size)
    arr = np.array(warp_pts, dtype=np.float32).reshape(-1, 1, 2)
    out = cv2.perspectiveTransform(arr, h).reshape(-1, 2)
    return [(float(x + origin[0]), float(y + origin[1])) for x, y in out]


def resample(pts: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Resample the polyline every `step` px; returns (points, arc length at each point)."""
    d = np.hypot(*np.diff(pts, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(d)])
    S = float(s[-1])
    n = max(2, int(math.ceil(S / max(step, 1e-3))) + 1)
    q = np.linspace(0.0, S, n)
    x = np.interp(q, s, pts[:, 0])
    y = np.interp(q, s, pts[:, 1])
    return np.stack([x, y], axis=1), q


def _trim_polyline(pts, head_trim: float, tail_trim: float, min_len: float = 1e-6):
    """Drop `tail_trim` px from the start and `head_trim` px from the end of a polyline."""
    P = [np.asarray(p, dtype=np.float64) for p in pts]
    if len(P) < 2:
        return None
    # 1) cut the tail
    while tail_trim > 1e-9 and len(P) >= 2:
        a, b = P[0], P[1]
        L = float(np.hypot(*(b - a)))
        if L <= 1e-9:
            P.pop(0)
            continue
        if tail_trim >= L - 1e-9:
            tail_trim -= L
            P.pop(0)
            continue
        P[0] = a + (b - a) * (tail_trim / L)
        tail_trim = 0.0
    # 2) cut the head
    while head_trim > 1e-9 and len(P) >= 2:
        a, b = P[-2], P[-1]
        L = float(np.hypot(*(b - a)))
        if L <= 1e-9:
            P.pop()
            continue
        if head_trim >= L - 1e-9:
            head_trim -= L
            P.pop()
            continue
        P[-1] = b - (b - a) * (head_trim / L)
        head_trim = 0.0
    if len(P) < 2:
        return None
    total = sum(float(np.hypot(*(P[i + 1] - P[i]))) for i in range(len(P) - 1))
    if total < min_len:
        return None
    return np.array(P, dtype=np.float64)


def arrow_shape(path_pts, cell: float, k: float = DEFAULT_SCALE):
    """Polygons of the reference arrow (screen coordinates).

    Returns a dict with:
        rects     list of shaft rectangles (one per straight leg; a knight move has two, the
                  joint is a sharp square corner)
        head      the triangular head (tip, left wing, right wing)
        tail_cap  (centre, radius) of the round tail cap
        tip       the tip point
        S         length of the arrow centre line (after trimming), px
        hl, hw    head length / half-width, w shaft half-width (px)
        w0, w1    alias of w kept for the old callers (the shaft does not taper any more)
    """
    k = max(0.05, float(k))
    P = _trim_polyline(path_pts, TIP_INSET * cell * k, TAIL_INSET * cell * k)
    if P is None:
        return None
    legs = []
    acc = 0.0
    for i in range(len(P) - 1):
        a, b = P[i], P[i + 1]
        L = float(np.hypot(*(b - a)))
        if L < 1e-6:
            continue
        legs.append((a, b, acc, acc + L))
        acc += L
    S = acc
    if S < 4.0:
        return None

    w = SHAFT_HALF * cell * k
    hw = HEAD_HALF * cell * k
    hl = min(HEAD_LEN * cell * k, 0.90 * S)

    end_a, end_b = legs[-1][0], legs[-1][1]
    u = (end_b - end_a) / max(1e-9, float(np.hypot(*(end_b - end_a))))
    n = np.array([-u[1], u[0]], dtype=np.float64)
    tip = end_b.copy()
    head = np.array([tip,
                     tip - u * hl + n * hw,
                     tip - u * hl - n * hw], dtype=np.float64)

    s_head = max(S - hl, 0.0)
    rects = []
    n_legs = len(legs)
    reached_head = False
    for i, (a, b, s0, s1) in enumerate(legs):
        if reached_head:
            break
        d = (b - a) / max(1e-9, s1 - s0)
        nn = np.array([-d[1], d[0]], dtype=np.float64)
        start = s0
        end = min(s1, s_head)
        if end <= start + 1e-6:
            continue
        p0 = a + d * (start - s0)
        p1 = a + d * (end - s0)
        ext0 = w if i > 0 else 0.0                 # sharp joint: the leg reaches w past it
        ext1 = w if (i < n_legs - 1 and abs(end - s1) < 1e-6) else 0.0
        p0e, p1e = p0 - d * ext0, p1 + d * ext1
        rects.append(np.array([p0e - nn * w, p1e - nn * w, p1e + nn * w, p0e + nn * w],
                              dtype=np.float64))
        if end >= s_head - 1e-6:
            reached_head = True
    if not rects:
        return None
    return {"rects": rects, "head": head, "tail_cap": (P[0].copy(), float(w)),
            "tip": tip, "S": S, "hl": hl, "hw": hw, "w": w, "w0": w, "w1": w,
            "s_head": s_head, "path": P}


# --------------------------------------------------------------------------- colours
def _bgr(rgb) -> np.ndarray:
    return np.array([float(rgb[2]), float(rgb[1]), float(rgb[0])], dtype=np.float32)


def colour_at(rgb, t: float) -> tuple[int, int, int]:
    """The arrow is a flat colour now: kept for old callers, ignores `t`."""
    return int(round(float(rgb[0]))), int(round(float(rgb[1]))), int(round(float(rgb[2])))


def _hex(rgb_bgr) -> str:
    return "#%02x%02x%02x" % (int(round(rgb_bgr[2])), int(round(rgb_bgr[1])), int(round(rgb_bgr[0])))


# --------------------------------------------------------------------------- OpenCV
def _bbox(polys, cap, margin: int, shape) -> tuple[int, int, int, int] | None:
    xs = [p[:, 0] for p in polys] + [np.array([cap[0][0] - cap[1], cap[0][0] + cap[1]])]
    ys = [p[:, 1] for p in polys] + [np.array([cap[0][1] - cap[1], cap[0][1] + cap[1]])]
    allx, ally = np.concatenate(xs), np.concatenate(ys)
    h, w = shape[:2]
    x0 = max(0, int(math.floor(float(allx.min()))) - margin)
    x1 = min(w, int(math.ceil(float(allx.max()))) + margin + 1)
    y0 = max(0, int(math.floor(float(ally.min()))) - margin)
    y1 = min(h, int(math.ceil(float(ally.max()))) + margin + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def draw_solid_arrow(frame_bgr: np.ndarray, quad_region, uci: str, rgb,
                     origin=(0, 0), flipped: bool = False, alpha: float = ARROW_ALPHA,
                     anchors=None, scale: float | None = None) -> np.ndarray:
    """One flat arrow (straight, or L-shaped for a knight) on a copy of the frame."""
    out = frame_bgr.copy()
    path = arrow_path_screen(uci, quad_region, origin=origin, flipped=flipped, anchors=anchors)
    if path is None:
        return out
    k = DEFAULT_SCALE if scale is None else max(0.05, float(scale))
    cell = _cell_size(quad_region)
    shp = arrow_shape(path, cell, k)
    if shp is None:
        return out
    cap_c, cap_r = shp["tail_cap"]
    box = _bbox([*shp["rects"], shp["head"]], shp["tail_cap"], 2, out.shape)
    if box is None:
        return out
    x0, y0, x1, y1 = box
    H, W = y1 - y0, x1 - x0
    off = np.array([x0, y0], dtype=np.float64)

    mask = np.zeros((H, W), np.uint8)
    for poly in shp["rects"]:
        cv2.fillPoly(mask, [np.round(poly - off).astype(np.int32)], 255, cv2.LINE_AA)
    cv2.fillPoly(mask, [np.round(shp["head"] - off).astype(np.int32)], 255, cv2.LINE_AA)
    cv2.circle(mask, (int(round(cap_c[0] - x0)), int(round(cap_c[1] - y0))),
               max(1, int(round(cap_r))), 255, -1, cv2.LINE_AA)

    a = (mask.astype(np.float32) / 255.0 * float(alpha))[..., None]
    col = _bgr(rgb)                                       # BGR
    sub = out[y0:y1, x0:x1].astype(np.float32)
    out[y0:y1, x0:x1] = np.clip(sub * (1.0 - a) + col[None, None, :] * a, 0.0, 255.0).astype(np.uint8)
    return out


# --------------------------------------------------------------------------- Tk canvas
def draw_solid_arrow_tk(canvas, quad, origin, uci: str, rgb, flipped: bool = False,
                        anchors=None, scale: float | None = None, tags=None) -> None:
    """The same flat arrow on a Tk canvas: shaft rectangles + tail oval + head polygon."""
    path = arrow_path_screen(uci, quad, origin=origin, flipped=flipped, anchors=anchors)
    if path is None:
        return
    k = DEFAULT_SCALE if scale is None else max(0.05, float(scale))
    cell = _cell_size(np.asarray(quad, dtype=np.float32))
    shp = arrow_shape(path, cell, k)
    if shp is None:
        return
    fill = _hex(_bgr(rgb))
    t = tags or ()
    for poly in shp["rects"]:
        canvas.create_polygon(*[float(v) for p in poly for v in p], fill=fill, outline=fill, tags=t)
    c0, r = shp["tail_cap"]
    canvas.create_oval(float(c0[0] - r), float(c0[1] - r), float(c0[0] + r), float(c0[1] + r),
                       fill=fill, outline=fill, tags=t)
    canvas.create_polygon(*[float(v) for p in shp["head"] for v in p], fill=fill, outline=fill, tags=t)


# Old names (live.py's draw_sleek_arrow* wrappers call these; v3.5 tests import them by name)
draw_glow_arrow = draw_solid_arrow
draw_glow_arrow_tk = draw_solid_arrow_tk
