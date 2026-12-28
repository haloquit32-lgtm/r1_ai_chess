"""v3.5 arrows: glowing gradient arrows (the reference look).

Look:
    * the shaft tapers: thin at the tail, wider at the head base;
    * the tail is translucent and fades in, the tip is bright and solid;
    * soft bloom (glow) around the whole arrow, stronger near the head;
    * swept-back arrowhead with a concave back edge and a white-hot core;
    * a KNIGHT move is drawn as an L-shaped path (the long leg first, then the short leg)
      with a rounded 90-degree bend -- the reference "L-SHAPED ARROW";
      every other move is a straight arrow -- the reference "STRAIGHT ARROW".

Geometry lives here. live.py keeps the old `arrow_geo` / `arrow_outline` helpers (tests and
diagnostics use them); `draw_sleek_arrow` and `draw_sleek_arrow_tk` now call this module.
"""
from __future__ import annotations

import math

import chess
import cv2
import numpy as np

from . import cv_board

WARP = 800
DEFAULT_SCALE = 0.70
BEND_FRAC = 0.42          # fillet radius of the L-shaped knight arrow, in squares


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
    """Screen polyline of the arrow: [tail, tip] or [tail, corner, tip] for a knight move."""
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


def rounded_path(pts, radius: float, n_arc: int = 10) -> np.ndarray:
    """Polyline with the corners rounded by a circular fillet (90-degree bend)."""
    P = [np.asarray(p, dtype=np.float64) for p in pts]
    if len(P) < 3:
        return np.array(P, dtype=np.float64)
    out = [P[0]]
    for i in range(1, len(P) - 1):
        a, b, c = P[i - 1], P[i], P[i + 1]
        v1, v2 = b - a, c - b
        l1, l2 = float(np.hypot(*v1)), float(np.hypot(*v2))
        if l1 < 1e-6 or l2 < 1e-6:
            out.append(b)
            continue
        u1, u2 = v1 / l1, v2 / l2
        r = min(radius, 0.45 * l1, 0.45 * l2)
        center = b - u1 * r + u2 * r
        for t in np.linspace(0.0, math.pi / 2.0, n_arc + 1):
            out.append(center - u2 * r * math.cos(t) + u1 * r * math.sin(t))
    out.append(P[-1])
    return np.array(out, dtype=np.float64)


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


def arrow_shape(path_pts, cell: float, k: float = DEFAULT_SCALE):
    """All polygons of the arrow (screen coordinates): tapered shaft + swept head."""
    path = rounded_path(path_pts, BEND_FRAC * cell)
    pts, s = resample(path, max(2.0, cell * 0.05))
    S = float(s[-1])
    if S < 4.0:
        return None
    d = np.gradient(pts, axis=0)
    ln = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)
    tang = d / ln[:, None]
    nrm = np.stack([-tang[:, 1], tang[:, 0]], axis=1)

    hl = min(cell * 0.62 * k, 0.55 * S)          # head length
    hw = cell * 0.30 * k                         # head half-width
    w0 = cell * 0.028 * k                        # half-width at the tail (thin)
    w1 = cell * 0.090 * k                        # half-width at the head base (wider)
    s_head = max(S - hl * 0.78, 1e-3)            # the shaft runs into the head

    idx = np.flatnonzero(s <= s_head)
    if len(idx) == 0:
        idx = np.array([0])
    sp, sn, ss = pts[idx], nrm[idx], s[idx]
    w = w0 + (w1 - w0) * np.clip(ss / max(s_head, 1e-6), 0.0, 1.0)
    left = sp + sn * w[:, None]
    right = sp - sn * w[:, None]
    shaft = np.concatenate([left, right[::-1]], axis=0)

    tip = pts[-1]
    u, nn = tang[-1], nrm[-1]
    wing_l = tip - u * hl + nn * hw
    wing_r = tip - u * hl - nn * hw
    ctrl = tip - u * hl * 0.32                   # concave back edge (the "swallow" notch)
    arc = []
    for q in np.linspace(0.0, 1.0, 12)[1:-1]:
        arc.append((1 - q) ** 2 * wing_l + 2 * (1 - q) * q * ctrl + q ** 2 * wing_r)
    head = np.array([tip, wing_l, *arc, wing_r], dtype=np.float64)

    return {"path": pts, "s": s, "S": S, "tang": tang, "nrm": nrm,
            "shaft": shaft, "head": head, "tip": tip, "hl": hl, "hw": hw,
            "w0": w0, "w1": w1, "s_head": s_head}


# --------------------------------------------------------------------------- colours
def _bgr(rgb) -> np.ndarray:
    return np.array([float(rgb[2]), float(rgb[1]), float(rgb[0])], dtype=np.float32)


def colour_at(rgb, t: float) -> tuple[int, int, int]:
    """Arrow colour at t (0 = tail, 1 = tip): deep at the tail, light at the tip."""
    c = np.array([float(rgb[2]), float(rgb[1]), float(rgb[0])], dtype=np.float32)   # BGR
    tail = c * 0.72
    tip = c + (255.0 - c) * 0.42
    v = tail + (tip - tail) * float(np.clip(t, 0.0, 1.0))
    return int(round(v[2])), int(round(v[1])), int(round(v[0]))    # -> RGB


def _hex(rgb_bgr) -> str:
    return "#%02x%02x%02x" % (int(round(rgb_bgr[2])), int(round(rgb_bgr[1])), int(round(rgb_bgr[0])))


# --------------------------------------------------------------------------- OpenCV
def draw_glow_arrow(frame_bgr: np.ndarray, quad_region, uci: str, rgb,
                    origin=(0, 0), flipped: bool = False, alpha: float = 0.95,
                    anchors=None, scale: float | None = None) -> np.ndarray:
    """One glowing arrow on a copy of the frame (straight or L-shaped for a knight)."""
    out = frame_bgr.copy()
    path = arrow_path_screen(uci, quad_region, origin=origin, flipped=flipped, anchors=anchors)
    if path is None:
        return out
    k = DEFAULT_SCALE if scale is None else max(0.2, float(scale))
    cell = _cell_size(quad_region)
    shp = arrow_shape(path, cell, k)
    if shp is None:
        return out
    pts, s, S = shp["path"], shp["s"], shp["S"]
    h, w = out.shape[:2]
    margin = int(round(cell * 0.60 * k + 10))
    x0 = max(0, int(math.floor(float(pts[:, 0].min()))) - margin)
    x1 = min(w, int(math.ceil(float(pts[:, 0].max()))) + margin + 1)
    y0 = max(0, int(math.floor(float(pts[:, 1].min()))) - margin)
    y1 = min(h, int(math.ceil(float(pts[:, 1].max()))) + margin + 1)
    if x1 <= x0 or y1 <= y0:
        return out
    H, W = y1 - y0, x1 - x0
    off = np.array([x0, y0], dtype=np.float64)

    mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mask, [np.round(shp["shaft"] - off).astype(np.int32)], 255, cv2.LINE_AA)
    cv2.fillPoly(mask, [np.round(shp["head"] - off).astype(np.int32)], 255, cv2.LINE_AA)
    m = mask.astype(np.float32) / 255.0

    # t (0 = tail, 1 = tip) for the mask pixels only: nearest point of the path
    ty, tx = np.nonzero(m > 0.004)
    t = np.zeros((H, W), np.float32)
    if len(tx):
        px = tx.astype(np.float32) + x0
        py = ty.astype(np.float32) + y0
        xs = pts[:, 0].astype(np.float32)
        ys = pts[:, 1].astype(np.float32)
        d2 = (px[:, None] - xs[None, :]) ** 2 + (py[:, None] - ys[None, :]) ** 2
        j = np.argmin(d2, axis=1)
        t[ty, tx] = (s[j] / S).astype(np.float32)

    c = _bgr(rgb)
    c_tail = c * 0.72
    c_tip = c + (255.0 - c) * 0.42
    col = c_tail[None, None, :] + (c_tip - c_tail)[None, None, :] * t[..., None]
    hot = np.clip((t - 0.78) / 0.22, 0.0, 1.0)[..., None] * 0.35     # white-hot core near the tip
    col = col * (1.0 - hot) + 255.0 * hot

    sub = out[y0:y1, x0:x1].astype(np.float32)
    # 1) bloom: two blurred copies, stronger towards the head
    src = (m * (0.10 + 0.90 * t)).astype(np.float32)
    sig1 = max(1.0, cell * 0.055 * k)
    sig2 = max(2.0, cell * 0.16 * k)
    glow = cv2.GaussianBlur(src, (0, 0), sig1) * 0.85 + cv2.GaussianBlur(src, (0, 0), sig2) * 0.75
    sub = sub + glow[..., None] * (c_tip * 0.9)[None, None, :] * (0.62 * alpha)
    # 2) translucent gradient fill (the tail fades in)
    a = (m * alpha * (0.45 + 0.55 * np.clip(t, 0.0, 1.0) ** 1.10))[..., None]
    sub = sub * (1.0 - a) + col * a
    out[y0:y1, x0:x1] = np.clip(sub, 0.0, 255.0).astype(np.uint8)
    return out


# --------------------------------------------------------------------------- Tk canvas
def draw_glow_arrow_tk(canvas, quad, origin, uci: str, rgb, flipped: bool = False,
                       anchors=None, scale: float | None = None, tags=None) -> None:
    """The same arrow on a Tk canvas (Tk has no alpha: gradient slices + bright head)."""
    path = arrow_path_screen(uci, quad, origin=origin, flipped=flipped, anchors=anchors)
    if path is None:
        return
    k = DEFAULT_SCALE if scale is None else max(0.2, float(scale))
    cell = _cell_size(np.asarray(quad, dtype=np.float32))
    shp = arrow_shape(path, cell, k)
    if shp is None:
        return
    pts, s, S = shp["path"], shp["s"], shp["S"]
    nrm = shp["nrm"]
    s_head = shp["s_head"]
    w0, w1 = shp["w0"], shp["w1"]

    def col_at(t: float) -> str:
        v = _bgr(rgb)
        tail = v * 0.72
        tip = v + (255.0 - v) * 0.42
        return _hex(tail + (tip - tail) * float(np.clip(t, 0.0, 1.0)))

    n_slices = 14
    for i in range(n_slices):
        sa = s_head * i / n_slices
        sb = s_head * (i + 1) / n_slices
        pa = np.array([np.interp(sa, s, pts[:, 0]), np.interp(sa, s, pts[:, 1])])
        pb = np.array([np.interp(sb, s, pts[:, 0]), np.interp(sb, s, pts[:, 1])])
        na = np.array([np.interp(sa, s, nrm[:, 0]), np.interp(sa, s, nrm[:, 1])])
        nb = np.array([np.interp(sb, s, nrm[:, 0]), np.interp(sb, s, nrm[:, 1])])
        na = na / max(1e-9, float(np.hypot(*na)))
        nb = nb / max(1e-9, float(np.hypot(*nb)))
        wa = w0 + (w1 - w0) * (sa / max(s_head, 1e-6))
        wb = w0 + (w1 - w0) * (sb / max(s_head, 1e-6))
        poly = [pa - na * wa, pb - nb * wb, pb + nb * wb, pa + na * wa]
        fill = col_at(((sa + sb) / 2.0) / S)
        canvas.create_polygon(*[float(v) for p in poly for v in p], fill=fill, outline=fill,
                              tags=tags or ())
    # tail cap (a small circle: Tk tests look for an oval, and it rounds the tail)
    r = max(1.0, float(w0))
    p0 = pts[0]
    canvas.create_oval(p0[0] - r, p0[1] - r, p0[0] + r, p0[1] + r, fill=col_at(0.0), outline=col_at(0.0),
                       tags=tags or ())
    fill = col_at(1.0)
    canvas.create_polygon(*[float(v) for p in shp["head"] for v in p], fill=fill, outline=fill,
                          tags=tags or ())
