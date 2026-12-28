"""Live mode: watch the screen, think with Stockfish, draw arrows over the board.

Threads:
  main thread   - grab a frame, detect/straighten the board, notice changes, redraw the overlay
  worker thread - Qwen-VL recognition -> BoardTracker -> Stockfish `go infinite` stream

The worker is restarted on every board change; Stockfish is stopped immediately, so the
arrows always belong to the position that is on screen right now.
"""
from __future__ import annotations

import math
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass, field

import chess
import cv2
import numpy as np

from . import arrow_reader, arrow_style, cv_board, fen_utils, hotkeys, synth, think
from .coach import coach_lines, threat_map
from .autoplay import drag_move, left_button_down, make_mouse
from .engine import EngineError, Stockfish, format_score, score_to_white
from .pipeline import Recognition, recognize
from .vision import BaseVision

try:  # newer vision.py ships a backend health check; stay compatible with older copies
    from .vision import check_backend, friendly_error
except ImportError:  # pragma: no cover
    def check_backend(vision, timeout: float = 3.0):
        return True, "backend check unavailable in this version"

    def friendly_error(exc, vision=None):
        return f"{type(exc).__name__}: {exc}"

WARP = cv_board.BOARD  # 800

# How big the move arrows are relative to the square (1.0 = the v2.x look).
# v3.3: 0.70 -- the user asked for 70% arrows (same shape, 30% slimmer everywhere).
ARROW_SCALE = 0.70

# an arrow must stay on the board this long before the move is rated (it is still growing
# while the player drags the mouse)
ARROW_CONFIRM_S = 0.12

# Eval bar geometry: bar width and the gap to the board (fractions of a square).
# v3.3: very thin, like the RoChess analysis bar (~6 px at an 800 px board).
EVAL_BAR_WIDTH_FRAC = 0.06
EVAL_BAR_GAP_FRAC = 0.03
EVAL_BAR_MIN_PX = 3.0
EVAL_BAR_MAX_PX = 10.0
# white share of the bar: 50% at 0.00, ~62% at +1.00, ~86% at +5.00, full at mate
EVAL_BAR_TANH = 450.0

# BGR for OpenCV, hex for Tk
ARROW_BGR = [(60, 190, 60), (240, 140, 40), (160, 160, 160)]
ARROW_HEX = ["#3cbe3c", "#f08c28", "#a0a0a0"]
# the same, but for the OPPONENT's move: blue tones, so it is visible at once that the arrow is
# not "your" move (Stockfish always answers for the side to move)
ARROW_BGR_OPP = [(200, 150, 60), (170, 135, 90), (140, 140, 140)]
ARROW_HEX_OPP = ["#3c96c8", "#5a87aa", "#8c8c8c"]

# Colour scale for square outlines: the best move is green, then the colour drifts towards
# yellow / orange / red as the evaluation drops (in centipawns) compared to the best line.
# (delta_cp, (R, G, B))
GRADE_SCALE = [
    (0.0, (0x3c, 0xbe, 0x3c)),     # best move - pleasant green
    (25.0, (0x8f, 0xd1, 0x3c)),    # ~equal, a bit yellowish
    (60.0, (0xe8, 0xc8, 0x1e)),    # yellow
    (120.0, (0xf0, 0x8c, 0x28)),   # orange
    (250.0, (0xe0, 0x3a, 0x3a)),   # red: the move loses a lot
]
GRADE_SCALE_OPP = [                # the opponent's move: blue tones
    (0.0, (0x3c, 0x96, 0xc8)),
    (60.0, (0x5a, 0x87, 0xaa)),
    (200.0, (0x8c, 0x8c, 0x8c)),
]


def grade_colour(delta_cp: float, opponent: bool = False) -> tuple[int, int, int]:
    """(R, G, B) for an eval drop in centipawns vs. the best line; interpolated smoothly."""
    scale = GRADE_SCALE_OPP if opponent else GRADE_SCALE
    d = max(0.0, float(delta_cp))
    if d <= scale[0][0]:
        return scale[0][1]
    for (d0, c0), (d1, c1) in zip(scale, scale[1:]):
        if d <= d1:
            t = (d - d0) / (d1 - d0)
            return tuple(int(round(a + (b - a) * t)) for a, b in zip(c0, c1))
    return scale[-1][1]


def rgb_to_bgr(rgb) -> tuple[int, int, int]:
    return int(rgb[2]), int(rgb[1]), int(rgb[0])


def rgb_to_hex(rgb) -> str:
    return "#%02x%02x%02x" % (int(rgb[0]), int(rgb[1]), int(rgb[2]))


def hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def line_cp(info: dict) -> float | None:
    """Score of a Stockfish line in centipawns, from the side-to-move point of view."""
    if not info or "score" not in info:
        return None
    s = float(info.get("score", 0))
    if info.get("score_kind") == "mate":
        return (1.0 if s > 0 else -1.0) * (100000.0 - abs(s) * 100.0)
    return s


# ------------------------------------------------------------------ geometry
def square_center_warped(square: chess.Square, warped_size: int = WARP,
                         flipped: bool = False) -> tuple[float, float]:
    """Centre of a square in the straightened 800x800 board.

    `flipped=False`: rank 8 on top, file a on the left (the usual orientation).
    `flipped=True`:  the board on screen is rotated 180 - black at the bottom (playing black).
    """
    f, r = chess.square_file(square), chess.square_rank(square)
    if flipped:
        f, r = 7 - f, 7 - r
    cell = warped_size / 8
    return (f + 0.5) * cell, (7 - r + 0.5) * cell


def piece_center_warped(warp: np.ndarray, square: chess.Square, flipped: bool = False,
                        warped_size: int = WARP) -> tuple[float, float] | None:
    """Центр фигуры на клетке (в координатах выпрямленной доски) или None, если клетка пустая.

    Центр клетки и центр нарисованной фигуры — не одно и то же: у фигуры широкая подставка,
    и её середина на пару пикселей ниже середины клетки. Поэтому берём маску фигуры (всё,
    что по цвету отличается от клетки у краёв) и её bbox-центр: стрелка выходит ровно из
    середины фигуры, а не из середины клетки.
    """
    if warp is None or getattr(warp, "ndim", 0) != 3:
        return None
    cell = warped_size / 8.0
    f, r = chess.square_file(square), chess.square_rank(square)
    if flipped:
        f, r = 7 - f, 7 - r
    col, row = f, 7 - r
    x0, y0 = int(round(col * cell)), int(round(row * cell))
    x1, y1 = int(round((col + 1) * cell)), int(round((row + 1) * cell))
    block = warp[y0:y1, x0:x1]
    if block.size == 0:
        return None
    h, w = block.shape[:2]
    b = 4
    if h <= 2 * b or w <= 2 * b:
        return None
    blk = block.astype(np.float32)
    ring = np.concatenate([blk[:b].reshape(-1, 3), blk[-b:].reshape(-1, 3),
                           blk[:, :b].reshape(-1, 3), blk[:, -b:].reshape(-1, 3)])
    base = np.median(ring, axis=0)
    diff = np.abs(blk - base).sum(2)
    mask = (diff > 55.0).astype(np.uint8)
    n, _lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    best = None
    for i in range(1, n):
        x, y, bw, bh, area = (int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 2]),
                              int(stats[i, 3]), int(stats[i, 4]))
        if area < 0.015 * w * h:
            continue
        if bw > 0.9 * w and bh > 0.9 * h:      # рамка по краю клетки, а не фигура
            continue
        if best is None or area > best[4]:
            best = (x, y, bw, bh, area)
    if best is None:
        return None
    x, y, bw, bh, _ = best
    return (x0 + x + (bw - 1) / 2.0, y0 + y + (bh - 1) / 2.0)


def quad_homography(quad_screen, warped_size: int = WARP) -> np.ndarray:
    """3x3 homography: straightened board -> screen quad (tl, tr, br, bl order is enforced)."""
    src = np.array([[0, 0], [warped_size, 0], [warped_size, warped_size], [0, warped_size]], dtype=np.float32)
    dst = cv_board.order_points(np.asarray(quad_screen, dtype=np.float32))
    return cv2.getPerspectiveTransform(src, dst)


def arrow_points_screen(uci: str, quad_screen, origin=(0, 0), warped_size: int = WARP,
                        flipped: bool = False, anchors=None):
    """Screen coordinates (x0,y0),(x1,y1) of an arrow for a UCI move, or None.

    `flipped=True` when the board on screen is rotated 180 (black at the bottom).
    `anchors` = (точка_откуда, точка_куда) в координатах выпрямленной доски (центры фигур);
    None вместо точки — взять центр клетки."""
    try:
        a = chess.parse_square(uci[:2])
        b = chess.parse_square(uci[2:4])
    except ValueError:
        return None
    a2 = square_center_warped(a, warped_size, flipped)
    b2 = square_center_warped(b, warped_size, flipped)
    if anchors:
        try:
            if anchors[0] is not None:
                a2 = anchors[0]
            if len(anchors) > 1 and anchors[1] is not None:
                b2 = anchors[1]
        except (TypeError, IndexError):
            pass
    h = quad_homography(quad_screen, warped_size)
    pts = np.array([[a2], [b2]], dtype=np.float32)
    out = cv2.perspectiveTransform(pts, h).reshape(2, 2)
    (x0, y0), (x1, y1) = out
    return (int(round(x0 + origin[0])), int(round(y0 + origin[1]))), (int(round(x1 + origin[0])), int(round(y1 + origin[1])))


def square_corners_warped(square: chess.Square, warped_size: int = WARP,
                          flipped: bool = False, inset: float = 0.0):
    """The 4 corners of a square in the straightened board (tl, tr, br, bl)."""
    f, r = chess.square_file(square), chess.square_rank(square)
    if flipped:
        f, r = 7 - f, 7 - r
    cell = warped_size / 8.0
    x0, y0 = f * cell, (7 - r) * cell
    x1, y1 = x0 + cell, y0 + cell
    pad = inset * cell
    return [(x0 + pad, y0 + pad), (x1 - pad, y0 + pad), (x1 - pad, y1 - pad), (x0 + pad, y1 - pad)]


def square_corners_screen(square: chess.Square, quad_screen, origin=(0, 0),
                          warped_size: int = WARP, flipped: bool = False, inset: float = 0.0):
    """The 4 corners of a square in screen coordinates (ints), or None."""
    h = quad_homography(quad_screen, warped_size)
    pts = np.array([square_corners_warped(square, warped_size, flipped, inset)], dtype=np.float32)
    out = cv2.perspectiveTransform(pts, h).reshape(4, 2)
    return [(int(round(x + origin[0])), int(round(y + origin[1]))) for x, y in out]


def move_squares(uci: str):
    """(from_square, to_square) of a UCI move, or None."""
    try:
        return chess.parse_square(uci[:2]), chess.parse_square(uci[2:4])
    except Exception:  # noqa: BLE001
        return None


def draw_move_boxes(frame_bgr: np.ndarray, quad_region, boxes, origin=(0, 0),
                    flipped: bool = False) -> np.ndarray:
    """Draw square outlines (from-square + to-square) for the candidate moves.

    `boxes` items: (uci, bgr_colour, rank) or dicts with "uci" / "bgr" / "rank".
    The destination square gets a thicker outline than the piece's square, so a glance is
    enough: "this piece goes there". Best move is green, worse moves drift to red.
    """
    out = frame_bgr.copy()
    quad = np.asarray(quad_region, dtype=np.float32) + np.array(origin, dtype=np.float32)
    cell = float(np.linalg.norm(quad[1] - quad[0])) / 8.0
    t_to = max(2, int(round(cell * 0.10)))
    t_from = max(2, int(round(cell * 0.055)))
    for item in boxes:
        if isinstance(item, dict):
            uci, colour = item.get("uci"), item.get("bgr")
        else:
            uci, colour, _rank = item[0], item[1], item[2]
        if not uci or colour is None:
            continue
        sq = move_squares(uci)
        if sq is None:
            continue
        for sq_i, inset, thick in ((sq[0], 0.045, t_from), (sq[1], 0.02, t_to)):
            pts = square_corners_screen(sq_i, quad, origin=(0, 0), flipped=flipped, inset=inset)
            poly = np.array(pts, np.int32).reshape(-1, 1, 2)
            cv2.polylines(out, [poly], True, tuple(int(c) for c in colour), thick, cv2.LINE_AA)
    return out


# ------------------------------------------------------------------ the big arrow
@dataclass
class ArrowGeo:
    """Geometry of one move arrow in screen coordinates."""
    p0: np.ndarray          # centre of the from-square (the tail)
    p1: np.ndarray          # the tip (centre of the to-square, a little short of it)
    u: np.ndarray           # unit vector tail -> tip
    n: np.ndarray           # unit vector, perpendicular to u
    cell: float             # square size on screen, px
    L: float                # distance tail -> tip
    sw: float               # half-width of the shaft
    hw: float               # half-width of the head
    hl: float               # length of the head
    shaft_end: np.ndarray   # where the shaft runs into the head (barbed look)
    wing: np.ndarray        # the back corners of the head


def square_center_screen(square: chess.Square, quad_screen, origin=(0, 0),
                         warped_size: int = WARP, flipped: bool = False):
    """Centre of a square in screen coordinates (ints)."""
    h = quad_homography(quad_screen, warped_size)
    pt = np.array([[square_center_warped(square, warped_size, flipped)]], dtype=np.float32)
    out = cv2.perspectiveTransform(pt, h).reshape(2)
    return (int(round(float(out[0]) + origin[0])), int(round(float(out[1]) + origin[1])))


def arrow_geo(uci: str, quad_screen, origin=(0, 0), warped_size: int = WARP,
              flipped: bool = False, anchors=None, scale: float | None = None) -> "ArrowGeo | None":
    """Shape of the arrow for a UCI move: rounded tail, shaft, barbed head.

    `scale` scales the whole shape (shaft/head width and length, the dark outline) relative to
    the v2.x look: 0.70 = the current default (ARROW_SCALE), 1.0 = the old size.
    The tip is the exact centre of the destination square (v3.3: it used to stop a little
    short of it, which looked off-centre).
    """
    pts = arrow_points_screen(uci, quad_screen, origin=origin, warped_size=warped_size,
                              flipped=flipped, anchors=anchors)
    if pts is None:
        return None
    k = ARROW_SCALE if scale is None else max(0.2, float(scale))
    p0 = np.asarray(pts[0], dtype=np.float64)
    p1 = np.asarray(pts[1], dtype=np.float64)
    d = p1 - p0
    L = float(np.hypot(d[0], d[1]))
    if L < 6.0:
        return None
    u = d / L
    n = np.array([-u[1], u[0]])
    q = np.asarray(quad_screen, dtype=np.float64).reshape(4, 2)
    side = float(np.mean([np.hypot(*(q[(i + 1) % 4] - q[i])) for i in range(4)]))
    cell = side / 8.0
    sw = cell * 0.105 * k
    hw = cell * 0.31 * k
    hl = min(cell * 0.60 * k, 0.55 * L)
    tip = p1                              # v3.3: the tip lands exactly on the square centre
    shaft_end = tip - u * (hl * 0.76)      # the shaft runs into the head
    wing = tip - u * hl
    return ArrowGeo(p0=p0, p1=tip, u=u, n=n, cell=cell, L=L, sw=sw, hw=hw, hl=hl,
                    shaft_end=shaft_end, wing=wing)


def arrow_outline_width(geo: "ArrowGeo", scale: float | None = None) -> float:
    """Thickness of the dark outline around the arrow (px), follows the arrow scale."""
    k = ARROW_SCALE if scale is None else max(0.2, float(scale))
    return max(1.6, geo.cell * 0.032 * k)


def arrow_outline(g: ArrowGeo, fat: float = 0.0, n_arc: int = 16) -> list[tuple[float, float]]:
    """The whole arrow as one polygon (rounded tail -> right side -> head -> left side)."""
    sw, hw = g.sw + fat, g.hw + fat
    pts: list[tuple[float, float]] = []
    for k in range(n_arc + 1):             # rounded tail cap: left -> back -> right
        a = np.pi * k / n_arc
        p = g.p0 + g.n * (sw * np.cos(a)) - g.u * (sw * np.sin(a))
        pts.append((float(p[0]), float(p[1])))
    for p in (g.p0 - g.n * sw,
              g.shaft_end - g.n * sw,
              g.wing - g.u * fat - g.n * hw,
              g.p1 + g.u * fat,
              g.wing - g.u * fat + g.n * hw,
              g.shaft_end + g.n * sw,
              g.p0 + g.n * sw):
        pts.append((float(p[0]), float(p[1])))
    return pts


def arrow_colours(rgb, t: float) -> tuple[int, int, int]:
    """Colour along the arrow: t=0 tail (deep, a bit darker), t=1 tip (light)."""
    c = [float(x) for x in rgb]
    tail = [v * 0.72 for v in c]
    tip = [v + (255.0 - v) * 0.45 for v in c]
    return tuple(int(round(a + (b - a) * t)) for a, b in zip(tail, tip))


def draw_sleek_arrow(frame_bgr: np.ndarray, quad_region, uci: str, rgb,
                     origin=(0, 0), flipped: bool = False, alpha: float = 0.94,
                     anchors=None, scale: float | None = None) -> np.ndarray:
    """v3.5: glowing gradient arrow (straight, or L-shaped for a knight move).

    The look is the reference "L-SHAPED / STRAIGHT ARROW": tapered translucent shaft that
    fades in from the tail, soft bloom, swept-back arrowhead. Geometry + painting live in
    boardvlm/arrow_style.py.
    """
    k = ARROW_SCALE if scale is None else max(0.2, float(scale))
    return arrow_style.draw_glow_arrow(frame_bgr, quad_region, uci, rgb, origin=origin,
                                       flipped=flipped, alpha=alpha, anchors=anchors, scale=k)


def draw_sleek_arrow_tk(canvas, quad, origin, uci: str, rgb, flipped: bool = False,
                        anchors=None, scale: float | None = None, tags=None) -> None:
    """The same arrow on a Tk canvas: gradient slices along the path + bright head."""
    k = ARROW_SCALE if scale is None else max(0.2, float(scale))
    arrow_style.draw_glow_arrow_tk(canvas, quad, origin, uci, rgb, flipped=flipped,
                                   anchors=anchors, scale=k, tags=tags)


def draw_arrows(frame_bgr: np.ndarray, quad_region, arrows, origin=(0, 0), thickness: int | None = None,
                flipped: bool = False, scale: float | None = None) -> np.ndarray:
    """Draw arrows on a copy of a frame. `quad_region` is in region coordinates, `origin` = region offset on screen."""
    out = frame_bgr.copy()
    quad = np.asarray(quad_region, dtype=np.float32) + np.array(origin, dtype=np.float32)
    h, w = out.shape[:2]
    k = ARROW_SCALE if scale is None else max(0.2, float(scale))
    for item in arrows:
        uci = item[0]
        color = item[1]
        pts = arrow_points_screen(uci, quad, flipped=flipped)
        if pts is None:
            continue
        (x0, y0), (x1, y1) = pts
        t = thickness or max(2, int(round(min(w, h) * 0.007 * k)))
        cv2.arrowedLine(out, (x0, y0), (x1, y1), color, t, cv2.LINE_AA, tipLength=0.22)
    return out


# ------------------------------------------------------------------ position check
_PROBLEM_RU = {
    "missing king": "нет короля",
    "too much material": "слишком много фигур",
    "invalid position for standard chess": "недопустимая позиция",
    "position is not legal": "позиция недопустима",
    "position check failed": "не удалось проверить позицию",
    "white has no king": "нет белого короля",
    "black has no king": "нет чёрного короля",
    "too many kings": "больше двух королей",
    "too many white pawns": "слишком много белых пешек",
    "too many black pawns": "слишком много чёрных пешек",
    "pawn on rank 1 or 8": "пешка на последней линии",
    "too many white pieces": "слишком много белых фигур",
    "too many black pieces": "слишком много чёрных фигур",
    "bad castling rights": "неверные права рокировки",
    "invalid en-passant square": "неверное поле взятия на проходе",
    "the side that just moved is in check": "сторона, которая ходила, под шахом",
    "empty board": "пустая доска",
    "too many checking pieces": "слишком много шахующих фигур",
    "impossible check": "невозможный шах",
}


def board_problems(board: chess.Board | None) -> list[str]:
    """Why this position must NOT be sent to Stockfish (empty list = fine).

    Stockfish 17.1 crashes (SIGSEGV) on a position python-chess calls invalid: a missing king,
    an empty board, bad castling rights. One such crash killed the engine for good and the
    session kept showing '[Errno 22] Invalid argument' forever (the engine was never restarted).
    Every position is checked here before it goes to the engine.
    """
    if board is None:
        return ["нет позиции"]
    try:
        if board.is_valid():
            return []
        flags = fen_utils.status_flags(board) or ["position is not legal"]
    except Exception:  # noqa: BLE001
        flags = ["position check failed"]
    return [_PROBLEM_RU.get(f, f) for f in flags]


# ------------------------------------------------------------------ eval bar
def eval_share(info: dict | None, white_to_move: bool) -> tuple[float, str] | None:
    """(share of white 0..1, label) from a Stockfish info line: 0.5 = equal, 1.0 = white mates."""
    if not info or "score" not in info:
        return None
    kind, val = score_to_white(info, "w" if white_to_move else "b")
    if kind == "mate":
        share = 1.0 if val > 0 else 0.0
    else:
        share = 0.5 + 0.5 * math.tanh(val / EVAL_BAR_TANH)
    return float(min(1.0, max(0.0, share))), format_score(kind, val)


def eval_bar_rect(quad_screen, origin=(0, 0), side: str = "left") -> tuple[int, int, int, int] | None:
    """Screen rect (x0, y0, x1, y1) of the vertical eval bar next to the board."""
    if quad_screen is None:
        return None
    q = np.asarray(quad_screen, dtype=np.float64).reshape(4, 2) + np.asarray(origin, dtype=np.float64)
    side_px = float(np.mean([np.hypot(*(q[(i + 1) % 4] - q[i])) for i in range(4)]))
    cell = side_px / 8.0
    w = max(EVAL_BAR_MIN_PX, min(EVAL_BAR_MAX_PX, cell * EVAL_BAR_WIDTH_FRAC))
    gap = max(2.0, cell * EVAL_BAR_GAP_FRAC)
    left_x = float(min(q[0][0], q[3][0]))
    right_x = float(max(q[1][0], q[2][0]))
    top_y = int(round(float(min(q[0][1], q[1][1]))))
    bot_y = int(round(float(max(q[2][1], q[3][1]))))
    if side == "right":
        x0 = right_x + gap
        x1 = x0 + w
    else:
        x1 = left_x - gap
        x0 = x1 - w
    return (int(round(x0)), top_y, int(round(x1)), bot_y)


def strip_edge_density(frame: np.ndarray | None, rect, origin=(0, 0)) -> float:
    """How busy the screen area under `rect` looks: 0 = plain background, 1 = only edges."""
    if frame is None or rect is None or getattr(frame, "ndim", 0) != 3:
        return 0.0
    x0, y0, x1, y1 = rect
    ox, oy = origin
    H, W = frame.shape[:2]
    X0, Y0 = max(0, int(x0 - ox)), max(0, int(y0 - oy))
    X1, Y1 = min(W, int(x1 - ox)), min(H, int(y1 - oy))
    if X1 - X0 < 4 or Y1 - Y0 < 8:
        return 0.0       # outside the captured frame: nothing to evaluate, treat as free
    gray = cv2.cvtColor(frame[Y0:Y1, X0:X1], cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 130)
    return float((edges > 0).mean())


def eval_bar_place(frame: np.ndarray | None, quad_screen, origin=(0, 0),
                   side: str = "left") -> dict | None:
    """Where to draw the eval bar: always to the LEFT of the board (v3.2).

    The bar is never placed to the right of the board and never on the board itself while
    there is room in the strip to its left. If the board touches the left edge of the
    captured frame there is no strip: the bar is clamped to the frame edge instead of
    vanishing (it used to disappear for a frame and come back, which looked like flicker).
    `side`: "off" -> None, anything else -> left.
    """
    if quad_screen is None:
        return None
    if str(side).strip().lower() in ("off", "0", "none", "false", "no"):
        return None
    rect = eval_bar_rect(quad_screen, origin, "left")
    if rect is None:
        return None
    fits = True
    if frame is not None and getattr(frame, "ndim", 0) >= 2:
        fw, ox = int(frame.shape[1]), origin[0]
        fits = (rect[0] - ox) >= 2 and (rect[2] - ox) <= fw - 2
    dens = strip_edge_density(frame, rect, origin)
    if fits:
        return {"side": "left", "rect": rect, "free": bool(dens <= 0.02)}
    # no room left of the board inside the frame: keep the bar on screen, clamped to the edge
    x0, y0, x1, y1 = rect
    w = x1 - x0
    fw = int(frame.shape[1]) if (frame is not None and getattr(frame, "ndim", 0) >= 2) else None
    if fw is None:
        return None
    nx0 = max(2, min(int(x0 - origin[0]), fw - w - 2)) + origin[0]
    return {"side": "left", "rect": (nx0, y0, nx0 + w, y1), "free": False}


# ------------------------------------------------------------------ game state
_START_PLACEMENT = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"


class BoardTracker:
    """Keeps the game between frames so the side to move is known without reading it from the image.

    A screenshot does not tell who moves next. But once the first position is known, every
    following position differs by exactly one legal move -> the turn flips and castling rights /
    en-passant are updated by python-chess itself.
    """

    def __init__(self, castling: str = "-", ep: str = "-"):
        self.castling = castling or "-"
        self.ep = ep or "-"
        self.board: chess.Board | None = None
        self.last_move_san: str | None = None

    def _apply_rights(self, b: chess.Board) -> chess.Board:
        if self.castling in ("", "-"):
            return b
        try:
            cand = chess.Board(f"{b.board_fen()} {'w' if b.turn else 'b'} {self.castling} {self.ep} 0 1")
            if cand.is_valid():
                return cand
        except ValueError:
            pass
        return b

    def update(self, rec_board: chess.Board, turn_known: bool = True,
               flipped: bool = False, last_move: str | None = None) -> tuple[chess.Board, str]:
        """Feed a recognised board (its turn field may be a guess). Returns (board, status).

        `turn_known=False` = the image did not show the side to move (no last-move highlight):
        then the previous turn is kept instead of the "white" default (wrong when playing black).
        """
        if self.board is None:
            # the very first frame: without a highlight the image cannot tell the side to move,
            # and "white" is the documented fallback (--turn overrides it)
            self.board = self._apply_rights(rec_board.copy())
            self.last_move_san = None
            return self.board, "first frame"

        if self.board.board_fen() == rec_board.board_fen():
            return self.board, "unchanged"

        hit = self._single_move(self.board, rec_board.board_fen())
        if hit is not None:
            self.board, self.last_move_san = hit
            return self.board, f"move {self.last_move_san}"

        # v3.2: castling -- O-O / O-O-O needs the castling right, which a screenshot does not
        # show; the king's two-square move used to look like "the position jumped" (reset)
        hit = self._castling_move(self.board, rec_board.board_fen())
        if hit is not None:
            self.board, self.last_move_san = hit
            return self.board, f"move {self.last_move_san} (castling)"

        # no move of the side to move explains the change: maybe the side to move was a guess
        # (the first frame never shows it, a reset can guess wrong) - try the other colour
        alt = self.board.copy()
        alt.turn = not alt.turn
        try:
            hit = self._single_move(alt, rec_board.board_fen())
        except Exception:  # noqa: BLE001 - an invalid flipped position is just a miss
            hit = None
        if hit is not None:
            self.board, self.last_move_san = hit
            return self.board, f"move {self.last_move_san} (side to move corrected)"
        try:
            hit = self._castling_move(alt, rec_board.board_fen())
        except Exception:  # noqa: BLE001 - an invalid flipped position is just a miss
            hit = None
        if hit is not None:
            self.board, self.last_move_san = hit
            return self.board, f"move {self.last_move_san} (castling, side to move corrected)"

        # the site's highlight names the move that was played last (from -> to): one or two
        # frames may have been missed (a fast opponent), the move still restores the game
        # with castling / en-passant rights intact
        if last_move:
            hit = self._move_by_highlight(self.board, rec_board.board_fen(), last_move)
            if hit is not None:
                self.board, self.last_move_san = hit
                return self.board, f"move {self.last_move_san} (by highlight)"

        # board jumped (undo, missed moves, wrong recognition) -> trust vision, guess the turn
        b = rec_board.copy()
        if not turn_known and self.board is not None:
            b.turn = self.board.turn      # no highlight in the image: keep the turn we knew
        if b.board_fen() == _START_PLACEMENT:
            b.turn = chess.WHITE          # the start position is always White to move
        if not b.is_valid():
            # the guessed side to move can make a legal placement illegal (the side that just
            # moved would be in check) -> try the other colour; still illegal -> keep the old
            # board: an invalid position must never reach Stockfish (it crashes on it)
            alt = b.copy()
            alt.turn = not alt.turn
            if not alt.is_valid():
                return self.board, "invalid (position is not legal)"
            b = alt
        self.board = self._apply_rights(b)
        self.last_move_san = None
        return self.board, "reset (no single-move transition)"

    @staticmethod
    def _move_by_highlight(board: chess.Board, board_fen: str, uci: str):
        """(board after, san) when the highlighted move (uci from+to) leads to `board_fen`.

        Tries the move on the tracked board itself, then a two-move sequence: some legal move
        followed by the highlighted one (a frame was missed between two fast moves).
        """
        key = uci[:4]

        def push_matching(b: chess.Board):
            for mv in b.legal_moves:
                if mv.uci()[:4] != key:
                    continue
                after = b.copy()
                after.push(mv)
                if after.board_fen() == board_fen:
                    return after, b.san(mv)
            return None

        hit = push_matching(board)
        if hit is not None:
            return hit
        for m1 in board.legal_moves:
            mid = board.copy()
            mid.push(m1)
            hit = push_matching(mid)
            if hit is not None:
                return hit[0], f"{board.san(m1)} {hit[1]}"
        return None

    @staticmethod
    def _single_move(board: chess.Board, board_fen: str):
        """(board after the move, san) when exactly one legal move gives `board_fen`, else None."""
        for mv in board.legal_moves:
            after = board.copy()
            after.push(mv)
            if after.board_fen() == board_fen:
                return after, board.san(mv)
        return None

    @staticmethod
    def _castling_move(board: chess.Board, board_fen: str):
        """(board after castling, san) when `board_fen` is O-O / O-O-O of the side to move."""
        for after, san, _mv in think.castling_candidates(board):
            if after.board_fen() == board_fen:
                return after, san
        return None

    def apply_move(self, mv: chess.Move) -> tuple[chess.Board, str]:
        """Push a move found locally (no VLM) onto the tracked game."""
        san = self.board.san(mv)
        self.board.push(mv)
        self.last_move_san = san
        return self.board, f"move {san}"


# ------------------------------------------------------------------ capture
class BaseGrabber:
    def grab(self) -> np.ndarray | None:
        raise NotImplementedError

    def close(self) -> None:
        pass


class MssGrabber(BaseGrabber):
    """Fast screen capture via `mss` (Windows/macOS/Linux X11). region = x0,y0,x1,y1 in screen pixels."""

    def __init__(self, region: tuple[int, int, int, int] | None = None):
        import mss
        self._sct = mss.mss()
        self.region = region

    def grab(self) -> np.ndarray:
        if self.region:
            x0, y0, x1, y1 = self.region
            mon = {"left": int(x0), "top": int(y0), "width": int(x1 - x0), "height": int(y1 - y0)}
        else:
            mon = self._sct.monitors[1]  # primary monitor
        shot = self._sct.grab(mon)
        return np.asarray(shot)[:, :, :3].copy()  # BGRA -> BGR

    def close(self) -> None:
        try:
            self._sct.close()
        except Exception:
            pass


class PilGrabber(BaseGrabber):
    """Fallback capture via PIL.ImageGrab (Windows/macOS; no extra dependency)."""

    def __init__(self, region: tuple[int, int, int, int] | None = None):
        from PIL import ImageGrab
        self._grab = ImageGrab.grab
        self.region = region

    def grab(self) -> np.ndarray:
        img = self._grab(bbox=self.region) if self.region else self._grab()
        return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)


class SequenceGrabber(BaseGrabber):
    """Test double: returns frames from a list (last one repeats)."""

    def __init__(self, frames: list[np.ndarray]):
        self.frames = [np.asarray(f) for f in frames]
        self.i = 0

    def grab(self) -> np.ndarray:
        f = self.frames[min(self.i, len(self.frames) - 1)]
        self.i += 1
        return f


class FileGrabber(BaseGrabber):
    """Reads an image file on every grab (re-read, so overwriting the file = a new frame)."""

    def __init__(self, path: str):
        self.path = path
        self.last = None

    def grab(self) -> np.ndarray | None:
        img = cv_board.imread(self.path)
        if img is not None:
            self.last = img
        return img if img is not None else self.last


def make_grabber(region=None) -> BaseGrabber:
    """Pick a working screen capture backend; a test grab is done here so failures surface early."""
    errors = []
    for cls in (MssGrabber, PilGrabber):
        g = None
        try:
            g = cls(region)
            f = g.grab()
            if f is not None and getattr(f, "size", 0):
                return g
            errors.append(f"{cls.__name__}: empty frame")
            g.close()
        except Exception as e:  # pragma: no cover - depends on the display
            errors.append(f"{cls.__name__}: {e}")
            try:
                if g is not None:
                    g.close()
            except Exception:
                pass
    raise RuntimeError("no screen capture backend works (" + "; ".join(errors) + ")")


def board_changed(prev: np.ndarray | None, cur: np.ndarray, threshold: float = 0.01,
                  cell_diff: float = 8.0) -> bool:
    """True when a piece has probably moved.

    Compares the two straightened boards square by square (8x8 mean abs difference) and counts
    squares whose mean difference exceeds `cell_diff`. A move changes 2-6 squares; JPEG noise
    or a small brightness shift changes none. `threshold` is the minimum fraction of the 64
    squares that must change (default 0.01 -> at least one square).
    """
    if prev is None:
        return True
    d = _cell_diffs(prev, cur)
    changed = int((d > cell_diff).sum())
    return changed >= max(1, int(round(threshold * 64)))


def _cell_diffs(prev: np.ndarray, cur: np.ndarray) -> np.ndarray:
    """8x8 mean absolute pixel difference per square (row 0 = rank 8, col 0 = file a).

    Same numbers as averaging |a-b| over each 100x100 block, but cv2.absdiff + one
    INTER_AREA resize do it in ~1 ms instead of ~20 ms (this runs on every poll).
    """
    if prev.shape[:2] != cur.shape[:2]:
        prev = cv2.resize(prev, (WARP, WARP))
        cur = cv2.resize(cur, (WARP, WARP))
    d = cv2.absdiff(prev, cur)
    d = cv2.resize(d, (8, 8), interpolation=cv2.INTER_AREA)
    return d.mean(axis=2)


def _uci_move(uci: str, board: chess.Board) -> chess.Move | None:
    """The legal move of `board` that `uci` names (a pawn to the last rank = a queen), else None."""
    try:
        mv = chess.Move.from_uci(str(uci)[:5])
    except ValueError:
        return None
    try:
        mvi = chess.Move.from_uci(str(uci)[:4])
    except ValueError:
        mvi = None
    for cand in (mv, mvi):
        if cand is None:
            continue
        if cand in board.legal_moves:
            return cand
        pc = board.piece_at(cand.from_square)
        if (pc is not None and pc.piece_type == chess.PAWN
                and chess.square_rank(cand.to_square) in (0, 7)):
            promo = chess.Move(cand.from_square, cand.to_square, promotion=chess.QUEEN)
            if promo in board.legal_moves:
                return promo
    return None


def _changed_cells(prev: np.ndarray, cur: np.ndarray, cell_diff: float = 8.0) -> set[tuple[int, int]]:
    """(row, col) of squares whose mean colour changed; row 0 = rank 8, col 0 = file a."""
    d = _cell_diffs(prev, cur)
    return {(int(r), int(c)) for r, c in zip(*np.nonzero(d > cell_diff))}


def _move_cells(board: chess.Board, mv: chess.Move, flipped: bool = False) -> set[tuple[int, int]]:
    """Squares (row, col) whose piece changes when `mv` is played, in warped-image coordinates
    (row 0 = top of the picture). `flipped` = the board on screen is rotated 180."""
    after = board.copy()
    after.push(mv)
    cells: set[tuple[int, int]] = set()
    for sq in chess.SQUARES:
        if board.piece_at(sq) != after.piece_at(sq):
            r, f = chess.square_rank(sq), chess.square_file(sq)
            cells.add((r, 7 - f) if flipped else (7 - r, f))
    return cells


def detect_simple_move(board: chess.Board, prev: np.ndarray, cur: np.ndarray,
                       cell_diff: float = 8.0, flipped: bool = False,
                       extra: set[tuple[int, int]] | None = None) -> chess.Move | None:
    """Find the legal move that explains the change prev -> cur, without calling the VLM.

    Fast path for live mode: once a position is known, the next frame usually differs by
    exactly one move, so the arrows can be refreshed in milliseconds. Returns None when the
    change is not one unambiguous move (castling, promotion, undo, mid-animation frames,
    several changed squares) -> the caller falls back to the VLM.
    """
    changed = _changed_cells(prev, cur, cell_diff)
    if not changed:
        return None
    noise = set(extra) if extra else set()   # e.g. the last-move highlight moved to other squares
    best: list[chess.Move] = []
    best_cost = 10 ** 6
    for mv in board.legal_moves:
        cost = len((_move_cells(board, mv, flipped) | noise) ^ changed)
        if cost < best_cost:
            best, best_cost = [mv], cost
        elif cost == best_cost:
            best.append(mv)
    if best_cost == 0 and len(best) == 1:  # exact match, no ambiguity
        return best[0]
    # v3.2: castling is not among legal_moves (no castling rights in the tracked board)
    for after_b, _san, mv in think.castling_candidates(board):
        cost = len((_move_cells(board, mv, flipped) | noise) ^ changed)
        if cost < best_cost:
            best, best_cost = [mv], cost
        elif cost == best_cost:
            best.append(mv)
    if best_cost == 0 and len(best) == 1:
        return best[0]
    return None


# ------------------------------------------------------------------ overlays
EVAL_BAR_STICKY_S = 8.0     # how long the bar keeps its last value while the engine recalculates


def _rr_points(x0: float, y0: float, x1: float, y1: float, r: float) -> list[float]:
    """Rounded-rectangle outline for Tk's `create_polygon(smooth=True)` (flat coord list)."""
    r = max(0.0, min(r, (x1 - x0) / 2.0, (y1 - y0) / 2.0))
    return [x0 + r, y0, x1 - r, y0, x1 - r, y0, x1, y0, x1, y0 + r, x1, y0 + r,
            x1, y1 - r, x1, y1 - r, x1, y1, x1 - r, y1, x1 - r, y1,
            x0 + r, y1, x0 + r, y1, x0, y1, x0, y1, x0, y1 - r, x0, y1 - r,
            x0, y0 + r, x0, y0 + r, x0, y0, x0 + r, y0]


class NullOverlay:
    """Prints the label to the console when it changes."""

    def __init__(self, log=print):
        self.log = log
        self._last = None

    def update(self, state: dict) -> None:
        if state.get("label") != self._last:
            self._last = state.get("label")
            self.log(f"[overlay] {self._last}")

    def close(self) -> None:
        pass


class Cv2Overlay:
    """Shows the grabbed frame with arrows in an OpenCV window (works everywhere, not transparent)."""

    def __init__(self, title: str = "chess-vlm live", max_width: int = 1100, log=print):
        self.title = title
        self.max_width = max_width
        self.log = log
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        try:
            cv2.setWindowProperty(title, cv2.WND_PROP_TOPMOST, 1)
        except Exception:
            pass
        self.closed = False

    @staticmethod
    def _draw_bar(img: np.ndarray, bar: dict, origin, flipped: bool) -> None:
        """Thin vertical evaluation bar (v3.3, like RoChess): just the white share and the dark one."""
        rect = bar.get("rect")
        if not rect:
            return
        ox, oy = origin
        x0, y0, x1, y1 = (int(rect[0]) - ox, int(rect[1]) - oy, int(rect[2]) - ox, int(rect[3]) - oy)
        H, W = img.shape[:2]
        if x0 < 1 or x1 > W - 1 or y1 > H or y0 < 0 or x1 <= x0 or y1 <= y0:
            return
        share = min(1.0, max(0.0, float(bar.get("share", 0.5))))
        h = y1 - y0
        if flipped:                       # доска перевёрнута: белые сверху
            ys = int(round(y0 + share * h))
            cv2.rectangle(img, (x0, y0), (x1 - 1, ys - 1), (245, 245, 245), -1)
            cv2.rectangle(img, (x0, ys), (x1 - 1, y1 - 1), (28, 28, 28), -1)
        else:                             # белые снизу, как на chess.com / RoChess
            ys = int(round(y1 - share * h))
            cv2.rectangle(img, (x0, ys), (x1 - 1, y1 - 1), (245, 245, 245), -1)
            cv2.rectangle(img, (x0, y0), (x1 - 1, ys - 1), (28, 28, 28), -1)
        cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), (60, 60, 60), 1)

    @staticmethod
    def _draw_threats(img: np.ndarray, threats: dict, quad, flipped: bool) -> np.ndarray:
        """v3.9: threat map in the OpenCV window -- red tint on the attacked squares and
        frames around the pieces in danger."""
        out = img
        mask = np.zeros(out.shape[:2], np.uint8)
        for sq in threats.get("squares") or []:
            pts = square_corners_screen(int(sq), quad, origin=(0, 0), flipped=flipped, inset=0.08)
            cv2.fillPoly(mask, [np.array(pts, np.int32).reshape(-1, 1, 2)], 255)
        if mask.any():
            blended = out.copy()
            blended[mask > 0] = (0.45 * blended[mask > 0] + 0.55 * np.array([50, 50, 200])).astype(np.uint8)
            out = blended
        for h in threats.get("hanging") or []:
            pts = square_corners_screen(int(h["square"]), quad, origin=(0, 0), flipped=flipped, inset=0.03)
            cv2.polylines(out, [np.array(pts, np.int32).reshape(-1, 1, 2)], True, (60, 60, 255), 3, cv2.LINE_AA)
        return out

    @staticmethod
    def _draw_coach(img: np.ndarray, lines) -> np.ndarray:
        """v3.10: the coach panel in the OpenCV window.

        cv2.putText knows no Cyrillic (it prints '?????'), so the text is painted with PIL
        using the same chess font render.py picked for this system.
        """
        if not lines:
            return img
        from PIL import Image, ImageDraw
        from .render import _font
        out = img.copy()
        pil = Image.fromarray(out[:, :, ::-1])
        d = ImageDraw.Draw(pil)
        f = _font(15)
        head = think._t("ТРЕНЕР", "COACH")
        texts = [head] + [str(x) for x in lines]
        wmax = max(d.textlength(x, font=f) for x in texts)
        x0, y0 = 10, 44
        hline = 21
        d.rectangle([x0, y0, x0 + wmax + 20, y0 + hline * len(texts) + 14], fill=(18, 26, 15))
        d.rectangle([x0, y0, x0 + wmax + 20, y0 + hline * len(texts) + 14], outline=(90, 74, 42))
        for i, line in enumerate(texts):
            d.text((x0 + 10, y0 + 8 + i * hline), line, font=f,
                   fill=(255, 224, 159) if i == 0 else (255, 255, 255))
        return np.asarray(pil)[:, :, ::-1].copy()

    def update(self, state: dict) -> None:
        frame = state.get("frame")
        if frame is None:
            return
        quad = state.get("quad")
        origin = state.get("origin", (0, 0))
        scale = state.get("arrow_scale", ARROW_SCALE)
        threats = state.get("threats")
        if quad is not None:
            img = frame.copy()
            if threats:
                # v3.10: the threat tint goes UNDER the arrows (it used to be painted after
                # them and the red tint dimmed the best-move arrow), plus the red arrows
                # attacker -> target, as on the Tk overlay
                img = self._draw_threats(img, threats, quad, bool(state.get("flipped")))
                for frm, to in (threats.get("arrows") or [])[:6]:
                    uci = chess.square_name(int(frm)) + chess.square_name(int(to))
                    img = draw_sleek_arrow(img, quad, uci, (255, 70, 70),
                                           flipped=bool(state.get("flipped")), scale=0.55)
            boxes = state.get("boxes") or []
            anchors = state.get("anchors") or {}
            for box in reversed(boxes):                            # best move drawn on top
                uci, colour = box.get("uci"), box.get("hex")
                if not uci or not colour:
                    continue
                img = draw_sleek_arrow(img, quad, uci, hex_to_rgb(colour),
                                       flipped=bool(state.get("flipped")),
                                       anchors=anchors.get(uci), scale=scale)
            if not boxes and state.get("arrows_bgr"):
                img = draw_arrows(frame, quad, state.get("arrows_bgr", []), origin=(0, 0),
                                  flipped=bool(state.get("flipped")), scale=scale)
        else:
            img = frame.copy()
        bar = state.get("eval_bar")
        if bar and quad is not None:
            self._draw_bar(img, bar, origin, bool(state.get("flipped")))
        label = state.get("label") or ""
        if label:
            cv2.putText(img, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
        coach = state.get("coach") or []
        if coach:
            img = self._draw_coach(img, coach)
        h, w = img.shape[:2]
        if w > self.max_width:
            img = cv2.resize(img, (self.max_width, int(h * self.max_width / w)))
        try:
            cv2.imshow(self.title, img)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # Esc
                self.closed = True
        except Exception:
            self.closed = True

    def close(self) -> None:
        try:
            cv2.destroyWindow(self.title)
        except Exception:
            pass


class TkOverlay:
    """Transparent always-on-top window over the screen (Windows: click-through colour key).

    The window is driven by Tk's event loop: every `poll_ms` it calls session.step().
    """

    def __init__(self, key_color: str = "#010203", log=print):
        import tkinter as tk
        self.tk = tk
        self.log = log
        self.key_color = key_color
        self.session = None
        self.root = tk.Tk()
        self.root.title("chess-vlm overlay")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.transparent = False
        if sys.platform == "win32":
            try:
                self.root.attributes("-transparentcolor", key_color)
                self.transparent = True
            except Exception as e:  # pragma: no cover
                self.log(f"transparent overlay unavailable: {e}")
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        self.sw, self.sh = sw, sh
        self.root.geometry(f"{sw}x{sh}+0+0")
        self.canvas = tk.Canvas(self.root, width=sw, height=sh, bg=key_color,
                                highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True)
        if not self.transparent:
            self.root.attributes("-alpha", 0.35)
        self.root.bind("<Escape>", lambda e: self.close())
        self._closed = False
        # what was drawn last time: if the state did not change, the canvas is not touched
        self._sig = None
        self._exclude_from_capture()
        self._make_click_through()

    def _make_click_through(self, verbose: bool = True) -> None:
        """Make the WHOLE window ignore the mouse (Windows: WS_EX_TRANSPARENT).

        With -transparentcolor only the colour-key pixels pass clicks through; the drawn
        arrows and the label still swallow them, so a click on an arrow hit the overlay
        (the browser below never saw it, and the overlay's own click/focus handling made the
        arrows blink away). WS_EX_TRANSPARENT makes every pixel click-through, so the game
        under the overlay can be used normally.
        """
        if sys.platform != "win32":
            return
        try:
            import ctypes
            from ctypes import wintypes
            self.root.update_idletasks()
            hwnd = self.root.winfo_id()
            parent = ctypes.windll.user32.GetParent(hwnd)
            hwnd = parent or hwnd
            u32 = ctypes.windll.user32
            u32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
            u32.GetWindowLongW.restype = ctypes.c_long
            u32.SetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_long]
            u32.SetWindowLongW.restype = ctypes.c_long
            GWL_EXSTYLE = -20
            WS_EX_LAYERED = 0x00080000
            WS_EX_TRANSPARENT = 0x00000020
            WS_EX_NOACTIVATE = 0x08000000
            ex = u32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            u32.SetWindowLongW(hwnd, GWL_EXSTYLE, ex | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE)
            if verbose:
                self.log("[overlay] click-through: on (the board under the arrows is clickable)")
        except Exception as e:  # pragma: no cover
            if verbose:
                self.log(f"[overlay] click-through unavailable: {e}")

    def _exclude_from_capture(self) -> None:
        """Windows 10 2004+: keep the overlay out of screen captures, so mss never sees the arrows."""
        if sys.platform != "win32":
            return
        try:
            import ctypes
            self.root.update_idletasks()
            hwnd = self.root.winfo_id()
            parent = ctypes.windll.user32.GetParent(hwnd)
            hwnd = parent or hwnd
            ok = ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, 0x11)  # WDA_EXCLUDEFROMCAPTURE
            self.log(f"[overlay] excluded from screen capture: {bool(ok)}")
        except Exception as e:  # pragma: no cover
            self.log(f"[overlay] could not exclude from capture: {e}")

    # -- drawing ---------------------------------------------------------
    def _draw_eval_bar(self, c, bar: dict, flipped: bool) -> None:
        """Thin vertical evaluation bar (v3.3, like RoChess): white share from the white side."""
        rect = bar.get("rect")
        if not rect:
            return
        x0, y0, x1, y1 = [int(v) for v in rect]
        w, h = x1 - x0, y1 - y0
        if w < 2 or h < 20:
            return
        share = min(1.0, max(0.0, float(bar.get("share", 0.5))))
        if flipped:                      # доска перевёрнута (играют чёрными) — белые сверху
            ys = y0 + share * h
            c.create_rectangle(x0, y0, x1, ys, fill="#f5f5f5", outline="")
            c.create_rectangle(x0, ys, x1, y1, fill="#1c1c1c", outline="")
        else:                            # белые снизу
            ys = y1 - share * h
            c.create_rectangle(x0, ys, x1, y1, fill="#f5f5f5", outline="")
            c.create_rectangle(x0, y0, x1, ys, fill="#1c1c1c", outline="")
        c.create_rectangle(x0, y0, x1, y1, outline="#3c3c3c")

    def _draw_label(self, c, label: str, quad, origin) -> None:
        if quad is not None:
            tx, ty = int(quad[0][0] + origin[0]) + 8, int(quad[0][1] + origin[1]) - 10
            anchor = "sw"
            if ty < 24:  # no room above the board: put the label inside its top-left corner
                tx, ty = int(quad[0][0] + origin[0]) + 10, int(quad[0][1] + origin[1]) + 8
                anchor = "nw"
        else:
            tx, ty, anchor = int(origin[0]) + 20, int(origin[1]) + 20, "nw"
        text_id = c.create_text(tx, ty, text=label, anchor=anchor, fill="#ffffff",
                                font=("Segoe UI", 13, "bold"))
        bbox = c.bbox(text_id)
        if bbox:
            rect = c.create_rectangle(bbox[0] - 6, bbox[1] - 2, bbox[2] + 6, bbox[3] + 2,
                                      fill="#111111", outline="")
            c.tag_lower(rect, text_id)

    def _draw_threats(self, c, threats: dict, quad, origin, flipped: bool,
                      caption: bool = True) -> None:
        """v3.9: threat map -- red tint on the squares the opponent attacks, a bright frame
        around the pieces in danger, and a red arrow from the attacker to the target.

        v3.10: `caption` is False when the coach panel is on (its "Под боем" line is the same
        text; two boxes with the same words on a small screen just sat one on top of the other).
        """
        for sq in threats.get("squares") or []:
            pts = square_corners_screen(int(sq), quad, origin=origin, flipped=flipped, inset=0.08)
            c.create_polygon(*[float(v) for p in pts for v in p], fill="#c83232",
                             stipple="gray25", outline="")
        for h in threats.get("hanging") or []:
            pts = square_corners_screen(int(h["square"]), quad, origin=origin, flipped=flipped,
                                        inset=0.03)
            c.create_polygon(*[float(v) for p in pts for v in p], fill="", outline="#ff3c3c", width=3)
        for frm, to in (threats.get("arrows") or [])[:6]:
            uci = chess.square_name(int(frm)) + chess.square_name(int(to))
            draw_sleek_arrow_tk(c, quad, origin, uci, (255, 70, 70), flipped, scale=0.55)
        text = "  ".join(threats.get("text") or []) if caption else ""
        if text:
            # v3.10: the caption used to be drawn at the board's top-right corner -- exactly
            # where the coach panel is (they overlapped), and at the right screen edge it was
            # cut off. Now: under the board, left-aligned, and pulled back onto the screen.
            text = think._t("Карта угроз: ", "Threat map: ") + text
            tx = int(quad[3][0] + origin[0]) + 12
            ty = int(quad[3][1] + origin[1]) + 12
            tid = c.create_text(tx, ty, text=text, anchor="nw", fill="#ffffff",
                                font=("Segoe UI", 11, "bold"))
            bbox = c.bbox(tid)
            if bbox:
                dx = int((self.sw or 0) - 4 - (bbox[2] + 8)) if (self.sw and bbox[2] + 8 > self.sw) else 0
                dy = int((self.sh or 0) - 4 - (bbox[3] + 4)) if (self.sh and bbox[3] + 4 > self.sh) else 0
                if dx or dy:
                    c.move(tid, min(0, dx), min(0, dy))
                    bbox = c.bbox(tid)
                rect = c.create_rectangle(bbox[0] - 6, bbox[1] - 3, bbox[2] + 6, bbox[3] + 3,
                                          fill="#7a1414", outline="#ff3c3c")
                c.tag_lower(rect, tid)

    def _draw_coach(self, c, lines, quad, origin) -> None:
        """v3.9: the coach panel -- a few lines of text next to the board.

        v3.10: the panel is placed where it fits on the screen. Candidates, in order:
        right of the board -> under it -> above it -> left of it -> clamped inside the screen.
        (v3.9 only tried "right" and "under", and "under" could fall off the bottom edge.)
        """
        sw, sh = getattr(self, "sw", 0), getattr(self, "sh", 0)
        left = int(quad[0][0] + origin[0])
        top = int(quad[0][1] + origin[1])
        right = int(quad[1][0] + origin[0])
        bottom = int(quad[3][1] + origin[1])
        tx, ty = right + 14, top + 8
        head = c.create_text(tx, ty, text=think._t("ТРЕНЕР", "COACH"), anchor="nw",
                             fill="#9fe0ff", font=("Segoe UI", 11, "bold"))
        body = c.create_text(tx, ty + 22, text="\n".join(lines), anchor="nw", fill="#ffffff",
                             font=("Segoe UI", 11), width=300)
        b1, b2 = c.bbox(head), c.bbox(body)
        if b1 and b2:
            w = max(b1[2], b2[2]) - min(b1[0], b2[0]) + 16
            h = b2[3] - b1[1] + 12
            chosen = (tx, ty)
            if sw and sh:
                cands = [(right + 14, top + 8), (left, bottom + 14),
                         (left, top - h - 14), (left - w - 14, top + 8)]
                chosen = None
                for cx, cy in cands:
                    if cx >= 0 and cy >= 0 and cx + w <= sw and cy + h <= sh:
                        chosen = (cx, cy)
                        break
                if chosen is None:        # last resort: anywhere inside the screen
                    chosen = (max(4, min(tx, sw - w - 4)), max(4, min(ty, sh - h - 4)))
            if chosen != (tx, ty):
                dx, dy = chosen[0] - tx, chosen[1] - ty
                for item in (head, body):
                    c.move(item, dx, dy)
                b1, b2 = c.bbox(head), c.bbox(body)
            if b1 and b2:
                rect = c.create_rectangle(min(b1[0], b2[0]) - 8, b1[1] - 6,
                                          max(b1[2], b2[2]) + 8, b2[3] + 6,
                                          fill="#0f1a22", outline="#2a4a5a")
                c.tag_lower(rect, head)
                c.tag_lower(rect, body)

    def update(self, state: dict) -> None:
        c = self.canvas
        now = time.time()
        quad = state.get("quad")
        origin = state.get("origin", (0, 0))
        flipped = bool(state.get("flipped"))
        scale = float(state.get("arrow_scale", ARROW_SCALE))
        bar = state.get("eval_bar")
        boxes = list(state.get("boxes") or [])
        label = state.get("label")
        coach = list(state.get("coach") or [])
        threats = state.get("threats")
        tkey = None
        if threats:
            tkey = (tuple(threats.get("squares") or ()),
                    tuple(h.get("square") for h in threats.get("hanging") or ()),
                    tuple(tuple(a) for a in threats.get("arrows") or ()),
                    tuple(threats.get("text") or ()))
        # the same picture as last frame -> do not touch the canvas at all (this is the hot path:
        # the overlay is redrawn 30-50 times a second, most of the time nothing has changed)
        key = (tuple((b.get("uci"), b.get("hex")) for b in boxes), label, flipped,
               quad is not None, round(scale, 3),
               (round(float(bar["share"]), 3), tuple(bar["rect"])) if bar else None,
               tuple(coach), tkey)
        if key == self._sig:
            return
        self._sig = key
        c.delete("all")
        if threats and quad is not None:
            self._draw_threats(c, threats, quad, origin, flipped, caption=not coach)
        if quad is not None:
            anchors = state.get("anchors") or {}
            for box in reversed(boxes):                       # best move drawn on top
                uci, colour = box.get("uci"), box.get("hex")
                if not uci or not colour:
                    continue
                draw_sleek_arrow_tk(c, quad, origin, uci, hex_to_rgb(colour), flipped,
                                    anchors=anchors.get(uci), scale=scale)
        if bar:
            self._draw_eval_bar(c, bar, flipped)
        if label:
            self._draw_label(c, label, quad, origin)
        if coach and quad is not None:
            self._draw_coach(c, coach, quad, origin)

    # -- loop ------------------------------------------------------------
    def attach(self, session) -> None:
        self.session = session

    def _tick(self) -> None:
        if self._closed or self.session is None:
            return
        try:
            self.session.step()
        except Exception as e:  # pragma: no cover
            self.log(f"[overlay] step error: {e}")
        if self.session.done or self._closed:
            self.close()
            return
        self.root.after(max(15, self.session.poll_ms), self._tick)

    def start(self) -> None:
        self._make_click_through(verbose=False)   # re-apply once the window is really mapped
        self.root.after(0, self._tick)
        self.root.mainloop()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.root.destroy()
        except Exception:
            pass


def make_overlay(kind: str = "auto", log=print):
    """kind: auto | tk | cv2 | none"""
    if kind == "auto":
        kind = "tk" if sys.platform == "win32" else "cv2"
    if kind == "tk":
        try:
            return TkOverlay(log=log)
        except Exception as e:
            log(f"[overlay] Tk unavailable ({e}); falling back to OpenCV window")
            kind = "cv2"
    if kind == "cv2":
        try:
            return Cv2Overlay(log=log)
        except Exception as e:
            log(f"[overlay] OpenCV window unavailable ({e}); printing to console")
    return NullOverlay(log=log)


# ------------------------------------------------------------------ worker
@dataclass
class WorkerCfg:
    tiles: int = 1
    multipv: int = 2
    movetime_ms: int | None = None      # None -> go infinite until the board changes
    threads: int = 2
    hash_mb: int = 64
    turn: str | None = None
    castling: str = "-"
    ep: str = "-"
    log: object = print


class AnalysisWorker(threading.Thread):
    """Recognise the board with the VLM (unless it is known), then stream Stockfish into the queue.

    With `engine_getter` the worker reuses ONE long-lived Stockfish process: spawning a new one
    costs ~0.5 s, and live mode restarts the worker on every move. Without it the worker
    spawns its own process and quits it when done (tests, --once).

    A position is checked with python-chess BEFORE it is sent to Stockfish: Stockfish 17.1
    crashes on an invalid position (no king, bad castling rights), and a crashed engine used
    to stay in the session forever ("invalid argument" on every next move).
    """
    ENGINE_RESTART_MSG = ("\u0434\u0432\u0438\u0436\u043e\u043a Stockfish \u0430\u0432\u0430\u0440\u0438\u0439\u043d\u043e \u0437\u0430\u0432\u0435\u0440\u0448\u0438\u043b \u0440\u0430\u0431\u043e\u0442\u0443 \u2014 "
                          "\u043f\u0435\u0440\u0435\u0437\u0430\u043f\u0443\u0441\u043a\u0430\u044e \u0435\u0433\u043e")

    def __init__(self, gen: int, warped: np.ndarray | None, vision: BaseVision, sf_path: str,
                 q: "queue.Queue", tracker: BoardTracker, cfg: WorkerCfg,
                 known_board: chess.Board | None = None,
                 engine_getter=None, engine_lock: "threading.Lock | None" = None):
        super().__init__(daemon=True)
        self.gen = gen
        self.warped = warped
        self.known_board = known_board   # set -> skip the VLM, the board was detected locally
        self.vision = vision
        self.sf_path = sf_path
        self.q = q
        self.tracker = tracker
        self.cfg = cfg
        self.engine_getter = engine_getter
        self.engine_lock = engine_lock
        self.stop_event = threading.Event()
        self.sf: Stockfish | None = None
        self._timer: threading.Timer | None = None

    def stop(self) -> None:
        self.stop_event.set()
        sf = self.sf
        if sf is not None:
            try:
                sf.stop()
            except Exception:
                pass
        if self._timer is not None:
            self._timer.cancel()

    def run(self) -> None:
        cfg = self.cfg
        if self.known_board is not None:
            # fast path: the move was found locally on the board diff, no VLM call at all
            board, status = self.known_board, "move (local)"
            self.q.put(("recognized", self.gen, (None, board, status)))
        else:
            try:
                rec: Recognition = recognize(
                    self.warped, self.vision, tiles=cfg.tiles, turn=cfg.turn, castling=cfg.castling, ep=cfg.ep,
                    log=cfg.log, warped=self.warped, board_score=1.0)
            except Exception as e:  # noqa: BLE001
                self.q.put(("error", self.gen, friendly_error(e, self.vision)))
                return
            if self.stop_event.is_set():
                return
            board, status = self.tracker.update(rec.board,
                                                turn_known=bool(getattr(rec, "turn_known", True)),
                                                flipped=bool(getattr(rec, "flipped", False)),
                                                last_move=getattr(rec, "last_move", None))
            self.q.put(("recognized", self.gen, (rec, board, status)))

        # never hand an illegal position to Stockfish: it segfaults on it. The legality check
        # goes FIRST: a half-recognised board (e.g. one king missing) also looks like
        # "insufficient material" to is_game_over() and used to be silently swallowed
        problems = board_problems(board)
        if problems:
            self.q.put(("error", self.gen, think._t(
                "\u043f\u043e\u0437\u0438\u0446\u0438\u044f \u043d\u0435 \u0440\u0430\u0441\u043f\u043e\u0437\u043d\u0430\u043d\u0430 \u043a\u043e\u0440\u0440\u0435\u043a\u0442\u043d\u043e (" + ", ".join(problems)
                + ") \u2014 \u0434\u0432\u0438\u0436\u043e\u043a \u043d\u0435 \u0437\u0430\u043f\u0443\u0441\u043a\u0430\u044e, \u0436\u0434\u0443 \u0441\u043b\u0435\u0434\u0443\u044e\u0449\u0438\u0439 \u0445\u043e\u0434",
                "position was not recognised correctly (" + ", ".join(problems)
                + ") - engine not started, waiting for the next move")))
            return
        if board.is_game_over(claim_draw=False):
            return                    # v3.2: mate / stalemate - there is no move to suggest

        self._run_engine(board, cfg)

    def _run_engine(self, board: chess.Board, cfg) -> None:
        """Stream Stockfish for `board` into the queue (HumanWorker replaces this)."""
        shared = self.engine_getter is not None
        sf: Stockfish | None = None
        locked = False
        try:
            sf = self.engine_getter() if shared else Stockfish(
                self.sf_path, threads=cfg.threads, hash_mb=cfg.hash_mb)
            if self.engine_lock is not None:
                locked = self.engine_lock.acquire(timeout=10.0)
                if not locked:
                    raise RuntimeError("stockfish is busy")
            if self.stop_event.is_set():
                return
            self.sf = sf
            sf.start_infinite(board.fen(), multipv=cfg.multipv, new_game=not shared)
            if self.stop_event.is_set():          # stop() raced with the start of the search
                sf.stop()
            if cfg.movetime_ms:
                self._timer = threading.Timer(cfg.movetime_ms / 1000.0, sf.stop)
                self._timer.daemon = True
                self._timer.start()
            for upd in sf.iter_updates():
                if "bestmove" in upd:
                    break
                if self.stop_event.is_set():
                    continue  # keep draining until the engine answers `stop` with bestmove
                self.q.put(("engine", self.gen, (board, upd)))
        except EngineError as e:
            # the engine process died (crash / killed): tell the session so it restarts it
            self.q.put(("engine_dead", self.gen, (str(e), board.fen())))
        except Exception as e:  # noqa: BLE001
            self.q.put(("error", self.gen, friendly_error(e, self.vision)))
        finally:
            self.sf = None
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            if locked and self.engine_lock is not None:
                try:
                    self.engine_lock.release()
                except RuntimeError:
                    pass
            if sf is not None and not shared:
                try:
                    sf.quit()
                except Exception:
                    pass



class HumanWorker(AnalysisWorker):
    """Human-like bot (v3.4/v3.5): the same board recognition, but the move comes from the policy
    network trained on 2300+ chess.com games (top-2 candidates), not from Stockfish.

    With `guard=True` the policy's top-6 candidates are checked by a shallow Stockfish search:
    a move that loses more than `guard_cp` centipawns compared with the best of them is dropped,
    so the two arrows are "two decent moves" instead of "a move + a blunder". The order of the
    remaining moves still follows the policy (it has to look human), and the eval bar shows
    Stockfish's score of the best kept move.
    """

    def __init__(self, *args, policy=None, guard: bool = True, guard_depth: int = 10,
                 guard_cp: int = 80, **kwargs):
        super().__init__(*args, **kwargs)
        self.policy = policy
        self.guard = bool(guard)
        self.guard_depth = int(guard_depth)
        self.guard_cp = int(guard_cp)

    def _run_engine(self, board: chess.Board, cfg) -> None:
        if self.stop_event.is_set():
            return
        try:
            if self.policy is None:
                raise RuntimeError(think._t("\u043c\u043e\u0434\u0435\u043b\u044c \u0447\u0435\u043b\u043e\u0432\u0435\u043a\u0430 \u043d\u0435 \u0437\u0430\u0433\u0440\u0443\u0436\u0435\u043d\u0430",
                                            "human model is not loaded"))
            k = 6 if self.guard else max(1, min(2, cfg.multipv))
            res = self.policy.analyse(board, k=k)
            cands = list(res.get("candidates") or [])
            win = max(1e-4, min(1.0 - 1e-4, float(res.get("win", 0.5))))
            cp = int(max(-1500, min(1500, 400.0 * math.log(win / (1.0 - win)))))
            guarded = False
            if self.guard and cands:
                from .human_engine import guard_candidates
                sf = None
                locked = False
                try:
                    sf = self.engine_getter() if self.engine_getter is not None else Stockfish(
                        self.sf_path, threads=cfg.threads, hash_mb=cfg.hash_mb)
                    if self.engine_lock is not None:
                        locked = self.engine_lock.acquire(timeout=10.0)
                        if not locked:
                            raise RuntimeError("stockfish is busy")
                    if self.stop_event.is_set():
                        return
                    cands, cp_guard = guard_candidates(sf, board, cands, depth=self.guard_depth,
                                                       cp_limit=self.guard_cp)
                    if cp_guard is not None:
                        cp = int(cp_guard)
                    guarded = True
                except Exception as e:  # noqa: BLE001 - the guard is optional, never kill the move
                    self.q.put(("error", self.gen, str(e)))
                finally:
                    if locked and self.engine_lock is not None:
                        try:
                            self.engine_lock.release()
                        except RuntimeError:
                            pass
                    if sf is not None and self.engine_getter is None:
                        try:
                            sf.quit()
                        except Exception:  # noqa: BLE001
                            pass
            if self.stop_event.is_set():
                return
            for i, c in enumerate(cands[:2]):
                info = {"multipv": i + 1, "depth": 99, "pv": [c["uci"]], "score_kind": "cp",
                        "score": cp, "human": True, "guard": guarded, "prob": c.get("prob")}
                self.q.put(("engine", self.gen, (board, info)))
        except Exception as e:  # noqa: BLE001
            self.q.put(("error", self.gen, str(e)))


# ------------------------------------------------------------------ control channel (v3.2)
def config_dir() -> str:
    """Per-user folder for the launcher settings and the control file (~/.chess-vlm)."""
    d = os.path.join(os.path.expanduser("~"), ".chess-vlm")
    try:
        os.makedirs(d, exist_ok=True)
    except OSError:
        pass
    return d


# ------------------------------------------------------------------ session
class LiveSession:
    """One `step()` = grab a frame, notice a board change, drain worker messages, redraw."""

    def __init__(self, grabber: BaseGrabber, vision: BaseVision, sf_path: str, *,
                 bbox=None, tiles: int = 1, multipv: int = 1, movetime_ms: int | None = None,
                 poll_ms: int = 20, change_threshold: float = 0.01, turn: str | None = None,
                 castling: str = "-", ep: str = "-", threads: int = 2, hash_mb: int = 64,
                 overlay=None, origin=(0, 0), log=print, health=None, backoff_s: float = 5.0,
                 local_moves: bool = True, settle_ms: int = 0, arrow_settle_ms: int = 0,
                 my_side: str | None = None, opponent_arrows: bool = True,
                 min_depth: int = 0, cnn_check_ms: int = 400,
                 play: bool = False, play_depth: int = 12, play_delay_ms: int = 150,
                 play_mouse=None, play_dry_run: bool = False,
                 think: bool = True, mouse_down=None,
                 arrow_scale: float | None = None, eval_bar=True,
                 hide_arrows: bool = False,
                 bot: str = "stockfish", policy=None,
                 human_guard: bool = True, human_guard_depth: int = 10, human_guard_cp: int = 80,
                 coach: bool = True, threat_key: str | None = "M", threat_probe=None):
        self.grabber = grabber
        self.vision = vision
        self.sf_path = sf_path
        self.bbox = bbox
        self.poll_ms = poll_ms
        self.change_threshold = change_threshold
        self.origin = origin
        self.overlay = overlay or NullOverlay(log=log)
        # v3.4: two bot modes -- "stockfish" (the engine) or "human" (our policy network)
        self.bot = "human" if str(bot).lower().startswith("human") else "stockfish"
        self.policy = policy
        self.human_guard = bool(human_guard)
        self.human_guard_depth = int(human_guard_depth)
        self.human_guard_cp = int(human_guard_cp)
        self.log = log
        self.cfg = WorkerCfg(tiles=tiles, multipv=multipv, movetime_ms=movetime_ms, threads=threads,
                             hash_mb=hash_mb, turn=turn, castling=castling, ep=ep, log=log)
        self.tracker = BoardTracker(castling, ep)
        self.q: "queue.Queue" = queue.Queue()
        self.gen = 0
        self.worker: AnalysisWorker | None = None
        self.quad = None
        self.frame = None
        self.last_warp = None
        self.flipped = False      # board on screen rotated 180 (black at the bottom)
        self.settle_ms = int(settle_ms)            # a change must stay this long on screen (drag!)
        self.arrow_settle_ms = int(arrow_settle_ms)  # arrows must stay this long before they change
        self.my_side = my_side if my_side in ("w", "b") else None   # None = auto (flipped -> black)
        self.opponent_arrows = bool(opponent_arrows)  # False = draw nothing while the opponent thinks
        self._settle_warp = None
        self._settle_at = 0.0
        self._eng_depth = -1
        self._eng_pending: dict[int, dict] = {}
        self._arrows_pending = None
        self._arrows_pending_at = 0.0
        self.board = None
        self.rec: Recognition | None = None
        self.status = "ищу доску…"
        self.engine: dict[int, dict] = {}
        self.arrows: list[tuple[str, int]] = []   # (uci, color index)
        self._col_state: dict[str, tuple[float, float, float]] = {}   # displayed RGB per move
        self._col_pal: bool | None = None         # palette the colours belong to
        self.colour_smooth = 0.35                 # 0 = jump to the target colour at once
        self.done = False
        self._steps = 0
        self.sf: Stockfish | None = None          # one long-lived engine for the whole session
        self._engine_lock = threading.Lock()      # serialises searches on the shared engine
        self._engine_create_lock = threading.Lock()
        self._last_log = (None, 0.0)
        self.stats = {"frames": 0, "recognitions": 0, "changes": 0, "local_moves": 0}
        # health() -> (ok, message); called before recognising so a dead backend is not hammered
        self.health = health if health is not None else (lambda: check_backend(self.vision, timeout=1.5))
        self.backoff_s = backoff_s
        self._backoff_until = 0.0
        self._last_msg = None
        self._pending = False   # a board change waiting for the backend to come back
        self.local_moves = local_moves   # try the no-VLM move detection before calling the model
        self.min_depth = int(min_depth)  # do not show a move before Stockfish reaches this depth
        self.cnn_check_ms = int(cnn_check_ms)   # periodic CNN "did the board really change?" check
        self._last_cnn_check = 0.0
        # auto-play (--play): the mouse drags the best move
        self.play = bool(play)
        self.play_depth = int(play_depth)
        self.play_delay_ms = int(play_delay_ms)
        self.play_mouse = play_mouse
        self.play_dry_run = bool(play_dry_run)
        self._play_tries: dict[str, tuple[int, float]] = {}
        self._eng_first_at: float | None = None
        self._rewind_prev = None
        # русский «поток мыслей» в консоль (--no-think выключает)
        self.think_enabled = bool(think)
        self._think_eng_key = None
        self._think_eng_at = 0.0
        # зажата ли левая кнопка мыши: пока зажата — фигуру ещё тянут, ход не засчитываем
        self.mouse_down = mouse_down or left_button_down
        self._drag_logged = False

        # ---- arrow size, thin eval bar (v3.3: move review + toast notifications removed) ----
        self.arrow_scale = float(ARROW_SCALE if arrow_scale is None else arrow_scale)
        if isinstance(eval_bar, str):
            m = eval_bar.strip().lower()
            # v3.2: the bar is only ever drawn on the LEFT of the board; "auto"/"right"
            # are accepted for old command lines and mean "left"
            self.eval_bar_mode = "off" if m in ("0", "off", "none", "false", "no") else "left"
        else:
            self.eval_bar_mode = "left" if eval_bar else "off"
        self._bar_last: dict | None = None       # last known bar (sticky while the engine thinks)
        self._pos_warp = None            # the current position WITHOUT the player's arrows
        self._pos_hl = None              # its last-move tint squares (computed once per position)
        self._arrow_cand = None          # (ucis, time) of drawn arrows still being drawn
        self.hide_arrows = bool(hide_arrows)    # --hide-arrows: do not show the hint arrows
        self.model_enabled = True               # analysis on/off (kept for the API)
        # ---- v3.9: the coach panel on screen + the threat map (hold the threat key) ----
        self.coach_enabled = bool(coach)
        tk = "" if threat_key is None else str(threat_key).strip()
        try:
            self.threat_key = tk if hotkeys.parse_bind(tk) is not None else ""
        except ValueError:
            self.threat_key = ""
        self.threat_probe = threat_probe or hotkeys.key_down
        self._threat_on = False
        # ---- v3.3: one drag per hotkey press (hotkey lives in live.py, not in a launcher) ----
        self._move_lock = threading.Lock()
        self._move_requests = 0
        self._manual_pending = False
        self._bar_memo = (None, None)    # (key, placement)
        self._anchor_key = None
        self._anchor_memo: dict = {}
        self._geom_tick = 0
        self._engine_fail = 0            # consecutive engine failures on the same position
        self._engine_fail_fen = None
        self._restart_at = 0.0
        self.stats.update({"arrows": 0, "engine_restarts": 0})

    # -- мысли вслух -------------------------------------------------------
    def _say(self, text: str) -> None:
        """Русская мысль в консоль (одна строка — одна мысль)."""
        if not self.think_enabled or not text:
            return
        for line in str(text).splitlines():
            if line.strip():
                self.log(think._t("[мысль] ", "[thought] ") + line.strip())

    def _mouse_held(self) -> bool:
        try:
            return bool(self.mouse_down())
        except Exception:  # noqa: BLE001
            return False

    def _think_engine(self, board: chess.Board) -> None:
        """Что думает Stockfish — в консоль, без спама: сменился ход или подросла глубина."""
        if not self.think_enabled:
            return
        info = self.engine.get(1)
        if not info:
            return
        pv = info.get("pv") or []
        if not pv:
            return
        depth = int(info.get("depth", 0) or 0)
        key = pv[0]
        now = time.time()
        if self._think_eng_key == (key, depth) :
            return
        changed = self._think_eng_key is None or self._think_eng_key[0] != key
        grew = self._think_eng_key is None or depth >= self._think_eng_key[1] + 3
        if not changed and not (grew and (now - self._think_eng_at) >= 0.7):
            return
        my_turn = None if self.board is None else not self._opp_turn()
        text = think.explain_engine(board, info, my_turn=my_turn)
        if text:
            self._think_eng_key = (key, depth)
            self._think_eng_at = now
            self._say(text)

    # -- worker management -------------------------------------------------
    def _get_engine(self) -> Stockfish:
        """Start Stockfish once; every following position reuses it (no 0.5 s respawn).

        A dead process (crashed on an illegal position / killed by the OS) is thrown away and a
        fresh one is started: the old code kept handing out the dead process forever, so after
        one crash every move showed "[Errno 22] Invalid argument" and no arrows at all.
        """
        with self._engine_create_lock:
            sf = self.sf
            if sf is not None and not sf.alive():
                self.sf = None
                self.log("[live] " + think._t("Stockfish не жив — запускаю новый процесс",
                                              "Stockfish is dead - starting a new process"))
                try:
                    sf.kill()
                except Exception:
                    pass
                sf = None
            if sf is None:
                self.sf = Stockfish(self.sf_path, threads=self.cfg.threads, hash_mb=self.cfg.hash_mb)
                sf = self.sf
            return sf

    def _drop_engine(self) -> None:
        """Kill the shared engine (died / hung) so that the next position starts a new one."""
        with self._engine_create_lock:
            sf = self.sf
            self.sf = None
        if sf is not None:
            try:
                sf.kill()
            except Exception:
                pass

    # -- the player's drawn arrow (v3.3: ignored, not rated) ---------------------
    def _set_pos_warp(self, warp: np.ndarray | None) -> None:
        """A new position is on the board: remember its clean picture (no player arrows)."""
        self._pos_warp = warp
        self._pos_hl = None
        self._arrow_cand = None

    def _detect_arrows(self, warp: np.ndarray) -> list[dict]:
        """Every arrow the player drew over the board (right-click drag), best first."""
        base, board = self._pos_warp, self.tracker.board
        if base is None or board is None or warp is None:
            return []
        if getattr(base, "shape", None) != getattr(warp, "shape", None):
            return []
        try:
            prev = base
            # the site's last-move tint may have moved to other squares - that is not an arrow
            if self._pos_hl is None:                      # the base does not change: one Canny pass
                self._pos_hl = frozenset(cv_board.highlight_squares(base))
            hl_prev = set(self._pos_hl)
            hl_cur = set(cv_board.highlight_squares(warp))
            cells = hl_prev ^ hl_cur
            if cells:
                prev = base.copy()
                cell = warp.shape[0] / 8.0
                for (r, c) in cells:
                    y0, y1 = int(round(r * cell)), int(round((r + 1) * cell))
                    x0, x1 = int(round(c * cell)), int(round((c + 1) * cell))
                    prev[y0:y1, x0:x1] = warp[y0:y1, x0:x1]
            return arrow_reader.detect_drawn_arrows(prev, warp, flipped=self.flipped)
        except Exception:  # noqa: BLE001 - an arrow guess must never break the loop
            return []

    def _detect_arrow(self, warp: np.ndarray) -> dict | None:
        """The best arrow the player drew (kept for callers that expect one arrow)."""
        arrows = self._detect_arrows(warp)
        return arrows[0] if arrows else None

    def _check_arrow(self, warp: np.ndarray) -> tuple[list[dict] | None, bool]:
        """On a change that is not a move: is it just an arrow drawn over the board?

        v3.3: drawn arrows are only ignored (the "rate the move" hint was removed). Returns
        (arrows, settled); `settled` is True once the shape has stopped growing (ARROW_CONFIRM_S).
        """
        arrows = self._detect_arrows(warp)
        if not arrows:
            self._arrow_cand = None
            return None, True
        key = tuple(a["uci"] for a in arrows)
        now = time.time()
        cand = self._arrow_cand
        if cand is None or cand[0] != key:
            self._arrow_cand = (key, now)
            return arrows, False
        if now - cand[1] < ARROW_CONFIRM_S:
            return arrows, False
        self._arrow_cand = None
        return arrows, True

    def _cancel_worker(self) -> None:
        if self.worker is not None and self.worker.is_alive():
            self.worker.stop()
        self.worker = None

    def _start_worker(self, warped: np.ndarray) -> None:
        self._cancel_worker()
        self.gen += 1
        self.stats["recognitions"] += 1
        # позиция, которая была до этого: если работник увидит «сброс» (откат партии),
        # он сможет сказать, что именно отмотали
        self._rewind_prev = self.board.copy() if self.board is not None else None
        # старое показание к прежней позиции больше не подходит: пока читаем заново —
        # стрелок нет (иначе после отката партии на доске висит стрелка «из прошлого»)
        self.arrows = []
        self.engine = {}
        self._eng_depth = -1
        self._eng_pending = {}
        self._arrows_pending = None
        self._arrow_cand = None
        self.status = "распознаю позицию…"
        self._worker_t0 = time.time()
        self.log("[live] доска изменилась → распознаю позицию (VLM)…")
        cls = HumanWorker if self.bot == "human" else AnalysisWorker
        kw = {"policy": self.policy, "guard": self.human_guard, "guard_depth": self.human_guard_depth,
              "guard_cp": self.human_guard_cp} if cls is HumanWorker else {}
        self.worker = cls(self.gen, warped, self.vision, self.sf_path, self.q, self.tracker,
                          self.cfg, engine_getter=self._get_engine, engine_lock=self._engine_lock, **kw)
        self.worker.start()

    def _start_engine_worker(self, board: chess.Board, status: str = "move (local)") -> bool:
        """No VLM: the board is already known, only start Stockfish on it.

        An illegal position is refused here: Stockfish crashes on it (SIGSEGV) and a dead engine
        used to poison every following move. Returns False when the engine was not started.
        """
        if not self.model_enabled:
            return False                  # hotkey: the analysis is paused
        probs = board_problems(board)
        if probs:
            self._cancel_worker()
            self._report(think._t(
                "позиция не распознана корректно (" + ", ".join(probs)
                + ") — движок не запускаю, жду следующий ход",
                "position was not recognised correctly (" + ", ".join(probs)
                + ") - engine not started, waiting for the next move"))
            self.arrows = []
            self.engine = {}
            self._eng_depth = -1
            self._eng_pending = {}
            return False
        over = think.game_over_text(board)          # v3.2: mate / stalemate / draw
        if over:
            self._cancel_worker()
            self.gen += 1
            self.board = board
            self.engine = {}
            self.arrows = []
            self._eng_depth = -1
            self._eng_pending = {}
            self._arrows_pending = None
            self.status = over
            self._say(over)
            self.log(f"[live] {over}")
            return False
        self._cancel_worker()
        self.gen += 1
        self.board = board
        self.engine = {}
        self._eng_first_at = None
        self.arrows = []
        self._eng_depth = -1          # v3.2: a new position starts from depth 0 - the old
        self._eng_pending = {}        # search's depth/pv must never gate or leak into it
        self._arrows_pending = None
        self._arrow_cand = None
        self.status = status
        self._worker_t0 = time.time()
        cls = HumanWorker if self.bot == "human" else AnalysisWorker
        kw = {"policy": self.policy, "guard": self.human_guard, "guard_depth": self.human_guard_depth,
              "guard_cp": self.human_guard_cp} if cls is HumanWorker else {}
        self.worker = cls(self.gen, None, self.vision, self.sf_path, self.q, self.tracker,
                          self.cfg, known_board=board,
                          engine_getter=self._get_engine, engine_lock=self._engine_lock, **kw)
        self.worker.start()
        return True

    # -- engine crash recovery ------------------------------------------------
    def _engine_failed(self, err: str, fen: str | None = None) -> None:
        """Stockfish died (crash / killed): drop the process and restart it on the same board."""
        self._drop_engine()
        if fen != self._engine_fail_fen:
            self._engine_fail_fen = fen
            self._engine_fail = 0
        self._engine_fail += 1
        self.log(f"[live] {think._t('движок упал', 'engine died')}: {err}")
        if self._engine_fail > 3:
            self._report(think._t("Stockfish раз за разом падает на этой позиции — жду следующий ход",
                                  "Stockfish keeps crashing on this position - waiting for the next move"))
            return
        self.report_engine_restart()
        self._restart_at = time.time() + 0.4
        self.arrows = []
        self.engine = {}
        self._eng_depth = -1
        self._eng_pending = {}
        self._arrows_pending = None

    def report_engine_restart(self) -> None:
        self._report(think._t("движок Stockfish упал — перезапускаю на текущей позиции",
                              "Stockfish crashed - restarting it on the current position"))
        self.stats["engine_restarts"] += 1

    def _maybe_restart_engine(self, now: float) -> None:
        """Called every step: once the pause after a crash has passed, start the engine again."""
        if not self._restart_at or now < self._restart_at:
            return
        self._restart_at = 0.0
        board = self.tracker.board
        if board is None:
            return
        if self.worker is not None and self.worker.is_alive():
            return
        self.log("[live] " + think._t("перезапускаю Stockfish на текущей позиции",
                                      "restarting Stockfish on the current position"))
        self._start_engine_worker(board.copy(), think._t("перезапуск движка", "engine restart"))

    def close(self) -> None:
        self.done = True
        self._cancel_worker()
        sf = self.sf
        self.sf = None
        if sf is not None:
            try:
                sf.quit()
            except Exception:
                pass
        try:
            self.grabber.close()
        except Exception:
            pass
        try:
            self.overlay.close()
        except Exception:
            pass
        hk = getattr(self, "hotkey", None)
        if hk is not None:
            try:
                hk.stop()
            except Exception:
                pass

    # -- messages ------------------------------------------------------------
    def _drain(self) -> None:
        self._apply_pending_arrows()
        while True:
            try:
                kind, gen, payload = self.q.get_nowait()
            except queue.Empty:
                break
            if gen != self.gen:
                continue  # stale: board already changed
            if kind == "recognized":
                rec, board, status = payload
                self.rec = rec
                self.board = board
                self._arrow_cand = None
                if rec is not None:
                    self.flipped = bool(getattr(rec, "flipped", False))
                self.engine = {}
                self._eng_first_at = None
                self.arrows = []
                self._eng_depth = -1
                self._eng_pending = {}
                self._arrows_pending = None
                self.status = status
                if board is not None:
                    over = think.game_over_text(board)
                    if over:
                        self.status = over
                dt = time.time() - getattr(self, "_worker_t0", time.time())
                self.log(f"[live] {self.status}: {board.fen()}  ({dt:.1f} с)")
                for w in (rec.warnings[:2] if rec is not None else []):
                    self.log(f"[live] ! {w}")
                if rec is not None and self.board is not None:
                    if status.startswith("reset") and self._rewind_prev is not None:
                        self._say(think.explain_rewind(self._rewind_prev, board))
                    self._say(think.explain_position(board, rec, my_turn=not self._opp_turn()))
                self._rewind_prev = None
            elif kind == "engine":
                board, info = payload
                # Stockfish prints the MultiPV lines one after another for every depth. Showing
                # them as they arrive mixes two depths (pv1 of the new one + pv2 of the old one)
                # and the arrows jump around: publish a set only when the whole depth is in.
                mpv = int(info.get("multipv", 1) or 1)
                depth = int(info.get("depth", 0) or 0)
                if depth < self.min_depth:
                    continue        # too shallow to show: wait for a reliable best move
                if depth > self._eng_depth:
                    self._eng_depth = depth
                    self._eng_pending = {}
                if depth < self._eng_depth:
                    continue
                self._eng_pending[mpv] = info
                need = max(1, min(self.cfg.multipv, 3))
                if all(k in self._eng_pending for k in range(1, need + 1)):
                    if self._eng_first_at is None:
                        self._eng_first_at = time.time()
                    self.engine = dict(self._eng_pending)
                    self._rebuild_arrows(board)
                    self._think_engine(board)
            elif kind == "engine_dead":
                err, fen = payload if isinstance(payload, tuple) else (str(payload), None)
                self._engine_failed(err, fen)
            elif kind == "error":
                self._report(payload)
                self._backoff_until = time.time() + self.backoff_s
                self._pending = True

    def _report(self, msg: str) -> None:
        """Show an error/status line; log it only when it changes (no spam every poll)."""
        first = msg.splitlines()[0] if msg else ""
        self.status = first
        if msg != self._last_msg:
            self._last_msg = msg
            self.log(f"[live] {msg}")

    def _rebuild_arrows(self, board: chess.Board) -> None:
        cand = []
        for mpv in sorted(self.engine)[:3]:
            info = self.engine[mpv]
            pv = info.get("pv") or []
            if not pv:
                continue
            # v3.2: a move that is not legal on the CURRENT board is a leftover of the
            # previous position (the "it tells me Ng1-f3 again after I played it" bug):
            # never draw it, never show it as the best move
            try:
                if chess.Move.from_uci(str(pv[0])) not in board.legal_moves:
                    continue
            except ValueError:
                continue
            cand.append((pv[0], mpv - 1))
        if cand == self.arrows:
            self._arrows_pending = None
            return
        if self.arrow_settle_ms <= 0 or not self.arrows:
            # nothing on screen yet -> show at once; no hysteresis requested -> show at once
            self.arrows = cand
            self._arrows_pending = None
            return
        # the new set must survive arrow_settle_ms before it replaces what is on screen
        if self._arrows_pending == cand:
            if (time.time() - self._arrows_pending_at) * 1000.0 >= self.arrow_settle_ms:
                self.arrows = cand
                self._arrows_pending = None
        else:
            self._arrows_pending = cand
            self._arrows_pending_at = time.time()

    def _apply_pending_arrows(self) -> None:
        p = self._arrows_pending
        if p is not None and (time.time() - self._arrows_pending_at) * 1000.0 >= self.arrow_settle_ms:
            self.arrows = p
            self._arrows_pending = None

    # -- state -> overlay ------------------------------------------------------
    def _my_side(self) -> str:
        """The side the user plays: explicit --side, else black when the board is flipped."""
        if self.my_side in ("w", "b"):
            return self.my_side
        return "b" if self.flipped else "w"

    def _opp_turn(self) -> bool:
        """True when it is the opponent's move: Stockfish then shows HIS move, not yours."""
        if self.board is None:
            return False
        return ("w" if self.board.turn else "b") != self._my_side()

    # -- v3.9: coach on screen + threat map ---------------------------------
    def _my_color(self) -> chess.Color:
        return chess.WHITE if self._my_side() == "w" else chess.BLACK

    def _coach(self) -> list[str]:
        """Lines of the coach panel on screen (best move, eval, main line, warnings)."""
        if not self.coach_enabled or self.board is None or not self.in_game():
            return []
        return coach_lines(self.board, self.engine.get(1), my_color=self._my_color(),
                           opp_turn=self._opp_turn())

    def _threats(self) -> dict | None:
        """Threat map while the threat key is held (default M); None otherwise."""
        if not self.threat_key or self.board is None or not self.in_game():
            self._threat_on = False
            return None
        try:
            held = bool(self.threat_probe(self.threat_key))
        except Exception:  # noqa: BLE001 - a probe error must never break the loop
            held = False
        if held != self._threat_on:
            self._threat_on = held
            title = hotkeys.bind_title(self.threat_key)
            self.log(think._t(f"[угрозы] карта угроз: держи {title}",
                              f"[threats] threat map: hold {title}")
                     if held else think._t("[угрозы] карта угроз скрыта", "[threats] threat map hidden"))
        if not held:
            return None
        return threat_map(self.board, my_color=self._my_color())

    def _label(self) -> str:
        if not self.engine:
            return self.status
        info = self.engine.get(1)
        if info is None:
            return self.status
        pv = info.get("pv") or []
        san = None
        if pv and self.board is not None:
            try:
                mv_best = chess.Move.from_uci(pv[0])
                if mv_best in self.board.legal_moves:
                    san = self.board.san(mv_best)
            except Exception:
                san = None
        if pv and self.board is not None and san is None:
            return self.status           # stale move: say what is going on instead
        kind, val = score_to_white(info, "w" if (self.board is not None and self.board.turn) else "b")
        ev = format_score(kind, val)
        depth = info.get("depth", "?")
        tag = think._t("чел.", "human") if info.get("human") else f"d{depth}"
        text = f"{san or pv[0]}   {ev}   {tag}"
        if self.board is None:
            return text
        return ("соперник: " if self._opp_turn() else "твой ход: ") + text

    def _target_colours(self, shown, opp: bool):
        """[(uci, idx, rgb, delta_cp or None)]: colour by eval drop vs. the best line."""
        best = line_cp(self.engine.get(1)) if self.engine else None
        out = []
        pal_rgb = [hex_to_rgb(h) for h in (ARROW_HEX_OPP if opp else ARROW_HEX)]
        for uci, idx in shown:
            delta = None
            info = self.engine.get(idx + 1) if self.engine else None
            cp = line_cp(info) if info else None
            if best is not None and cp is not None:
                delta = max(0.0, best - cp)
            rgb = grade_colour(delta, opp) if delta is not None else pal_rgb[min(idx, 2)]
            out.append((uci, idx, rgb, delta))
        return out

    def _bar_placement(self) -> dict | None:
        """Where the eval bar goes (cached: it moves only when the board window moves)."""
        q = None if self.quad is None else tuple(round(float(v), 1) for v in np.asarray(self.quad).reshape(-1))
        fh = None if self.frame is None else tuple(int(v) for v in self.frame.shape[:2])
        key = (q, tuple(self.origin), self.eval_bar_mode, fh)
        if self._bar_memo[0] == key:
            return self._bar_memo[1]
        placement = eval_bar_place(self.frame, self.quad, self.origin, self.eval_bar_mode)
        self._bar_memo = (key, placement)
        return placement

    def _eval_bar(self) -> dict | None:
        if self.eval_bar_mode == "off" or self.quad is None or self.frame is None:
            return None
        if self.board is not None and self.board.is_checkmate():
            # v3.2: the game is over - the bar shows the winner, not the last search
            share = 0.0 if self.board.turn else 1.0     # board.turn = the mated side
            self._bar_last = {"share": share, "text": think._t("мат", "mate"),
                              "at": time.time()}
            placement = self._bar_placement()
            if placement is None:
                return None
            return {"side": placement["side"], "rect": placement["rect"],
                    "free": bool(placement["free"]), "share": share,
                    "text": self._bar_last["text"]}
        white_to_move = True if self.board is None else bool(self.board.turn)
        sh = eval_share(self.engine.get(1), white_to_move) if self.engine else None
        if sh is not None:
            # remember the value: while Stockfish thinks about the NEXT move the bar keeps
            # showing it instead of blinking away and back on every move
            self._bar_last = {"share": round(float(sh[0]), 4), "text": sh[1], "at": time.time()}
        elif self._bar_last is not None and (time.time() - self._bar_last.get("at", 0.0)) <= EVAL_BAR_STICKY_S:
            sh = (self._bar_last["share"], self._bar_last["text"])
        if sh is None:
            return None
        placement = self._bar_placement()
        if placement is None:
            return None
        return {"side": placement["side"], "rect": placement["rect"],
                "free": bool(placement["free"]), "share": round(sh[0], 4), "text": sh[1]}

    def in_game(self) -> bool:
        """Is a game actually being played on the board?

        v3.3: the initial position with no move made is not a game - an analysis board, a board
        editor, a freshly opened page. Arrows are not drawn there.
        """
        b = self.board
        if b is None:
            return True          # no board yet: nothing to hide (arrows are empty anyway)
        return b.board_fen() != _START_PLACEMENT

    def state(self) -> dict:
        opp = self._opp_turn()
        in_game = self.in_game()
        shown = self.arrows if (in_game and (self.opponent_arrows or not opp)) else []
        if self.hide_arrows:
            shown = []
        targets = self._target_colours(shown, opp)
        # smooth colour transitions: the outline drifts to the new colour over a few frames
        if self._col_pal != opp:
            self._col_state = {}
            self._col_pal = opp
        k = max(0.0, min(1.0, float(self.colour_smooth)))
        cur: dict[str, tuple[float, float, float]] = {}
        boxes = []
        arrows_bgr = []
        arrows_hex = []
        for uci, idx, rgb, delta in targets:
            prev = self._col_state.get(uci)
            if prev is None or k >= 1.0:
                c = tuple(float(x) for x in rgb)
            else:
                c = tuple(p + (t - p) * k for p, t in zip(prev, rgb))
            cur[uci] = c
            ci = tuple(int(round(x)) for x in c)
            bgr = rgb_to_bgr(ci)
            hx = rgb_to_hex(ci)
            boxes.append({"uci": uci, "bgr": bgr, "rgb": ci, "hex": hx, "rank": idx,
                          "delta_cp": None if delta is None else round(delta)})
            arrows_bgr.append((uci, bgr, idx))
            arrows_hex.append(hx)
        self._col_state = cur
        return {
            "frame": self.frame,
            "quad": self.quad,
            "origin": self.origin,
            "arrows": [b["uci"] for b in boxes],
            "arrows_bgr": arrows_bgr,
            "arrows_hex": arrows_hex,
            "boxes": boxes,
            "opponent_turn": opp,
            "in_game": in_game,
            "label": self._label() if in_game or self.board is None
                     else think._t("не в партии — стрелки не рисую", "not in a game - no arrows"),
            "status": self.status,
            "flipped": self.flipped,
            "fen": self.board.fen() if self.board is not None else None,
            "turn": ("w" if self.board.turn else "b") if self.board is not None else None,
            "arrow_scale": self.arrow_scale,
            "eval_bar": self._eval_bar(),
            "coach": self._coach(),
            "threats": self._threats(),
        }

    def _detect_with_other_side(self, warp: np.ndarray,
                                extra: set[tuple[int, int]] | None = None,
                                hl_cur: set[tuple[int, int]] | None = None) -> chess.Move | None:
        """No move for the tracked side to move explains the change - maybe the side to move
        was a wrong guess (first frame, reset). Try the same board with the turn flipped."""
        board = self.tracker.board
        if board is None:
            return None
        alt = board.copy()
        alt.turn = not alt.turn
        try:
            mv = detect_simple_move(alt, self.last_warp, warp, flipped=self.flipped, extra=extra)
        except Exception:  # noqa: BLE001
            return None
        if mv is None:
            return None
        if hl_cur and len(hl_cur) == 2 and not _move_cells(alt, mv, self.flipped) <= hl_cur:
            return None
        board.turn = alt.turn    # accept the corrected side to move, then the move itself
        return mv

    def _cnn_sync(self, warp: np.ndarray, allow_reset: bool = False) -> tuple[bool, bool]:
        """Read the board with the local CNN and sync the game tracker.

        Returns (handled, moved): handled = the CNN could read the board (no worker needed);
        moved = the position of the tracked game has really changed.

        This is what makes "did the human move?" reliable: highlights, legal-move dots and
        animations change pixels but not the pieces, so the same position comes back and
        nothing is restarted. A real move is matched as one legal move (or from the highlight).
        """
        vision = self.vision
        if self.tracker.board is None or not hasattr(vision, "read_labels"):
            return False, False
        try:
            labels, conf = vision.read_labels(warp, recover_kings=True)
        except TypeError:        # старушка-читалка без восстановления короля
            labels, conf = vision.read_labels(warp)
        if conf < 0.60:
            return False, False
        try:
            placement = synth.labels_to_placement(labels)
            turn = getattr(vision, "last_turn", None) or ("w" if self.tracker.board.turn else "b")
            rec_board = chess.Board(f"{placement} {turn}")
        except Exception:  # noqa: BLE001
            return False, False
        before = self.tracker.board.board_fen()
        if rec_board.board_fen() == before:
            return True, False                  # only a highlight / dots / animation
        prev = self.tracker.board
        try:
            board, status = self.tracker.update(
                rec_board, turn_known=bool(getattr(vision, "last_turn", None)),
                flipped=bool(getattr(vision, "last_flipped", False)),
                last_move=getattr(vision, "last_move", None))
        except Exception:  # noqa: BLE001
            self.tracker.board = prev
            return False, False
        if status.startswith("reset"):
            # положение изменилось не одним ходом: откат партии / перестановка. Принять его
            # можно только если позиция вообще законная (иначе пусть решает полный работник)
            if not allow_reset or not board.is_valid():
                self.tracker.board = prev
                return False, False
        if board.board_fen() == before:
            return True, False
        self.flipped = bool(getattr(vision, "last_flipped", False))
        self._last_msg = None
        self._set_pos_warp(warp)
        self.stats["changes"] += 1
        self.log(f"[live] {status}")
        if status.startswith("reset"):
            self._say(think.explain_rewind(prev, board))
        else:
            self._say(think.explain_move(prev, board))
        self._start_engine_worker(board, status)
        return True, True

    def request_move(self) -> None:
        """Hotkey: drag the best move once. Every press = one drag (press again -> next move)."""
        with self._move_lock:
            self._move_requests += 1
        self._say(think._t("Клавиша: делаю лучший ход мышкой.", "Hotkey: playing the best move."))

    def _play_move(self) -> None:
        """--play: drag the best move automatically; or one drag per hotkey press (v3.3)."""
        manual = False
        with self._move_lock:
            if self._move_requests > 0:
                self._move_requests -= 1
                manual = True
        if manual:
            self._manual_pending = True
        if not self.play and not self._manual_pending:
            return
        if self.board is None or self.quad is None:
            return
        if self._opp_turn():
            return                      # opponent's turn: the request waits for our move
        info = self.engine.get(1)
        if not info:
            return
        depth = int(info.get("depth", 0) or 0)
        if depth < self.play_depth and not info.get("human"):
            return
        pv = info.get("pv") or []
        if not pv:
            return
        uci = str(pv[0])
        try:
            mv = chess.Move.from_uci(uci)
        except ValueError:
            return
        if mv not in self.board.legal_moves:
            return
        now = time.time()
        if self._eng_first_at is None or (now - self._eng_first_at) * 1000.0 < self.play_delay_ms:
            return
        key = self.board.fen()
        tries, last = self._play_tries.get(key, (0, 0.0))
        if self._manual_pending:
            # a pressed hotkey: one drag per press; a double press must not drag twice at once
            if last and (now - last) < 0.6:
                return
        else:
            if tries >= 2:
                return
            if tries and (now - last) < 1.5:        # give the site time to react; no double drag
                return
        sq = move_squares(uci)
        if sq is None:
            return
        self._play_tries[key] = (tries + 1, now)
        try:
            san = self.board.san(mv)
        except Exception:  # noqa: BLE001
            san = uci
        if len(uci) >= 5:                       # promotion: the site shows a piece chooser
            self.log(f"[play] {san}: promotion — сделайте этот ход сами")
            self._play_tries[key] = (2, now)
            self._manual_pending = False
            return
        p_from = square_center_screen(sq[0], self.quad, origin=self.origin, flipped=self.flipped)
        p_to = square_center_screen(sq[1], self.quad, origin=self.origin, flipped=self.flipped)
        if self.play_dry_run or self.play_mouse is None:
            self.log(f"[play] would drag {san}: {p_from} -> {p_to}")
            self._play_tries[key] = (2, now)
            self._manual_pending = False
            return
        self._say(f"Делаю ход мышкой: {think.ru_san(san)} "
                  f"({chess.square_name(mv.from_square)} -> {chess.square_name(mv.to_square)}).")
        ok = drag_move(self.play_mouse, p_from, p_to)
        self.log(f"[play] {'dragged' if ok else 'failed'}: {san}  {p_from} -> {p_to}")
        self._manual_pending = False

    def _wait_settle(self, warp: np.ndarray, now: float) -> bool:
        """True while a board change has not yet lasted `settle_ms` on screen.

        While a piece is being dragged (or an animation plays) the picture changes every poll;
        reacting to it would recalculate the whole position mid-drag. Only a picture that stays
        the same for settle_ms is treated as "the move has been made".
        """
        if self.last_warp is None:
            return False
        if self._mouse_held():
            # кнопка мыши зажата: фигуру ещё держат (перетаскивание). Кадр, где она уже
            # на новой клетке, — это ещё не сделанный ход: ждём, пока её отпустят.
            self._settle_warp = warp.copy()
            self._settle_at = now
            if not self._drag_logged:
                self._drag_logged = True
                self._say("Вижу: кнопка мыши зажата — фигуру перетаскивают. Ход не засчитываю, "
                          "пока её не отпустят.")
            return True
        self._drag_logged = False
        if self.settle_ms <= 0:
            return False
        if self._settle_warp is None or _changed_cells(self._settle_warp, warp):
            self._settle_warp = warp.copy()
            self._settle_at = now
            return True
        return (now - self._settle_at) * 1000.0 < self.settle_ms

    # -- the loop step ---------------------------------------------------------
    def step(self) -> None:
        self._steps += 1
        if self.done:
            return
        frame = self.grabber.grab()
        if frame is None:
            return
        self.frame = frame
        self.stats["frames"] += 1
        self._maybe_restart_engine(time.time())

        warp = None
        if self.quad is not None:
            warp = cv_board.warp_board(frame, self.quad)
            # the checkerboard test is not free (~1.7 ms): every 2nd frame is enough, a moved
            # window is still noticed within ~40 ms
            self._geom_tick += 1
            if self._geom_tick % 2 == 0 and cv_board.checkerboard_score(warp) < 0.90:
                self.quad = None  # window moved / board resized -> re-detect
                warp = None
        if warp is None:
            det = cv_board.find_board(frame, self.bbox)
            score = float(det.get("score", 0.0))
            if score < 0.90 and self.bbox is None:
                # no board on screen (a window covers it?): do not send a random crop to the VLM
                self.quad = None
                self._report(
                    f"доска не найдена (score {score:.2f}). Окно не должно перекрывать доску — "
                    f"подвиньте/сверните его, либо задайте --bbox x0,y0,x1,y1 (координаты экрана)")
                self._drain()
                self.overlay.update(self.state())
                return
            self.quad = det["quad"]
            warp = det["warped"]
        if board_changed(self.last_warp, warp, self.change_threshold):
            now = time.time()
            if self._wait_settle(warp, now):
                # the picture is still moving (a piece is being dragged / animation) - wait
                self._drain()
                self.overlay.update(self.state())
                if getattr(self.overlay, "closed", False):
                    self.done = True
                return
            if now >= self._backoff_until:
                mv = None
                # chess sites tint the two squares of the last move: those squares change on
                # every move without any piece moving there -> subtract them from the diff
                hl_prev: set[tuple[int, int]] = set()
                hl_cur: set[tuple[int, int]] = set()
                try:
                    hl_prev = set(cv_board.highlight_squares(self.last_warp))
                    hl_cur = set(cv_board.highlight_squares(warp))
                except Exception:  # noqa: BLE001
                    hl_prev, hl_cur = set(), set()
                noise = hl_prev ^ hl_cur
                if self.local_moves and self.tracker.board is not None and self.last_warp is not None:
                    try:
                        mv = detect_simple_move(self.tracker.board, self.last_warp, warp,
                                                flipped=self.flipped, extra=noise)
                        if mv is not None and len(hl_cur) == 2:
                            # the site highlights the squares of the LAST move: if the detected
                            # move is not those squares, a frame was missed (two moves happened
                            # between polls) -> let the full reader restore the move from the
                            # highlight instead of guessing a wrong (stale) position
                            if not _move_cells(self.tracker.board, mv, self.flipped) <= hl_cur:
                                mv = None
                        if mv is None:
                            mv = self._detect_with_other_side(warp, noise, hl_cur)
                    except Exception:  # noqa: BLE001 - never let the fast path break the loop
                        mv = None
                handled, moved = False, False
                if mv is not None and noise and hasattr(self.vision, "read_labels"):
                    # the highlight squares changed too: a pixel diff cannot tell a real move
                    # from a highlight-only change (the site tints the last move). Let the
                    # local CNN read the pieces - it knows whether the position really changed.
                    try:
                        handled, moved = self._cnn_sync(warp, allow_reset=False)
                    except Exception:  # noqa: BLE001
                        handled, moved = False, False
                    if handled:
                        mv = None
                if mv is not None:
                    prev_board = self.tracker.board.copy()
                    board, status = self.tracker.apply_move(mv)
                    self._last_msg = None
                    self.last_warp = warp
                    self._set_pos_warp(warp)
                    self._settle_warp = None
                    self.stats["changes"] += 1
                    self.stats["local_moves"] += 1
                    self.log(f"[live] move without VLM: {status} ({mv.uci()})")
                    self._say(think.explain_move(prev_board, board))
                    self._start_engine_worker(board, status)
                    self._pending = False
                else:
                    if not handled and self.tracker.board is not None:
                        try:
                            # не один ход (откат/перестановка) -> сюда не берём: пусть полный
                            # работник прочитает позицию (он же сбросит старые стрелки)
                            handled, moved = self._cnn_sync(warp, allow_reset=False)
                        except Exception:  # noqa: BLE001 - the CNN read is an optimisation
                            handled, moved = False, False
                    if handled:
                        # the local CNN read the board itself: either a real move is already
                        # applied, or it was only a highlight / dots change -> no restart
                        self._last_msg = None
                        self._settle_warp = None
                        if moved:
                            self.last_warp = warp
                            self.stats["changes"] += 1
                            self._pending = False
                        else:
                            # no move: maybe the player has just drawn an arrow over the board
                            _arrow, settled = self._check_arrow(warp)
                            if settled:
                                self.last_warp = warp
                    else:
                        # no local reader: the arrow is checked before any slow VLM restart
                        _arrow, settled = self._check_arrow(warp)
                        if _arrow is not None:
                            self._last_msg = None
                            self._settle_warp = None
                            if settled:
                                self.last_warp = warp
                        else:
                            ok, msg = self.health()
                            if ok:
                                self._last_msg = None
                                self.last_warp = warp
                                self._set_pos_warp(warp)
                                self._settle_warp = None
                                self.stats["changes"] += 1
                                self._start_worker(warp)
                                self._pending = False
                            else:
                                # backend is down / model missing: keep the change pending, retry after a pause
                                self._backoff_until = now + self.backoff_s
                                self._pending = True
                                self._report(msg)
        elif (self.cnn_check_ms > 0 and warp is not None and self.quad is not None
              and self.tracker.board is not None and self.last_warp is not None
              and hasattr(self.vision, "read_labels")
              and (time.time() - self._last_cnn_check) * 1000.0 >= self.cnn_check_ms):
            # pixels say "nothing changed" - still ask the CNN now and then: a tiny change
            # (a highlight moved, a piece slipped under the threshold) must not freeze the board
            self._last_cnn_check = time.time()
            try:
                _handled, moved = self._cnn_sync(warp, allow_reset=False)
            except Exception:  # noqa: BLE001
                moved = False
            if moved:
                self.last_warp = warp
                self._set_pos_warp(warp)
                self._settle_warp = None

        self._drain()
        self._play_move()
        self.overlay.update(self.state())
        if getattr(self.overlay, "closed", False):
            self.done = True

    def run(self) -> None:
        """Blocking loop for non-Tk overlays. Ctrl+C stops it."""
        try:
            while not self.done:
                self.step()
                time.sleep(max(0.005, self.poll_ms / 1000.0))
        except KeyboardInterrupt:
            self.log("\n[live] остановлено пользователем")
        finally:
            self.close()

    def wait_idle(self, timeout_s: float = 60.0) -> bool:
        """Wait until the current worker (recognition + engine) has finished. Mainly for tests/scripts."""
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            self._drain()
            if self.worker is None or not self.worker.is_alive():
                self._drain()
                return True
            time.sleep(0.03)
        return False

    # -- one-shot --------------------------------------------------------------
    def run_once(self, timeout_s: float = 180.0) -> dict:
        """Grab one frame, recognise it, let Stockfish think for movetime_ms (or until timeout), return the state."""
        frame = self.grabber.grab()
        if frame is None:
            raise RuntimeError("no frame captured")
        self.frame = frame
        det = cv_board.find_board(frame, self.bbox)
        self.quad = det["quad"]
        self.last_warp = det["warped"]
        ok, msg = self.health()
        if not ok:
            self._report(msg)
            st = self.state()
            self.close()
            return st
        self._start_worker(det["warped"])
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            self._drain()
            self.overlay.update(self.state())
            if self.worker is not None and not self.worker.is_alive():
                self._drain()
                break
            time.sleep(0.05)
        self._drain()
        st = self.state()
        self.close()
        return st
