"""Live mode: watch the screen, think with Stockfish, draw arrows over the board.

Threads:
  main thread   - grab a frame, detect/straighten the board, notice changes, redraw the overlay
  worker thread - Qwen-VL recognition -> BoardTracker -> Stockfish `go infinite` stream

The worker is restarted on every board change; Stockfish is stopped immediately, so the
arrows always belong to the position that is on screen right now.
"""
from __future__ import annotations

from .eval_bar import eval_share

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

from . import arrow_reader, arrow_style, cv_board, fen_utils, synth, think
from . import premove, premove_verify, puzzle, site_ui
from . import move_marks as MM, game_detect as GD, pgn_export as PGNX
from . import tactics as TACT, openings as OPEN, analytics as AN, overlay_style as OST
from .autoplay import click_at, drag_move, left_button_down, make_mouse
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

# --- v3.13: the auto-play retry budget --------------------------------------------------
PLAY_MAX_TRIES = 5
"""How many drags auto-play may spend on the same position before it pauses for PLAY_RESET_S."""
PLAY_RESET_S = 6.0
"""After this long an exhausted position is tried again: auto-play never stalls for good."""

# v3.18: after dragging a pawn to the last rank the site shows its piece chooser and the
# board does not change until a piece is picked: do not drag the same pawn again for a while.
PROMO_WAIT_S = 20.0
"""How long a promotion drag is not repeated (the piece chooser is open on the board)."""

# v3.20: a promotion piece symbol -> the name said in the log
_PROMO_NAMES = {"q": "queen", "r": "rook", "b": "bishop", "n": "knight"}

# How big the move arrows are relative to the reference look of arrow_style.py.
# v3.7: 1.0 -- the arrows are drawn exactly like the reference (solid blue, see arrow_style).
ARROW_SCALE = 1.0

# an arrow must stay on the board this long before the move is rated (it is still growing
# while the player drags the mouse)
ARROW_CONFIRM_S = 0.12

# Eval bar geometry: bar width and the gap to the board (fractions of a square).
# v3.7: 3x wider than the thin v3.3 bar (0.18 squares = ~18 px at an 800 px board) and the
# evaluation number is written inside the bar, on the side that leads.
EVAL_BAR_WIDTH_FRAC = 0.18
EVAL_BAR_GAP_FRAC = 0.08
EVAL_BAR_MIN_PX = 9.0
EVAL_BAR_MAX_PX = 30.0
# white share = 1 / (1 + exp(-K * cp)): the Lichess curve -- 50% at 0.00, 59% at +1.00,
# 75% at +3.00, 86% at +5.00, 98% at +10.00; mate is 100% / 0%
EVAL_BAR_K = 0.00368208
# a new score of the SAME position is eased in (the deepening search used to make the bar
# jump on every depth); a move to another position jumps at once
EVAL_BAR_SMOOTH = 0.45

# BGR for OpenCV, hex for Tk: v3.7 blue arrows (the reference shape, our colour)
ARROW_BGR = [(246, 125, 47), (247, 147, 77), (140, 140, 140)]
ARROW_HEX = ["#2f7df6", "#4d93f7", "#8c8c8c"]
# the same, but for the OPPONENT's move: a lighter cyan-blue, so it is visible at once that
# the arrow is not "your" move (Stockfish always answers for the side to move)
ARROW_BGR_OPP = [(221, 166, 70), (196, 164, 102), (140, 140, 140)]
ARROW_HEX_OPP = ["#46a6dd", "#66a4c4", "#8c8c8c"]

# v3.11: the premove arrow (the move that is already on the board for the next turn)
PREMOVE_RGB = (255, 159, 28)

# Colour scale of the candidate arrows: the best move is the vivid blue, a worse move fades
# out towards grey as the evaluation drops (in centipawns) compared to the best line.
# (delta_cp, (R, G, B))
GRADE_SCALE = [
    (0.0, (0x2f, 0x7d, 0xf6)),     # best move - vivid blue
    (40.0, (0x4d, 0x93, 0xf7)),    # a bit lighter blue
    (120.0, (0x7f, 0x9c, 0xc9)),   # washed out
    (250.0, (0x8c, 0x8c, 0x8c)),   # grey: the move loses a lot
]
GRADE_SCALE_OPP = [                # the opponent's move: lighter, colder blue
    (0.0, (0x46, 0xa6, 0xdd)),
    (60.0, (0x66, 0xa4, 0xc4)),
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


def info_turn(info: dict | None, board: chess.Board | None) -> str:
    """Side to move the engine line `info` was computed for: "w" or "b" (v3.8).

    Engine scores are always from the side to move.  The line carries the turn it was
    computed for in `_turn` (set together with `position fen`); `board` is only the fallback
    for old callers/tests.  Using the stored turn is what keeps the eval bar from flipping
    sign when the tracked board has already moved on to the next move.
    """
    if info:
        t = info.get("_turn")
        if t in ("w", "b"):
            return t
    return "w" if (board is None or board.turn) else "b"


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
    """Centre of the piece on a square (in warped-board coordinates) or None if the square is empty.

    The square centre and the centre of the drawn piece are not the same: a piece has a wide base,
    and its middle sits a couple of pixels below the middle of the square. So we take the mask of
    the piece (everything whose colour differs from the square edge colour) and its bbox centre:
    the arrow starts exactly at the centre of the piece, not at the centre of the square.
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
        if bw > 0.9 * w and bh > 0.9 * h:      # the border along the cell edge, not the piece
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
    `anchors` = (from_point, to_point) in warped-board coordinates (piece centres);
    None instead of a point - take the square centre."""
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
    enough: "this piece goes there". Best move is the vivid blue, worse moves fade to grey.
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
                     origin=(0, 0), flipped: bool = False, alpha: float = arrow_style.ARROW_ALPHA,
                     anchors=None, scale: float | None = None) -> np.ndarray:
    """v3.7: solid flat blue arrow (straight, or L-shaped for a knight move).

    The look is the reference "L-SHAPED / STRAIGHT ARROW": a constant-width shaft, a plain
    triangular head, a round tail cap and a sharp 90-degree corner for a knight move.
    Geometry + painting live in boardvlm/arrow_style.py.
    """
    k = ARROW_SCALE if scale is None else max(0.2, float(scale))
    return arrow_style.draw_solid_arrow(frame_bgr, quad_region, uci, rgb, origin=origin,
                                        flipped=flipped, alpha=alpha, anchors=anchors, scale=k)


def draw_sleek_arrow_tk(canvas, quad, origin, uci: str, rgb, flipped: bool = False,
                        anchors=None, scale: float | None = None, tags=None) -> None:
    """The same flat arrow on a Tk canvas: shaft polygons + tail oval + head triangle."""
    k = ARROW_SCALE if scale is None else max(0.2, float(scale))
    arrow_style.draw_solid_arrow_tk(canvas, quad, origin, uci, rgb, flipped=flipped,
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
_PROBLEM_EN = {
    "missing king": "no king",
    "too much material": "too many pieces",
    "invalid position for standard chess": "invalid position",
    "position is not legal": "illegal position",
    "position check failed": "could not check the position",
    "white has no king": "no white king",
    "black has no king": "no black king",
    "too many kings": "more than two kings",
    "too many white pawns": "too many white pawns",
    "too many black pawns": "too many black pawns",
    "pawn on rank 1 or 8": "pawn on the last rank",
    "too many white pieces": "too many white pieces",
    "too many black pieces": "too many black pieces",
    "bad castling rights": "bad castling rights",
    "invalid en-passant square": "bad en-passant square",
    "the side that just moved is in check": "the side that just moved is in check",
    "empty board": "empty board",
    "too many checking pieces": "too many checking pieces",
    "impossible check": "impossible check",
}


def board_problems(board: chess.Board | None) -> list[str]:
    """Why this position must NOT be sent to Stockfish (empty list = fine).

    Stockfish 17.1 crashes (SIGSEGV) on a position python-chess calls invalid: a missing king,
    an empty board, bad castling rights. One such crash killed the engine for good and the
    session kept showing '[Errno 22] Invalid argument' forever (the engine was never restarted).
    Every position is checked here before it goes to the engine.
    """
    if board is None:
        return ["no position"]
    try:
        if board.is_valid():
            return []
        flags = fen_utils.status_flags(board) or ["position is not legal"]
    except Exception:  # noqa: BLE001
        flags = ["position check failed"]
    return [_PROBLEM_EN.get(f, f) for f in flags]


# ------------------------------------------------------------------ eval bar
def bar_label_anchor(rect, share: float, flipped: bool) -> tuple[float, str]:
    """(y centre, text colour) of the evaluation number inside the bar (v3.7).

    The number sits in the part of the bar that belongs to the side that leads: in the white
    part when white is better, in the black part when black is better. `flipped` = the board
    is rotated (white at the top of the bar).
    """
    x0, y0, x1, y1 = rect
    h = float(y1 - y0)
    share = float(min(1.0, max(0.0, share)))
    white = share >= 0.5
    if white:
        cy = (y0 + share * h / 2.0) if flipped else (y1 - share * h / 2.0)
    else:
        cy = (y1 - (1.0 - share) * h / 2.0) if flipped else (y0 + (1.0 - share) * h / 2.0)
    return cy, ("#111111" if white else "#ffffff")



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


# ------------------------------------------------------------------ windows timer (v3.9)
def begin_high_res_timer(ms: int = 1) -> bool:
    """Windows: let sleep() / Tk after() resolve to ~1 ms instead of the system's 15.6 ms.

    The poll loop waits 20 ms between frames; with the default clock resolution every wait
    rounded up to the next ~15.6 ms tick, so a "20 ms" poll really was 31 ms.  Returns True
    when the timer was raised (no-op on other systems).
    """
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        return int(ctypes.windll.winmm.timeBeginPeriod(int(ms))) == 0
    except Exception:  # noqa: BLE001
        return False


def end_high_res_timer(ms: int = 1) -> None:
    """Give the Windows timer resolution back (mirror of begin_high_res_timer)."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ctypes.windll.winmm.timeEndPeriod(int(ms))
    except Exception:  # noqa: BLE001
        pass


# ------------------------------------------------------------------ game state
_START_PLACEMENT = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"

# home squares of the kings and rooks -> the castling right they allow
_HOME_CASTLING = ((chess.E1, chess.H1, chess.A1, "K", "Q"),
                  (chess.E8, chess.H8, chess.A8, "k", "q"))


def infer_castling_rights(board: chess.Board) -> str:
    """Castling rights the position allows: king and rook still on their home squares.

    A screenshot never shows the rights, but the placement usually tells them. Only a real
    king and a real rook of the same colour give a right, so a bare-king position (and any
    position after the king or the rook moved) gets none.
    """
    out = ""
    for king_sq, k_sq, q_sq, kc, qc in _HOME_CASTLING:
        kp = board.piece_at(king_sq)
        if kp is None or kp.piece_type != chess.KING:
            continue
        for rook_sq, ch in ((k_sq, kc), (q_sq, qc)):
            rp = board.piece_at(rook_sq)
            if rp is not None and rp.piece_type == chess.ROOK and rp.color == kp.color:
                out += ch
    return out or "-"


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
        # v3.17: the side the user plays ("w"/"b", set by the session).  A move of THAT colour
        # appearing while it is the opponent's turn is a PREMOVE on the site, never a real move.
        self.my_side: str | None = None
        # v3.17: the side to move is a guess (a first frame / reset without a highlight).  Only
        # then may a move of the other colour mean "the turn was wrong"; once the turn is known
        # the same picture is a premove.
        self.turn_guessed: bool = False
        # v3.17: the premove the last update() saw on the board (uci) - read by the session
        self.premove_seen: str | None = None

    def _apply_rights(self, b: chess.Board) -> chess.Board:
        """Castling rights of a board read from the screen (v3.7: guessed from the placement).

        `--castling` wins when it is given explicitly; the default "-" now means "guess":
        king and rook on their home squares -> the right is granted. Without it the tracked
        game never had castling rights, so Stockfish could not suggest O-O / O-O-O and the
        king's two-square arrow never appeared. python-chess drops a right by itself as soon
        as the king or the rook moves (or the rook is captured), so the guess stays correct.
        """
        rights = infer_castling_rights(b) if self.castling in ("", "-") else self.castling
        if rights in ("", "-"):
            return b
        try:
            cand = chess.Board(f"{b.board_fen()} {'w' if b.turn else 'b'} {rights} {self.ep} 0 1")
            if cand.is_valid():
                return cand
        except ValueError:
            pass
        return b

    def update(self, rec_board: chess.Board, turn_known: bool = True,
               flipped: bool = False, last_move: str | None = None,
               my_side: str | None = None) -> tuple[chess.Board, str]:
        """Feed a recognised board (its turn field may be a guess). Returns (board, status).

        `turn_known=False` = the image did not show the side to move (no last-move highlight):
        then the previous turn is kept instead of the "white" default (wrong when playing black).
        `my_side` (v3.17) = the colour the user plays: a move of that colour while it is the
        opponent's turn is a premove -> status "premove <uci>", the board does not change.
        """
        if self.board is None:
            # the very first frame: without a highlight the image cannot tell the side to move,
            # and "white" is the documented fallback (--turn overrides it)
            self.board = self._apply_rights(rec_board.copy())
            self.last_move_san = None
            self.turn_guessed = not turn_known
            return self.board, "first frame"

        if self.board.board_fen() == rec_board.board_fen():
            # the image's turn is only a guess here (a VLM always says "white to move"):
            # a repeated position must not flip the side the tracker already knows
            return self.board, "unchanged"

        hit = self._single_move(self.board, rec_board.board_fen())
        if hit is not None:
            self.board, self.last_move_san = hit
            self.turn_guessed = False
            tag = " (castling)" if self.last_move_san in ("O-O", "O-O-O") else ""
            return self.board, f"move {self.last_move_san}{tag}"

        # v3.2: castling -- O-O / O-O-O needs the castling right, which a screenshot does not
        # show; the king's two-square move used to look like "the position jumped" (reset)
        hit = self._castling_move(self.board, rec_board.board_fen())
        if hit is not None:
            self.board, self.last_move_san = hit
            self.turn_guessed = False
            return self.board, f"move {self.last_move_san} (castling)"

        # v3.17: a move of MY colour while it is HIS turn is a PREMOVE on the site (the site
        # plays it the moment he moves).  It is not a real move and not a wrong side to move:
        # the tracked position stays where it is, the session only remembers the premove.
        # Before this the premove was taken for a real move as soon as the site tinted its
        # squares - the engine then evaluated the position WITH the premove while the game was
        # still waiting for his move (the eval bar dropped) and the arrows were drawn from a
        # square the piece had only just left on the screen.
        side = my_side if my_side in ("w", "b") else self.my_side
        self.premove_seen = None
        if side in ("w", "b") and not self.turn_guessed and self.board.turn != premove.colour_of(side):
            pre = self._single_move_uci(premove.my_turn_copy(self.board, side),
                                        rec_board.board_fen())
            if pre is not None:
                self.premove_seen = pre
                return self.board, f"premove {pre}"

        # no move of the side to move explains the change: maybe the side to move was a guess
        # (the first frame never shows it, a reset can guess wrong) - try the other colour.
        # v3.17: a move of MY colour while he is to move never gets here (the premove branch
        # above returns first), so this stays the old "wrong turn" correction.
        alt = self.board.copy()
        alt.turn = not alt.turn
        try:
            hit = self._single_move(alt, rec_board.board_fen())
        except Exception:  # noqa: BLE001 - an invalid flipped position is just a miss
            hit = None
        if hit is not None:
            self.board, self.last_move_san = hit
            self.turn_guessed = False
            return self.board, f"move {self.last_move_san} (side to move corrected)"
        try:
            hit = self._castling_move(alt, rec_board.board_fen())
        except Exception:  # noqa: BLE001 - an invalid flipped position is just a miss
            hit = None
        if hit is not None:
            self.board, self.last_move_san = hit
            self.turn_guessed = False
            return self.board, f"move {self.last_move_san} (castling, side to move corrected)"

        # the site's highlight names the move that was played last (from -> to): one or two
        # frames may have been missed (a fast opponent), the move still restores the game
        # with castling / en-passant rights intact
        if last_move:
            hit = self._move_by_highlight(self.board, rec_board.board_fen(), last_move)
            if hit is not None:
                self.board, self.last_move_san = hit
                self.turn_guessed = False
                return self.board, f"move {self.last_move_san} (by highlight)"

        # board jumped (undo, missed moves, wrong recognition) -> trust vision, guess the turn
        b = rec_board.copy()
        if not turn_known and self.board is not None:
            # v3.10: the image has no last-move highlight. After a jump the old turn is a coin
            # flip - a new puzzle arbitrarily has White or Black to move, and keeping the
            # previous puzzle's turn made the app play for the wrong side. The site shows the
            # player's side at the bottom, and it is the player's move -> the bottom side moves.
            b.turn = chess.BLACK if flipped else chess.WHITE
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
        self.turn_guessed = not turn_known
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
        # v3.10: only a move that starts on a square whose piece differs from the target can be
        # the first of the two plies (35-45 legal moves -> 2-6 candidates, 15x faster)
        diff = None
        try:
            target = chess.Board(board_fen + " w - - 0 1")
            diff = {sq for sq in chess.SQUARES if board.piece_at(sq) != target.piece_at(sq)}
        except Exception:  # noqa: BLE001 - a broken placement: fall back to the plain loop
            diff = None
        for m1 in board.legal_moves:
            if diff is not None and m1.from_square not in diff:
                continue
            mid = board.copy()
            mid.push(m1)
            hit = push_matching(mid)
            if hit is not None:
                return hit[0], f"{board.san(m1)} {hit[1]}"
        return None

    @staticmethod
    def _single_move_uci(board: chess.Board, board_fen: str) -> str | None:
        """uci of a single legal move of the side to move that gives `board_fen` (or None).

        v3.17: the premove branch needs the move itself (the san is not a uci), and castling is
        not among legal_moves when the tracked board has no rights - both are tried here.
        """
        try:
            target = chess.Board(board_fen + " w - - 0 1")
            diff = {sq for sq in chess.SQUARES if board.piece_at(sq) != target.piece_at(sq)}
        except Exception:  # noqa: BLE001 - a broken placement: fall back to the plain loop
            diff = None
        for mv in board.legal_moves:
            if diff is not None and mv.from_square not in diff:
                continue
            after = board.copy()
            after.push(mv)
            if after.board_fen() == board_fen:
                return mv.uci()
        try:
            for after, _san, mv in think.castling_candidates(board):
                if after.board_fen() == board_fen:
                    return mv.uci()
        except Exception:  # noqa: BLE001 - no castling is a normal answer
            pass
        return None

    @staticmethod
    def _single_move(board: chess.Board, board_fen: str):
        """(board after the move, san) when exactly one legal move gives `board_fen`, else None."""
        # v3.9: only a move that touches a square whose piece differs can be the one; the old
        # loop copied + pushed + formatted all 30-40 legal moves on every recognition
        try:
            target = chess.Board(board_fen + " w - - 0 1")
        except Exception:  # noqa: BLE001 - a broken placement: fall back to the plain loop
            target = None
        diff = None
        if target is not None:
            diff = {sq for sq in chess.SQUARES if board.piece_at(sq) != target.piece_at(sq)}
        for mv in board.legal_moves:
            if diff is not None and mv.from_square not in diff:
                continue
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

    def grab_rect(self, rect: tuple[int, int, int, int]) -> np.ndarray | None:
        """Grab only `rect` (x0, y0, x1, y1 in frame coordinates). v3.9.

        The live loop asks for the board area only: the whole screen is ~6 MB per frame, the
        board with its eval-bar strip ~2 MB. Backends that can read a region override this;
        the rest crop the full frame.
        """
        frame = self.grab()
        if frame is None:
            return None
        x0, y0, x1, y1 = (int(v) for v in rect)
        h, w = frame.shape[:2]
        x0, x1 = max(0, min(x0, w)), max(0, min(x1, w))
        y0, y1 = max(0, min(y0, h)), max(0, min(y1, h))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return frame
        return frame[y0:y1, x0:x1]          # a view: the live loop only reads the frame

    def close(self) -> None:
        pass


class MssGrabber(BaseGrabber):
    """Fast screen capture via `mss` (Windows/macOS/Linux X11). region = x0,y0,x1,y1 in screen pixels."""

    def __init__(self, region: tuple[int, int, int, int] | None = None):
        import mss
        self._sct = mss.mss()
        self.region = region
        # v3.19: the raw BGRA buffer of the last shot and the BGR frame made from it.  When the
        # screen did not change the raw bytes are equal and the SAME array object is returned:
        # the BGRA->BGR conversion (and the 1 MB compare in the loop) are skipped for free.
        self._last_raw = None
        self._last_bgr = None
        if region:
            x0, y0, x1, y1 = region
            self._mon = {"left": int(x0), "top": int(y0), "width": int(x1 - x0), "height": int(y1 - y0)}
        else:
            self._mon = dict(self._sct.monitors[1])  # primary monitor
        self._left = int(self._mon.get("left", 0) or 0)
        self._top = int(self._mon.get("top", 0) or 0)

    @staticmethod
    def _to_bgr(shot) -> np.ndarray:
        """mss screenshot (BGRA) -> BGR. v3.9: cv2 does the whole conversion in one SIMD pass.

        The old `np.asarray(shot)[:, :, :3].copy()` was a strided copy of a 4-channel buffer:
        11 ms for a 1920x1080 screen instead of 0.36 ms.
        """
        return cv2.cvtColor(np.asarray(shot), cv2.COLOR_BGRA2BGR)

    def _shot_bgr(self, mon):
        """Grab `mon` and return its BGR frame (v3.19: cached by the raw BGRA bytes)."""
        shot = self._sct.grab(mon)
        raw = getattr(shot, "raw", None)
        if raw is not None and self._last_raw is not None and raw == self._last_raw:
            return self._last_bgr
        bgr = self._to_bgr(shot)
        if raw is not None:
            self._last_raw, self._last_bgr = raw, bgr
        return bgr

    def grab(self) -> np.ndarray:
        return self._shot_bgr(self._mon)

    def grab_rect(self, rect: tuple[int, int, int, int]) -> np.ndarray:
        """Capture only `rect` (frame coordinates) - mss copies just those pixels (v3.9)."""
        x0, y0, x1, y1 = (int(v) for v in rect)
        mon = {"left": self._left + x0, "top": self._top + y0,
               "width": max(1, x1 - x0), "height": max(1, y1 - y0)}
        return self._shot_bgr(mon)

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
    (row 0 = top of the picture). `flipped` = the board on screen is rotated 180.

    v3.9: worked out from the move itself - the old version copied the board, pushed the move
    and compared all 64 squares (a copy+push per legal move on every change check).
    """
    fr, to = mv.from_square, mv.to_square
    squares = {fr, to}
    pc = board.piece_at(fr)
    if pc is not None:
        if pc.piece_type == chess.PAWN:
            # en passant: the captured pawn stands behind the destination square
            if (chess.square_file(fr) != chess.square_file(to)
                    and board.piece_at(to) is None
                    and board.piece_at(chess.square(chess.square_file(to), chess.square_rank(fr))) is not None):
                squares.add(chess.square(chess.square_file(to), chess.square_rank(fr)))
        elif pc.piece_type == chess.KING and abs(chess.square_file(to) - chess.square_file(fr)) == 2:
            # castling: the rook jumps over the king
            rank = chess.square_rank(fr)
            if chess.square_file(to) == 6:
                squares.add(chess.square(7, rank))
                squares.add(chess.square(5, rank))
            else:
                squares.add(chess.square(0, rank))
                squares.add(chess.square(3, rank))
    cells: set[tuple[int, int]] = set()
    for sq in squares:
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


def round_outline(x0: float, y0: float, x1: float, y1: float, r: float,
                  top: bool = True, bottom: bool = True, steps: int = 6) -> list[float]:
    """Flat coordinate list of a rectangle whose ends are round (or square) (v3.20.1).

    `top` / `bottom` choose which ends are rounded: the evaluation bar is drawn in two parts
    (the white and the black half), so only the outer end of each part is round and the split
    stays a straight line.  Returned as x0, y0, x1, y1, ... for `create_polygon`.
    """
    x0, y0, x1, y1 = (float(v) for v in (x0, y0, x1, y1))
    r = max(0.0, min(float(r), (x1 - x0) / 2.0, (y1 - y0) / 2.0))
    if x1 <= x0 or y1 <= y0:
        return []
    if r <= 0.0 or (not top and not bottom):
        return [x0, y0, x1, y0, x1, y1, x0, y1]
    pts: list[tuple[float, float]] = []

    def arc(cx: float, cy: float, a0: float, a1: float) -> None:
        for i in range(steps + 1):
            a = math.radians(a0 + (a1 - a0) * i / steps)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))

    if top:                                        # top-left and top-right corners
        arc(x0 + r, y0 + r, 180.0, 270.0)
        arc(x1 - r, y0 + r, 270.0, 360.0)
    else:
        pts.extend([(x0, y0), (x1, y0)])
    if bottom:                                     # bottom-right and bottom-left corners
        arc(x1 - r, y1 - r, 0.0, 90.0)
        arc(x0 + r, y1 - r, 90.0, 180.0)
    else:
        pts.extend([(x1, y1), (x0, y1)])
    return [v for p in pts for v in p]


def fill_round_rect(img: np.ndarray, x0: float, y0: float, x1: float, y1: float, colour,
                    r: float, top: bool = True, bottom: bool = True) -> None:
    """Fill a (partly) rounded rectangle straight onto a BGR frame (v3.20.1, OpenCV bar).

    (x1, y1) is exclusive, like the old `cv2.rectangle((x0, y0), (x1 - 1, y1 - 1))`: the shape
    never paints a pixel outside its rect (no anti-aliasing bleed onto the board beside it).
    """
    pts = round_outline(x0, y0, x1 - 1, y1 - 1, r, top=top, bottom=bottom)
    if not pts:
        return
    poly = np.round(np.asarray(pts, dtype=np.float32).reshape(-1, 2)).astype(np.int32)
    cv2.fillPoly(img, [poly], colour, cv2.LINE_8)


def outline_round_rect(img: np.ndarray, x0: float, y0: float, x1: float, y1: float,
                       colour, r: float, thickness: int = 1) -> None:
    """1 px rounded outline on a BGR frame (v3.20.1), kept inside its rect."""
    pts = round_outline(x0, y0, x1 - 1, y1 - 1, r)
    if not pts:
        return
    poly = np.round(np.asarray(pts, dtype=np.float32).reshape(-1, 2)).astype(np.int32)
    cv2.polylines(img, [poly], True, colour, thickness, cv2.LINE_8)


def eval_bar_radius(rect) -> float:
    """Corner radius of the evaluation bar (v3.20.1): a soft corner, ~ a third of its width."""
    x0, y0, x1, y1 = (float(v) for v in rect)
    w, h = x1 - x0, y1 - y0
    return max(0.0, min(max(2.0, min(w, h) * 0.35), w / 2.0, h / 2.0))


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
    def _draw_bar_text(img: np.ndarray, rect, share: float, text: str, flipped: bool) -> None:
        """The evaluation number inside the bar, rotated 90 degrees (it reads bottom-to-top)."""
        if not text:
            return
        x0, y0, x1, y1 = (int(v) for v in rect)
        w, h = x1 - x0, y1 - y0
        if w < 5 or h < 40:
            return
        cy, hexcol = bar_label_anchor((x0, y0, x1, y1), share, flipped)
        scale = max(0.3, (w * 0.62) / 22.0)
        thick = max(1, int(round(scale * 1.5)))
        (tw, th), _base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        pad = 2
        canvas = np.zeros((th + 2 * pad, tw + 2 * pad), np.uint8)
        cv2.putText(canvas, text, (pad, th + pad - 1), cv2.FONT_HERSHEY_SIMPLEX, scale, 255,
                    thick, cv2.LINE_AA)
        rot = cv2.rotate(canvas, cv2.ROTATE_90_COUNTERCLOCKWISE)
        rh, rw = rot.shape[:2]
        if rw > w - 2:                    # too wide for the bar: shrink it to fit
            f = (w - 2) / float(rw)
            rot = cv2.resize(rot, (max(1, int(rw * f)), max(1, int(rh * f))),
                             interpolation=cv2.INTER_AREA)
            rh, rw = rot.shape[:2]
        tx = int(round((x0 + x1) / 2.0 - rw / 2.0))
        ty = int(round(cy - rh / 2.0))
        tx = max(x0, min(tx, x1 - rw))
        ty = max(y0, min(ty, y1 - rh))
        if tx < 0 or ty < 0 or rw < 1 or rh < 1 or tx + rw > img.shape[1] or ty + rh > img.shape[0]:
            return
        a = rot.astype(np.float32)[..., None] / 255.0
        rgb = hex_to_rgb(hexcol)
        col = np.array([float(rgb[2]), float(rgb[1]), float(rgb[0])], dtype=np.float32)
        sub = img[ty:ty + rh, tx:tx + rw].astype(np.float32)
        img[ty:ty + rh, tx:tx + rw] = np.clip(sub * (1.0 - a) + col[None, None, :] * a,
                                              0.0, 255.0).astype(np.uint8)

    @staticmethod
    def _draw_bar(img: np.ndarray, bar: dict, origin, flipped: bool) -> None:
        """Vertical evaluation bar (v3.7: wider, with the score written inside it)."""
        rect = bar.get("rect")
        if not rect:
            return
        ox, oy = origin
        x0, y0, x1, y1 = (int(rect[0]) - ox, int(rect[1]) - oy, int(rect[2]) - ox, int(rect[3]) - oy)
        H, W = img.shape[:2]
        if x0 < 0 or x1 > W or y1 > H or y0 < 0 or x1 <= x0 or y1 <= y0:
            return
        share = min(1.0, max(0.0, float(bar.get("share", 0.5))))
        h = y1 - y0
        # v3.20.1: the bar has soft corners: one rounded dark base, the white (leading) part is
        # laid over it with only its outer end rounded - the split stays a straight line
        rad = eval_bar_radius((x0, y0, x1, y1))
        fill_round_rect(img, x0, y0, x1, y1, (28, 28, 28), rad)
        if flipped:                       # the board is flipped: white at the top
            ys = int(round(y0 + share * h))
            if ys > y0:
                fill_round_rect(img, x0, y0, x1, ys, (245, 245, 245), rad,
                                top=True, bottom=(ys >= y1))
        else:                             # white at the bottom, like chess.com / RoChess
            ys = int(round(y1 - share * h))
            if ys < y1:
                fill_round_rect(img, x0, ys, x1, y1, (245, 245, 245), rad,
                                top=(ys <= y0), bottom=True)
        outline_round_rect(img, x0, y0, x1, y1, (60, 60, 60), rad, 1)
        Cv2Overlay._draw_bar_text(img, (x0, y0, x1, y1), share, str(bar.get("text") or ""), flipped)

    def update(self, state: dict) -> None:
        frame = state.get("frame")
        if frame is None:
            return
        # v3.19.1: the same picture as last tick -> no 6 MB copy, no arrow redraw, no imshow
        # (the Tk overlay has had this short-circuit since v3.7; this one redrew every tick)
        boxes0 = list(state.get("boxes") or [])
        bar0 = state.get("eval_bar")
        mark0 = state.get("mark")
        sig = (tuple(np.asarray(state.get("quad")).ravel()), tuple(state.get("origin", (0, 0))),
               tuple(state.get("frame_offset") or (0, 0)), tuple((b.get("uci"), b.get("hex")) for b in boxes0), state.get("label") or "",
               bool(state.get("flipped")), state.get("quad") is not None,
               (round(float(bar0.get("share", 0.5)), 3), bar0.get("text"), tuple(bar0.get("rect") or ()))
               if bar0 else None,
               (mark0.get("gid"), mark0.get("sq"),
                int(round(float(mark0.get("age", 0.0)) * 30)),
                int(round(float(mark0.get("phase", 0.0)) * 30)))
               if mark0 else None)
        if sig == getattr(self, "_sig", None):
            try:
                cv2.waitKey(1)          # the window still has to answer (Esc / the X button)
            except Exception:           # noqa: BLE001
                pass
            return
        self._sig = sig
        quad = state.get("quad")
        origin = state.get("origin", (0, 0))
        # v3.9: the frame can be a crop of the screen (the live loop grabs the board area only)
        off = state.get("frame_offset") or (0, 0)
        if off[0] or off[1]:
            if quad is not None:
                quad = np.asarray(quad, dtype=np.float32) - np.asarray(off, dtype=np.float32)
            origin = (origin[0] + off[0], origin[1] + off[1])
        scale = state.get("arrow_scale", ARROW_SCALE)
        boxes = state.get("boxes") or []
        bar = state.get("eval_bar")
        label = state.get("label") or ""
        # v3.9: the frame is copied only when something is drawn on it (a 1080p copy is ~6 MB);
        # with no arrows, no bar and no label the frame itself is shown
        need_copy = bool(boxes or (bar and quad is not None) or label or state.get("mark"))
        img = frame.copy() if need_copy else frame
        if quad is not None and not boxes and state.get("arrows_bgr"):
            img = draw_arrows(frame, quad, state.get("arrows_bgr", []), origin=(0, 0),
                              flipped=bool(state.get("flipped")), scale=scale)
        elif quad is not None and boxes:
            anchors = state.get("anchors") or {}
            for box in reversed(boxes):                            # best move drawn on top
                uci, colour = box.get("uci"), box.get("hex")
                if not uci or not colour:
                    continue
                img = draw_sleek_arrow(img, quad, uci, hex_to_rgb(colour),
                                       flipped=bool(state.get("flipped")),
                                       anchors=anchors.get(uci), scale=scale)
        if bar and quad is not None:
            self._draw_bar(img, bar, origin, bool(state.get("flipped")))
        if label:
            cv2.putText(img, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.putText(img, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
        mark = state.get("mark")
        if mark and quad is not None:
            try:
                mq = np.asarray(quad, dtype=np.float32).reshape(4, 2)
                cell = float(max(8.0, 0.5 * (np.linalg.norm(mq[1] - mq[0])
                                             + np.linalg.norm(mq[2] - mq[3])) / 8.0))
                mx, my = square_center_screen(int(mark.get("sq")), quad, (0, 0),
                                              flipped=bool(state.get("flipped")))
                MM.draw_badge_cv(img, mx, my, cell, str(mark.get("gid") or "good"),
                                 float(mark.get("age") or 0.0), sticky=True,
                                 phase_s=mark.get("phase"))
            except Exception:  # noqa: BLE001
                pass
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
        # v3.7.1: the tray icon (or the exit hotkey) closes the overlay from another thread:
        # a flag is set there and this loop - which owns Tk - does the actual destroy
        self._quit = False
        self.tick_hook = None            # called on every tick, e.g. to poll the updater
        try:                             # window/taskbar icon (the exe carries the same .ico)
            from . import tray as _tray
            ico = _tray.icon_file("ico")
            if ico is not None and sys.platform == "win32":
                self.root.iconbitmap(default=str(ico))
        except Exception:                # noqa: BLE001 - a missing icon is not a problem
            pass
        # what was drawn last time: if the state did not change, the canvas is not touched
        self._sig = None
        self._drawn_at = 0.0
        self.min_redraw_s = 0.04       # v3.19: at most ~25 redraws a second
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
        """Vertical evaluation bar (v3.7: wider, with the score inside it).

        v3.20.1: the corners are round - the bar is drawn as two polygons, each with only its
        outer end rounded, so the white/black split stays a straight line.
        """
        rect = bar.get("rect")
        if not rect:
            return
        x0, y0, x1, y1 = [int(v) for v in rect]
        w, h = x1 - x0, y1 - y0
        if w < 2 or h < 20:
            return
        share = min(1.0, max(0.0, float(bar.get("share", 0.5))))
        rad = eval_bar_radius((x0, y0, x1, y1))
        if flipped:                      # the board is flipped (playing black) - white at the top
            ys = y0 + share * h
            if ys > y0:
                c.create_polygon(*round_outline(x0, y0, x1, ys, rad, top=True, bottom=(ys >= y1)),
                                 fill="#f5f5f5", outline="")
            if ys < y1:
                c.create_polygon(*round_outline(x0, ys, x1, y1, rad, top=(ys <= y0), bottom=True),
                                 fill="#1c1c1c", outline="")
        else:                            # white at the bottom
            ys = y1 - share * h
            if ys < y1:
                c.create_polygon(*round_outline(x0, ys, x1, y1, rad, top=(ys <= y0), bottom=True),
                                 fill="#f5f5f5", outline="")
            if ys > y0:
                c.create_polygon(*round_outline(x0, y0, x1, ys, rad, top=True, bottom=(ys >= y1)),
                                 fill="#1c1c1c", outline="")
        c.create_polygon(*round_outline(x0, y0, x1, y1, rad), fill="", outline="#3c3c3c")
        text = str(bar.get("text") or "")
        if text and w >= 5 and h >= 40:
            cy, colour = bar_label_anchor((x0, y0, x1, y1), share, flipped)
            size = max(7, int(round(w * 0.62)))
            c.create_text((x0 + x1) / 2.0, cy, text=text, angle=90, fill=colour,
                          font=("Segoe UI", -size, "bold"), tags=("bar_text",))

    def _draw_label(self, c, label: str, quad, origin) -> None:
        if quad is not None:
            tx, ty = int(quad[0][0] + origin[0]) + 8, int(quad[0][1] + origin[1]) - 10
            anchor = "sw"
            if ty < 24:  # no room above the board: put the label inside its top-left corner
                tx, ty = int(quad[0][0] + origin[0]) + 10, int(quad[0][1] + origin[1]) + 8
                anchor = "nw"
        else:
            tx, ty, anchor = int(origin[0]) + 20, int(origin[1]) + 20, "nw"
        font = ("Segoe UI", 13, "bold")
        # v3.27: никакой чёрной заливки — только мягкая тень-контур (2 смещённых текста)
        for dx, dy, col in ((1, 2, "#111111"), (-1, 1, "#111111"), (1, 0, "#111111")):
            c.create_text(tx + dx, ty + dy, text=label, anchor=anchor, fill=col,
                          font=font, tags=("label_shadow",))
        c.create_text(tx, ty, text=label, anchor=anchor, fill="#ffffff", font=font,
                      tags=("label_text",))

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
        # the same picture as last frame -> do not touch the canvas at all (this is the hot path:
        # the overlay is redrawn 30-50 times a second, most of the time nothing has changed)
        mark = state.get("mark")                      # v3.27: значок хода (анимация)
        main = (tuple((b.get("uci"), b.get("hex")) for b in boxes), label, flipped,
                tuple(np.asarray(quad).ravel()), tuple(origin), round(scale, 3),
                (mark.get("gid"), mark.get("sq"),
                 int(round(float(mark.get("age", 0.0)) * 30)),
                 int(round(float(mark.get("phase", 0.0)) * 30)))
                if mark else None)
        key = (main, (round(float(bar["share"]), 3), bar.get("text"), tuple(bar["rect"]))
               if bar else None)
        if key == self._sig:
            return
        # v3.19: the engine streams a line per depth - the eval bar moves every few ms and every
        # change deleted and redrew the whole canvas.  A BAR-ONLY change is redrawn at most
        # ~25 fps: the newest state is picked up by the next tick (20 ms later), nothing is
        # lost.  A new arrow or a new label is drawn at once.
        drawn_at = getattr(self, "_drawn_at", 0.0)
        min_s = getattr(self, "min_redraw_s", 0.04)
        if main == getattr(self, "_sig_main", None) and drawn_at and (now - drawn_at) < min_s:
            return
        self._drawn_at = now
        self._sig = key
        self._sig_main = main
        c.delete("all")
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
        if mark and quad is not None:
            self._draw_mark(c, mark, quad, origin, flipped)

    @staticmethod
    def _cell_from_quad(quad, origin=(0, 0)) -> float:
        """Размер клетки (px) по четырём углам доски."""
        try:
            q = np.asarray(quad, dtype=np.float32).reshape(4, 2)
            side = 0.5 * (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3]))
            return float(max(8.0, side / 8.0))
        except Exception:  # noqa: BLE001
            return 40.0

    def _draw_mark(self, c, mark: dict, quad, origin, flipped: bool) -> None:
        """v3.27: анимированный значок хода у только что перемещённой фигуры."""
        try:
            sq = int(mark.get("sq"))
            cx, cy = square_center_screen(sq, quad, origin, flipped=flipped)
            cell = self._cell_from_quad(quad, origin)
            MM.draw_badge_tk(c, cx, cy, cell, str(mark.get("gid") or "good"),
                             float(mark.get("age") or 0.0), tag="move_mark", sticky=True,
                             phase_s=mark.get("phase"))
        except Exception:  # noqa: BLE001 - значок никогда не должен ломать отрисовку
            pass

    # -- loop ------------------------------------------------------------
    def attach(self, session) -> None:
        self.session = session

    def request_quit(self) -> None:
        """Ask the loop to close the overlay (safe from any thread: tray menu, hotkey)."""
        self._quit = True

    def _tick(self) -> None:
        if self._closed:
            return
        if self._quit:                    # tray -> Exit / exit hotkey
            self._quit = False
            self.close()
            return
        if self.session is None:
            return
        t0 = time.perf_counter()
        try:
            self.session.step()
        except Exception as e:  # pragma: no cover
            self.log(f"[overlay] step error: {e}")
        hook = self.tick_hook
        if hook is not None:
            try:
                hook()
            except Exception as e:  # pragma: no cover
                self.log(f"[overlay] tick hook error: {e}")
        if self.session.done or self._closed:
            self.close()
            return
        # v3.9: the wait is counted from the START of the tick: the old
        # after(poll_ms) added the whole step time on top (a 6 ms step polled every 26 ms
        # instead of 20, and even after the fast step the 15 ms floor held the rate down)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        delay = self.session.poll_delay_ms()          # v3.19: slower while the board is silent
        self.root.after(int(max(1, round(delay - elapsed_ms))), self._tick)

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
    movetime_ms: int | None = None      # None -> search until depth/movetime/board change
    max_depth: int = 20                 # v3.19: stop the search at this depth (0 = never)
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
    ENGINE_RESTART_MSG = "the Stockfish engine crashed - restarting it"

    def __init__(self, gen: int, warped: np.ndarray | None, vision: BaseVision, sf_path: str,
                 q: "queue.Queue", tracker: BoardTracker, cfg: WorkerCfg,
                 known_board: chess.Board | None = None,
                 known_status: str | None = None,
                 engine_getter=None, engine_lock: "threading.Lock | None" = None):
        super().__init__(daemon=True)
        self.gen = gen
        self.warped = warped
        self.known_board = known_board   # set -> skip the VLM, the board was detected locally
        self.known_status = known_status # v3.8: "move Nf3" instead of the old "move (local)"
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
            # v3.8: report the real move ("move Nf3"), not the internal "move (local)" tag:
            # that text used to sit on the overlay label until the engine reached min_depth
            board, status = self.known_board, (self.known_status or "move")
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
            self.q.put(("error", self.gen,
                        "position was not recognised correctly (" + ", ".join(problems)
                        + ") - engine not started, waiting for the next move"))
            return
        if board.is_game_over(claim_draw=False):
            return                    # v3.2: mate / stalemate - there is no move to suggest

        self._run_engine(board, cfg)

    def _run_engine(self, board: chess.Board, cfg) -> None:
        """Stream Stockfish for `board` into the queue (HumanWorker replaces this)."""
        # v3.8: the side to move is fixed HERE, together with `position fen`, and travels with
        # every line.  The session used to convert the score with self.board.turn at display
        # time; if that board had moved on (the next move was already applied) the number came
        # out with the sign of the other side - the "-6 became +6" bug on the eval bar.
        turn0 = "w" if board.turn else "b"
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
            # v3.19: `go infinite` on 2-4 threads kept the CPU at 200-400 % for the whole
            # game - also while the board simply waited for a move.  The analysis is now
            # stopped at `max_depth`: the depth the bar and the arrows need is reached in
            # about a second, and after that the engine idles (0 % CPU) until the next
            # position.  The last lines stay in the session - nothing is cleared.
            stop_at = int(getattr(cfg, "max_depth", 0) or 0)
            _depth, _at_depth = -1, 0
            for upd in sf.iter_updates():
                if "bestmove" in upd:
                    break
                if self.stop_event.is_set():
                    continue  # keep draining until the engine answers `stop` with bestmove
                upd = dict(upd)
                upd["_turn"] = turn0
                if stop_at:
                    d = int(upd.get("depth", 0) or 0)
                    if d != _depth:
                        _depth, _at_depth = d, 0
                    _at_depth += 1
                    if d >= stop_at and _at_depth >= max(1, int(cfg.multipv)):
                        sf.stop()       # enough: idle until the position changes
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
                raise RuntimeError("human model is not loaded")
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
            turn0 = "w" if board.turn else "b"
            for i, c in enumerate(cands[:2]):
                info = {"multipv": i + 1, "depth": 99, "pv": [c["uci"]], "score_kind": "cp",
                        "score": cp, "human": True, "guard": guarded, "prob": c.get("prob"),
                        "_turn": turn0}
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
                 min_depth: int = 0, cnn_check_ms: int = 800, max_depth: int = 20,
                 idle_poll: bool = True,
                 play: bool = False, play_depth: int = 12, play_delay_ms: int = 150,
                 play_mouse=None, play_dry_run: bool = False,
                 premove: bool = False, premove_slack_cp: int = 60,
                 premove_cooldown_ms: int = 1200, auto_budget_ms: int = 120,
                 premove_min_depth: int = 6, play_retry_ms: int = 800,
                 verify_premoves: bool = False, premove_verify_depth: int = 10,
                 puzzle_mode: str = "auto", puzzle_next=None, puzzle_idle_ms: int = 2500,
                 puzzle_click_ms: int = 1500, puzzle_wait_ms: int = 800,
                 promo_drag: bool = True,
                 think: bool = True, mouse_down=None,
                 arrow_scale: float | None = None, eval_bar=True,
                 hide_arrows: bool = False,
                 bot: str = "stockfish", policy=None,
                 human_guard: bool = True, human_guard_depth: int = 10, human_guard_cp: int = 80,
                 move_marks: bool = True, game_detect: bool = True,
                 pgn_folder: str | None = None, overlay_style: dict | None = None):
        self.grabber = grabber
        self.vision = vision
        self.sf_path = sf_path
        self.bbox = bbox
        self.poll_ms = poll_ms
        # v3.19: adaptive polling - a board that has not changed for a few seconds is polled
        # less often (20 -> 35 -> 60 ms by default): the capture, the compare and the overlay
        # state are the per-tick cost, and a silent board used to pay it 50 times a second.
        self._idle_since = time.time()
        self.idle_poll = bool(idle_poll)      # --no-idle-poll: poll at --poll all the time
        self.idle_backoff_s = (1.5, 8.0, 40.0)  # v3.19.1: 1.5 s -> 35 ms, 8 s -> 60 ms, 40 s -> 120 ms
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
                             hash_mb=hash_mb, turn=turn, castling=castling, ep=ep, log=log,
                             max_depth=max_depth)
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
        self.status = "looking for the board…"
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
        self.stats = {"frames": 0, "recognitions": 0, "changes": 0, "local_moves": 0,
                      "side_changes": 0}
        # health() -> (ok, message); called before recognising so a dead backend is not hammered
        self.health = health if health is not None else (lambda: check_backend(self.vision, timeout=1.5))
        self.backoff_s = backoff_s
        self._backoff_until = 0.0
        self._last_msg = None
        self._pending = False   # a board change waiting for the backend to come back
        self._over_text = ""    # v3.8: the game on the board is finished ("Checkmate - you won")
        self._covered_at = 0.0  # v3.8: when the board was last seen covered (result window)
        # v3.9: fast path state - is the picture identical to the last one (nothing to do)
        self._grab_prev: np.ndarray | None = None
        self._cur_warp: np.ndarray | None = None
        self._cur_covered = False
        self._settling = False      # a change is on screen but has not settled yet (see _wait_settle)
        self._frame_off: tuple[int, int] = (0, 0)   # where self.frame starts inside a full frame
        self._covered_since = 0.0   # v3.8: when the cover started (a flicker is ignored)
        self.covered_grace_s = 0.25  # v3.8: how long a cover must last to count as "game over"
        self.local_moves = local_moves   # try the no-VLM move detection before calling the model
        self.min_depth = int(min_depth)  # do not show a move before Stockfish reaches this depth
        self.cnn_check_ms = int(cnn_check_ms)   # periodic CNN "did the board really change?" check
        self._last_cnn_check = 0.0
        # v3.19.1: the periodic CNN check backs off (x2 up to 8x) while the board stays the
        # same, and is skipped entirely when the board is the picture the CNN read last time
        self._cnn_iv_ms = float(self.cnn_check_ms)
        self._cnn_check_warp = None
        # auto-play (--play): the mouse drags the best move
        self.play = bool(play)
        self.play_depth = int(play_depth)
        self.play_delay_ms = int(play_delay_ms)
        self.play_mouse = play_mouse
        self.play_dry_run = bool(play_dry_run)
        self._play_tries: dict[str, tuple[int, float]] = {}
        self.play_retry_s = max(0.1, play_retry_ms / 1000.0)   # v3.13: first retry pause
        self._eng_first_at: float | None = None
        # ---- v3.11: premoves (a move put on the board while the opponent thinks) ----------
        self.premove_enabled = bool(premove)   # auto-play may premove (--premove of the CLI)
        self.premove_slack_cp = int(premove_slack_cp)
        self.premove_cooldown_ms = int(premove_cooldown_ms)
        self.auto_budget_ms = int(auto_budget_ms)
        self.premove_min_depth = int(premove_min_depth)   # his answers are read from here on
        # v3.15: every premove candidate is confirmed by Stockfish before it is dragged (the
        # static scan cannot see a fork / a mate net: a premove that scored 0 there lost a +5
        # game).  A separate small engine: the shared one analyses his position right now.
        self.premove_verifier = (premove_verify.PremoveVerifier(sf_path, depth=premove_verify_depth)
                                 if (premove and verify_premoves and sf_path) else None)
        # ---- v3.18: puzzles (a puzzle is not a game) ---------------------------------------
        self.puzzle = puzzle.PuzzleMode(puzzle_mode)   # --puzzle auto|on|off
        # v3.27: значки ходов (chess.com-стиль), детектор «своя партия» и история для PGN
        self.move_marks = bool(move_marks)
        self.game_detect = bool(game_detect)
        self.detector = GD.GameDetector()
        self.move_history: list[dict] = []
        self._mark: dict | None = None
        self._mark_pending: dict | None = None
        self._cp_cache: dict[str, float] = {}     # v4.0.1: оценка позиции по FEN (для значка)
        self.pgn_folder = pgn_folder
        # v4.0.0: overlay style, panic stop, live analytics (eval graph / opening / motifs)
        self.style = OST.OverlayStyle.from_dict(overlay_style)
        self._panic = False
        self.graph = AN.EvalGraph()
        self._v4_cache: dict = {"fen": None, "motifs": None, "opening": None, "graph_fen": None}
        self.mouse = None
        self.puzzle_next = puzzle.parse_point(puzzle_next)   # --puzzle-next x,y (rochess)
        self.puzzle_idle_ms = int(puzzle_idle_ms)    # silent this long -> the puzzle is over
        self.puzzle_click_ms = int(puzzle_click_ms)  # pause between two clicks on Next
        # v3.20.1: a puzzle page: the site's own move (its opening move / its reply after ours)
        # is awaited for this long before our move is played - see _puzzle_hold_active()
        self.puzzle_wait_ms = int(puzzle_wait_ms)
        self._puzzle_hold_until = 0.0                # our move is held until this time
        self._puzzle_hold_said = False               # the hold was already logged
        self._board_changed_at = time.time()         # when the position last changed
        self._puzzle_click_at = 0.0
        self._puzzle_tries = 0
        self._next_probe_at = 0.0                    # v3.20: when the button is looked for again
        # v3.20: the site's promotion chooser - the piece the dragged promotion needs and when
        # the pawn was dragged; None = no chooser is awaited
        self._promo_need: dict | None = None
        # v3.18: a promotion is played like a person plays it - the pawn is dragged to the last
        # rank and the site opens its piece chooser (`--no-promo-drag` = the old "do nothing")
        self.promo_drag = bool(promo_drag)
        self._promo_wait: dict[str, float] = {}
        self.stats.update({"puzzle_next_clicks": 0, "promotions": 0, "promo_picks": 0,
                           "puzzle_holds": 0})
        self._premove_key: str | None = None    # the position last decided (do not redo it)
        self._premove_at = 0.0
        self.premove: str | None = None        # uci of the premove that is on the board now
        self.premove_kind = ""                 # "mate" | "safe" | "board"
        # v3.17: the position BEFORE the premove (the one the engine must keep analysing: the
        # premove on the screen has not been played - his move has not happened yet)
        self._premove_base: chess.Board | None = None
        self._eng_fast: dict[int, dict] = {}   # newest engine line at ANY depth
        self._eng_fast_at: float | None = None
        self.stats.update({"premoves": 0, "premove_mates": 0})
        self._rewind_prev = None
        # thought stream to the log (--no-think turns it off)
        self.think_enabled = bool(think)
        self._think_eng_key = None
        self._think_eng_at = 0.0
        # is the left mouse button held: while it is, the piece is still being dragged, do not count the move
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
        self._bar_ema: dict | None = None        # v3.7: eased share within one position
        self._pos_warp = None            # the current position WITHOUT the player's arrows
        self._pos_hl = None              # its last-move tint squares (computed once per position)
        self._arrow_cand = None          # (ucis, time) of drawn arrows still being drawn
        self.hide_arrows = bool(hide_arrows)    # --hide-arrows: do not show the hint arrows
        self.model_enabled = True               # analysis on/off (kept for the API)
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

    # -- thoughts out loud -------------------------------------------------------
    def _say(self, text: str) -> None:
        """One thought per line into the log."""
        if not self.think_enabled or not text:
            return
        for line in str(text).splitlines():
            if line.strip():
                self.log("[thought] " + line.strip())

    def poll_delay_ms(self) -> int:
        """v3.19: the pause before the next step - grows while the board stays unchanged."""
        base = max(1, int(self.poll_ms))
        if not self.idle_poll:
            return base
        idle = time.time() - self._idle_since
        a, b = self.idle_backoff_s[0], self.idle_backoff_s[1]
        c = self.idle_backoff_s[2] if len(self.idle_backoff_s) > 2 else None
        if idle < a:
            return base
        if idle < b:
            return max(base, min(35, base * 2))
        if c is None or idle < c:
            return max(base, min(60, base * 4))
        return max(base, min(120, base * 8))     # v3.19.1: a board silent for 40 s -> 120 ms

    # v3.20: the noise gate works on the CHANGED SAMPLES of a 1/8 grid, not on the mean over
    # the frame (a mean is diluted by the frame size) and not on the bare count either: at a
    # 300 px board a 32 px cursor is exactly as big as a piece (16 samples vs 12-22), so the
    # count alone cannot tell them apart - the SHAPE can.  A cursor is ONE compact lump, a
    # move changes two squares and is two or more lumps at every board size (measured 160 px
    # to 800 px, quiet moves, captures and castling).
    FRAME_QUIET_BLOCKS = 30   # a single lump up to this many samples is still a cursor
    FRAME_QUIET_DIFF = 18     # a sample counts as changed when a channel differs this much

    @staticmethod
    def _lumps(changed: np.ndarray) -> int:
        """v3.20: how many separate lumps the changed samples form (8-neighbourhood).

        Called only for a small mask (under FRAME_QUIET_BLOCKS samples), where the union-find
        over the few coordinates costs microseconds - no cv2, no full-frame morphology.
        """
        ys, xs = np.nonzero(changed)
        n = int(ys.size)
        if n <= 1:
            return n
        parent = list(range(n))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        yr = ys.tolist()
        xr = xs.tolist()
        for i in range(n):
            yi, xi = yr[i], xr[i]
            for j in range(i + 1, n):
                if abs(yi - yr[j]) <= 1 and abs(xi - xr[j]) <= 1:
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[ri] = rj
        roots = {find(i) for i in range(n)}
        return len(roots)

    @classmethod
    def _frame_quiet(cls, prev, frame) -> bool:
        """v3.20: is `frame` the same picture as `prev`?

        The old `np.array_equal` compared 1.9 MB byte by byte (0.43 ms a call) and called ANY
        changed pixel a change: a cursor over the board or a clock ticking inside the crop sent
        the loop through the warp, the checkerboard test and the square diff on every poll.
        v3.19.1 compared the MEAN |difference| on a 1/8 grid - but that mean is diluted by the
        frame size: a whole move on a 300 px board in a 1080p frame is 0.045 (below the 0.15
        floor) and the move was never seen.

        Now the changed SAMPLES of the 1/8 grid are counted and their shape is looked at:
        nothing changed -> the same picture; many samples -> a change; a few samples in ONE
        lump -> a cursor (the same picture); a few samples in TWO OR MORE lumps -> a move
        (a change).  The periodic CNN verification (`_cnn_verify_due`) stays as the safety net
        for a change that is too small even for this.
        """
        if prev is None or getattr(prev, "shape", None) != getattr(frame, "shape", None):
            return False
        a = prev[::8, ::8].astype(np.int16)
        b = frame[::8, ::8].astype(np.int16)
        changed = np.abs(a - b).max(axis=2) > cls.FRAME_QUIET_DIFF
        n = int(changed.sum())
        if n == 0:
            return True
        if n >= cls.FRAME_QUIET_BLOCKS:
            return False
        return cls._lumps(changed) <= 1

    def _cnn_verify_due(self) -> bool:
        """v3.20: the safety net for a change that fell below the noise gate.

        A small board (a windowed game) moves a piece over 16-40 samples - right at the noise
        floor of `_frame_quiet`.  The periodic CNN check used to run only on a frame that
        ALREADY differed (it was inside the `not same` branch), so a change the gate called
        "quiet" stayed unseen for ever.  Now, while the picture is quiet, the board is
        straightened again and the CNN is asked once per (slow) interval.
        """
        if self.cnn_check_ms <= 0 or self.quad is None or self.tracker.board is None:
            return False
        if not hasattr(self.vision, "read_labels"):
            return False
        iv = max(2.0, float(self._cnn_iv_ms) * 2.0 / 1000.0)
        return (time.time() - self._last_cnn_check) >= iv

    def _cnn_check_due(self, warp) -> bool:
        """v3.19.1: is the periodic CNN check due?  (and is there anything to ask)

        The check exists for a change the pixel threshold missed.  While the board keeps
        changing it runs every `--cnn-check-ms`; while the board stays the same the interval
        doubles up to 8x, and the check is SKIPPED when the straightened board is the very
        picture the CNN read last time - the same picture cannot give another answer.
        """
        if self.cnn_check_ms <= 0 or warp is None or self.quad is None:
            return False
        if self.tracker.board is None or self.last_warp is None:
            return False
        if not hasattr(self.vision, "read_labels"):
            return False
        if (time.time() - self._last_cnn_check) * 1000.0 < self._cnn_iv_ms:
            return False
        if self._cnn_check_warp is not None and not board_changed(
                self._cnn_check_warp, warp, self.change_threshold):
            self._last_cnn_check = time.time()      # nothing to ask: wait one interval
            return False
        return True

    def _cnn_check_done(self, moved: bool) -> None:
        """v3.19.1: the CNN check ran - back off while it finds nothing, reset on a move."""
        base = float(self.cnn_check_ms)
        self._last_cnn_check = time.time()
        if moved:
            self._cnn_iv_ms = base
        else:
            self._cnn_iv_ms = min(base * 8.0, max(base, self._cnn_iv_ms * 2.0))

    def _mouse_held(self) -> bool:
        try:
            return bool(self.mouse_down())
        except Exception:  # noqa: BLE001
            return False

    def _think_engine(self, board: chess.Board) -> None:
        """What Stockfish is thinking: to the log, without spam: the move changed or the depth grew."""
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
                self.log("[live] Stockfish is dead - starting a new process")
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
        # the position that was on the board before: if the worker sees a "reset" (the game was rewound),
        # it can say exactly what the game went back to
        self._rewind_prev = self.board.copy() if self.board is not None else None
        # the old picture of the previous position is no longer valid: while we re-read, there is
        # no arrow (otherwise an "old" arrow would hang on the board after a rewind)
        self.arrows = []
        self._clear_engine()
        self._eng_depth = -1
        self._eng_pending = {}
        self._arrows_pending = None
        self._arrow_cand = None
        self.status = "reading the position…"
        self._worker_t0 = time.time()
        self.log("[live] the board changed -> reading the position (VLM)…")
        cls = HumanWorker if self.bot == "human" else AnalysisWorker
        kw = {"policy": self.policy, "guard": self.human_guard, "guard_depth": self.human_guard_depth,
              "guard_cp": self.human_guard_cp} if cls is HumanWorker else {}
        # v3.10: the worker reads on its own thread: give it a fork with private memory so a
        # slow worker finishing an old frame cannot rewrite the live orientation state
        vision = self.vision.fork() if hasattr(self.vision, "fork") else self.vision
        self.tracker.my_side = self._my_side()   # v3.17: the worker reads premoves too
        self.worker = cls(self.gen, warped, vision, self.sf_path, self.q, self.tracker,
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
            self._report("position was not recognised correctly (" + ", ".join(probs)
                         + ") - engine not started, waiting for the next move")
            self.arrows = []
            self._clear_engine()
            self._eng_depth = -1
            self._eng_pending = {}
            return False
        over = self._game_over(board)               # v3.8: mate / stalemate / draw (for you)
        if over:
            self._cancel_worker()
            self.gen += 1
            self.board = board
            self._clear_engine()
            self.arrows = []
            self._eng_depth = -1
            self._eng_pending = {}
            self._arrows_pending = None
            self.status = over
            self._say(over)
            self.log(f"[live] {over}")
            self._note_board_change()      # v3.18: the mate is the last position of the game
            return False
        self._over_text = ""
        self._cancel_worker()
        self.gen += 1
        self.board = board
        self._note_board_change()
        self._clear_engine()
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
                          self.cfg, known_board=board, known_status=status,
                          engine_getter=self._get_engine, engine_lock=self._engine_lock, **kw)
        self.worker.start()
        return True

    def _clear_engine(self) -> None:
        """Drop the engine lines of the previous position (shown lines + the quick ones)."""
        self.engine = {}
        self._eng_fast = {}
        self._eng_fast_at = None
        self._eng_depth = -1
        self._eng_pending = {}

    # -- engine crash recovery ------------------------------------------------
    def _engine_failed(self, err: str, fen: str | None = None) -> None:
        """Stockfish died (crash / killed): drop the process and restart it on the same board."""
        self._drop_engine()
        if fen != self._engine_fail_fen:
            self._engine_fail_fen = fen
            self._engine_fail = 0
        self._engine_fail += 1
        self.log(f"[live] engine died: {err}")
        if self._engine_fail > 3:
            self._report("Stockfish keeps crashing on this position - waiting for the next move")
            return
        self.report_engine_restart()
        self._restart_at = time.time() + 0.4
        self.arrows = []
        self._clear_engine()
        self._eng_depth = -1
        self._eng_pending = {}
        self._arrows_pending = None

    def report_engine_restart(self) -> None:
        self._report("Stockfish crashed - restarting it on the current position")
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
        self.log("[live] restarting Stockfish on the current position")
        self._start_engine_worker(board.copy(), "engine restart")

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
        pv = self.premove_verifier
        self.premove_verifier = None
        if pv is not None:
            try:
                pv.close()
            except Exception:  # noqa: BLE001
                pass
        try:
            self.grabber.close()
        except Exception:
            pass
        try:
            self.overlay.close()
        except Exception:
            pass
        for name in ("hotkey", "autoplay_key"):
            hk = getattr(self, name, None)
            if hk is not None:
                try:
                    hk.stop()
                except Exception:  # noqa: BLE001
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
                prev_place = self.board.board_fen() if self.board is not None else None
                rec, board, status = payload
                if str(status).startswith("premove"):
                    # v3.17: the worker read the position with our premove on it - the tracked
                    # position did not change: remember the premove, keep the engine and the
                    # arrows (nothing was played)
                    pre = self.tracker.premove_seen or self.premove
                    if pre and pre != self.premove:
                        self._set_premove(pre, source="board")
                    self._pending = False
                    continue
                self.rec = rec
                prev_board = self.board           # v3.27: до замены — для разметки хода
                self.board = board
                self._note_board_change()
                self._puzzle_observe(getattr(self, "_rewind_prev", None), board, status)
                self._v327_observe(prev_board, board, status)
                if self.premove and (board is None or board.board_fen() != prev_place):
                    self._clear_premove("a new position was read")
                self._arrow_cand = None
                if rec is not None and not str(status).startswith("invalid"):
                    self.flipped = bool(getattr(rec, "flipped", False))
                self._clear_engine()
                self._eng_first_at = None
                self.arrows = []
                self._eng_depth = -1
                self._eng_pending = {}
                self._arrows_pending = None
                self.status = status
                if board is not None:
                    over = self._game_over(board)
                    if over:
                        self.status = over
                    elif not self._covered_check(self.last_warp):
                        self._over_text = ""      # a new game started
                dt = time.time() - getattr(self, "_worker_t0", time.time())
                self.log(f"[live] {self.status}: {board.fen()}  ({dt:.1f}s)")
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
                if depth >= 1:
                    # v3.11: the newest line of every MultiPV slot, at ANY depth. Auto-play
                    # has to move "as soon as the move is seen" and a premove needs his likely
                    # answers at once; waiting for --min-depth 12 would waste the whole point.
                    self._eng_fast[mpv] = info
                    if self._eng_fast_at is None:
                        self._eng_fast_at = time.time()
                    # v4.0.1: значок хода — как только движок дал осмысленную оценку,
                    # и запомнить оценку позиции для следующего хода
                    if mpv == 1:
                        try:
                            cp_w = self._white_cp(info, board)
                            if cp_w is not None:
                                cache = getattr(self, "_cp_cache", None)
                                if cache is None:
                                    cache = self._cp_cache = {}
                                cache[board.fen()] = float(cp_w)
                                if len(cache) > 16:
                                    for k in list(cache)[:-8]:
                                        cache.pop(k, None)
                        except Exception:  # noqa: BLE001
                            pass
                        if self._mark_pending is not None and depth >= 6:
                            self._v327_engine()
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
                    self._v327_engine()          # v3.27: разметить сделанный ход
                    self._v4_graph_point(board.fen() if board is not None else None)
                    self._think_engine(board)
            elif kind == "engine_dead":
                err, fen = payload if isinstance(payload, tuple) else (str(payload), None)
                self._engine_failed(err, fen)
            elif kind == "error":
                self._report(payload)
                self._backoff_until = time.time() + self.backoff_s
                self._pending = True

    def _game_over(self, board: chess.Board | None) -> str:
        """Result text for a finished position, remembered in `self._over_text` (v3.8)."""
        if board is None:
            return ""
        txt = think.game_result(board, self._my_side())
        if txt:
            self._over_text = txt
        return txt

    def _board_lost(self, score: float = 0.0) -> None:
        """The board is not on screen any more.

        v3.8: a game was being played, so a vanished board is the site's result window (a
        minimised window looks the same - the message says both).  When the last position
        the app saw had a mate in one for the mover, that is what just happened: the result
        is announced at once instead of "board not found".
        """
        board = self.board
        if board is not None and not self._over_text and self.in_game():
            try:
                mv = think.mate_in_one(board)
            except Exception:  # noqa: BLE001
                mv = None
            if mv is not None:
                mine = ("w" if board.turn else "b") == self._my_side()
                self._over_text = "Checkmate - you won" if mine else "Checkmate - you lost"
                self._cancel_worker()
                self.gen += 1
                self.arrows = []
                self._clear_engine()
                self._eng_depth = -1
                self._eng_pending = {}
                self._arrows_pending = None
                self._report(self._over_text)
                self._say(self._over_text)
                self.log(f"[live] {self._over_text} (the result window covers the board)")
                return
        if self._over_text:
            self._report(self._over_text + " (result window on the board)")
            return
        self._report(
            f"board not found (score {score:.2f}): a window covers the board or the site's "
            f"game-over window is on it - arrows are off until the board is back. "
            f"Move or minimise that window, or pass --bbox x0,y0,x1,y1 (screen coordinates)")
        if board is not None and self.in_game():
            self.arrows = []
            self._clear_engine()
            self._eng_depth = -1
            self._eng_pending = {}

    def _handle_covered(self, now: float | None = None) -> None:
        """A frame whose board is covered by the site's dialog (v3.8).

        Nothing is read from a covered board: the dialog is not a chess position.  After
        `covered_grace_s` (a tooltip or a highlight animation is not a result) the frame is
        announced as the end of the game: the arrows disappear at once (they used to stay
        over the mate and the dialog for the whole read timeout) and the overlay says what
        happened.
        """
        now = time.time() if now is None else float(now)
        if not self._covered_since:
            self._covered_since = now
        if now - self._covered_since < self.covered_grace_s:
            return
        self._covered_at = now
        if not self._over_text:
            self._covered_game_over()

    def _covered_game_over(self) -> None:
        """The result window appeared over a live game (resign / draw / mate) (v3.8)."""
        txt = "Game over - the result window is on the board"
        board = self.board
        if board is not None and not board.is_game_over(claim_draw=False):
            # the last position had a mate in one for the mover: that is what just happened
            try:
                if think.mate_in_one(board) is not None:
                    mine = ("w" if board.turn else "b") == self._my_side()
                    txt = "Checkmate - you won" if mine else "Checkmate - you lost"
            except Exception:  # noqa: BLE001
                pass
        self._over_text = txt
        self._cancel_worker()
        self.gen += 1
        self.arrows = []
        self._clear_engine()
        self._eng_depth = -1
        self._eng_pending = {}
        self._arrows_pending = None
        self.status = txt
        self._report(txt)
        self._say(txt)
        self.log(f"[live] {txt}")

    def _covered_check(self, warp: np.ndarray | None) -> bool:
        """The board is on screen but a window (the site's result / rematch dialog) covers it.

        v3.8: chess.com and lichess drop their result window over the middle of the board the
        moment a game ends.  The corners stay visible, so the board is still "found" and the
        reader used to feed the dialog to the CNN and come back with a garbage position -
        the app never understood that the game was over.  A covered board fails the
        checkerboard test (the dialog is a flat panel over a chunk of the squares).
        """
        if warp is None:
            return False
        try:
            # v3.20: the score is the median-based one now, so the promotion chooser (a white
            # column over one file, 0.97) no longer makes a live board look like a result
            # dialog; a board really covered by a dialog still drops under 0.90
            return cv_board.checkerboard_score(warp) < 0.90
        except Exception:  # noqa: BLE001
            return False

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
    def _is_last_played(self, uci: str) -> bool:
        """Is `uci` the move that was applied to the tracked board last? (v3.14)

        An engine line computed before that move still names it; such a line is stale by
        definition and must never be dragged or premoved.
        """
        b = self.board
        if b is None:
            return False
        try:
            if getattr(b, "move_stack", None):
                return str(b.peek().uci()) == str(uci)
        except Exception:  # noqa: BLE001 - a board without a stack is simply "no"
            return False
        return False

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
        kind, val = score_to_white(info, info_turn(info, self.board))
        ev = format_score(kind, val)
        depth = info.get("depth", "?")
        tag = "human" if info.get("human") else f"d{depth}"
        text = f"{san or pv[0]}   {ev}   {tag}"
        if self.board is None:
            return text
        return ("opponent: " if self._opp_turn() else "your move: ") + text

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
        off = tuple(self._frame_off or (0, 0))
        key = (q, tuple(self.origin), self.eval_bar_mode, fh, off)
        if self._bar_memo[0] == key:
            return self._bar_memo[1]
        # v3.9: the frame can be a crop of the screen - the quad goes in crop coordinates and
        # the origin is shifted by the crop offset, so the rect stays in screen coordinates
        origin = (self.origin[0] + off[0], self.origin[1] + off[1])
        q_local = None if self.quad is None else self._local_quad(self.quad, off)
        placement = eval_bar_place(self.frame, q_local, origin, self.eval_bar_mode)
        self._bar_memo = (key, placement)
        return placement

    def _eval_bar(self, fen: str | None = None) -> dict | None:
        if self.eval_bar_mode == "off" or self.quad is None or self.frame is None:
            return None
        if self.board is None:
            self._bar_last = self._bar_ema = None
            return None
        fen = fen or self.board.fen()
        if self._bar_last and self._bar_last.get("fen") != fen:
            self._bar_last = self._bar_ema = None
        if self.board.is_checkmate():
            # v3.2: the game is over - the bar shows the winner, not the last search
            share = 0.0 if self.board.turn else 1.0     # board.turn = the mated side
            self._bar_last = {"fen": fen, "share": share, "text": "mate",
                              "at": time.time()}
            self._bar_ema = None
            placement = self._bar_placement()
            if placement is None:
                return None
            return {"side": placement["side"], "rect": placement["rect"],
                    "free": bool(placement["free"]), "share": share,
                    "text": self._bar_last["text"]}
        if self._over_text:
            return None            # v3.8: game over (resign / draw / result window): no bar
        info1 = self.engine.get(1) if self.engine else None
        white_to_move = info_turn(info1, self.board) == "w"
        sh = eval_share(info1, white_to_move) if info1 else None
        if sh is not None:
            # remember the value: while Stockfish thinks about the NEXT move the bar keeps
            # showing it instead of blinking away and back on every move
            share, label = float(sh[0]), sh[1]
            if fen is None and self.board is not None:
                fen = self.board.fen()
            ema = self._bar_ema
            if ema is not None and ema.get("fen") == fen and 0.0 < share < 1.0:
                prev = float(ema["share"])
                if abs(share - float(ema.get("raw", -1.0))) < 1e-9:
                    share = prev              # the same engine line again: nothing moves
                else:
                    # v3.7: a new score of the SAME position (the search went one depth
                    # deeper) is eased in, so the bar stops jumping between +0.2 and -0.2
                    share = prev + (share - prev) * EVAL_BAR_SMOOTH
            self._bar_ema = {"fen": fen, "share": share, "raw": float(sh[0])}
            sh = (share, label)              # the bar shows the eased share, the text the score
            self._bar_last = {"fen": fen, "share": round(share, 4), "text": label, "at": time.time()}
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

    # ------------------------------------------------------------------ v3.27: разметка ходов
    @staticmethod
    def _white_cp(info: dict | None, board: chess.Board | None) -> float | None:
        """Оценка позиции в сантипешках с точки зрения БЕЛЫХ (None — движок молчит)."""
        if not info or board is None:
            return None
        kind = str(info.get("score_kind") or "cp")
        try:
            val = float(info.get("score") or 0.0)
        except (TypeError, ValueError):
            return None
        sign = 1.0 if board.turn == chess.WHITE else -1.0
        if kind.startswith("mate"):
            return sign * MM.cp_after_mate(int(val) if val else 0)
        return sign * val

    @staticmethod
    def _material(board: chess.Board) -> int:
        vals = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
        total = 0
        for pc in board.piece_map().values():
            v = vals.get(pc.piece_type, 0)
            total += v if pc.color == chess.WHITE else -v
        return total

    def _v327_observe(self, prev_board, board, status: str) -> None:
        """Новая позиция: обновить детектор партии и запомнить только что сделанный ход."""
        if board is not None and prev_board is not None and board.fen() == prev_board.fen():
            return
        self._mark = self._mark_pending = None
        if board is not None and board.board_fen() == _START_PLACEMENT:
            self.move_history.clear()
            self.graph = AN.EvalGraph()
            self._v4_cache.clear()
            self._cp_cache.clear()
        now = time.time()
        if self.game_detect:
            self.detector.observe(prev_board, board, status, now)
            if self.puzzle.on:
                self.detector.on_puzzle()
        if board is None or prev_board is None:
            return
        mv = None
        try:
            target = board.board_fen()
            for m in prev_board.legal_moves:
                b = prev_board.copy(stack=False)
                b.push(m)
                if b.board_fen() == target:
                    mv = m
                    break
        except Exception:  # noqa: BLE001
            mv = None
        if mv is None:
            # v4.0.1: доска сменилась не ходом (новая партия / сброс) — значок убираем
            self._mark_pending = None
            self._mark = None
            return
        try:
            san = prev_board.san(mv)
        except Exception:  # noqa: BLE001
            san = mv.uci()
        self._v4_cache["opening"] = None      # v4.0.0: пересчитать дебют
        self.move_history.append({"uci": mv.uci(), "san": san,
                                  "side": "w" if prev_board.turn == chess.WHITE else "b",
                                  "time": None})
        if not self.move_marks:
            return
        info1 = (self.engine.get(1) if self.engine else None)
        if info1 is None and getattr(self, "_eng_fast", None):
            info1 = self._eng_fast.get(1)          # v4.0.1: мелкая линия тоже годится
        cp_white = self._white_cp(info1, prev_board)
        static = False
        if cp_white is None:
            cp_white = getattr(self, "_cp_cache", {}).get(prev_board.fen())
        if cp_white is None:
            # v4.0.1: движок не успел оценить позицию до хода — статическая оценка, чтобы
            # значок всё равно появился (потом её заменит настоящая оценка движка)
            mover_white = prev_board.turn == chess.WHITE
            qe = float(premove.quick_eval(prev_board, "w" if mover_white else "b"))
            cp_white = qe if mover_white else -qe
            static = True
        pv = (info1.get("pv") or []) if info1 else []
        self._mark_pending = {
            "uci": mv.uci(), "sq": int(mv.to_square),
            "best": str(pv[0]) if pv else "",
            "cp_before_white": float(cp_white),
            "prev": prev_board.copy(stack=False), "board": board.copy(stack=False),
            "at": now, "ply": len(self.move_history),
            "static": bool(static),
        }
        if static:
            self._v327_static(self._mark_pending)

    def _v327_engine(self) -> None:
        """Пришла оценка новой позиции — поставить значок на сделанный ход."""
        pend = self._mark_pending
        if pend is None or not self.move_marks:
            return
        if time.time() - float(pend.get("at") or 0.0) > 5.0:
            self._mark_pending = None               # v4.0.1: слишком старая заявка
            return
        info1 = (self.engine.get(1) if self.engine else None)
        if info1 is None and getattr(self, "_eng_fast", None):
            info1 = self._eng_fast.get(1)
        if not info1:
            return
        depth = int(info1.get("depth", 0) or 0)
        if depth < 6:
            return                                  # слишком мелко, подождём ещё
        cp_after_white = self._white_cp(info1, pend["board"])
        if cp_after_white is None:
            return
        self._v327_finish(pend, cp_after_white)

    def _v327_static(self, pend: dict) -> None:
        """v4.0.1: значок без движка — статическая оценка (material + piece-square)."""
        try:
            mover_white = pend["prev"].turn == chess.WHITE
            side = "w" if mover_white else "b"
            m_after = float(premove.quick_eval(pend["board"], side))
            cp_after_white = m_after if mover_white else -m_after
            self._v327_finish(pend, cp_after_white, static=True)
        except Exception:  # noqa: BLE001 - значок никогда не должен ломать цикл
            pass

    def _v327_finish(self, pend: dict, cp_after_white: float, static: bool = False) -> None:
        """Посчитать потерю/accuracy хода и выставить значок (общий код для движка и статики)."""
        mover_white = pend["prev"].turn == chess.WHITE
        f = 1.0 if mover_white else -1.0
        m_before = pend["cp_before_white"] * f
        m_after = cp_after_white * f
        w_before = MM.win_prob(m_before)
        w_after = MM.win_prob(m_after)
        win_loss = max(0.0, w_before - w_after)
        loss_cp = max(0.0, m_before - m_after)
        is_best = bool(pend.get("best")) and pend["uci"] == pend.get("best")
        is_book = is_best and int(pend.get("ply", 99)) <= 8
        mat_before = self._material(pend["prev"]) * f
        mat_after = self._material(pend["board"]) * f
        sacrifice = bool(is_best and (mat_before - mat_after) >= 2 and m_after >= 250.0)
        was_winning = m_before >= 250.0
        still_winning = m_after >= 250.0
        # v4.0.0: Miss Win — был форсированный выигрыш (или мат) и упущен
        missed_win = bool((not is_best) and w_before >= 0.90 and w_after <= 0.60
                          and win_loss >= 0.25)
        ev = MM.MoveEval(loss_cp=loss_cp, win_loss=win_loss, is_best=is_best, is_book=is_book,
                         is_sacrifice=sacrifice, was_winning=was_winning,
                         still_winning=still_winning, missed_win=missed_win)
        gid = MM.classify(ev)
        acc = MM.accuracy(w_before, w_after)
        self._mark = {"gid": gid, "uci": pend["uci"], "sq": int(pend["sq"]),
                      "at": float(pend.get("at") or time.time()),
                      "accuracy": round(acc, 1), "static": bool(static)}
        if not static:
            self._mark_pending = None
        if self.move_history:
            if not static:
                self.graph.acc[self.move_history[-1]["side"]].append(acc)
            self.move_history[-1]["mark"] = gid
            self.move_history[-1]["accuracy"] = round(acc, 1)
        self.log(f"[mark] {pend['uci']} -> {gid} (loss {loss_cp:.0f} cp, "
                 f"accuracy {acc:.0f}%{', static' if static else ''})")

    def export_pgn(self, path: str | None = None) -> str:
        """v3.27: сохранить сыгранную партию в PGN (горячая клавиша / кнопка лаунчера)."""
        text = PGNX.build_pgn(self.move_history, result="*")
        if not text:
            self.log("[pgn] пока нечего сохранять: ходов ещё нет")
            return ""
        try:
            if path:
                from pathlib import Path
                out = Path(path)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(text, encoding="utf-8")
            else:
                out = PGNX.save_pgn(text, folder=self.pgn_folder)
        except Exception as e:  # noqa: BLE001 - I/O не должен ронять цикл
            self.log(f"[pgn] не удалось сохранить: {e}")
            return ""
        self.log(f"[pgn] партия сохранена: {out}")
        self._say(f"PGN saved: {out}")
        return str(out)

    def _v327_bar_ok(self) -> bool:
        """Шкала оценки: только когда идёт партия (в анализе её показывает сам сайт)."""
        if not self.game_detect:
            return True
        return self.detector.state in (GD.GAME, GD.UNKNOWN)

    def _v327_mark_state(self) -> dict | None:
        """v4.0.1: значок хода висит у фигуры до следующего хода (а не 1.5 секунды)."""
        m = self._mark
        if m is None:
            return None
        age = max(0.0, time.time() - float(m.get("at") or 0.0))
        if not MM.badge_alive(age, sticky=True):
            return None
        gid = str(m.get("gid") or "good")
        disp, phase = MM.sticky_age(age, gid)
        return {"gid": gid, "uci": m.get("uci"), "sq": int(m["sq"]),
                "age": round(float(disp), 3), "phase": round(float(phase), 3),
                "sticky": True}

    def your_game(self) -> bool:
        """v3.27: идёт ли ИМЕННО МОЯ партия (не анализ, не видео, не задача)."""
        if not self.game_detect:
            return self.in_game()
        return self.detector.state in (GD.GAME, GD.UNKNOWN) and self.in_game()

    # ------------------------------------------------------------------ v4.0.0: tactics + panic
    def _v4_motifs(self, fen: str | None) -> dict:
        """Threats / captures / motifs of the current position (cached per FEN)."""
        if self.board is None or not fen:
            return {}
        if self._v4_cache.get("fen") == fen:
            return self._v4_cache.get("motifs") or {}
        try:
            m = TACT.motifs(self.board)
        except Exception:  # noqa: BLE001 - tactics must never break the overlay
            m = {}
        self._v4_cache["fen"] = fen
        self._v4_cache["motifs"] = m
        return m

    def _v4_opening(self) -> str:
        """'C60 Ruy Lopez' for the overlay (from the move history)."""
        if self._v4_cache.get("opening") is not None:
            return self._v4_cache["opening"]
        try:
            info = OPEN.identify(self.move_history)
            txt = OPEN.label(info)
        except Exception:  # noqa: BLE001
            txt = ""
        self._v4_cache["opening"] = txt
        return txt

    def _v4_graph_point(self, fen: str | None) -> None:
        """One eval-graph point per position (uses the engine's best line, white's view)."""
        if self.board is None or not fen or fen == self._v4_cache.get("graph_fen"):
            return
        info1 = self.engine.get(1) if self.engine else None
        cp = self._white_cp(info1, self.board)
        if cp is None:
            return
        self.graph.add(cp, ply=len(self.move_history))
        self._v4_cache["graph_fen"] = fen

    def panic_stop(self) -> None:
        """v4.0.0: the panic hotkey — hide the overlay, release the mouse, stop autoplay."""
        self._panic = True
        with self._move_lock:
            self._move_requests = 0
            self._manual_pending = False
        for attr in ("premove", "autoplay_on", "play"):
            if hasattr(self, attr) and isinstance(getattr(self, attr), bool):
                setattr(self, attr, False)
        m = getattr(self, "mouse", None) or getattr(self, "play_mouse", None)
        if m is not None:
            try:
                m.button_up()
            except Exception:  # noqa: BLE001
                pass
        self.log("[panic] overlay hidden, mouse released, autoplay stopped")

    def panic_resume(self) -> None:
        self.play = False
        self._panic = False
        self.log("[panic] resumed")

    def state(self) -> dict:
        opp = self._opp_turn()
        # v3.19.1: one fen() a tick - in_game() and the eval bar's "same position" key used to
        # build it again (chess.Board.fen() is ~0.05 ms each time, 60 ticks a second)
        fen = self.board.fen() if self.board is not None else None
        in_game = True if fen is None else fen.split(" ", 1)[0] != _START_PLACEMENT
        shown = self.arrows if (in_game and (self.opponent_arrows or not opp)) else []
        if self._panic:
            shown = []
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
        if self.premove and not self._panic:
            # v3.11: the premove is drawn as an orange arrow (it is already on the board, the
            # site will play it the moment the opponent moves)
            boxes = [{"uci": self.premove, "bgr": rgb_to_bgr(PREMOVE_RGB), "rgb": PREMOVE_RGB,
                      "hex": rgb_to_hex(PREMOVE_RGB), "rank": 0, "delta_cp": None,
                      "premove": True}] + boxes
        return {
            "frame": self.frame,
            "frame_offset": self._frame_off,
            "quad": self.quad,
            "origin": self.origin,
            "arrows": [b["uci"] for b in boxes],
            "arrows_bgr": arrows_bgr,
            "arrows_hex": arrows_hex,
            "boxes": boxes,
            "opponent_turn": opp,
            "in_game": in_game,
            "label": (self._over_text or self._label()) if (in_game or self.board is None)
                     else "not in a game - no arrows",
            "status": self.status,
            "flipped": self.flipped,
            "fen": fen,
            "turn": ("w" if self.board.turn else "b") if self.board is not None else None,
            "arrow_scale": self.arrow_scale,
            "eval_bar": (None if self._panic or self.puzzle.on or self._covered_since else
                         self._eval_bar(fen) if self._v327_bar_ok() else None),
            "mark": self._v327_mark_state() if (in_game and self.move_marks and not self._panic and not self._over_text and not self.puzzle.on) else None,
            "game": self.detector.state,
            "premove": self.premove,
            "puzzle": self.puzzle.on,
            # ---- v4.0.0 --------------------------------------------------------
            "panic": self._panic,
            "motifs": self._v4_motifs(fen) if (in_game and (self.style.show_threats
                                                             or self.style.show_icons)) else {},
            "opening": self._v4_opening() if self.style.show_opening else "",
            "graph": AN.sparkline(self.graph.series()) if self.style.show_graph else [],
            "accuracy": {"w": self.graph.accuracy("w"), "b": self.graph.accuracy("b")},
            "style": self.style.to_dict(),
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
        cells = _move_cells(alt, mv, self.flipped)
        highlighted = bool(hl_cur and len(hl_cur) == 2 and cells <= hl_cur)
        if hl_cur and len(hl_cur) == 2 and not highlighted:
            return None
        if ("w" if alt.turn else "b") == self._my_side() and not self.tracker.turn_guessed:
            # v3.11/v3.17: MY piece moved while the opponent is to move - that is a PREMOVE on
            # the site (the site plays it after his move), never a real move and never a wrong
            # side to move.  v3.17: the site tints a premove too, so the old "only when it is
            # not highlighted" rule let the premove through as a real move - and it flipped
            # the tracked turn to mine.  Then the CNN read saw "my turn + my piece on the
            # premove square" and applied the premove as a move: the engine evaluated a
            # position that did not exist (the eval bar dropped) and the arrows were drawn
            # from a square the piece had only just left on the screen.
            if self.premove != mv.uci():
                self._set_premove(mv.uci(), source="board")
            return None
        board.turn = alt.turn    # accept the corrected side to move, then the move itself
        self.tracker.turn_guessed = False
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
            # v3.14: while a premove is on the board the picture may jump two plies at once
            # (his move + our premove): the orientation must not be re-decided on that frame
            vision.lock_orient = bool(self.premove)
        except Exception:  # noqa: BLE001 - a reader without the flag is fine
            pass
        try:
            labels, conf = vision.read_labels(warp, recover_kings=True)
        except TypeError:        # legacy reader without king recovery
            labels, conf = vision.read_labels(warp)
        if conf < 0.60:
            return False, False
        try:
            placement = synth.labels_to_placement(labels)
            last_turn = getattr(vision, "last_turn", None)
            last_flipped = bool(getattr(vision, "last_flipped", False))
            # v3.10: the geometric tint is the reliable turn source (the network head is a guess)
            turn_from_geom = bool(getattr(vision, "last_turn_geom", False))
            # no highlight -> the side at the bottom (the player's side) is to move
            turn = (last_turn if last_turn in ("w", "b") else None) or ("b" if last_flipped else "w")
            rec_board = chess.Board(f"{placement} {turn}")
        except Exception:  # noqa: BLE001
            return False, False
        before = self.tracker.board.board_fen()
        prev = self.tracker.board
        my = self._my_side()
        self.tracker.my_side = my          # v3.17: the tracker itself must know my colour
        if rec_board.board_fen() != before:
            # v3.11: a move of MY colour on the board while the opponent is to move can only be
            # a premove (any site - this compares positions, not interface elements). The
            # tracked position does not change: the site plays the premove after his move.
            pre = premove.detect_premove(prev, rec_board.board_fen(), my)
            if pre is not None:
                if pre != self.premove:
                    self._set_premove(pre, source="board")
                return True, False
        elif self.premove:
            self._clear_premove("the site dropped it (the board is back)")
        if rec_board.board_fen() == before:
            # v3.10: same pieces, different side or orientation. A puzzle swap can show the
            # same position from the other side (or turn the board 180 for the same position);
            # the old early return called this "unchanged", so the session kept the previous
            # side / arrow direction for ever and the app played for the wrong colour.
            # A manual "flip board" is the same picture rotated: orientation follows, the
            # side to move is only taken from the last-move tint (the image's own evidence),
            # never from "bottom side moves" - flipping the board does not change whose turn it is.
            flip_changed = last_flipped != self.flipped
            want_turn = (chess.WHITE if last_turn == "w" else chess.BLACK) \
                if (last_turn in ("w", "b") and turn_from_geom) else None
            turn_changed = want_turn is not None and want_turn != prev.turn
            if turn_changed:
                b = prev.copy()
                b.turn = want_turn
                if not b.is_valid():
                    turn_changed = False          # the side that would move is in check
            if not flip_changed and not turn_changed:
                return True, False                # only a highlight / dots / animation
            self.flipped = last_flipped
            self._last_msg = None
            self._set_pos_warp(warp)
            self.stats["changes"] += 1
            self.stats["side_changes"] = self.stats.get("side_changes", 0) + 1
            if turn_changed:
                prev.turn = want_turn
                self.tracker.last_move_san = None
                self.log(f"[live] side to move: {'white' if prev.turn else 'black'} "
                         f"(same position, flipped={self.flipped})")
                self._start_engine_worker(prev.copy(), "side to move changed")
            else:
                self.log(f"[live] the board is now shown flipped={self.flipped} (same position)")
            return True, True
        try:
            # v3.11: a premove that is on the board is the move the site will play: it is the
            # last move of the position (after his move), so the tracker's highlight search
            # restores the two moves at once even when the site does not tint them
            last_move = getattr(vision, "last_move", None) or (self.premove or None)
            board, status = self.tracker.update(
                rec_board, turn_known=bool(last_turn),
                flipped=last_flipped, last_move=last_move, my_side=my)
        except Exception:  # noqa: BLE001
            self.tracker.board = prev
            return False, False
        if status.startswith("premove"):
            # v3.17: the picture is the position with MY premove on the board (the site shows
            # it while he is still to move) - the tracked position must not change
            pre = self.tracker.premove_seen
            self.tracker.board = prev
            if pre and pre != self.premove:
                self._set_premove(pre, source="board")
            return True, False
        if status.startswith("reset") and self.premove and last_move != self.premove:
            # the tint named HIS move (or nothing at all): the picture is his move PLUS our
            # premove.  Retry with the premove as the highlight - otherwise the two-ply jump
            # falls to "reset" and the full worker re-reads the board (and the premove is lost).
            self.tracker.board = prev
            try:
                b2, st2 = self.tracker.update(
                    rec_board, turn_known=bool(last_turn),
                    flipped=last_flipped, last_move=self.premove)
            except Exception:  # noqa: BLE001
                b2, st2 = None, status
            if b2 is not None and not st2.startswith(("reset", "invalid")):
                board, status = b2, st2
        if status.startswith("reset"):
            # the position changed by more than one move: a rewind of the game / a rearrangement.
            # We take it only if the position is legal at all (otherwise the full worker decides)
            if not allow_reset or not board.is_valid():
                self.tracker.board = prev
                return False, False
        if status.startswith("invalid") or board.board_fen() == before:
            # v3.10: the read did not give a legal position (a mid-animation frame, a covered
            # board, a stale orientation). This used to return "handled, not moved" and the
            # live loop silently ignored the change - a new puzzle was never adopted. Restore
            # the tracked board and report "not handled": the full worker re-reads the frame.
            self.tracker.board = prev
            return False, False
        if self.premove:
            self._clear_premove("a new position is on the board")
        self.flipped = last_flipped
        self._last_msg = None
        self._set_pos_warp(warp)
        self.stats["changes"] += 1
        self.log(f"[live] {status}")
        if status.startswith("reset"):
            self._say(think.explain_rewind(prev, board))
        else:
            self._say(think.explain_move(prev, board))
        self._puzzle_observe(prev, board, status)
        self._v327_observe(prev, board, status)
        self._start_engine_worker(board, status)
        return True, True

    def request_move(self) -> None:
        """Hotkey: drag the best move once. Every press = one drag (press again -> next move)."""
        with self._move_lock:
            if self._panic:
                return
            self._move_requests += 1
        self._say("Hotkey: playing the best move.")

    def _play_move(self) -> None:
        """Auto-play: drag the best move (v3.11: as soon as one is known) or premove; one
        drag per hotkey press (v3.3)."""
        if self._panic:
            return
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
            # v3.11: the opponent thinks - this is the moment for a premove. Auto-play only:
            # a manual press still waits for our own move, as it always did.
            if self.play and self.premove_enabled and not self._manual_pending:
                self._premove_now()
            return                      # opponent's turn: the request waits for our move
        if self._puzzle_hold_active():
            # v3.20.1: a puzzle page - the site's own move is awaited before ours (auto-play
            # and a manual press alike: the board it would be played on is not final yet)
            self._manual_pending = False
            return
        info = self.engine.get(1)
        if not info and self.play:
            info = self._eng_fast.get(1)        # v3.11: a move at any depth, not only shown ones
        if not info:
            return
        now = time.time()
        depth = int(info.get("depth", 0) or 0)
        if info.get("human"):
            ready = (self._eng_first_at is not None
                     and (now - self._eng_first_at) * 1000.0 >= self.play_delay_ms)
        elif depth >= self.play_depth:
            ready = (self._eng_first_at is not None
                     and (now - self._eng_first_at) * 1000.0 >= self.play_delay_ms)
        else:
            # v3.11: auto-play moves as soon as it has a move - when the budget ran out the
            # best move known at that moment is dragged (no waiting for play_depth at all)
            ready = bool(self.play and depth >= 1 and self._eng_fast_at is not None
                         and (now - self._eng_fast_at) * 1000.0 >= self.auto_budget_ms)
        if not ready:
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
        if self._is_last_played(uci):
            # v3.14: the engine line is still the one for the position BEFORE the move that
            # was just applied (it suggests the move that has just been played, "it repeats
            # the opponent's move").  A line of the current position cannot name a move that
            # is not legal any more - wait for the restarted search instead of dragging it.
            return
        key = self.board.fen()
        tries, last = self._play_tries.get(key, (0, 0.0))
        if self._manual_pending:
            # a pressed hotkey: one drag per press; a double press must not drag twice at once
            if last and (now - last) < 0.6:
                return
        else:
            # v3.13: never give up after two tries.  A drag can be swallowed (an unfocused
            # browser eats the first click, the site is still animating his move), so the
            # budget is PLAY_MAX_TRIES attempts with a growing pause, and after PLAY_RESET_S
            # the budget is restored - auto-play never stalls on a position for good.
            if tries >= PLAY_MAX_TRIES:
                if (now - last) < PLAY_RESET_S:
                    return
                tries = 0
            if tries and (now - last) < self.play_retry_s * (1.0 + 0.4 * tries):
                return
        sq = move_squares(uci)
        if sq is None:
            return
        try:
            san = self.board.san(mv)
        except Exception:  # noqa: BLE001
            san = uci
        if mv.promotion and self.promo_drag:
            # v3.18: a promotion is played the way a person plays it - the pawn is dragged to
            # the last rank and the site opens its piece chooser.  Until a piece is picked the
            # pawn still stands on its square (the board does not change), so the drag is not
            # repeated for PROMO_WAIT_S and the chooser is left to the player.
            waited = self._promo_wait.get(key)
            if waited is not None and (now - waited) < PROMO_WAIT_S:
                return
            p_from = square_center_screen(sq[0], self.quad, origin=self.origin, flipped=self.flipped)
            p_to = square_center_screen(sq[1], self.quad, origin=self.origin, flipped=self.flipped)
            if self.play_dry_run or self.play_mouse is None:
                self.log(f"[play] would drag the pawn to promote ({san}): {p_from} -> {p_to}")
                self._promo_wait[key] = now
                self._manual_pending = False
                return
            if len(self._promo_wait) > 64:
                self._promo_wait = {key: now}
            self._promo_wait[key] = now
            self._play_tries[key] = (tries + 1, now)
            want = chess.piece_symbol(mv.promotion) if mv.promotion else "q"
            self._say(f"Promotion {think.ru_san(san)}: I drag the pawn to "
                      f"{chess.square_name(mv.to_square)} and pick the "
                      f"{_PROMO_NAMES.get(want, want)} in the site's chooser.")
            ok = drag_move(self.play_mouse, p_from, p_to)
            if ok:
                self._puzzle_arm_hold()    # v3.20.1: the puzzle answers our move - wait for it
                self.stats["promotions"] = self.stats.get("promotions", 0) + 1
                # v3.20: the chooser is about to open - `_promo_tick` clicks the piece
                self._promo_need = {"want": want, "at": now, "last": 0.0, "tries": 0,
                                    "cell": self._warp_cell(mv.to_square)}
            self.log(f"[play] {'dragged the pawn to' if ok else 'failed to drag the pawn to'} "
                     f"{chess.square_name(mv.to_square)} ({san}): the site shows its piece "
                     f"chooser, the {want} will be clicked there  {p_from} -> {p_to}")
            self._manual_pending = False
            return
        self._play_tries[key] = (tries + 1, now)
        if len(uci) >= 5:                       # a promotion with --no-promo-drag: only the arrow
            self.log(f"[play] {san}: promotion - play this move yourself")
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
        self._say(f"Playing the move with the mouse: {think.ru_san(san)} "
                  f"({chess.square_name(mv.from_square)} -> {chess.square_name(mv.to_square)}).")
        ok = drag_move(self.play_mouse, p_from, p_to)
        if ok:
            self._puzzle_arm_hold()    # v3.20.1: the puzzle answers our move - wait for it
        self.log(f"[play] {'dragged' if ok else 'failed'} (attempt {tries + 1}/{PLAY_MAX_TRIES}): "
                 f"{san}  {p_from} -> {p_to}")
        if len(self._play_tries) > 128:            # a long game: forget the old positions
            self._play_tries = {key: self._play_tries.get(key, (0, now))}
        self._manual_pending = False

    # -- v3.11: premoves -------------------------------------------------------
    def toggle_autoplay(self) -> bool:
        """The autoplay bind: one press makes the moves by itself, the next one stops it."""
        if self._panic:
            return False
        self.play = not bool(self.play)
        msg = ("Auto-play ON: I make every move as soon as I see it"
               + (" (with safe premoves)" if self.premove_enabled else "") + ".") if self.play \
            else "Auto-play OFF."
        self.log(f"[play] {msg}")
        self._say(msg)
        return self.play

    def _set_premove(self, uci: str, source: str = "board", kind: str = "") -> None:
        """Remember the premove that is on the board now and say what it is.

        v3.17: also remember the position BEFORE the premove (`_premove_base`): the board the
        engine has to think about while the premove waits (the site only shows the premove, it
        has not been played - his move has not happened yet).
        """
        self.premove = uci
        self.premove_kind = kind or "board"
        if self.board is not None:
            self._premove_base = self.board.copy()
        san = uci
        try:
            if self.board is not None:
                base = premove.my_turn_copy(self.board, self._my_side())
                mv = chess.Move.from_uci(uci)
                if mv in base.legal_moves:
                    san = base.san(mv)
        except Exception:  # noqa: BLE001 - a name is only for the log
            pass
        self.log(f"[premove] {san} ({uci}) is on the board - the site plays it when he moves "
                 f"[{source}]")
        self._say(f"Premove on the board: {san} - it will be played the moment he moves.")

    def _clear_premove(self, why: str) -> None:
        if not self.premove:
            return
        self.log(f"[premove] {self.premove} is gone: {why}")
        self.premove = None
        self.premove_kind = ""
        self._premove_base = None

    def _premove_now(self) -> None:
        """Put a premove on the board while the opponent thinks (v3.11).

        A mate premove first - the site plays it the instant he moves - else the safest move:
        his likely answers are the engine MultiPV lines (pv[0] = his move, pv[1] = our reply)
        and a premove is only made when the worst of those answers leaves us no worse than we
        stand now (`premove_slack_cp` is the slack allowed).
        """
        if self.board is None or self.quad is None or self.premove:
            return
        if self._over_text or self.board.is_game_over():
            return                      # the game is over: nothing to premove on a finished board
        if self.puzzle.on:
            # v3.18: a puzzle.  The site plays the opponent's reply by itself; a premove put on
            # the board now would be played the instant that reply appears - and when the
            # puzzle's reply is not the one the engine predicted, the premove is a wrong move
            # and the puzzle is lost.  Wait for the puzzle's reply instead.
            return
        if self.play_mouse is None and not self.play_dry_run:
            return
        now = time.time()
        key = "pre:" + self.board.fen()
        tries, last = self._play_tries.get(key, (0, 0.0))
        if tries >= PLAY_MAX_TRIES:                # v3.13: the budget is restored, not lost
            if (now - last) < PLAY_RESET_S:
                return
            tries = 0
        if last and (now - last) * 1000.0 < self.premove_cooldown_ms * (1 + tries):
            return
        # the decision costs a few ms (every candidate x every answer): once per position per
        # cooldown, not on every 20 ms poll
        if (self._premove_key == key
                and (now - self._premove_at) * 1000.0 < self.premove_cooldown_ms):
            return
        infos = self._eng_fast or self.engine
        info = infos.get(1) or {}
        depth = int(info.get("depth", 0) or 0)
        if depth < self.premove_min_depth:
            # his answers are a depth-1 guess: wait a few plies, but not for ever
            waited_ms = ((now - self._eng_fast_at) * 1000.0) if self._eng_fast_at else 0.0
            if waited_ms < self.auto_budget_ms * 2:
                return
        self._premove_key, self._premove_at = key, now
        opp, replies = premove.likely_lines(infos)
        opp = [u for u in opp if not self._is_last_played(u)]
        replies = [u for u in replies if not self._is_last_played(u)]
        if not opp:
            return
        side = self._my_side()
        # v3.12: the bar is what the premove may COST in the worst line (over every answer of
        # his), not an absolute score: his move may win material by itself, and that is not
        # the premove's fault (`premove._premove_worst` measures the cost per line).
        # v3.19: the decision is the same for the same position and the same engine lines - it
        # was re-computed on every cooldown tick (~40 ms on the UI thread each time).  Cached
        # by (position, his likely answers, our replies); a deeper search that changes a line
        # changes the key and the decision is made again.
        ck = (key, tuple(opp), tuple(replies))
        cached = getattr(self, "_premove_cache", None)
        if cached is not None and cached[0] == ck:
            dec = cached[1]
        else:
            dec = premove.decide(self.board, side, opp, replies, evaluate=premove.quick_eval,
                                 max_loss=self.premove_slack_cp)
            self._premove_cache = (ck, dec)
        if dec is None or len(dec.uci) >= 5:       # a promotion needs the site's piece chooser
            return
        if self.premove_verifier is not None and not self._verify_premove(dec, side, opp):
            return
        sq = move_squares(dec.uci)
        if sq is None:
            return
        p_from = square_center_screen(sq[0], self.quad, origin=self.origin, flipped=self.flipped)
        p_to = square_center_screen(sq[1], self.quad, origin=self.origin, flipped=self.flipped)
        if self.play_dry_run:
            # print-only: no mouse, and no attempt is spent (the cooldown paces the log)
            self.log(f"[premove] would drag {dec.uci} ({dec.kind}: {dec.reason}) "
                     f"{p_from} -> {p_to}")
            return
        self._play_tries[key] = (tries + 1, now)
        ok = drag_move(self.play_mouse, p_from, p_to)
        self.log(f"[premove] {'dragged' if ok else 'failed'} (attempt {tries + 1}/{PLAY_MAX_TRIES}): "
                 f"{dec.uci} ({dec.kind}: {dec.reason})  {p_from} -> {p_to}")
        if ok:
            self.stats["premoves"] += 1
            if dec.kind == "mate":
                self.stats["premove_mates"] += 1
            self._set_premove(dec.uci, source=dec.kind, kind=dec.kind)

    # -- v3.18: puzzles ---------------------------------------------------------
    def _note_board_change(self) -> None:
        """A new position was applied: the puzzle "Next" timer starts again."""
        self._board_changed_at = time.time()
        self._puzzle_tries = 0
        if hasattr(self, "_cnn_iv_ms"):
            self._cnn_iv_ms = float(self.cnn_check_ms)     # v3.19.1: a real change -> fast checks
        self._puzzle_arm_hold()        # v3.20.1: the site may be about to move on a puzzle page

    def _puzzle_arm_hold(self, now: float | None = None) -> None:
        """v3.20.1: hold our move for `puzzle_wait_ms` on a puzzle page.

        Called when a position is applied (a new puzzle, the site's reply), when puzzle mode is
        turned on and right after our own drag.  Only a puzzle is affected: a normal game is
        never delayed.
        """
        if not self.puzzle.on or self.puzzle_wait_ms <= 0:
            self._puzzle_hold_until = 0.0
            return
        now = time.time() if now is None else float(now)
        self._puzzle_hold_until = max(self._puzzle_hold_until, now + self.puzzle_wait_ms / 1000.0)
        self._puzzle_hold_said = False

    def _puzzle_hold_active(self, now: float | None = None) -> bool:
        """v3.20.1: is the site's move still awaited before ours?

        RoChess loads a puzzle with the site's opening move still to come and plays its reply
        after our move with a short animation.  While that move is on its way the board still
        reads as "my move is next" (the highlight of the site's move has not appeared yet), so
        the old code dragged the next solution move at once: the drag was eaten by the
        animation or landed on the wrong position, and the arrows of the puzzle's own line were
        drawn from the wrong side (a pawn "going backwards").  In a puzzle the move is held for
        `puzzle_wait_ms` after every position change: if the site moves in that window the
        board changes and the next move is decided on the new position; if nothing happens the
        hold simply expires and the move is played - a puzzle that waits for us is never stalled.
        """
        if not self.puzzle.on:
            return False
        now = time.time() if now is None else float(now)
        if now >= float(self._puzzle_hold_until):
            return False
        if not self._puzzle_hold_said:
            self._puzzle_hold_said = True
            self.stats["puzzle_holds"] = self.stats.get("puzzle_holds", 0) + 1
            self.log(f"[puzzle] waiting for the site's move before playing "
                     f"(hold {self.puzzle_wait_ms} ms)")
        return True

    def _puzzle_observe(self, prev_board, board, status: str) -> None:
        """A new position was read: is the board a puzzle now? (v3.18, --puzzle auto)"""
        if board is None:
            return
        was = self.puzzle.on
        now_on = self.puzzle.observe(prev_board, board, self._my_side(), status)
        if now_on == was:
            return
        if now_on:
            self._puzzle_arm_hold()     # v3.20.1: the site may play its own move first
            self.log(f"[puzzle] puzzle mode ON ({status}): the reply of the puzzle is awaited, "
                     f"no premoves, Next is clicked when it stops answering")
            self._say("Puzzle detected: I wait for the puzzle's reply instead of premoving.")
        else:
            self.log("[puzzle] puzzle mode off (the initial position: a normal game)")
            self._say("A normal game now: premoves are back.")

    PUZZLE_NEXT_PROBE_S = 0.75   # v3.20: how often the screen is searched for the button

    def _puzzle_next_point(self, now: float) -> tuple[float, float] | None:
        """Where the puzzle "Next" button is: --puzzle-next, else found on the screen (v3.20).

        rochess (Roblox) draws it as a solid blue rounded button with white text in the panel
        beside the board.  When no point was given it is searched on a fresh full-screen grab
        (the live crop holds the board only), and its centre shifted by the grab origin is the
        point.  The search is throttled to one per PUZZLE_NEXT_PROBE_S.
        """
        if self.puzzle_next is not None:
            return self.puzzle_next
        if now < self._next_probe_at:
            return None
        self._next_probe_at = now + self.PUZZLE_NEXT_PROBE_S
        try:
            frame = self.grabber.grab()
        except Exception:  # noqa: BLE001 - a failed grab is not an error here
            frame = None
        if frame is None:
            return None
        btn = site_ui.find_next_button(frame, board_quad=self.quad)
        if btn is None:
            return None
        cx, cy = btn["center"]
        x = float(cx) + float(self.origin[0])
        y = float(cy) + float(self.origin[1])
        self.log(f"[puzzle] Next button found at ({x:.0f}, {y:.0f})")
        return (x, y)

    def _puzzle_tick(self, now: float | None = None) -> None:
        """v3.18 + v3.20: click the site's "Next" button when the puzzle has stopped answering.

        rochess (Roblox) needs the click; chess.com / lichess load the next puzzle by
        themselves (no button on the screen -> nothing is clicked anywhere).  v3.20: the
        button is found on the screen itself when --puzzle-next is not given.  The click only
        happens when it is the opponent's move (our move was just played) and the board has
        not changed for --puzzle-idle-ms: the puzzle owes us no reply any more.
        """
        if not self.puzzle.on or self.board is None:
            return
        if not self._opp_turn():
            return                      # it is my move: the puzzle is waiting for me, not for Next
        now = time.time() if now is None else float(now)
        if not puzzle.next_due(now, self._board_changed_at, self._puzzle_click_at,
                               self._puzzle_tries, self.puzzle_idle_ms, self.puzzle_click_ms):
            return
        point = self._puzzle_next_point(now)
        if point is None:
            return                      # no point given and no button on the screen
        self._puzzle_click_at = now
        self._puzzle_tries += 1
        x, y = point
        if self.play_dry_run or self.play_mouse is None:
            self.log(f"[puzzle] would click Next at ({x:.0f}, {y:.0f}) "
                     f"(attempt {self._puzzle_tries}, the puzzle has been silent for "
                     f"{(now - self._board_changed_at) * 1000.0:.0f} ms)")
            return
        ok = click_at(self.play_mouse, x, y)
        if ok:
            self.stats["puzzle_next_clicks"] = self.stats.get("puzzle_next_clicks", 0) + 1
        self.log(f"[puzzle] {'clicked' if ok else 'failed to click'} Next at ({x:.0f}, {y:.0f}) "
                 f"(attempt {self._puzzle_tries})")

    # -- v3.20: the promotion chooser -------------------------------------------
    PROMO_PICK_S = 12.0          # how long the piece chooser is waited for after the drag
    PROMO_PICK_EVERY_S = 0.8     # one pick attempt per this many seconds

    def _warp_cell(self, square: int) -> tuple[int, int] | None:
        """The (row, col) of a square in the 8x8 grid of the straightened board (v3.20)."""
        try:
            cx, cy = square_center_warped(square, WARP, self.flipped)
        except Exception:  # noqa: BLE001
            return None
        cell = WARP / 8.0
        r, c = int(float(cy) // cell), int(float(cx) // cell)
        if not (0 <= r < 8 and 0 <= c < 8):
            return None
        return (r, c)

    def _warped_to_screen(self, wx: float, wy: float) -> tuple[int, int]:
        """A point of the straightened board (WARP x WARP) -> screen pixels."""
        h = quad_homography(self.quad, WARP)
        pt = np.array([[[float(wx), float(wy)]]], dtype=np.float32)
        out = cv2.perspectiveTransform(pt, h).reshape(2)
        return (int(round(float(out[0]) + self.origin[0])),
                int(round(float(out[1]) + self.origin[1])))

    def _promo_tick(self, warp, now: float | None = None) -> bool:
        """v3.20: pick the promotion piece in the site's chooser (True = the chooser is handled).

        The pawn was dragged to the last rank and the site opened its chooser (RoChess: a
        white column of four pieces over the file).  The piece the move needs is known (the
        uci of the move ends with it), so its cell is clicked.  The glyphs are recognised by
        shape (`site_ui`); a cell that matches no template with confidence is NOT clicked -
        the pick stays manual and the log says so.  After our click the column disappears and
        the normal board-change pipeline reads the promoted position.
        """
        need = self._promo_need
        if not need:
            return False
        now = time.time() if now is None else float(now)
        if (now - float(need.get("at", 0.0))) > self.PROMO_PICK_S:
            self._promo_need = None
            return False
        cells = (site_ui.chooser_cells(warp, anchor=need.get("cell"))
                 if warp is not None else [])
        if not cells:
            if int(need.get("tries", 0)) > 0:
                # we clicked the piece and the column is gone: the chooser is closed
                self._promo_need = None
            return False
        if (now - float(need.get("last", 0.0))) < self.PROMO_PICK_EVERY_S:
            return True                 # the chooser is on the board: wait for the next attempt
        want = str(need.get("want") or "")
        cell = site_ui.pick_cell(cells, want)
        if cell is None:
            if not need.get("warned"):
                need["warned"] = True
                seen = ", ".join(str(c.get("piece")) for c in cells)
                self.log(f"[promo] the chooser is on the board but I cannot tell which cell is "
                         f"'{want}' (read: {seen}) - pick the piece yourself")
            need["last"] = now
            return True
        need["last"] = now
        need["tries"] = int(need.get("tries", 0)) + 1
        wx, wy = cell["center"]
        x, y = self._warped_to_screen(wx, wy)
        if self.play_dry_run or self.play_mouse is None:
            self.log(f"[promo] would click '{want}' in the chooser at ({x}, {y})")
            return True
        ok = click_at(self.play_mouse, x, y)
        if ok:
            self.stats["promo_picks"] = self.stats.get("promo_picks", 0) + 1
        self.log(f"[promo] {'clicked' if ok else 'failed to click'} '{want}' in the chooser at "
                 f"({x}, {y}) (attempt {need['tries']})")
        return True

    def _verify_premove(self, dec, side: str, opp) -> bool:
        """v3.15: Stockfish's verdict on the candidate before the drag.

        The static scan (`premove.quick_eval`: material + piece-square) is blind to tactics: a
        premove into a fork, a pin or a mate net costs nothing there.  The worst few answers of
        his (static scan + his engine lines) are re-scored by a real search, and a premove
        whose worst cost is over `--premove-slack` is refused.  No engine -> no premove.
        """
        answers: list[str] = []
        if dec.answer:
            answers.append(str(dec.answer))
        try:
            answers += premove.worst_answers(self.board, dec.uci, side, k=3)
        except Exception:  # noqa: BLE001 - the engine check below still runs on the lines
            pass
        answers += [str(u) for u in (opp or [])[:2]]
        seen: set[str] = set()
        answers = [u for u in answers if u and not (u in seen or seen.add(u))]
        res = self.premove_verifier.confirm(self.board, dec.uci, side, answers,
                                            self.premove_slack_cp)
        if res is None:
            self.log(f"[premove] no engine verdict for {dec.uci} - premove skipped")
            return False
        ok, loss, worst_o = res
        if not ok:
            self.log(f"[premove] refused by the engine: {dec.uci} costs {loss} cp after "
                     f"{worst_o} (slack {self.premove_slack_cp}; the static scan saw "
                     f"{dec.loss} cp) - playing after his move instead")
            return False
        self.log(f"[premove] engine ok: {dec.uci} costs {loss} cp at worst"
                 + (f" ({worst_o})" if worst_o else ""))
        dec.loss = max(int(dec.loss or 0), int(loss))
        return True

    def _wait_settle(self, warp: np.ndarray, now: float) -> bool:
        """True while a board change has not yet lasted `settle_ms` on screen.

        While a piece is being dragged (or an animation plays) the picture changes every poll;
        reacting to it would recalculate the whole position mid-drag. Only a picture that stays
        the same for settle_ms is treated as "the move has been made".
        """
        if self.last_warp is None:
            return False
        if self._mouse_held():
            # the mouse button is held: the piece is still being dragged. A frame where it is already
            # on the new square is not a finished move yet: we wait until it is released.
            self._settle_warp = warp.copy()
            self._settle_at = now
            if not self._drag_logged:
                self._drag_logged = True
                self._say("I see the mouse button held - a piece is being dragged. Not counting the move "
                          "until it is released.")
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
    BOARD_CROP_PAD = 12      # px kept around the board quad when grabbing only the board
    BAR_CROP_PAD = 72        # px kept to the LEFT of the board: the eval bar lives there

    def _grab(self) -> tuple[np.ndarray | None, tuple[int, int]]:
        """Grab the next frame: only the board area once its quad is known (v3.9).

        The quad stays in full-frame coordinates; the returned offset says where the crop
        begins inside a full frame (`self.quad = crop quad + offset`).
        """
        q = self.quad
        if q is not None:
            try:
                # v3.19: the crop rectangle is the same on every tick - it is recomputed only
                # when the quad object changes (a new detection replaces the array)
                memo = getattr(self, "_crop_memo", None)
                if memo is not None and memo[0] is q:
                    rect = memo[1]
                else:
                    qa = np.asarray(q, dtype=np.float64).reshape(4, 2)
                    rect = (max(0, int(np.floor(qa[:, 0].min())) - self.BAR_CROP_PAD),
                            max(0, int(np.floor(qa[:, 1].min())) - self.BOARD_CROP_PAD),
                            int(np.ceil(qa[:, 0].max())) + self.BOARD_CROP_PAD,
                            int(np.ceil(qa[:, 1].max())) + self.BOARD_CROP_PAD)
                    self._crop_memo = (q, rect)
                if rect[2] - rect[0] >= 16 and rect[3] - rect[1] >= 16:
                    f = self.grabber.grab_rect(rect)
                    if f is not None:
                        return f, (rect[0], rect[1])
            except Exception:  # noqa: BLE001 - a crop is an optimisation, never a failure
                pass
        return self.grabber.grab(), (0, 0)

    @staticmethod
    def _local_quad(q, off):
        """The quad in the coordinates of a frame that starts at `off` inside a full frame."""
        if not off or (off[0] == 0 and off[1] == 0):
            return q
        return np.asarray(q, dtype=np.float32) - np.asarray(off, dtype=np.float32)

    def step(self) -> None:
        if self._panic:
            self.overlay.update({"frame": self.frame, "boxes": [], "label": ""})
            return
        self._steps += 1
        if self.done:
            return
        frame, off = self._grab()
        if frame is None:
            return
        self.frame = frame
        self._frame_off = off
        self.stats["frames"] += 1
        self._maybe_restart_engine(time.time())

        # v3.9: the picture did not change by a single pixel -> there is nothing to warp, to
        # test or to detect.  This is the common case (the board waits for a move): the loop
        # used to warp the board and run the checkerboard test 1.5 times on every 20 ms tick.
        # v3.19: the grabber returns the SAME array when the picture did not change (the raw
        # BGRA shot was equal): `is` is free, the 1 MB compare is skipped on the hot path
        prev_frame = self._grab_prev
        same = (prev_frame is frame) or self._frame_quiet(prev_frame, frame)
        # v3.19: `_idle_since` is NOT reset here any more.  A cursor moving over the board, a
        # clock ticking inside the crop - the pixels change every frame while the POSITION is
        # the same, and the loop stayed at 20 ms warping and diffing an unchanged board for
        # ever (warp 1.3 + checkerboard 0.6 + diff 0.9 ms per tick).  The timer is reset only
        # on a real change: a new board detected, a move (board_changed), the result window.
        if same and self._cur_covered:
            # the result window is still on the board: the grace timer keeps running
            self._handle_covered()
            self._drain()
            self.overlay.update(self.state())
            return
        if same and self._cur_warp is None:
            # the last frame had no board either: do not search the screen again and again
            self._drain()
            self.overlay.update(self.state())
            return
        if same and self._pending and time.time() >= self._backoff_until:
            same = False        # a change waits for the backend: retry it when the pause is over
        if same and self._settling:
            same = False        # a change is on screen and must be re-checked until it settles
        # v3.20: the picture looks unchanged (below the noise gate) - still verify with the
        # CNN now and then: a small board can hide a whole move under the gate
        if (same and self._cur_warp is not None and self.quad is not None
                and self._cnn_verify_due()):
            try:
                w2 = cv_board.warp_board(frame, self._local_quad(self.quad, off))
                _handled, moved = self._cnn_sync(w2, allow_reset=False)
            except Exception:  # noqa: BLE001 - a verification must never break the loop
                moved = False
                w2 = None
            self._cnn_check_warp = w2
            self._cnn_check_done(bool(moved))
            if moved and w2 is not None:
                # the move was real: this picture IS the position now - keep the loop's own
                # state in step with it (otherwise the next tick warps the same frame again
                # and compares it with a stale `_grab_prev`)
                self.last_warp = w2
                self._set_pos_warp(w2)
                self._settle_warp = None
                self._cur_warp = w2
                self._grab_prev = frame
                self._idle_since = time.time()

        warp = None
        if same:
            warp = self._cur_warp
        else:
            self._grab_prev = frame
            self._cur_warp = None
            self._cur_covered = False
            self._settling = False
            if self.quad is not None:
                warp = cv_board.warp_board(frame, self._local_quad(self.quad, off))
                # the checkerboard test is ~0.5 ms: every 2nd changed frame is enough, a moved
                # window is still noticed at once
                self._geom_tick += 1
                # v3.20: 0.90 -> 0.60.  A board under the site's dialog (the result window, a
                # dimmed board with the promotion chooser) scores 0.6-0.9: that is NOT "the
                # window moved" - `_covered_check` handles it below with its result message.
                # Throwing the quad away made the app re-detect (150 ms) and then report
                # "board not found" about a board that was right in front of it.
                if self._geom_tick % 2 == 0 and cv_board.checkerboard_score(warp) < 0.60:
                    self.quad = None  # window moved / board resized -> re-detect
                    warp = None
            if warp is None:
                if off[0] or off[1]:
                    # the board has to be searched on the whole screen: a crop is no good
                    frame = self.grabber.grab()
                    if frame is None:
                        return
                    self.frame = frame
                    self._frame_off = off = (0, 0)
                det = cv_board.find_board(frame, self.bbox)
                score = float(det.get("score", 0.0))
                if score < 0.60 and self.bbox is None:      # v3.20: was 0.90 - see above
                    # no board on screen (a window covers it?): do not send a random crop to the VLM
                    self.quad = None
                    self._board_lost(score)
                    self._drain()
                    self.overlay.update(self.state())
                    return
                self.quad = det["quad"]
                warp = det["warped"]
                self._idle_since = time.time()      # v3.19: a board was (re)detected
            self._cur_warp = warp
        # v3.20: the site's promotion chooser is on the board -> click the piece the move needs.
        # Handled before the board-change pipeline: the white column is not a move and the
        # reader must not hand the chooser glyphs (a queen, a knight, a rook, a bishop) to the
        # CNN as if they were pieces of the position.
        if self._promo_need is not None and warp is not None and self._promo_tick(warp):
            self._drain()
            self.overlay.update(self.state())
            if getattr(self.overlay, "closed", False):
                self.done = True
            return
        # v3.8: chess.com / lichess drop their result window (win / loss / draw / resign)
        # over the middle of the board the moment a game ends.  The corners stay visible, so
        # the board is still "found" - the reader would hand the dialog to the CNN and come
        # back with a made-up position and the app would never notice the game is over.
        # A covered board fails the checkerboard test: stop reading it, drop the arrows and
        # announce the result (an exact one when the position itself says mate / stalemate).
        if not same and self._covered_check(warp):
            self._cur_covered = True
            self._idle_since = time.time()         # v3.19: the result window appeared
            self._handle_covered()
            self._drain()
            self.overlay.update(self.state())
            return
        if not same:
            self._covered_since = 0.0
        # a result is on screen but the board came back (a new game started, the dialog was
        # closed): the remembered result is dropped by the next successful recognition
        if (not same) and board_changed(self.last_warp, warp, self.change_threshold):
            now = time.time()
            self._idle_since = now                 # v3.19: a real change - poll fast again
            if self._wait_settle(warp, now):
                # the picture is still moving (a piece is being dragged / animation) - wait
                self._settling = True       # v3.9: keep the change pipeline alive while waiting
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
                            # highlight instead of guessing a wrong (stale) position.
                            # v3.7: castling moves 4 squares (king e1->g1, rook h1->f1) while
                            # the site tints only the king's two squares - that is a match too
                            cells = _move_cells(self.tracker.board, mv, self.flipped)
                            if not (cells <= hl_cur or hl_cur <= cells):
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
                    self._clear_premove("a move was played")
                    self._last_msg = None
                    self.last_warp = warp
                    self._set_pos_warp(warp)
                    self._settle_warp = None
                    self.stats["changes"] += 1
                    self.stats["local_moves"] += 1
                    self.log(f"[live] move without VLM: {status} ({mv.uci()})")
                    self._say(think.explain_move(prev_board, board))
                    self._v327_observe(prev_board, board, status)
                    self._start_engine_worker(board, status)
                    self._pending = False
                else:
                    if not handled and self.tracker.board is not None:
                        try:
                            # not a single move (a rewind / a rearrangement) -> do not take it here: the full
                            # worker will read the position (it also drops the old arrows)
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
        elif (not same and self._cnn_check_due(warp)):
            # pixels say "nothing changed" - still ask the CNN now and then: a tiny change
            # (a highlight moved, a piece slipped under the threshold) must not freeze the board.
            # v3.9: only for a frame that differs at all - an identical frame (the common case,
            # the board waits for a move) cannot hide a change, so the 8 ms check is skipped
            try:
                _handled, moved = self._cnn_sync(warp, allow_reset=False)
            except Exception:  # noqa: BLE001
                moved = False
            self._cnn_check_warp = warp
            self._cnn_check_done(moved)
            if moved:
                self.last_warp = warp
                self._set_pos_warp(warp)
                self._settle_warp = None

        self._drain()
        self._play_move()
        self._puzzle_tick()
        self.overlay.update(self.state())
        if getattr(self.overlay, "closed", False):
            self.done = True

    def run(self) -> None:
        """Blocking loop for non-Tk overlays. Ctrl+C stops it."""
        try:
            while not self.done:
                t0 = time.perf_counter()
                self.step()
                dt = time.perf_counter() - t0
                time.sleep(max(0.001, self.poll_delay_ms() / 1000.0 - dt))
        except KeyboardInterrupt:
            self.log("\n[live] stopped by the user")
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
