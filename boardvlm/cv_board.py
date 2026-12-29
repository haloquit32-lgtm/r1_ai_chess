"""Geometry only: find the board in a screenshot, warp it, cut it into tiles.

Piece *types* are left to the VLM. This module is theme-agnostic: it relies on
the 8x8 checkerboard alternation, not on colours of any particular chess site.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

BOARD = 800  # size we warp the board to (8 * 100)


def imread(path: str):
    """cv2.imread that also works with non-ASCII paths (Cyrillic usernames on Windows)."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return cv2.imread(path, cv2.IMREAD_COLOR)


def imwrite(path: str, img) -> bool:
    """cv2.imwrite that also works with non-ASCII paths."""
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False
    buf.tofile(path)
    return True


def order_points(pts: np.ndarray) -> np.ndarray:
    """tl, tr, br, bl ordering."""
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def warp_board(img: np.ndarray, quad: np.ndarray, size: int = BOARD, m: np.ndarray | None = None) -> np.ndarray:
    """Straighten the board quad to a size x size image.

    `m` = a matrix from `board_warp_matrix(quad, size)`, so a live loop that warps the same
    quad on every frame does not recompute the homography each time (v3.9).
    """
    if m is None:
        m = board_warp_matrix(quad, size)
    return cv2.warpPerspective(img, m, (size, size), flags=cv2.INTER_AREA)


def board_warp_matrix(quad: np.ndarray, size: int = BOARD) -> np.ndarray:
    """Homography from the board quad to a size x size square (cache it for a fixed quad)."""
    dst = np.array([[0, 0], [size, 0], [size, size], [0, size]], dtype=np.float32)
    return cv2.getPerspectiveTransform(order_points(quad), dst)


def square_means(warped: np.ndarray) -> np.ndarray:
    """8x8x3 mean colour per square, row 0 = rank 8 (top of the image)."""
    return cv2.resize(warped, (8, 8), interpolation=cv2.INTER_AREA).astype(np.float32)


def _ring_pixels(warped: np.ndarray, border_frac: float = 0.10) -> np.ndarray:
    """(64, N, C) border-ring pixels of all 64 cells at once (v3.9).

    The ring is read instead of the whole cell because a piece sits in the middle: on a
    differently coloured board a piece-covered square would tilt the light/dark split.
    Every cell is sampled with a stride (about 28 samples along an edge): a median of the
    subsample is the same plain square colour, but no 800x800 copy and no 64 separate
    np.median calls are needed (~0.3 ms instead of ~1.7 ms).
    """
    h, w = warped.shape[:2]
    ch, cw = max(1, h // 8), max(1, w // 8)
    step = max(1, min(ch, cw) // 28)
    g = warped[:ch * 8, :cw * 8].reshape(8, ch, 8, cw, -1).transpose(0, 2, 1, 3, 4)
    g = g[:, :, ::step, ::step]                                    # (8,8,ch',cw',C) view
    hs, ws = g.shape[2], g.shape[3]
    b = max(1, int(round(min(ch, cw) * border_frac)) // step)
    if b * 2 >= hs or b * 2 >= ws:                                 # tiny cell: take a thin ring
        b = max(1, min(hs, ws) // 4)
    top = g[:, :, :b].reshape(8, 8, -1, g.shape[4])
    bot = g[:, :, -b:].reshape(8, 8, -1, g.shape[4])
    left = g[:, :, b:-b, :b].reshape(8, 8, -1, g.shape[4])
    right = g[:, :, b:-b, -b:].reshape(8, 8, -1, g.shape[4])
    return np.concatenate([top, bot, left, right], axis=2).reshape(64, -1, g.shape[4])


def _cell_colours(warped: np.ndarray, border_frac: float = 0.10) -> np.ndarray:
    """(8,8,3) plain colour of every square: median of its border ring."""
    px = _ring_pixels(warped, border_frac)
    return np.median(px, axis=1).reshape(8, 8, px.shape[2]).astype(np.float32)


def checkerboard_score(warped: np.ndarray) -> float:
    """1.0 = perfect alternation of two colours, ~0.5 = random noise.

    Colour-agnostic: works for green, blue, purple, wooden, dark or black-and-white boards.

    v3.20: the two square colours are the MEDIAN brightness of each parity, and every cell is
    compared with both.  The old 2-means (min/max seeds) put the "light" centre on the brightest
    cell in the picture: the site's promotion chooser (a white panel over one file) or a dimmed
    board with the chooser on it pulled the centre to the panel's 255 and every real light
    square became "dark" - the score of a perfect board dropped to 0.53 and find_board then
    "did not see the board" that was right in front of it.  A median ignores a few bright
    outlier cells, so the board keeps its 1.0 with the chooser open.
    """
    # v3.9: the ring is sampled with a stride inside _cell_colours, so the 800x800 board is
    # read as it is - the old cv2.resize to 200x200 cost ~1 ms on every call
    cols = _cell_colours(warped).reshape(64, 3).astype(np.float32)
    lum = cols.mean(axis=1).reshape(8, 8)
    par = ((np.arange(8)[:, None] + np.arange(8)[None, :]) % 2) == 0
    a, b = lum[par], lum[~par]
    if a.size == 0 or b.size == 0:
        return 0.0
    ma, mb = float(np.median(a)), float(np.median(b))
    if abs(ma - mb) < 6.0:  # uniform image (or the two colours are indistinguishable)
        return 0.0
    # a cell agrees when it is closer to the median of its own parity than to the other one
    own = np.abs(lum - ma) <= np.abs(lum - mb)
    agree = float((own == par).mean())
    return float(max(agree, 1.0 - agree))


def _square_border_colour(cell: np.ndarray, border: int = 8) -> np.ndarray:
    """Median colour of the outer ring of a cell (the piece sits in the middle, so the ring is
    the plain square colour; a highlight tints the whole square, ring included)."""
    b = border
    px = np.concatenate([cell[:b].reshape(-1, 3), cell[-b:].reshape(-1, 3),
                         cell[:, :b].reshape(-1, 3), cell[:, -b:].reshape(-1, 3)])
    return np.median(px, axis=0)


def _square_border_colours(warped: np.ndarray, border: int = 8) -> np.ndarray:
    """(8,8,3) median colour of the border ring of every cell - all 64 at once (v3.9).

    The same numbers as calling _square_border_colour() per square, but the ring of all
    cells is read with numpy strides and one np.median: ~0.4 ms instead of ~3.6 ms (this is
    the hot part of the CNN reader and of every change check).
    """
    h, w = warped.shape[:2]
    ch, cw = max(1, h // 8), max(1, w // 8)
    b = max(1, min(int(border), max(1, ch // 2), max(1, cw // 2)))
    step = max(1, min(ch, cw) // 28)
    g = warped[:ch * 8, :cw * 8].reshape(8, ch, 8, cw, -1).transpose(0, 2, 1, 3, 4)
    g = g[:, :, ::step, ::step]
    hs, ws = g.shape[2], g.shape[3]
    bb = max(1, b // step)
    if bb * 2 >= hs or bb * 2 >= ws:
        return np.array([[_square_border_colour(warped[int(r * h / 8):int((r + 1) * h / 8),
                                                            int(c * w / 8):int((c + 1) * w / 8)], border)
                          for c in range(8)] for r in range(8)], np.float32)
    c_n = g.shape[4]
    top = g[:, :, :bb].reshape(8, 8, -1, c_n)
    bot = g[:, :, -bb:].reshape(8, 8, -1, c_n)
    left = g[:, :, bb:-bb, :bb].reshape(8, 8, -1, c_n)
    right = g[:, :, bb:-bb, -bb:].reshape(8, 8, -1, c_n)
    px = np.concatenate([top, bot, left, right], axis=2).reshape(64, -1, c_n)
    return np.median(px, axis=1).reshape(8, 8, c_n).astype(np.float32)


_PARITY8 = (np.arange(8)[:, None] + np.arange(8)[None, :]) % 2


def highlight_squares(warped: np.ndarray, threshold: float = 40.0, border: int = 8) -> list[tuple[int, int]]:
    """(row, col) of squares tinted against the plain colour of their parity, row 0 = top.

    Chess sites mark the last move by tinting its two squares. The plain colour of light/dark
    squares is the median of the square borders; a tinted square stands out by more than
    `threshold` (sum of |dBGR| over the channels). 0 squares = no highlight on this board.
    """
    cols = _square_border_colours(warped, border)
    par = _PARITY8
    out: list[tuple[int, int]] = []
    for p in (0, 1):
        base = np.median(cols[par == p], axis=0)
        d = np.abs(cols - base).sum(axis=2)
        for r, c in np.argwhere((par == p) & (d > threshold)):
            out.append((int(r), int(c)))
    return out


def _mask_quads(gray: np.ndarray) -> list[np.ndarray]:
    """Candidate quads from the bright 'board' region.

    Chess sites draw a big bright square (the board) on a darker page. On screenshots with
    side panels the Canny contours often merge the board with the panels into one huge
    contour, so the contour pass alone misses the board. The connected component of the
    bright mask is the board itself: its bounding box / rotated rectangle is a good quad.

    v3.9: the mask is built on a half-resolution copy of the screen (4x fewer pixels:
    ~9 ms instead of ~36 ms per mask) and the quads are scaled back - the edges are snapped
    to the real grid later anyway.
    """
    out: list[np.ndarray] = []
    h0, w0 = gray.shape[:2]
    scale = 2 if min(h0, w0) >= 600 else 1
    if scale > 1:
        gray = cv2.resize(gray, (w0 // scale, h0 // scale), interpolation=cv2.INTER_AREA)
    h, w = gray.shape[:2]
    side_min = 0.06 * min(h, w)                  # a board can be small (a widget, a mini window)
    masks = []
    for thr in (80, 125):
        masks.append((gray > thr).astype(np.uint8) * 255)       # board brighter than the page
        masks.append((gray < thr).astype(np.uint8) * 255)       # board darker than the page
    k5 = np.ones((5, 5), np.uint8)
    for mask in masks:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k5)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        if n <= 1:
            continue
        order = sorted(range(1, n), key=lambda i: int(stats[i, cv2.CC_STAT_AREA]), reverse=True)[:4]
        for i in order:
            x, y, ww, hh = (int(stats[i, 0]), int(stats[i, 1]),
                            int(stats[i, 2]), int(stats[i, 3]))
            if min(ww, hh) < side_min:
                continue
            if not 0.80 <= ww / max(1, hh) <= 1.25:    # a board is a square
                continue
            out.append(np.array([[x, y], [x + ww, y], [x + ww, y + hh], [x, y + hh]], dtype=np.float32))
            x0, y0 = max(0, x - 2), max(0, y - 2)
            X1, Y1 = min(w, x + ww + 2), min(h, y + hh + 2)
            comp = (lab[y0:Y1, x0:X1] == i).astype(np.uint8) * 255
            cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            c = max(cnts, key=cv2.contourArea)
            box = cv2.boxPoints(cv2.minAreaRect(c)).astype(np.float32)
            box[:, 0] += x0
            box[:, 1] += y0
            out.append(box)
    if scale > 1:
        out = [(q * scale).astype(np.float32) for q in out]
    return out


def _pattern_quads(gray: np.ndarray, top: int = 3) -> list[np.ndarray]:
    """Candidate quads found by the checkerboard texture itself (v3.20).

    The contour and bright-mask passes need a contrast between the board and the page. A board
    the site has dimmed (its own chooser / dialog is open) or a bright theme page has little
    contrast: the contour merges with the page, the mask is the page, and find_board said
    "no board on screen" about a board right in front of it (score 0.53 on the screenshot).

    Here the screen is scanned at ~1/5 scale: an 8x8 block average of a candidate square
    already shows the alternating pattern, so no edges are needed at all.  The scan runs from
    the biggest square down, then the best hit is refined a few pixels.  Only called when the
    normal passes found nothing, and only the best few squares are returned.
    """
    h0, w0 = gray.shape[:2]
    short = float(min(h0, w0))
    f = max(1.0, short / 210.0)                         # scan at ~210 px on the short side
    if f > 1.0:
        small = cv2.resize(gray, (max(16, int(round(w0 / f))), max(16, int(round(h0 / f)))),
                           interpolation=cv2.INTER_AREA)
    else:
        small = gray
    hs, ws = small.shape[:2]
    if hs < 24 or ws < 24:
        return []
    par = _PARITY.reshape(8, 8).astype(bool)

    def score_at(x0: int, y0: int, s: int) -> float:
        sub = small[y0:y0 + s, x0:x0 + s]
        lum = cv2.resize(sub, (8, 8), interpolation=cv2.INTER_AREA).astype(np.float32)
        ma = float(np.median(lum[par]))
        mb = float(np.median(lum[~par]))
        if abs(ma - mb) < 8.0:
            return 0.0
        own = np.abs(lum - ma) <= np.abs(lum - mb)
        sc = float((own == par).mean())
        return max(sc, 1.0 - sc)

    best: list[tuple[float, int, int, int]] = []
    for frac in (0.95, 0.88, 0.80, 0.72, 0.64, 0.56, 0.48, 0.42):
        s = int(round(frac * min(hs, ws)))
        if s < 24 or s > min(hs, ws):
            continue
        step = max(4, s // 12)
        for y0 in range(0, hs - s + 1, step):
            for x0 in range(0, ws - s + 1, step):
                sc = score_at(x0, y0, s)
                if sc >= 0.80:          # coarse: the fine score is taken by find_board itself
                    best.append((sc, x0, y0, s))
    if not best:
        return []
    best.sort(key=lambda t: (-t[0], -t[3]))
    out: list[np.ndarray] = []
    for sc, x0, y0, s in best[:24]:
        # refine the square (the scan grid is a few pixels coarse): +- step, then +-2
        step = max(2, s // 24)
        bx, by, bs = x0, y0, sc
        for st in (step, 2):
            grown = True
            while grown:
                grown = False
                for dx, dy in ((st, 0), (-st, 0), (0, st), (0, -st), (st, st), (-st, -st),
                               (st, -st), (-st, st)):
                    nx, ny = bx + dx, by + dy
                    if nx < 0 or ny < 0 or nx + s > ws or ny + s > hs:
                        continue
                    nsc = score_at(nx, ny, s)
                    if nsc > bs + 1e-6:
                        bx, by, bs = nx, ny, nsc
                        grown = True
        q = np.array([[bx * f, by * f], [(bx + s) * f, by * f],
                      [(bx + s) * f, (by + s) * f], [bx * f, (by + s) * f]], dtype=np.float32)
        if all(float(np.abs(q - o).max()) > max(8.0, 0.06 * s * f) for o in out):
            out.append(q)
        if len(out) >= max(1, int(top)):
            break
    return out


def _quad_candidates(gray: np.ndarray) -> list[np.ndarray]:
    cands: list[np.ndarray] = []
    variants = [
        cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 30, 90),
        cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 60, 160),
    ]
    min_area = 0.0015 * gray.shape[0] * gray.shape[1]     # ~ a 72x72 px square on a 1080p screen
    for edges in variants:
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
        cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in sorted(cnts, key=cv2.contourArea, reverse=True)[:40]:
            if cv2.contourArea(cnt) < min_area:
                break
            peri = cv2.arcLength(cnt, True)
            for eps in (0.02, 0.04, 0.06):
                ap = cv2.approxPolyDP(cnt, eps * peri, True)
                if len(ap) == 4 and cv2.isContourConvex(ap):
                    cands.append(ap.reshape(4, 2))
                    break
    cands.extend(_mask_quads(gray))
    return cands


_PARITY = np.fromfunction(lambda r, c: (r + c) % 2, (8, 8)).astype(bool).ravel()
_REFINE_PX = 200          # the grid is warped to 200x200 while refining (cheap)
_SCREEN_PX = 200          # candidate quads are compared on a 200x200 warp (cheap)


def _grid_metric(img: np.ndarray, quad: np.ndarray) -> float:
    """How well the quad edges land on the 8x8 grid: mean contrast across the 14 inner lines.

    A quad shifted by a few pixels still alternates light/dark, so the plain checkerboard
    score stays high and cannot tell a good quad from a slightly shifted one. Measured on
    thin strips on both sides of every inner line the contrast is maximal when the lines
    sit exactly on the square borders. Works for any board colours (contrast is absolute
    brightness difference) and ignores the piece in the middle of a square.
    """
    dst = np.array([[0, 0], [_REFINE_PX, 0], [_REFINE_PX, _REFINE_PX], [0, _REFINE_PX]], np.float32)
    m = cv2.getPerspectiveTransform(order_points(quad), dst)
    warped = cv2.warpPerspective(img, m, (_REFINE_PX, _REFINE_PX), flags=cv2.INTER_LINEAR)
    w = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY).astype(np.float32)
    c = _REFINE_PX // 8
    g = w[:c * 8, :c * 8].reshape(8, c, 8, c)          # (cell row, y, cell col, x)
    off = max(1, int(round(c * 0.12)))
    pad = max(1, int(round(c * 0.12)))
    inner = g[:, pad:c - pad, :, :]
    left = inner[:, :, :, :off].mean(axis=(1, 3))        # strip at the left edge of every cell
    right = inner[:, :, :, -off:].mean(axis=(1, 3))
    innerc = g[:, :, :, pad:c - pad]
    top = innerc[:, :off, :, :].mean(axis=(1, 3))
    bottom = innerc[:, -off:, :, :].mean(axis=(1, 3))
    v = np.abs(right[:, :-1] - left[:, 1:])               # 7 inner vertical lines x 8 segments
    hline = np.abs(bottom[:-1, :] - top[1:, :])           # 7 inner horizontal lines x 8 segments
    return float((v.sum() + hline.sum()) / (v.size + hline.size))


def _refine_quad(img: np.ndarray, quad: np.ndarray, steps=(16, 8, 4, 2, 1)) -> np.ndarray:
    """Coordinate descent on the 4 edges of an axis-aligned board quad (~20 ms)."""
    q = order_points(quad)
    x0, x1 = float(q[:, 0].min()), float(q[:, 0].max())
    y0, y1 = float(q[:, 1].min()), float(q[:, 1].max())

    def make(a, b, c, d):
        return np.array([[a, c], [b, c], [b, d], [a, d]], dtype=np.float32)

    best = _grid_metric(img, make(x0, x1, y0, y1))
    for st in steps:
        improved = True
        while improved:
            improved = False
            for edge in range(4):
                for sgn in (-1, 1):
                    a, b, c, d = x0, x1, y0, y1
                    if edge == 0:
                        a += sgn * st
                    elif edge == 1:
                        b += sgn * st
                    elif edge == 2:
                        c += sgn * st
                    else:
                        d += sgn * st
                    if b - a < 40 or d - c < 40:
                        continue
                    sc = _grid_metric(img, make(a, b, c, d))
                    if sc > best + 1e-6:
                        best, x0, x1, y0, y1 = sc, a, b, c, d
                        improved = True

    # sub-pixel finish (parabola through the 3 points around each edge): without it two
    # captures of the same position can differ by 1 px and that reads as "the board changed"
    for _ in range(2):
        for edge in range(4):
            base = [x0, x1, y0, y1]
            vals = []
            for delta in (-1.0, 0.0, 1.0):
                v = list(base)
                v[edge] += delta
                vals.append(_grid_metric(img, make(*v)))
            den = vals[0] - 2 * vals[1] + vals[2]
            if abs(den) > 1e-6:
                shift = float(np.clip(0.5 * (vals[0] - vals[2]) / den, -1.0, 1.0))
                if edge == 0:
                    x0 += shift
                elif edge == 1:
                    x1 += shift
                elif edge == 2:
                    y0 += shift
                else:
                    y1 += shift
    return make(x0, x1, y0, y1)


def _phase_fix(img: np.ndarray, quad: np.ndarray) -> tuple[np.ndarray, float]:
    """Pick the grid phase that really is the board (v3.20).

    `_grid_metric` cannot tell a grid sitting on the square borders from one shifted by a WHOLE
    square: both land on square borders, so the refinement may stop one file or rank off - the
    quad then covers a column of the page instead of a column of the board.  The checkerboard
    score does tell them apart (a whole column of cells stops alternating), so the 8 neighbours
    one square away are scored and the best one wins.
    """
    q = order_points(quad).astype(np.float64)
    u = (q[1] - q[0]) / 8.0
    v = (q[3] - q[0]) / 8.0
    h, w = img.shape[:2]
    best_q = q.astype(np.float32)
    best_s = checkerboard_score(warp_board(img, best_q, _SCREEN_PX))
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            cand = (q + dx * u + dy * v).astype(np.float32)
            if cand[:, 0].min() < 0 or cand[:, 1].min() < 0:
                continue
            if cand[:, 0].max() > w or cand[:, 1].max() > h:
                continue
            sc = checkerboard_score(warp_board(img, cand, _SCREEN_PX))
            if sc > best_s + 1e-6:
                best_s, best_q = sc, cand
    return best_q, best_s


# --------------------------------------------------------------------------- v3.16: coordinates
# The rank numbers and file letters printed on the board (chess.com / lichess: inside the
# squares - a rank number in the top-left corner of the left column, a file letter in the
# bottom-right corner of the bottom row) are a fixed reference that does not depend on the
# position.  The top-left square is a8 (number 8 -> white at the bottom) or a1 (number 1 ->
# the board is turned around); "8" carries about twice the ink of "1".
#
# A piece has details of the same size in the corner of its square (a rook's crenellation is
# an 8x12 blob too), so a glyph is only trusted on a square that has NO piece: there the small
# blob can only be a coordinate.  Those empty squares prove the board is labelled at all.

def _cell_glyph(cell_img: np.ndarray, corner: str = "tl") -> tuple[int, int, int, int] | None:
    """(area, w, h, y) of the small coordinate glyph in a corner of a square, or None."""
    if cell_img is None or getattr(cell_img, "ndim", 0) != 3:
        return None
    h, w = cell_img.shape[:2]
    if h < 16 or w < 16:
        return None
    blk = cell_img.astype(np.float32)
    b = max(2, int(min(h, w) * 0.06))
    ring = np.concatenate([blk[:b].reshape(-1, 3), blk[-b:].reshape(-1, 3),
                           blk[:, :b].reshape(-1, 3), blk[:, -b:].reshape(-1, 3)])
    base = np.median(ring, axis=0)
    mask = (np.abs(blk - base).sum(2) > 55.0).astype(np.uint8)
    if corner == "tl":
        y0, y1, x0, x1 = 1, int(0.45 * h), 1, int(0.45 * w)
    else:                                     # "br"
        y0, y1, x0, x1 = int(0.55 * h), h - 1, int(0.55 * w), w - 1
    box = mask[y0:y1, x0:x1]
    if box.size == 0:
        return None
    n, _lab, stats, _cent = cv2.connectedComponentsWithStats(box, 8)
    cell_area = float(h * w)
    best = None
    for i in range(1, n):
        x, y, bw, bh, area = (int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 2]),
                              int(stats[i, 3]), int(stats[i, 4]))
        if area < 0.0012 * cell_area or area > 0.05 * cell_area:
            continue
        if bh < 0.06 * h or bh > 0.32 * h or bw < 0.025 * w or bw > 0.26 * w:
            continue
        if x + bw >= box.shape[1] - 1 or y + bh >= box.shape[0] - 1:
            continue                           # runs out of the corner box: the piece, not the glyph
        if best is None or area > best[0]:
            best = (area, bw, bh, y)
    return best


def _cell_has_piece(cell_img: np.ndarray) -> bool:
    """True when the square holds a piece (a big blob of its own colour)."""
    h, w = cell_img.shape[:2]
    blk = cell_img.astype(np.float32)
    b = max(2, int(min(h, w) * 0.06))
    ring = np.concatenate([blk[:b].reshape(-1, 3), blk[-b:].reshape(-1, 3),
                           blk[:, :b].reshape(-1, 3), blk[:, -b:].reshape(-1, 3)])
    base = np.median(ring, axis=0)
    mask = (np.abs(blk - base).sum(2) > 55.0).astype(np.uint8)
    n, _lab, stats, _cent = cv2.connectedComponentsWithStats(mask, 8)
    for i in range(1, n):
        if int(stats[i, 4]) >= 0.10 * h * w:
            return True
    return False


def coord_orientation(warped: np.ndarray) -> bool | None:
    """Is the board on screen rotated 180 (black at the bottom)?  None = no coordinates read.

    v3.16: the rank number in the top-left square is "8" when white is at the bottom and "1"
    when the board is turned - the ink of the two (top-left square against the bottom-left one)
    decides.  The board must be labelled at all: a glyph on an EMPTY square (no piece there) is
    the proof.  No coordinates on the board (a site setting), no empty square on the edge, a
    weak contrast -> None, never a guess.
    """
    if warped is None or getattr(warped, "ndim", 0) != 3:
        return None
    h, w = warped.shape[:2]
    ch, cw = h / 8.0, w / 8.0
    if ch < 16 or cw < 16:
        return None
    try:
        col = [warped[int(r * ch):int((r + 1) * ch), 0:int(cw)] for r in range(8)]
        row = [warped[int(7 * ch):h, int(c * cw):int((c + 1) * cw)] for c in range(8)]
        glyph_col = [_cell_glyph(c, "tl") for c in col]
        glyph_row = [_cell_glyph(c, "br") for c in row]
        ev_col = [g for c, g in zip(col, glyph_col) if g and not _cell_has_piece(c)]
        ev_row = [g for c, g in zip(row, glyph_row) if g and not _cell_has_piece(c)]
        proof = len(ev_col) + len(ev_row)
    except Exception:  # noqa: BLE001 - an orientation hint must never break a read
        return None
    if proof < 3:
        return None                           # no coordinates on this board (or nothing legible)
    # the glyphs of a line all look the same (one font, one size): a blob that does not match
    # the line's own reliable glyphs is a piece detail, not a coordinate
    wm = float(np.median([g[1] for g in ev_col])) if ev_col else float(np.median([g[1] for g in ev_row]))
    hm = float(np.median([g[2] for g in ev_col])) if ev_col else float(np.median([g[2] for g in ev_row]))
    top, bot = glyph_col[0], glyph_col[7]     # a8/a1 and a1/a8: the rank numbers 8 and 1
    if not top or not bot:
        return None
    for g in (top, bot):
        if abs(g[1] - wm) > max(2.0, 0.45 * wm) or abs(g[2] - hm) > max(2.0, 0.45 * hm):
            return None                       # a piece detail, not the coordinate glyph
    at, ab = float(top[0]), float(bot[0])
    if at >= 1.35 * ab:
        return False                          # the 8 is on top -> white at the bottom
    if ab >= 1.35 * at:
        return True                           # the 8 is at the bottom -> turned around
    return None


def find_board(img: np.ndarray, bbox: tuple[int, int, int, int] | None = None) -> dict:
    """Locate the chessboard.

    Returns {"quad": 4x2 array, "score": float, "warped": ndarray, "method": str}.
    If `bbox` is given it is used as-is (manual override, wins over detection).
    """
    h, w = img.shape[:2]
    if bbox is not None:
        x0, y0, x1, y1 = bbox
        quad = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)
        warped = warp_board(img, quad)
        return {"quad": quad, "score": checkerboard_score(warped), "warped": warped, "method": "manual-bbox"}

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    best = None
    seen: set[tuple[int, ...]] = set()
    for quad in _quad_candidates(gray):
        quad = order_points(quad)
        # v3.9: bucket the corners (4 px) - the same edge found by Canny, by the mask and by
        # two epsilons used to be evaluated again and again (1 px apart); 81 candidates -> ~15
        key = tuple((int(round(x / 4.0)), int(round(y / 4.0))) for x, y in quad)
        if key in seen:                             # the same quad from Canny and from the mask
            continue
        seen.add(key)
        sides = [float(np.linalg.norm(quad[i] - quad[(i + 1) % 4])) for i in range(4)]
        if min(sides) < 40:                         # too tiny to be a board
            continue
        if max(sides) / max(1.0, min(sides)) > 1.45:   # a board is a square, not a panel or a line
            continue
        warped = warp_board(img, quad, _SCREEN_PX)
        sc = checkerboard_score(warped)
        if best is None or sc > best["score"]:
            best = {"quad": quad, "score": sc, "method": "contour"}

    if best is None or best["score"] < 0.70:
        # v3.20: no contour found the board (a dimmed board / a dialog over the page): let the
        # checkerboard pattern itself say where it is
        for quad in _pattern_quads(gray):
            quad = order_points(quad)
            sides = [float(np.linalg.norm(quad[i] - quad[(i + 1) % 4])) for i in range(4)]
            if min(sides) < 40 or max(sides) / max(1.0, min(sides)) > 1.45:
                continue
            warped = warp_board(img, quad, _SCREEN_PX)
            sc = checkerboard_score(warped)
            if best is None or sc > best["score"]:
                best = {"quad": quad, "score": sc, "method": "pattern"}

    if best is not None and best["score"] >= 0.70:
        # snap the edges onto the real grid: a 10-25 px error is invisible to the checkerboard
        # score but it smears the pieces across cell borders (and breaks the CNN reader)
        q = best["quad"]
        side = float(min(q[:, 0].max() - q[:, 0].min(), q[:, 1].max() - q[:, 1].min()))
        steps = tuple(max(1, int(round(side * f))) for f in (0.02, 0.01, 0.005, 0.0025, 0.001, 0.0005))
        quad = _refine_quad(img, q, steps=steps)
        # every score here is taken on the same 200x200 warp as the candidates above, so the
        # numbers compare with each other (an 800x800 warp differs by a few thousandths)
        score = checkerboard_score(warp_board(img, quad, _SCREEN_PX))
        # v3.20: the refinement can stop one whole square off (every square border looks the
        # same to `_grid_metric`); the checkerboard score picks the right phase
        if score < 0.99:
            quad2, fixed = _phase_fix(img, quad)
            if fixed > score:
                quad, score = quad2, fixed
        if score >= best["score"]:
            warped = warp_board(img, quad)
            return {"quad": quad, "score": checkerboard_score(warped), "warped": warped,
                    "method": best["method"]}
        return {"quad": q, "score": best["score"], "warped": warp_board(img, q), "method": best["method"]}

    # fallback: assume the board is a centred square covering the smaller side
    side = min(h, w)
    x0 = (w - side) // 2
    y0 = (h - side) // 2
    quad = np.array([[x0, y0], [x0 + side, y0], [x0 + side, y0 + side], [x0, y0 + side]], dtype=np.float32)
    warped = warp_board(img, quad)
    return {"quad": quad, "score": checkerboard_score(warped), "warped": warped, "method": "centered-square-fallback"}


def make_tiles(warped: np.ndarray, grid: int = 2) -> list[dict]:
    """Split the warped board into grid x grid tiles.

    grid=1 -> whole board; grid=2 -> 4 quadrants (4x4 squares each);
    grid=4 -> 16 tiles of 2x2 squares; grid=8 -> 8 strips of one rank.
    Ranks/files are absolute (rank 8 at the top, file a at the left).
    """
    assert grid in (1, 2, 4, 8)
    h, w = warped.shape[:2]
    files = "abcdefgh"
    n = 8 // grid  # squares per tile side
    tiles = []
    for ti in range(grid):
        for tj in range(grid):
            x0, x1 = tj * w // grid, (tj + 1) * w // grid
            y0, y1 = ti * h // grid, (ti + 1) * h // grid
            tiles.append({
                "image": warped[y0:y1, x0:x1].copy(),
                "top_rank": 8 - ti * n,
                "bottom_rank": 8 - (ti + 1) * n + 1,
                "left_file": files[tj * n],
                "right_file": files[(tj + 1) * n - 1],
                "rows": n,
                "cols": n,
            })
    return tiles


def save_tiles(tiles: list[dict], path_prefix: str) -> list[str]:
    paths = []
    for i, t in enumerate(tiles):
        p = f"{path_prefix}_tile{i}_r{t['top_rank']}-{t['bottom_rank']}_{t['left_file']}-{t['right_file']}.png"
        imwrite(p, t["image"])
        paths.append(p)
    return paths
