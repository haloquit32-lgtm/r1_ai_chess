"""v3.20: the site's own widgets on the board -- the promotion chooser and the puzzle "Next" button.

Two things the session could not see before and asked the player to do by hand:

  * **The promotion chooser.**  After the pawn is dragged to the last rank, RoChess draws a
    white column of four pieces over the file of the pawn (queen, knight, rook, bishop from
    the promotion square towards the middle).  The app dragged the pawn and stopped there
    ("pick the piece in the site's chooser").  Now the column is read from the straightened
    board and the cell of the piece the move needs is clicked.  The four glyphs are recognised
    by their shape (an outline of the silhouette, normalised to 32x32) - the order on screen is
    never assumed.  A cell that does not match any template with confidence is NOT clicked.

  * **The puzzle "Next" button.**  RoChess (Roblox) waits for a click on a solid blue button
    with white text in the panel beside the board; `--puzzle-next x,y` was the only way to give
    its point.  `find_next_button` finds the button itself: a saturated blue rounded rectangle,
    wider than tall, filled solid, with white text inside, and not drawn over the board.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import cv_board

# --------------------------------------------------------------------------- promotion chooser
_TPL_N = 32                       # template grid (32x32)
_MIN_SIM = 0.45                   # outline IoU with the best template
_MIN_MARGIN = 0.12                # ... and how far the second best must be behind
_CELL_WHITE = 246                 # a chooser cell is pure white (255); a light square is ~226
_CELL_INSET = 0.08                # px fraction of a cell cropped off each side (grid lines)

_TEMPLATES_SRC = {
    'q': (
        '.........#...#....#...#.........',
        '........##...##..##...##........',
        '.......##.....#..#.....##.......',
        '.......#......#..#......#.......',
        '.......##.....#..#.....##.......',
        '........##...##..##...##........',
        '..###....#...#....#...#....###..',
        '.##.##...#...##..##...#...##.##.',
        '##...##..#....#..#....#..##...##',
        '......#..#....#.##....#..#......',
        '......#..#....###.....#..#....##',
        '##....##.#............#.##....#.',
        '.###...###............###...###.',
        '...##......................##...',
        '....#......................#....',
        '....#.....................##....',
        '....##....................#.....',
        '.....#...................##.....',
        '.....##..................#......',
        '......#..................#......',
        '......##................##......',
        '.......#................#.......',
        '.......#................#.......',
        '......##................##......',
        '......#..................#......',
        '......#..................#......',
        '......#..................#......',
        '....###..................###....',
        '...##......................##...',
        '...#........................#...',
        '...#........................#...',
        '...#........................#...',
    ),
    'n': (
        '...........#..#.................',
        '...........#..##................',
        '...........#...####.............',
        '..........##......######........',
        '........###............#........',
        '.......##..............#........',
        '......##...............##.......',
        '......#.................###.....',
        '.....##...................###...',
        '...###......................##..',
        '..##.........................#..',
        '.##..........................#..',
        '##..........................##..',
        '............................#...',
        '##.......#####..............##..',
        '.#.....###...#...............##.',
        '.##...##....##................#.',
        '..#####....##.................##',
        '...........#..................##',
        '..........##.................##.',
        '.........##.................##..',
        '........##.................##...',
        '.......##..................#....',
        '.......#...................#....',
        '......##...................#....',
        '.....##....................##...',
        '.....#......................#...',
        '...###......................###.',
        '...#..........................#.',
        '..##..........................##',
        '..##..........................##',
        '...#..........................#.',
    ),
    'r': (
        '....#...#....#....#....#...#....',
        '...##...##..##....##..##...###..',
        '...#.....#..#......#..#.....##..',
        '...#.....##.#......#.##.....#...',
        '...#......###......###......#...',
        '...#........................#...',
        '...#........................#...',
        '...#........................#...',
        '...###....................###...',
        '.....##..................##.....',
        '......#..................#......',
        '......#..................#......',
        '......#..................#......',
        '......#..................#......',
        '......#..................#......',
        '......#..................#......',
        '......#..................#......',
        '.....##..................#......',
        '.....#...................##.....',
        '.....#....................#.....',
        '.....#....................#.....',
        '.....#....................#.....',
        '.....#....................#.....',
        '.....#....................#.....',
        '...###....................###...',
        '...#........................#...',
        '..##........................##..',
        '###..........................##.',
        '..............................##',
        '................................',
        '..............................##',
        '..............................#.',
    ),
    'b': (
        '............#.......#...........',
        '...........##.......#...........',
        '...........#........#...........',
        '...........##......##...........',
        '............#.....##............',
        '...........##....##.............',
        '.........###.....#...##.........',
        '........##......##..####........',
        '.......##.......#...#..###......',
        '......##........#..##....##.....',
        '.....##........##..#......#.....',
        '....##.........#...#......##....',
        '...##..........#..##.......##...',
        '...#...........#..#.........##..',
        '..##..........##..#..........#..',
        '..#...........#...#..........#..',
        '..#...........#####..........#..',
        '..#..........................#..',
        '..#..........................#..',
        '..##.........................#..',
        '...#........................##..',
        '...##.......................#...',
        '....#......................##...',
        '....##....................##....',
        '.....#....................#.....',
        '....##....................###...',
        '.####.......................###.',
        '.#............................##',
        '##..............................',
        '................................',
        '................................',
        '................................',
    ),
}


def _templates() -> dict[str, np.ndarray]:
    """Parse the 32x32 template strings once."""
    out: dict[str, np.ndarray] = {}
    for name, rows in _TEMPLATES_SRC.items():
        arr = np.array([[1 if ch == "#" else 0 for ch in row] for row in rows], dtype=np.uint8)
        out[name] = arr
    return out


_TPL: dict[str, np.ndarray] | None = None


def _tpl() -> dict[str, np.ndarray]:
    global _TPL
    if _TPL is None:
        _TPL = _templates()
    return _TPL


def glyph_edge(cell: np.ndarray, size: int = _TPL_N) -> np.ndarray | None:
    """Outline of the piece drawn in a chooser cell, normalised to `size` x `size` (v3.20).

    The glyph is dark strokes on the white panel.  `raw` is thresholded against the panel's
    own brightness, the external contours give the filled silhouette (the same for a white
    piece drawn in outline and a black piece drawn solid) and the edge of that silhouette is
    the shape signature: the four pieces differ in it by 90 % (IoU 1.0 vs <= 0.12), while
    their filled blobs are all ~0.7 alike.
    """
    if cell is None or getattr(cell, "ndim", 0) != 3 or cell.size == 0:
        return None
    try:
        g = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
        bg = float(np.percentile(g, 90))
        if bg < 120.0:                          # not a white panel cell
            return None
        raw = (g < 0.62 * bg).astype(np.uint8)
        if int(raw.sum()) < 40:                 # no glyph at all
            return None
        cnts, _ = cv2.findContours(raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        sil = np.zeros_like(raw)
        cv2.drawContours(sil, cnts, -1, 1, thickness=-1)
        ys, xs = np.where(sil)
        if ys.size == 0:
            return None
        y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
        if (y1 - y0) < 8 or (x1 - x0) < 6:      # a speck, not a piece
            return None
        crop = sil[y0:y1, x0:x1].astype(np.float32)
        nm = (cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA) > 0.5).astype(np.uint8)
        er = cv2.erode(nm, np.ones((3, 3), np.uint8))
        edge = (nm - er).astype(np.uint8)
        return edge if int(edge.sum()) >= 30 else None
    except Exception:  # noqa: BLE001 - a chooser guess must never break the loop
        return None


def classify_glyph(cell: np.ndarray) -> tuple[str | None, float]:
    """Which promotion piece is drawn in this cell: ("q"|"n"|"r"|"b", score) or (None, score).

    None when the outline matches no template with confidence - the caller must not click then.
    """
    edge = glyph_edge(cell)
    if edge is None:
        return None, 0.0
    scores: dict[str, float] = {}
    for name, tpl in _tpl().items():
        inter = int((edge & tpl).sum())
        uni = int((edge | tpl).sum())
        scores[name] = (inter / uni) if uni else 0.0
    best = max(scores, key=scores.get)
    s = float(scores[best])
    second = max((v for k, v in scores.items() if k != best), default=0.0)
    if s >= _MIN_SIM and (s - second) >= _MIN_MARGIN:
        return best, s
    return None, s


def _runs(white: np.ndarray, along_rows: bool) -> list[list[tuple[int, int]]]:
    """Consecutive white cells in every column (along_rows=False) or row (along_rows=True)."""
    out: list[list[tuple[int, int]]] = []
    for i in range(8):
        run: list[tuple[int, int]] = []
        for j in range(8):
            r, c = (i, j) if along_rows else (j, i)
            if white[r, c]:
                run.append((r, c))
            else:
                if run:
                    out.append(run)
                run = []
        if run:
            out.append(run)
    return out


def _read_run(warped: np.ndarray, run: list[tuple[int, int]],
              ch: float, cw: float) -> list[dict]:
    """The cells of one white run, with the glyph of every cell classified."""
    out: list[dict] = []
    for (r, c) in run:
        x0 = int(round(c * cw + _CELL_INSET * cw))
        x1 = int(round((c + 1) * cw - _CELL_INSET * cw))
        y0 = int(round(r * ch + _CELL_INSET * ch))
        y1 = int(round((r + 1) * ch - _CELL_INSET * ch))
        piece, score = classify_glyph(warped[y0:y1, x0:x1])
        out.append({"row": int(r), "col": int(c), "piece": piece, "score": float(score),
                    "center": ((c + 0.5) * cw, (r + 0.5) * ch)})
    return out


def chooser_cells(warped: np.ndarray, anchor: tuple[int, int] | None = None) -> list[dict]:
    """The promotion chooser on a straightened board: its cells, or [] (v3.20).

    RoChess draws it as a pure-white column of four cells over the file of the promoting pawn
    (a horizontal chooser is handled the same way).  A normal board alternates light and dark,
    so three or more neighbouring white cells in one line are the chooser and nothing else.

    Two guards against reading something else as the chooser:
      * `anchor` = the (row, col) of the promotion square in the 8x8 grid of the straightened
        board: only a run that contains it is considered (the chooser always covers the square
        the pawn was dropped on, wherever the site starts drawing it);
      * among the runs left, the one with the most RECOGNISED pieces wins, then the longest -
        a board with a white theme has runs of empty light squares too, and those have none.

    Returns a list of {"row", "col", "piece", "score", "center"}; `center` is in the
    straightened board's pixels (the caller maps it back to the screen), `piece` is
    "q"/"n"/"r"/"b" or None when the glyph was not recognised.
    """
    if warped is None or getattr(warped, "ndim", 0) != 3:
        return []
    h, w = warped.shape[:2]
    if h < 8 or w < 8:
        return []
    try:
        cols = cv_board._cell_colours(warped)          # (8, 8, 3) median ring colour
        white = cols.min(axis=2) >= _CELL_WHITE
    except Exception:  # noqa: BLE001
        return []
    if int(white.sum()) < 3:
        return []
    runs = [r for r in (_runs(white, along_rows=False) + _runs(white, along_rows=True))
            if len(r) >= 3]
    if anchor is not None:
        a = (int(anchor[0]), int(anchor[1]))
        runs = [r for r in runs if a in r]
    if not runs:
        return []
    ch, cw = h / 8.0, w / 8.0
    scored: list[tuple[int, int, list[dict]]] = []
    for run in runs:
        cells = _read_run(warped, run, ch, cw)
        known = sum(1 for c in cells if c["piece"])
        scored.append((known, len(run), cells))
    scored.sort(key=lambda t: (-t[0], -t[1]))
    return scored[0][2]


def pick_cell(cells: list[dict], want: str) -> dict | None:
    """The cell of the piece the move needs ("q"/"n"/"r"/"b"), or None when it is not there."""
    want = str(want or "").lower()[:1]
    if not want:
        return None
    for cell in cells or []:
        if cell.get("piece") == want:
            return cell
    return None


# --------------------------------------------------------------------------- puzzle "Next" button
def find_next_button(frame: np.ndarray, board_quad=None) -> dict | None:
    """The puzzle "Next" button: a solid blue rounded rectangle with white text (v3.20).

    RoChess (Roblox) draws it in the panel beside the board.  The test is shape based, not a
    fixed point: saturated blue, wider than tall (a board square is 1:1), filled solid (an
    outline or a ring is not a button), white text inside, and not drawn over the board.
    The search runs on a half-resolution copy (~8 ms instead of ~30 ms on a 1080p frame) -
    a click point 1-2 px off the centre of a 110x58 px button is the same click.

    Returns {"rect": (x0, y0, x1, y1), "center": (x, y), "score": float} or None.
    """
    if frame is None or getattr(frame, "ndim", 0) != 3 or frame.size == 0:
        return None
    h, w = frame.shape[:2]
    if h < 24 or w < 24:
        return None
    k = 2 if min(h, w) >= 600 else 1
    f = frame[::k, ::k] if k > 1 else frame
    hs, ws = f.shape[:2]
    try:
        b = f[:, :, 0].astype(np.int16)
        g = f[:, :, 1].astype(np.int16)
        rr = f[:, :, 2].astype(np.int16)
        mask = (((b - rr) > 60) & (b > 110) & ((b - g) > 25)).astype(np.uint8)
        n, _lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
    except Exception:  # noqa: BLE001
        return None
    min_area = max(100.0, 0.001 * hs * ws)
    bx0 = by0 = bx1 = by1 = None
    if board_quad is not None:
        try:
            q = np.asarray(board_quad, dtype=np.float32).reshape(4, 2) / float(k)
            bx0, by0 = float(q[:, 0].min()), float(q[:, 1].min())
            bx1, by1 = float(q[:, 0].max()), float(q[:, 1].max())
        except Exception:  # noqa: BLE001
            bx0 = None
    best = None
    for i in range(1, n):
        x, y, cw, chh, area = (int(v) for v in stats[i])
        if area < min_area or cw < 20 or chh < 6:
            continue
        aspect = cw / max(1.0, float(chh))
        if not (1.2 <= aspect <= 5.0):          # wider than tall: a square is a board square
            continue
        fill = area / max(1.0, float(cw * chh))
        if fill < 0.60:                          # a solid rounded rectangle, not a ring
            continue
        if bx0 is not None:
            cx, cy = float(cent[i][0]), float(cent[i][1])
            if bx0 <= cx <= bx1 and by0 <= cy <= by1:
                continue                         # drawn over the board: not the panel's button
        sub = f[y:y + chh, x:x + cw]
        white = int((sub.min(axis=2) > 180).sum())
        if white < (30 if k == 1 else 8):       # a button has white text on it
            continue
        score = float(area) * float(fill)
        if best is None or score > best[0]:
            best = (score, x, y, cw, chh)
    if best is None:
        return None
    score, x, y, cw, chh = best
    x0, y0, x1, y1 = x * k, y * k, (x + cw) * k, (y + chh) * k
    return {"rect": (x0, y0, x1, y1),
            "center": ((x0 + x1) / 2.0, (y0 + y1) / 2.0),
            "score": score * float(k * k)}
