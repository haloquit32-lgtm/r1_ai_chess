"""Synthetic chess boards for training the CNN board reader.

Pieces are composited from the sprites of ONE real theme (see tools/make_sprites.py),
the board is then decorated the way chess sites do it: square highlights, legal-move dots,
arrows, coordinates, a cursor, JPEG noise, brightness shifts, a small shift of the grid.
"""
from __future__ import annotations

import os

import cv2
import numpy as np

CELL = 100
BOARD = 800
CLASSES = ".PNBRQKpnbrqk"          # index -> piece char, 0 = empty
N_CLASSES = len(CLASSES)
SPRITES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "sprites.npz")
# other piece sets (lichess 2D sets + pseudo-3D variants), packed by tools/fetch_styles.py
STYLES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "styles.npz")

_HIGHLIGHT = [
    np.array([0, 199, 155], np.float32),    # chess.com last move (greenish-yellow, BGR)
    np.array([0, 170, 170], np.float32),    # selected square
    np.array([40, 40, 230], np.float32),    # check (red)
]
# RoChess (the site from the user's screenshots) tints the two squares of the last move purple:
# light square (242,234,227) becomes (249,190,198) BGR, dark (160,127,94) becomes (208,137,133)
_HIGHLIGHT_PURPLE = np.array([255, 124, 154], np.float32)   # BGR

# Palette of OTHER sites' themes (light square, dark square; BGR). The board must stay
# recognisable whatever the site's colours are: green / blue / grey / wooden / pink ...
# plus a random smooth colour shift (see _random_theme).
_THEMES = [
    (np.array([242, 234, 227], np.float32), np.array([160, 127, 94], np.float32)),    # brown (RoChess)
    (np.array([232, 235, 239], np.float32), np.array([105, 140, 80], np.float32)),    # green (chess.com)
    (np.array([238, 238, 238], np.float32), np.array([112, 112, 112], np.float32)),   # grey
    (np.array([235, 228, 210], np.float32), np.array([205, 165, 120], np.float32)),   # light wood
    (np.array([240, 225, 205], np.float32), np.array([150, 185, 220], np.float32)),   # blue
    (np.array([225, 215, 240], np.float32), np.array([160, 120, 190], np.float32)),   # purple
    (np.array([225, 240, 225], np.float32), np.array([120, 165, 120], np.float32)),   # sage
    (np.array([235, 225, 235], np.float32), np.array([200, 130, 170], np.float32)),   # pink
    (np.array([218, 232, 245], np.float32), np.array([150, 100, 70], np.float32)),    # tournament blue/brown
]
# colours of the last-move tint: every site picks its own (purple, green, yellow, blue, ...)
_HL_TINTS = [np.array(c, np.float32) for c in (
    (255, 124, 154),  # RoChess purple
    (0, 199, 155),    # chess.com green-yellow
    (60, 220, 240),   # yellow
    (230, 170, 60),   # blue
    (60, 190, 90),    # green
    (200, 110, 250),  # pink/orange
    (170, 220, 120),  # light green
)]


def _hsv_shift(rgb_bgr: np.ndarray, rng: np.random.Generator, hue: float = 0.0,
               sat: float = 1.0, val: float = 1.0) -> np.ndarray:
    """Shift one BGR colour (or an (H,W,3) image) in HSV; returns float32 BGR."""
    img = np.clip(rgb_bgr, 0, 255).astype(np.float32).reshape(1, -1, 3) / 255.0
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hsv[..., 0] = (hsv[..., 0] + hue) % 180.0
    hsv[..., 1] = np.clip(hsv[..., 1] * sat, 0, 1)
    hsv[..., 2] = np.clip(hsv[..., 2] * val, 0, 1)
    out = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR) * 255.0
    return out.reshape(rgb_bgr.shape)


def _random_theme(rng: np.random.Generator):
    """Light/dark square colours: either this theme with a cast, or a random other theme."""
    if rng.random() < 0.45:                      # same theme, colour cast / brightness
        g = rng.uniform(0.86, 1.12)
        light = np.clip(np.array([242.0, 234.0, 227.0], np.float32) * g + rng.normal(0, 6, 3), 0, 255)
        dark = np.clip(np.array([160.0, 127.0, 94.0], np.float32) * g + rng.normal(0, 6, 3), 0, 255)
        if rng.random() < 0.5:
            hue = float(rng.uniform(-14, 14))
            light = _hsv_shift(light, rng, hue=hue, sat=rng.uniform(0.8, 1.15))
            dark = _hsv_shift(dark, rng, hue=hue, sat=rng.uniform(0.8, 1.15))
        return light.astype(np.float32), dark.astype(np.float32)
    light, dark = _THEMES[int(rng.integers(0, len(_THEMES)))]
    light, dark = light.copy(), dark.copy()
    if rng.random() < 0.6:                       # a random colour shift on top of the theme
        hue = float(rng.uniform(-25, 25))
        light = _hsv_shift(light, rng, hue=hue, sat=rng.uniform(0.7, 1.25), val=rng.uniform(0.88, 1.08))
        dark = _hsv_shift(dark, rng, hue=hue, sat=rng.uniform(0.7, 1.25), val=rng.uniform(0.88, 1.08))
    return np.clip(light, 0, 255).astype(np.float32), np.clip(dark, 0, 255).astype(np.float32)


class Renderer:
    def __init__(self, sprite_path: str | None = None, styles_path: str | None = None):
        d = np.load(sprite_path or SPRITES)
        self.alpha = d["alpha"].astype(np.float32)          # (13, 100, 100)
        self.colour = d["colour"].astype(np.float32)        # (13, 100, 100, 3)
        self.light = d["light"].astype(np.float32)
        self.dark = d["dark"].astype(np.float32)
        self.has_sprite = self.alpha.reshape(N_CLASSES, -1).max(axis=1) > 0.5
        # other piece sets: (S, 13, 80, 80) uint8 alpha + colour (BGR), names
        self.styles_alpha = None
        self.styles_colour = None
        self.style_names: list[str] = []
        self.style_p = 0.80                                  # chance a training board uses another set
        self._style_cache: dict[int, dict] = {}
        sp = styles_path or (STYLES if os.path.isfile(STYLES) else None)
        if sprite_path is None and sp:
            sd = np.load(sp)
            self.styles_alpha = sd["alpha"]
            self.styles_colour = sd["colour"]
            self.style_names = [str(x) for x in sd["names"]]
        # centre of the silhouette of every piece (we rotate/scale around it to imitate a "different piece set")
        self.center = []
        for k in range(N_CLASSES):
            ys, xs = np.nonzero(self.alpha[k] > 0.5)
            self.center.append(((float(xs.min()) + float(xs.max())) / 2.0,
                                (float(ys.min()) + float(ys.max())) / 2.0) if len(xs) else
                               (CELL / 2.0, CELL / 2.0))

    def _style(self, i: int) -> dict:
        """One piece set scaled to the 100x100 cell (built lazily, cached)."""
        st = self._style_cache.get(i)
        if st is None:
            a = np.stack([cv2.resize(self.styles_alpha[i][k], (CELL, CELL),
                                     interpolation=cv2.INTER_LINEAR) for k in range(N_CLASSES)])
            a = a.astype(np.float32) / 255.0
            c = np.stack([cv2.resize(self.styles_colour[i][k], (CELL, CELL),
                                     interpolation=cv2.INTER_LINEAR) for k in range(N_CLASSES)])
            c = c.astype(np.float32)
            has = a.reshape(N_CLASSES, -1).max(axis=1) > 0.5
            center = []
            for k in range(N_CLASSES):
                ys, xs = np.nonzero(a[k] > 0.5)
                center.append(((float(xs.min()) + float(xs.max())) / 2.0,
                               (float(ys.min()) + float(ys.max())) / 2.0) if len(xs) else
                              (CELL / 2.0, CELL / 2.0))
            st = {"alpha": a, "colour": c, "has": has, "center": center}
            self._style_cache[i] = st
        return st

    # ------------------------------------------------------------------ board
    def render(self, labels: np.ndarray, rng: np.random.Generator, aug: bool = True,
               hl: list[tuple[int, int]] | None = None, style: int | None = None) -> np.ndarray:
        """labels (8,8) int -> BGR uint8 800x800 image.

        `hl`: the squares of the last move to tint (drawn under the pieces). None = the random
        augmentations pick tints themselves (kept for backward compatibility of training data).
        `style`: index into self.style_names — draw the board with that piece set (evaluation).
        """
        light, dark = self.light.copy(), self.dark.copy()
        alpha, colour, has, center = self.alpha, self.colour, self.has_sprite, self.center
        if style is not None and self.styles_alpha is not None:
            st = self._style(int(style))
            alpha, colour, has, center = st["alpha"], st["colour"], st["has"], st["center"]
        piece_tint = np.ones(3, np.float32)
        piece_gain = 1.0
        if aug:
            light, dark = _random_theme(rng)
            if self.styles_alpha is not None and rng.random() < self.style_p:
                st = self._style(int(rng.integers(0, len(self.styles_alpha))))
                alpha, colour, has, center = st["alpha"], st["colour"], st["has"], st["center"]
            # another piece set: warm/cool cast and a different brightness of the pieces
            if rng.random() < 0.55:
                piece_tint = rng.uniform(0.80, 1.20, 3).astype(np.float32)
                piece_gain = float(rng.uniform(0.82, 1.08))
            # "a different piece set": a site lets you change the look of the pieces (the king too) -
            # the silhouette is different then. We imitate it: scale/rotate/shift the sprite and sometimes an outline.
            skin = None
            if rng.random() < 0.55:
                skin = {
                    "sx": float(rng.uniform(0.84, 1.12)), "sy": float(rng.uniform(0.86, 1.14)),
                    "rot": float(rng.uniform(-8, 8)),
                    "dx": float(rng.uniform(-5, 5)), "dy": float(rng.uniform(-4, 4)),
                    "outline": bool(rng.random() < 0.35),
                }
                oc = rng.uniform(25, 95) if rng.random() < 0.5 else rng.uniform(165, 250)
                skin["ocol"] = np.array([oc, oc, oc], np.float32)

        yy = (np.arange(BOARD) // CELL)[:, None]
        xx = (np.arange(BOARD) // CELL)[None, :]
        parity = (yy + xx) % 2
        img = np.where(parity[..., None] == 0, light, dark).astype(np.float32).reshape(BOARD, BOARD, 3).copy()

        # --- square tints (drawn under the pieces, like the sites do) ---
        if hl is not None:
            tint = _HL_TINTS[int(rng.integers(0, len(_HL_TINTS)))] if aug else _HIGHLIGHT_PURPLE
            al = float(rng.uniform(0.30, 0.55)) if aug else 0.42
            for r, c in hl:
                cell_sl = (slice(r*CELL, (r+1)*CELL), slice(c*CELL, (c+1)*CELL))
                img[cell_sl] = (1.0 - al) * img[cell_sl] + al * tint
        elif aug and rng.random() < 0.35:                    # last-move highlight
            for _ in range(2):
                r, c = int(rng.integers(0, 8)), int(rng.integers(0, 8))
                img[r*CELL:(r+1)*CELL, c*CELL:(c+1)*CELL] = (
                    0.6 * img[r*CELL:(r+1)*CELL, c*CELL:(c+1)*CELL] + 0.4 * _HIGHLIGHT[0])
        if aug and rng.random() < 0.12:                      # selected square
            r, c = int(rng.integers(0, 8)), int(rng.integers(0, 8))
            img[r*CELL:(r+1)*CELL, c*CELL:(c+1)*CELL] = (
                0.6 * img[r*CELL:(r+1)*CELL, c*CELL:(c+1)*CELL] + 0.4 * _HIGHLIGHT[1])

        # --- pieces ---
        skin = skin if aug else None
        for r in range(8):
            for c in range(8):
                k = int(labels[r, c])
                if k == 0 or not has[k]:
                    continue
                cell = img[r*CELL:(r+1)*CELL, c*CELL:(c+1)*CELL]
                col = colour[k]
                if aug and piece_gain != 1.0 or (aug and not np.allclose(piece_tint, 1.0)):
                    col = np.clip(col * piece_tint[None, None, :] * piece_gain, 0, 255)
                al = alpha[k]
                if skin is not None:
                    cx, cy = center[k]
                    th = np.deg2rad(skin["rot"])
                    cs, sn = float(np.cos(th)), float(np.sin(th))
                    a11, a12 = cs * skin["sx"], -sn * skin["sy"]
                    a21, a22 = sn * skin["sx"], cs * skin["sy"]
                    tx = cx - (a11 * cx + a12 * cy) + skin["dx"]
                    ty = cy - (a21 * cx + a22 * cy) + skin["dy"]
                    M = np.float32([[a11, a12, tx], [a21, a22, ty]])
                    al = cv2.warpAffine(np.ascontiguousarray(al), M, (CELL, CELL),
                                        flags=cv2.INTER_LINEAR, borderValue=0)
                    col = cv2.warpAffine(np.ascontiguousarray(col), M, (CELL, CELL),
                                         flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    if skin["outline"]:
                        grown = cv2.dilate(al, np.ones((3, 3), np.uint8), iterations=1)
                        ring = np.clip(grown - al, 0.0, 1.0)[..., None]
                        cell[:] = ring * skin["ocol"][None, None, :] + (1.0 - ring) * cell
                a = al[..., None]
                cell[:] = a * col + (1 - a) * cell

        img = np.clip(img, 0, 255)

        if aug:
            img = self._decorate(img, labels, rng)
            img = self._photo(img, rng)
        return np.clip(img, 0, 255).astype(np.uint8)

    # ------------------------------------------------------------- overlays
    def _decorate(self, img: np.ndarray, labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        out = np.clip(img, 0, 255).astype(np.uint8)   # drawing functions need uint8
        # legal-move dots / capture rings on some random empty cells
        if rng.random() < 0.15:
            for _ in range(int(rng.integers(1, 4))):
                r, c = int(rng.integers(0, 8)), int(rng.integers(0, 8))
                cx, cy = c*CELL + CELL//2, r*CELL + CELL//2
                overlay = out.copy()
                if labels[r, c] == 0:
                    cv2.circle(overlay, (cx, cy), 16, (60, 60, 60), -1, cv2.LINE_AA)
                else:
                    cv2.circle(overlay, (cx, cy), 44, (40, 160, 40), 8, cv2.LINE_AA)
                out = (0.72 * out.astype(np.float32) + 0.28 * overlay.astype(np.float32)).astype(np.uint8)
        # arrows (chess sites draw them on analysis boards a lot: 3x more often than v2.x,
        # otherwise a network trained on 63 piece sets starts reading a pawn under an arrow)
        if rng.random() < 0.30:
            r0, c0 = int(rng.integers(0, 8)), int(rng.integers(0, 8))
            r1, c1 = int(rng.integers(0, 8)), int(rng.integers(0, 8))
            overlay = out.copy()
            p0 = (c0*CELL + CELL//2, r0*CELL + CELL//2)
            p1 = (c1*CELL + CELL//2, r1*CELL + CELL//2)
            cv2.arrowedLine(overlay, p0, p1, (60, 200, 60), 9, cv2.LINE_AA, tipLength=0.25)
            if rng.random() < 0.5:      # chess.com style: arrow + a dot on its target square;
                # the shaft under the dot reads as a pawn body, so it has to be in the training data
                cv2.circle(overlay, p1, 16, (60, 60, 60), -1, cv2.LINE_AA)
            out = (0.65 * out.astype(np.float32) + 0.35 * overlay.astype(np.float32)).astype(np.uint8)
        # coordinates in the corners
        if rng.random() < 0.3:
            for c in range(8):
                cv2.putText(out, "abcdefgh"[c], (c*CELL + 4, BOARD - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 90, 90), 1, cv2.LINE_AA)
            for r in range(8):
                cv2.putText(out, str(8 - r), (4, r*CELL + 24),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (90, 90, 90), 1, cv2.LINE_AA)
        # cursor
        if rng.random() < 0.08:
            x, y = int(rng.integers(40, BOARD-60)), int(rng.integers(40, BOARD-60))
            pts = np.array([[x, y], [x, y+34], [x+10, y+26], [x+18, y+44], [x+25, y+40],
                            [x+17, y+23], [x+30, y+23]], np.int32)
            cv2.fillPoly(out, [pts], (250, 250, 250))
            cv2.polylines(out, [pts], True, (20, 20, 20), 2, cv2.LINE_AA)
        return out.astype(np.float32)

    def _photo(self, img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        out = img
        if rng.random() < 0.35:                             # colour cast of the whole picture
            out = out * rng.uniform(0.82, 1.18, 3).astype(np.float32)[None, None, :]
        if rng.random() < 0.35:                             # saturation: a dull / vivid monitor
            out = _hsv_shift(np.clip(out, 0, 255).astype(np.uint8), rng,
                             hue=float(rng.uniform(-12, 12)),
                             sat=rng.uniform(0.60, 1.50), val=1.0)
        if rng.random() < 0.5:                              # brightness / contrast
            a = rng.uniform(0.80, 1.18)
            b = rng.uniform(-20, 20)
            out = out * a + b
        if rng.random() < 0.25:                             # gamma
            g = rng.uniform(0.78, 1.22)
            out = 255.0 * np.power(np.clip(out, 0, 255) / 255.0, g)
        if rng.random() < 0.25:                             # tiny blur
            out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.3, 1.0))
        if rng.random() < 0.35:                             # the grid is 1-4 px off
            dx, dy = int(rng.integers(-4, 5)), int(rng.integers(-4, 5))
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            out = cv2.warpAffine(out, M, (BOARD, BOARD), borderMode=cv2.BORDER_REPLICATE)
        if rng.random() < 0.55:
            # the board on screen may be 300-800 px wide and the warp blows it up to 800:
            # downscale + upscale reproduces that softness (the CNN must survive it)
            f = rng.uniform(0.35, 0.95)
            small = cv2.resize(out, (int(BOARD * f), int(BOARD * f)), interpolation=cv2.INTER_AREA)
            out = cv2.resize(small, (BOARD, BOARD), interpolation=rng.choice(
                [cv2.INTER_LINEAR, cv2.INTER_CUBIC]))
        if rng.random() < 0.5:                              # jpeg artefacts
            q = int(rng.integers(55, 96))
            ok, buf = cv2.imencode(".jpg", np.clip(out, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, q])
            if ok:
                out = cv2.imdecode(buf, cv2.IMREAD_COLOR).astype(np.float32)
        return out


# ------------------------------------------------------------------ labels
def board_to_labels(board) -> np.ndarray:
    """python-chess Board -> (8,8) class indices, row 0 = rank 8."""
    out = np.zeros((8, 8), np.int64)
    for r in range(8):
        for c in range(8):
            p = board.piece_at((7 - r) * 8 + c)
            if p is not None:
                out[r, c] = CLASSES.index(p.symbol())
    return out


def labels_to_placement(labels: np.ndarray) -> str:
    rows = []
    for r in range(8):
        run, out = 0, []
        for c in range(8):
            ch = CLASSES[int(labels[r, c])]
            if ch == ".":
                run += 1
            else:
                if run:
                    out.append(str(run)); run = 0
                out.append(ch)
        if run:
            out.append(str(run))
        rows.append("".join(out))
    return "/".join(rows)


def random_labels(rng: np.random.Generator) -> np.ndarray:
    """A realistic-enough position: mostly random games, sometimes random placements."""
    import chess
    r = rng.random()
    if r < 0.45:                                   # position from a random game
        b = chess.Board()
        n = int(rng.integers(0, 70))
        for _ in range(n):
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(moves[int(rng.integers(len(moves)))])
        if b.is_game_over():
            b = chess.Board()
        return board_to_labels(b)
    if r < 0.85:                                   # random placement
        b = chess.Board(None)
        counts = {"P": 8, "N": 2, "B": 2, "R": 2, "Q": 1, "K": 1}
        cells = list(range(64))
        rng.shuffle(cells)
        n_pieces = int(rng.integers(2, 33))
        for i in range(min(n_pieces, len(cells))):
            side = "w" if rng.random() < 0.5 else "b"
            kind = str(rng.choice(list(counts), p=[0.45, 0.15, 0.15, 0.15, 0.05, 0.05]))
            if counts[kind] <= 0:
                continue
            counts[kind] -= 1
            sq = cells[i]
            b.set_piece_at(sq, chess.Piece.from_symbol(kind.upper() if side == "w" else kind.lower()))
        return board_to_labels(b)
    if r < 0.93:                                   # start position
        return board_to_labels(chess.Board())
    b = chess.Board(None)                          # kings + a few pieces (endgame-ish)
    for sq in rng.choice(64, 2, replace=False):
        b.set_piece_at(int(sq), chess.Piece.from_symbol(str(rng.choice(["K", "k"]))))
    for _ in range(int(rng.integers(2, 10))):
        sq = int(rng.integers(0, 64))
        if b.piece_at(sq) is None:
            b.set_piece_at(sq, chess.Piece.from_symbol(str(rng.choice(list("QRNBPqrnbp")))))
    return board_to_labels(b)


# ------------------------------------------------------------------ cells
def cells_from_board(img: np.ndarray, size: int = 24) -> np.ndarray:
    """800x800 board -> (64, size, size, 3) uint8 cell crops (row-major, row 0 = rank 8).

    One resize of the whole board to 8*size and then a cheap split: the same area averaging
    as resizing every 100x100 cell separately, but ~0.3 ms instead of ~3.5 ms.
    """
    if img.shape[0] != BOARD or img.shape[1] != BOARD:
        img = cv2.resize(img, (BOARD, BOARD), interpolation=cv2.INTER_AREA)
    small = cv2.resize(img, (8 * size, 8 * size), interpolation=cv2.INTER_AREA)
    return small.reshape(8, size, 8, size, 3).transpose(0, 2, 1, 3, 4).reshape(64, size, size, 3)
