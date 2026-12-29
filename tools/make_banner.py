#!/usr/bin/env python3
"""Draw the launcher banner (v3.8): a deep-blue arena with a board in perspective and pieces.

    python tools/make_banner.py  ->  assets/banner.png   (1200x300, 4:1)

The title text is NOT in the picture: the launcher writes it over the image, so the version
number next to it is always the one that is running.

The pieces come from the same sprites as the board reader (boardvlm/data/sprites.npz):
a dark silhouette of a piece plus a blue glow behind it.
"""
from __future__ import annotations

import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, "assets")
SPRITES = os.path.join(ROOT, "boardvlm", "data", "sprites.npz")

W, H = 1200, 300

BG_LEFT = (5, 14, 27)
BG_RIGHT = (11, 33, 58)
GLOW = (28, 92, 158)
SQUARE_LIGHT = (28, 82, 138)
SQUARE_DARK = (12, 40, 70)
LINE = (60, 150, 230)
PIECE_TOP = (225, 243, 255)
PIECE_BOT = (86, 164, 245)


def _background() -> Image.Image:
    """Horizontal gradient + a soft radial glow in the middle-right."""
    xs = np.linspace(0.0, 1.0, W)
    ys = np.linspace(0.0, 1.0, H)
    gx = xs[None, :]
    gy = ys[:, None]
    base = np.zeros((H, W, 3), dtype=np.float32)
    for i in range(3):
        base[:, :, i] = BG_LEFT[i] + (BG_RIGHT[i] - BG_LEFT[i]) * gx
    cx, cy, rad = 0.63, 0.62, 0.75
    d = np.sqrt(((gx - cx) * 1.0) ** 2 + ((gy - cy) * 1.6) ** 2)
    glow = np.clip(1.0 - d / rad, 0.0, 1.0) ** 2.2
    for i in range(3):
        base[:, :, i] += GLOW[i] * glow * 0.85
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), "RGB")


def _quad_pt(u: float, v: float, quad) -> tuple[float, float]:
    """Bilinear point of the board: u 0..1 left->right, v 0..1 bottom->top."""
    bl, br, tr, tl = quad
    bx = bl[0] + (br[0] - bl[0]) * u
    by = bl[1] + (br[1] - bl[1]) * u
    tx = tl[0] + (tr[0] - tl[0]) * u
    ty = tl[1] + (tr[1] - tl[1]) * u
    return bx + (tx - bx) * v, by + (ty - by) * v


def _draw_board(draw: ImageDraw.ImageDraw, quad) -> None:
    for r in range(8):
        for c in range(8):
            u0, u1 = c / 8.0, (c + 1) / 8.0
            v0, v1 = r / 8.0, (r + 1) / 8.0
            pts = [_quad_pt(u0, v0, quad), _quad_pt(u1, v0, quad),
                   _quad_pt(u1, v1, quad), _quad_pt(u0, v1, quad)]
            col = SQUARE_LIGHT if (r + c) % 2 == 0 else SQUARE_DARK
            # the far rows are dimmer (depth)
            f = 0.55 + 0.45 * (1.0 - (r / 7.0))
            col = tuple(int(x * f) for x in col)
            draw.polygon(pts, fill=col)
    # glowing grid
    for i in range(9):
        t = i / 8.0
        draw.line([_quad_pt(t, 0, quad), _quad_pt(t, 1, quad)], fill=LINE + (90,), width=1)
        draw.line([_quad_pt(0, t, quad), _quad_pt(1, t, quad)], fill=LINE + (70,), width=1)


def _load_sprites():
    z = np.load(SPRITES, allow_pickle=True)
    c = z["classes"]
    classes = str(c.item()) if getattr(c, "shape", None) == () else "".join(str(x) for x in c)
    alpha = z["alpha"].astype(np.float32)
    return classes, alpha


def _piece_image(alpha: np.ndarray, size: int) -> Image.Image:
    """One sprite as a light-blue glowing piece (RGBA)."""
    a = alpha[..., 0] if alpha.ndim == 3 else alpha
    a = np.clip(a, 0.0, 1.0)
    im = Image.fromarray((a * 255).astype(np.uint8), "L").resize((size, size), Image.LANCZOS)
    mask = np.asarray(im, dtype=np.float32) / 255.0
    grad = np.linspace(0.0, 1.0, size)[:, None]
    out = np.zeros((size, size, 4), dtype=np.float32)
    for i in range(3):
        out[:, :, i] = PIECE_TOP[i] + (PIECE_BOT[i] - PIECE_TOP[i]) * grad
    out[:, :, 3] = mask * 255.0
    return Image.fromarray(out.astype(np.uint8), "RGBA")


def render(w: int = W, h: int = H) -> Image.Image:
    img = _background().resize((w, h), Image.LANCZOS).convert("RGBA")

    # board quad (bottom-left, bottom-right, top-right, top-left) in 1200x300 coordinates
    quad = [(330, 340), (1160, 340), (930, 150), (600, 150)]
    quad = [(x * w / W, y * h / H) for x, y in quad]

    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    _draw_board(ImageDraw.Draw(layer), quad)
    img = Image.alpha_composite(img, layer)

    # pieces: the composition of the mockup (white side in front, black behind)
    classes, alpha = _load_sprites()
    idx = {ch: i for i, ch in enumerate(classes)}
    layout = [
        ("K", 4, 0.55), ("Q", 3, 0.60), ("R", 0, 0.52), ("R", 7, 0.50),
        ("N", 2, 0.42), ("N", 5, 0.40), ("B", 3, 0.30), ("P", 1, 0.44),
        ("P", 6, 0.42), ("P", 0, 0.30), ("P", 5, 0.22),
        ("k", 4, 0.80), ("q", 6, 0.82), ("r", 1, 0.78), ("p", 3, 0.86),
        ("p", 5, 0.70), ("n", 7, 0.72),
    ]
    glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    for ch, col_i, v in layout:
        i = idx.get(ch)
        if i is None:
            continue
        u = (col_i + 0.5) / 8.0
        px, py = _quad_pt(u, v, quad)
        cell = abs(_quad_pt(u + 0.06, v, quad)[0] - _quad_pt(u - 0.06, v, quad)[0]) / 0.12 / 8.0
        size = int(max(18, min(140, cell * 1.55)))
        piece = _piece_image(alpha[i], size)
        pos = (int(px - size / 2), int(py - size * 0.86))
        img.alpha_composite(piece, pos) if 0 <= pos[0] < w and 0 <= pos[1] < h else None
        # glow: the same piece, blurred and tinted
        g = Image.new("RGBA", piece.size, (0, 0, 0, 0))
        tint = Image.new("RGBA", piece.size, (60, 150, 255, 0))
        tint.putalpha(piece.getchannel("A").point(lambda v: int(v * 0.65)))
        g = Image.alpha_composite(g, tint)
        p2 = (pos[0] - size // 12, pos[1] - size // 12)
        glow.alpha_composite(g, p2) if 0 <= p2[0] < w and 0 <= p2[1] < h else None
    glow = glow.filter(ImageFilter.GaussianBlur(max(3, w // 220)))
    img = Image.alpha_composite(img, glow)

    # a dark gradient on the left so the launcher's title text stays readable
    shade = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sd = np.zeros((h, w), dtype=np.float32)
    for x in range(w):
        t = x / max(1, w - 1)
        sd[:, x] = max(0.0, 0.72 - 1.55 * t) ** 1.4
    shade.putalpha(Image.fromarray((np.clip(sd, 0, 1) * 255).astype(np.uint8), "L"))
    shade.putalpha(Image.eval(shade.getchannel("A"), lambda v: int(v * 0.95)))
    img = Image.alpha_composite(img, shade)

    # thin bright frame inside the banner
    rim = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(rim).rounded_rectangle([1, 1, w - 2, h - 2], radius=int(h * 0.06),
                                          outline=(70, 170, 255, 90), width=2)
    img = Image.alpha_composite(img, rim)
    return img.convert("RGB")


def main(out_dir: str = ASSETS) -> int:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "banner.png")
    render().save(path, optimize=True)
    print("wrote", path, os.path.getsize(path), "bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
