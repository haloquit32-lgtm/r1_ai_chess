#!/usr/bin/env python3
"""Draw the ChessVLM app icon (v3.7.1): a rook on a deep-blue rounded square.

  python tools/make_icon.py            -> assets/chessvlm.png (256) + assets/chessvlm.ico

The picture is drawn at 1024 px and downsampled, so the small sizes (16/24/32) stay clean.
Colours are the blue palette of the arrows: background #3f8cf8 -> #1f5cd0, rook #ffffff ->
#e9f1ff, keyhole in the background blue.
"""
from __future__ import annotations

import os
import sys

from PIL import Image, ImageChops, ImageDraw, ImageFilter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, "assets")

S = 1024                       # working canvas
BG_TOP = (63, 140, 248)        # #3f8cf8
BG_BOT = (31, 92, 208)         # #1f5cd0
ROOK_TOP = (255, 255, 255)
ROOK_BOT = (233, 241, 255)     # #e9f1ff
EDGE = (27, 79, 184)           # #1b4fb8
KEYHOLE = (31, 95, 214)        # #1f5fd6

ICO_SIZES = (16, 24, 32, 48, 64, 128, 256)


def _gradient(size, top, bottom) -> Image.Image:
    img = Image.new("RGB", (1, size), top)
    px = img.load()
    for y in range(size):
        t = y / max(1, size - 1)
        px[0, y] = tuple(int(round(top[i] + (bottom[i] - top[i]) * t)) for i in range(3))
    return img.resize((size, size))


def _rounded_mask(size, radius) -> Image.Image:
    m = Image.new("L", (size, size), 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, size - 1, size - 1], radius=radius, fill=255)
    return m


def rook_polygons(s: int = S) -> dict[str, list[tuple[float, float]]]:
    """The rook, in 1024-px coordinates (scaled to `s`).  One list per part."""
    k = s / 1024.0

    def sc(pts):
        return [(x * k, y * k) for x, y in pts]

    # battlements: three merlons 80 wide, two crenels 40 wide -> total 320
    merlons = [[(352, 250), (432, 250), (432, 360), (352, 360)],
               [(472, 250), (552, 250), (552, 360), (472, 360)],
               [(592, 250), (672, 250), (672, 360), (592, 360)]]
    collar = [[(340, 356), (684, 356), (684, 412), (340, 412)]]
    shaft = [[(372, 408), (652, 408), (676, 782), (348, 782)]]
    step1 = [[(326, 778), (698, 778), (712, 840), (312, 840)]]
    step2 = [[(286, 836), (738, 836), (738, 914), (286, 914)]]
    parts = {"merlons": [sc(p) for p in merlons], "collar": [sc(p) for p in collar],
             "shaft": [sc(p) for p in shaft], "step1": [sc(p) for p in step1],
             "step2": [sc(p) for p in step2]}
    return parts


def _keyhole(s: int = S) -> tuple[tuple[float, float, float], list[tuple[float, float]]]:
    k = s / 1024.0
    cx, cy, r = 512 * k, 552 * k, 46 * k
    stem = [(512 * k - 26 * k, 585 * k), (512 * k + 26 * k, 585 * k),
            (512 * k + 15 * k, 672 * k), (512 * k - 15 * k, 672 * k)]
    return (cx, cy, r), stem


def render(size: int = S) -> Image.Image:
    """The full icon at `size` px (RGBA)."""
    bg = _gradient(size, BG_TOP, BG_BOT).convert("RGBA")

    # a soft light sheen in the upper half, like the reference picture
    sheen = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(sheen)
    d.ellipse([size * 0.10, -size * 0.55, size * 0.90, size * 0.62], fill=46)
    sheen = sheen.filter(ImageFilter.GaussianBlur(size * 0.05))
    bg = Image.composite(Image.new("RGBA", (size, size), (255, 255, 255, 255)), bg, sheen)

    # the rook: one white silhouette, slightly shaded from top to bottom
    mask = Image.new("L", (size, size), 0)
    dm = ImageDraw.Draw(mask)
    parts = rook_polygons(size)
    for name in ("merlons", "collar", "shaft", "step1", "step2"):
        for poly in parts[name]:
            dm.polygon(poly, fill=255)
    (cx, cy, r), stem = _keyhole(size)
    dm.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
    dm.polygon(stem, fill=255)

    body = _gradient(size, ROOK_TOP, ROOK_BOT).convert("RGBA")
    out = Image.composite(body, bg, mask)

    # blue edge around the silhouette (only the ring OUTSIDE the shape, the body stays white)
    grow = 2 * max(3, size // 64) + 1
    ring = ImageChops.subtract(mask.filter(ImageFilter.MaxFilter(grow)), mask)
    out = Image.composite(Image.new("RGBA", (size, size), EDGE + (255,)), out, ring)

    # the keyhole is cut out again (background colour), on top of the edge
    kh = Image.new("L", (size, size), 0)
    dk = ImageDraw.Draw(kh)
    dk.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
    dk.polygon(stem, fill=255)
    out = Image.composite(Image.new("RGBA", (size, size), KEYHOLE + (255,)), out, kh)

    out.putalpha(_rounded_mask(size, int(size * 0.225)))
    return out


def main(out_dir: str = ASSETS) -> int:
    os.makedirs(out_dir, exist_ok=True)
    big = render(S)
    png = os.path.join(out_dir, "chessvlm.png")
    big.resize((256, 256), Image.LANCZOS).save(png)
    ico = os.path.join(out_dir, "chessvlm.ico")
    big.save(ico, format="ICO", sizes=[(n, n) for n in ICO_SIZES])
    print("wrote", png, os.path.getsize(png), "bytes")
    print("wrote", ico, os.path.getsize(ico), "bytes", ICO_SIZES)
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
