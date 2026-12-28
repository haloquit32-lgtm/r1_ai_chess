"""Turn one screenshot of a chessboard (starting position) into 12 piece sprites.

The sprites are stored as (alpha, colour) so a piece can be composited onto a light *or*
a dark square of the same theme: the CNN trainer then renders arbitrary synthetic boards
from them (see boardvlm/synth.py).

Usage:
    python tools/make_sprites.py tests/out/shot_start.png
    python tools/make_sprites.py screenshot.png --out boardvlm/data/sprites.npz
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from boardvlm import cv_board  # noqa: E402

CELL = 100  # the warped board is 800x800 => 8 cells of 100 px

# FEN start position, rank 8 first (row 0 = top of the warped image)
START = ["rnbqkbnr", "pppppppp", "........", "........",
         "........", "........", "PPPPPPPP", "RNBQKBNR"]


def square_colours(warped: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Median colour of light and dark squares, measured on empty squares."""
    light, dark = [], []
    for r in range(8):
        for c in range(8):
            cell = warped[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL]
            if _edge_density(cell) < 15.0:                # no outlines -> empty square
                (light if (r + c) % 2 == 0 else dark).append(cell.reshape(-1, 3).mean(axis=0))
    if not light or not dark:
        raise SystemExit("no empty squares found: pass a screenshot of the STARTING position")
    return np.median(light, axis=0).astype(np.float32), np.median(dark, axis=0).astype(np.float32)


def _edge_density(cell: np.ndarray) -> float:
    g = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    return float(np.sqrt(gx * gx + gy * gy).mean())


def extract_sprite(crop: np.ndarray, bg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """alpha (100x100) and colour (100x100x3) of the piece on a known flat background."""
    px = crop.astype(np.float32)
    d = np.abs(px - bg).max(axis=2)
    m = (d > 12).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    keep = np.zeros_like(m)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= 20:
            keep[lab == i] = 1
    inv = (keep == 0).astype(np.uint8)
    n2, lab2 = cv2.connectedComponents(inv, 4)
    border = set(np.unique(np.concatenate([lab2[0], lab2[-1], lab2[:, 0], lab2[:, -1]]))) - {0}
    outer = np.isin(lab2, list(border))
    hard = ((keep == 1) | ((inv == 1) & ~outer)).astype(np.uint8)   # piece + filled holes
    hard = cv2.morphologyEx(hard, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    core = cv2.erode(hard, np.ones((3, 3), np.uint8), iterations=1).astype(bool)
    alpha = core.astype(np.float32)
    band = (~core) & hard.astype(bool)
    alpha[band] = np.clip(d[band] / 30.0, 0, 1)
    colour = px.copy()
    valid = alpha > 0.55
    for _ in range(10):   # bleed colour outwards so the anti-aliased edge has a colour too
        if valid.all():
            break
        dil = cv2.dilate(colour, np.ones((3, 3), np.uint8))
        vd = cv2.dilate(valid.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        colour = np.where((vd & ~valid)[..., None], dil, colour)
        valid = vd
    return alpha, colour


def build(screenshot: str, out_path: str) -> None:
    img = cv_board.imread(screenshot)
    if img is None:
        raise SystemExit(f"cannot read {screenshot}")
    det = cv_board.find_board(img)
    warped = det["warped"]
    n, lab, stats, _ = cv2.connectedComponentsWithStats(
        (np.abs(warped.astype(np.float32) - warped.reshape(-1, 3).mean(0)).max(axis=2) > 30).astype(np.uint8), 8)
    light, dark = square_colours(warped)
    print(f"board score {det['score']:.2f}; light {light.astype(int)} dark {dark.astype(int)}")

    classes = ".PNBRQKpnbrqk"
    alphas = np.zeros((13, CELL, CELL), np.float32)
    colours = np.zeros((13, CELL, CELL, 3), np.float32)
    found = set()
    for r in range(8):
        for c in range(8):
            ch = START[r][c]
            if ch == "." or ch in found:
                continue
            bg = light if (r + c) % 2 == 0 else dark
            crop = warped[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL]
            a, col = extract_sprite(crop, bg)
            if a.mean() < 0.05:
                print(f"  ! {ch} at r{r}c{c}: empty cell, skipped")
                continue
            i = classes.index(ch)
            alphas[i], colours[i] = a, col
            found.add(ch)
            rec = a[..., None] * col + (1 - a[..., None]) * bg
            print(f"  {ch}: area {a.mean():.2f}  reconstruction error {np.abs(rec - crop).mean():.2f}")

    missing = [c for c in classes[1:] if c not in found]
    if missing:
        raise SystemExit(f"missing pieces on the screenshot: {missing} "
                         "(use a screenshot of the starting position)")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    np.savez_compressed(out_path, alpha=alphas, colour=colours,
                        light=light, dark=dark, classes=np.array(classes))
    print(f"saved {out_path}: {len(found)} sprites, {os.path.getsize(out_path) / 1024:.0f} KB")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("screenshot")
    p.add_argument("--out", default=os.path.join(HERE, "boardvlm", "data", "sprites.npz"))
    a = p.parse_args()
    build(a.screenshot, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
