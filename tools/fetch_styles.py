"""Pack the open 2D piece sets (lichess "lila" repository) into one file for training.

    python tools/fetch_styles.py                  # -> boardvlm/data/styles.npz
    python tools/fetch_styles.py --no-3d          # flat sets only
    python tools/fetch_styles.py --cache /tmp/lila-pieces

Every set is 12 SVGs (wP wN wB wR wQ wK bP bN bB bR bQ bK). They are rasterised to
80x80 RGBA (ImageMagick `convert`) and stored as `alpha` (S,13,80,80 uint8) +
`colour` (S,13,80,80,3 uint8), class order as in synth.CLASSES = ".PNBRQKpnbrqk".

Half of the sets additionally get a pseudo-3D ("-3d") variant: a bevel + top/bottom
gradient, so the CNN also sees shaded pieces like the sites' 3D/wood/plastic themes.
The SVGs stay in the cache dir and are NOT shipped; only this npz (training data) is.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.request

import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

RAW = "https://raw.githubusercontent.com/lichess-org/lila/master/public/piece"
API = "https://api.github.com/repos/lichess-org/lila/contents/public/piece"
PIECES = [("wP", 1), ("wN", 2), ("wB", 3), ("wR", 4), ("wQ", 5), ("wK", 6),
          ("bP", 7), ("bN", 8), ("bB", 9), ("bR", 10), ("bQ", 11), ("bK", 12)]
SIZE = 80
OUT = os.path.join(HERE, "boardvlm", "data", "styles.npz")


def _fetch(url: str, dst: str, timeout: float = 30.0) -> bool:
    if os.path.isfile(dst) and os.path.getsize(dst) > 0:
        return True
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "chess-vlm/3.0"})
        with urllib.request.urlopen(req, timeout=timeout) as r, open(dst, "wb") as f:
            f.write(r.read())
        return os.path.getsize(dst) > 0
    except Exception:  # noqa: BLE001 - a missing set is simply skipped
        return False


def _rasterise_cairo(src: str, dst: str) -> bool:
    """SVG -> RGBA PNG via cairosvg (if it is installed: ImageMagick's built-in SVG renderer
    draws some sets, e.g. reillycraig, as solid blocks and cairosvg handles them correctly)."""
    if not src.lower().endswith(".svg"):
        return False
    try:
        import cairosvg  # type: ignore
        cairosvg.svg2png(url=src, write_to=dst, output_width=SIZE, output_height=SIZE)
        return os.path.isfile(dst) and os.path.getsize(dst) > 0
    except Exception:  # noqa: BLE001 - no cairosvg / no cairo lib -> fall back to convert
        return False


def _rasterise(src: str, dst: str) -> np.ndarray | None:
    """SVG/WebP -> RGBA 80x80 (uint8), or None when neither renderer could draw it."""
    if not _rasterise_cairo(src, dst):
        cmd = ["convert", "-background", "none", "-depth", "8", src, "-resize", f"{SIZE}x{SIZE}", dst]
        try:
            subprocess.run(cmd, capture_output=True, timeout=60)
        except Exception:  # noqa: BLE001
            return None
    if not os.path.isfile(dst):
        return None
    im = cv2.imread(dst, cv2.IMREAD_UNCHANGED)
    if im is None:
        return None
    if im.shape[2] == 3:                                   # no alpha -> build it from the backdrop
        g = im.astype(np.int16)
        bg = np.median(g.reshape(-1, 3), axis=0)
        diff = np.abs(g - bg).max(axis=2)
        alpha = np.clip(diff * 8, 0, 255).astype(np.uint8)
        im = np.dstack([im.astype(np.uint8), alpha])
    return im.astype(np.uint8)


def _shade3d(alpha: np.ndarray, colour: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Pseudo-3D look for one piece: top-lit gradient + bevel rim (plastic / wooden sets)."""
    a = alpha[k].astype(np.float32)
    if a.max() < 10:
        return alpha[k], colour[k]
    c = colour[k].astype(np.float32).copy()
    h, w = a.shape
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    mask = (a > 127).astype(np.uint8)
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    shade = 1.16 - 0.42 * yy                               # lighter top, darker bottom
    c *= shade[..., None]
    rim = np.clip(1.0 - dist / 3.5, 0.0, 1.0)              # 1 at the silhouette edge, 0 inside
    c += (rim * (1.0 - 2.2 * yy) * 70.0)[..., None]        # top rim glows, bottom rim darkens
    cx = (np.arange(w, dtype=np.float32)[None, :] / w - 0.42)
    spec = np.exp(-(cx ** 2 + (yy - 0.22) ** 2) * 30.0) * 0.35   # soft highlight top-left
    c += (255.0 - c) * spec[..., None]
    return alpha[k], np.clip(c, 0, 255).astype(np.uint8)


def build(cache: str, out: str, with_3d: bool = True) -> int:
    os.makedirs(cache, exist_ok=True)
    with urllib.request.urlopen(API, timeout=30) as r:
        listing = json.load(r)
    names = [x["name"] for x in listing]
    alphas: list[np.ndarray] = []
    colours: list[np.ndarray] = []
    kept: list[str] = []
    for si, name in enumerate(names):
        a = np.zeros((13, SIZE, SIZE), np.uint8)
        c = np.zeros((13, SIZE, SIZE, 3), np.uint8)
        ok = True
        for piece, idx in PIECES:
            src = os.path.join(cache, name, piece + ".svg")
            if not _fetch(f"{RAW}/{name}/{piece}.svg", src):
                src = os.path.join(cache, name, piece + ".webp")
                if not _fetch(f"{RAW}/{name}/{piece}.webp", src):
                    ok = False
                    break
            dst = os.path.join(cache, name, piece + ".png")
            im = _rasterise(src, dst)
            if im is None or im.shape[0] != SIZE or im.shape[1] != SIZE or im[..., 3].mean() < 2:
                ok = False
                break
            a[idx] = im[..., 3]
            c[idx] = im[..., :3]
        if not ok:
            print(f"  skip {name}: not every piece could be rasterised")
            continue
        alphas.append(a)
        colours.append(c)
        kept.append(name)
        print(f"  {len(kept):2d} {name}: ok")
        if with_3d and si % 2 == 0:
            a3, c3 = a.copy(), c.copy()
            for k in range(1, 13):
                a3[k], c3[k] = _shade3d(a, c, k)
            alphas.append(a3)
            colours.append(c3)
            kept.append(name + "-3d")

    alpha = np.stack(alphas)
    colour = np.stack(colours)
    np.savez_compressed(out, alpha=alpha, colour=colour, names=np.array(kept))
    print(f"{len(kept)} sets ({alpha.shape[0]} styles), {os.path.getsize(out) / 1e6:.1f} MB -> {out}")
    return len(kept)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--cache", default="/tmp/lila-pieces")
    p.add_argument("--out", default=OUT)
    p.add_argument("--no-3d", action="store_true")
    a = p.parse_args()
    return 0 if build(a.cache, a.out, not a.no_3d) else 1


if __name__ == "__main__":
    sys.exit(main())
