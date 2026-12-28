#!/usr/bin/env python3
"""v3.9 preview: renders the real overlay drawing code (TkOverlay.update / Cv2Overlay.update)
into PNG files that can be looked at with your own eyes.

The Tk canvas is emulated by a tiny PIL-backed recorder (no display needed): every
create_polygon / create_rectangle / create_text / create_oval call of the real TkOverlay
code is painted at the coordinates the code computed, so the picture IS what the user sees.

    python tools/preview_v39.py [out_dir]
"""
from __future__ import annotations

import os
import sys

import chess
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

from boardvlm import live, synth  # noqa: E402

SCREEN = (1500, 1000)
QUAD = np.array([[100, 100], [900, 100], [900, 900], [100, 900]], np.float32)
BG = (44, 47, 51)

FONT = None
for _p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
           "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"):
    if os.path.isfile(_p):
        FONT = _p
        break


def _font(size: int, bold: bool = False):
    if FONT is None:
        return ImageFont.load_default()
    try:
        path = FONT
        if bold:
            b = FONT.replace("DejaVuSans.ttf", "DejaVuSans-Bold.ttf")
            if os.path.isfile(b):
                path = b
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def _rgb(c, default=None):
    if c is None:
        return None
    if isinstance(c, str):
        s = c.strip()
        if s.startswith("#") and len(s) == 7:
            return tuple(int(s[i:i + 2], 16) for i in (1, 3, 5))
        return default
    return tuple(int(v) for v in c)


class TkCanvasPIL:
    """Records the Tk canvas primitives and paints them with PIL, bottom-up like Tk."""

    def __init__(self, w: int, h: int):
        self.w, self.h = w, h
        self.items = []

    def delete(self, *a):
        self.items = []

    def create_polygon(self, *coords, **kw):
        self.items.append(("poly", coords, kw))
        return len(self.items)

    def create_rectangle(self, *coords, **kw):
        self.items.append(("rect", coords, kw))
        return len(self.items)

    def create_oval(self, *coords, **kw):
        self.items.append(("oval", coords, kw))
        return len(self.items)

    def create_text(self, x, y, **kw):
        self.items.append(("text", (x, y), kw))
        return len(self.items)

    def bbox(self, item):
        """Approximate bbox of a text item (id = 1-based index)."""
        if not item or item > len(self.items) or self.items[item - 1][0] != "text":
            return None
        _k, (x, y), kw = self.items[item - 1]
        text = str(kw.get("text", ""))
        f = self._f(kw.get("font"))
        lines = text.split("\n")
        wmax = max((f.getlength(l) for l in lines), default=0.0)
        hline = f.size * 1.25
        total_h = hline * len(lines)
        anchor = kw.get("anchor", "center")
        if anchor == "nw":
            x0, y0 = x, y
        elif anchor == "sw":
            x0, y0 = x, y - total_h
        else:
            x0, y0 = x - wmax / 2, y - total_h / 2
        return (x0, y0, x0 + wmax, y0 + total_h)

    @staticmethod
    def _f(font):
        if isinstance(font, (tuple, list)) and len(font) >= 2:
            size = int(font[1])
            bold = len(font) >= 3 and "bold" in str(font[2])
            return _font(max(8, int(round(size * 1.33))), bold)   # Tk pt -> px at 96 dpi
        return _font(14)

    def move(self, item, dx, dy):
        """Shift one item (Tk: canvas.move(item, dx, dy))."""
        if isinstance(item, int) and 0 < item <= len(self.items):
            kind, coords, kw = self.items[item - 1]
            if kind == "text":
                self.items[item - 1] = (kind, (coords[0] + dx, coords[1] + dy), kw)
            else:
                nc = list(coords)
                for i in range(0, len(nc), 2):
                    nc[i] += dx
                    nc[i + 1] += dy
                self.items[item - 1] = (kind, tuple(nc), kw)

    def tag_lower(self, *a):
        """Move the item behind the others (Tk: tag_lower(item, below))."""
        if len(a) >= 2 and isinstance(a[0], int):
            item, below = a[0] - 1, a[1] - 1
            if 0 <= item < len(self.items) and 0 <= below < len(self.items):
                it = self.items.pop(item)
                below = below - 1 if item < below else below
                self.items.insert(max(0, below), it)

    def render(self) -> Image.Image:
        img = Image.new("RGB", (self.w, self.h), BG)
        d = ImageDraw.Draw(img, "RGBA")
        for kind, coords, kw in self.items:
            fill = _rgb(kw.get("fill"))
            outline = _rgb(kw.get("outline"))
            width = int(kw.get("width", 1) or 1)
            if kind == "poly":
                pts = [(float(coords[i]), float(coords[i + 1])) for i in range(0, len(coords), 2)]
                if len(pts) < 3:
                    continue
                if fill:
                    st = kw.get("stipple")
                    if st:
                        alpha = {"gray25": 64, "gray50": 128, "gray75": 192}.get(st, 96)
                        f = fill + (alpha,)
                    else:
                        f = fill
                    d.polygon(pts, fill=f)
                if outline and width > 0:
                    d.line(pts + [pts[0]], fill=outline, width=width, joint="curve")
            elif kind == "rect":
                x0, y0, x1, y1 = [float(v) for v in coords[:4]]
                if x1 < x0:
                    x0, x1 = x1, x0
                if y1 < y0:
                    y0, y1 = y1, y0
                d.rectangle([x0, y0, x1, y1], fill=fill, outline=outline, width=width)
            elif kind == "oval":
                x0, y0, x1, y1 = [float(v) for v in coords[:4]]
                d.ellipse([x0, y0, x1, y1], fill=fill, outline=outline, width=width)
            elif kind == "text":
                x, y = float(coords[0]), float(coords[1])
                text = str(kw.get("text", ""))
                f = self._f(kw.get("font"))
                anchor = kw.get("anchor", "center")
                amap = {"nw": "la", "sw": "ls", "center": "mm"}
                d.multiline_text((x, y), text, fill=fill or (255, 255, 255), font=f,
                                 anchor=amap.get(anchor, "mm"), spacing=int(f.size * 0.25))
        return img


def build_state(fen: str, info: dict | None, threat_held: bool, my_side: str = "w",
                flipped: bool = False, hide_arrows: bool = False):
    from boardvlm.cnn_vision import CnnVision
    from test_pipeline import ENGINE
    rng = np.random.default_rng(3)
    r = synth.Renderer()
    b = chess.Board(fen)
    board_img = r.render(synth.board_to_labels(b), rng, aug=False)
    frame = np.full((SCREEN[1], SCREEN[0], 3), BG, np.uint8)
    x0, y0 = int(QUAD[0][0]), int(QUAD[0][1])
    side = int(round(float(np.linalg.norm(QUAD[1] - QUAD[0]))))
    if side != board_img.shape[0]:
        import cv2
        board_img = cv2.resize(board_img, (side, side))
    frame[y0:y0 + side, x0:x0 + side] = board_img
    sess = live.LiveSession(live.SequenceGrabber([frame]), CnnVision(), ENGINE,
                            tiles=1, multipv=1, movetime_ms=100, poll_ms=10,
                            overlay=live.NullOverlay(log=lambda *a: None), log=lambda *a: None,
                            my_side=my_side, threat_probe=lambda k: threat_held)
    sess.board = b
    sess.quad = QUAD.copy()
    sess.origin = (0, 0)
    sess.frame = frame
    sess.flipped = flipped
    sess.in_game_flag = None
    if info is not None:
        sess.engine = {1: info}
        sess.arrows = [(info["pv"][0], 0)]
    return sess, frame


def render_tk(sess, out: str) -> str:
    ov = object.__new__(live.TkOverlay)
    ov.sw, ov.sh = SCREEN
    ov.canvas = TkCanvasPIL(*SCREEN)
    ov._sig = None
    ov.session = None
    ov._closed = False
    ov.log = lambda *a: None
    st = sess.state()
    ov.update(st)
    img = ov.canvas.render()
    img.save(out)
    return out


def render_cv2(sess, out: str) -> str:
    st = sess.state()
    frame = st.get("frame")
    img = frame.copy()
    quad = st.get("quad")
    boxes = st.get("boxes") or []
    anchors = st.get("anchors") or {}
    for box in reversed(boxes):
        uci, colour = box.get("uci"), box.get("hex")
        if uci and colour:
            img = live.draw_sleek_arrow(img, quad, uci, live.hex_to_rgb(colour),
                                        flipped=bool(st.get("flipped")),
                                        anchors=anchors.get(uci),
                                        scale=float(st.get("arrow_scale", live.ARROW_SCALE)))
    if st.get("threats") and quad is not None:
        img = live.Cv2Overlay._draw_threats(img, st["threats"], quad, bool(st.get("flipped")))
    bar = st.get("eval_bar")
    if bar and quad is not None:
        live.Cv2Overlay._draw_bar(img, bar, (0, 0), bool(st.get("flipped")))
    label = st.get("label") or ""
    if label:
        import cv2
        cv2.putText(img, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    Image.fromarray(img[:, :, ::-1]).save(out)
    return out


def main(out_dir: str | None = None) -> int:
    out = out_dir or os.path.join("/home/user/preview_v39")
    os.makedirs(out, exist_ok=True)

    # 1. after 1.e4 d5, white to move: e4 pawn is attacked by d5 pawn -> threat map shows it
    info = {"multipv": 1, "depth": 14, "pv": ["e4d5", "d8d5"], "score_kind": "cp", "score": 20}
    sess, _ = build_state("rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
                          info, threat_held=False)
    print("1 tk no threats:", render_tk(sess, os.path.join(out, "1_tk_no_threats.png")))
    sess, _ = build_state("rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
                          info, threat_held=True)
    print("2 tk threats:", render_tk(sess, os.path.join(out, "2_tk_threats.png")))
    print("3 cv2 threats:", render_cv2(sess, os.path.join(out, "3_cv2_threats.png")))
    print("   state:", sess.state()["coach"], sess.state()["threats"]["text"],
          sess.state()["threats"]["arrows"])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else None))
