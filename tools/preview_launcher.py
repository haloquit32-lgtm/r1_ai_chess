#!/usr/bin/env python3
"""Render the launcher window WITHOUT a display, to check the layout in CI / a sandbox.

There is no Tk here (no X11), so this file provides a tiny fake Canvas that paints the same
items with Pillow.  It is not a pixel-exact copy of Tk (fonts differ), but positions, sizes
and text overflow are the real ones - exactly what a layout check needs.

    python tools/preview_launcher.py /tmp/launcher_main.png
    python tools/preview_launcher.py /tmp/launcher_versions.png --page main --versions
    python tools/preview_launcher.py /tmp/launcher_power.png --page power
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from boardvlm import launcher_ui  # noqa: E402

_FONT_CACHE: dict = {}
FONT_PATHS = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
]


def _font(size: int, bold: bool):
    key = (size, bold)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    path = FONT_PATHS[1] if bold else FONT_PATHS[0]
    try:
        f = ImageFont.truetype(path, max(6, size))
    except Exception:  # noqa: BLE001
        f = ImageFont.load_default()
    _FONT_CACHE[key] = f
    return f


class FakePhoto:
    """Stands in for ImageTk.PhotoImage: just holds the PIL picture."""

    def __init__(self, im):
        self.im = im.convert("RGB")


def _color(c, default=None):
    if c in (None, ""):
        return default
    return c


class FakeCanvas:
    def __init__(self, root, w, h):
        self.root = root
        self.w, self.h = w, h
        self.items: list[dict] = []
        self.bg = "#000000"
        self.cursor = ""
        self._seq = 0

    # -- API used by the launcher ------------------------------------------
    def pack(self, **kw):
        pass

    def configure(self, **kw):
        if "bg" in kw:
            self.bg = kw["bg"]

    def bind(self, *a, **k):
        pass

    def delete(self, what):
        if what == "all":
            self.items.clear()

    def _add(self, kind, **data):
        self._seq += 1
        data.update(kind=kind, id=self._seq)
        self.items.append(data)
        return self._seq

    def create_image(self, x, y, image=None, anchor="nw", **kw):
        return self._add("image", x=x, y=y, image=image, anchor=anchor)

    def create_text(self, x, y, text="", font=None, fill="", anchor="nw", **kw):
        return self._add("text", x=x, y=y, text=text, font=font, fill=fill, anchor=anchor)

    def create_polygon(self, pts, fill="", outline="", width=1, **kw):
        pts = list(pts)
        xy = [(pts[i], pts[i + 1]) for i in range(0, len(pts), 2)]
        return self._add("polygon", xy=xy, fill=fill, outline=outline, width=width)

    def create_line(self, x0, y0, x1, y1, fill="", width=1, **kw):
        return self._add("line", xy=[(x0, y0), (x1, y1)], fill=fill, width=width)

    def create_rectangle(self, x0, y0, x1, y1, fill="", outline="", width=1, **kw):
        return self._add("rect", xy=[(x0, y0), (x1, y1)], fill=fill, outline=outline, width=width)

    def create_oval(self, x0, y0, x1, y1, fill="", outline="", width=1, **kw):
        return self._add("oval", xy=[(x0, y0), (x1, y1)], fill=fill, outline=outline, width=width)

    def create_arc(self, x0, y0, x1, y1, start=0, extent=90, style="arc", outline="", width=1, **kw):
        return self._add("arc", xy=[(x0, y0), (x1, y1)], start=start, extent=extent,
                         outline=outline, width=width)

    # -- hit testing (kept minimal: the preview only clicks by action name) --
    def find_overlapping(self, *a):
        return []

    def gettags(self, item):
        return ()

    def itemcget(self, item, opt):
        return "normal"

    # -- painting ------------------------------------------------------------
    def paint(self) -> Image.Image:
        img = Image.new("RGB", (self.w, self.h), _color(self.bg, "#000000"))
        d = ImageDraw.Draw(img, "RGBA")
        for it in self.items:
            k = it["kind"]
            if k == "image" and it["image"] is not None:
                src = it["image"].im if hasattr(it["image"], "im") else it["image"]
                img.paste(src, (int(it["x"]), int(it["y"])))
            elif k == "polygon":
                xy = it["xy"]
                if it["fill"]:
                    d.polygon(xy, fill=_color(it["fill"]))
                if it["outline"]:
                    d.line(xy + [xy[0]], fill=_color(it["outline"]), width=max(1, int(it["width"])))
            elif k == "line":
                d.line(it["xy"], fill=_color(it["fill"], "#ffffff"), width=int(it["width"]))
            elif k == "rect":
                (x0, y0), (x1, y1) = it["xy"]
                d.rectangle([x0, y0, x1, y1], fill=_color(it["fill"]),
                            outline=_color(it["outline"]), width=max(1, int(it["width"])))
            elif k == "oval":
                (x0, y0), (x1, y1) = it["xy"]
                d.ellipse([x0, y0, x1, y1], fill=_color(it["fill"]),
                          outline=_color(it["outline"]), width=max(1, int(it["width"])))
            elif k == "arc":
                (x0, y0), (x1, y1) = it["xy"]
                a0 = -int(it["start"] + it["extent"])
                a1 = -int(it["start"])
                d.arc([x0, y0, x1, y1], a0, a1, fill=_color(it["outline"], "#ffffff"),
                      width=max(1, int(it["width"])))
            elif k == "text":
                self._paint_text(d, it)
        return img

    def _paint_text(self, d, it):
        fam, size, weight = it["font"] or ("Segoe UI", 10, "normal")
        f = _font(int(size), "bold" in str(weight))
        anchor = {"nw": "la", "w": "lm", "center": "mm", "e": "rm", "sw": "ls"}.get(it["anchor"], "la")
        xy = (it["x"], it["y"])
        d.text(xy, it["text"], font=f, fill=_color(it["fill"], "#ffffff"), anchor=anchor)


class FakeRoot:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self._cv = None
        self._geom = ""
        self.title_text = ""

    def winfo_fpixels(self, _):
        return 96.0

    def winfo_screenwidth(self):
        return 1920

    def winfo_screenheight(self):
        return 1080

    def winfo_id(self):
        return 1

    def title(self, t):
        self.title_text = t

    def configure(self, **kw):
        pass

    def attributes(self, *a, **k):
        pass

    def overrideredirect(self, *a):
        pass

    def geometry(self, s=None):
        if s:
            self._geom = s
        return self._geom

    def minsize(self, *a):
        pass

    def bind(self, *a, **k):
        pass

    def after(self, ms, fn):
        return None

    def destroy(self):
        pass

    def state(self):
        return "normal"


def render(out: str, *, page="main", versions_open=False, confirm=None, size=(1180, 742),
           installed=("3.8.0", "3.7.1", "3.6")):
    root = FakeRoot(*size)
    cv = FakeCanvas(root, *size)
    app = launcher_ui.LauncherApp.__new__(launcher_ui.LauncherApp)
    app.root = root
    app.cv = cv
    app.repo = None
    app.k = 1.0
    app.w, app.h = size
    app.cfg = launcher_ui.engine_config.clamp({"threads": 4, "hash_mb": 256,
                                               "mode": "challenge", "selected": "3.8.0"})
    app.page = page
    app.show_versions = versions_open
    app.confirm_delete = confirm
    app.status_msg = ""
    app.status_until = 0.0
    app.available = ["3.8.0", "3.7.1", "3.7.0", "3.6.1", "3.6", "3.5"]
    app.downloads = {}
    app.latest = "3.8.0"
    app.selected = "3.8.0"
    app._bg_img = None
    app._banner_img = None
    app._hover = None
    app._click = {}
    app._sliders = {}
    app._hit_boxes = []
    app._drag_from = None
    app.installed = [{"version": v, "dir": None, "exe": None, "size_mb": 154.0,
                      "bundled": v == "3.8.0"} for v in installed]
    app._make_photo = lambda im: FakePhoto(im)
    app._load_images()
    app.render()
    img = cv.paint()
    img.save(out)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--page", default="main")
    ap.add_argument("--versions", action="store_true")
    ap.add_argument("--confirm", default=None)
    a = ap.parse_args()
    render(a.out, page=a.page, versions_open=a.versions, confirm=a.confirm)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
