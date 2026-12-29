#!/usr/bin/env python3
"""The blue launcher window (v3.8): Main / Settings / Power of Engine.

Mockup -> code: a frameless dark-blue window with its own title bar, a rounded sidebar,
the wide banner (assets/banner.png + the title drawn over it), three mode cards, the ENGINE
STATUS panel with a power ring, the version selector, the PLAY button and an update hint in
the bottom-left corner.

Everything is drawn on one Tk canvas, so the whole look is under our control (no widget
themes) and the window is scaled by the screen DPI.

State the window keeps (persisted in %LOCALAPPDATA%/ChessVLM/launcher.json):
    threads, hash_mb, gpu, mode, selected version
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path

from . import engine_config, tray, updater, versions
from .version import __version__ as LAUNCHER_VERSION

# --------------------------------------------------------------------------- look
BG_TOP = "#071322"
BG_BOT = "#040c16"
PANEL = "#0b1c30"
PANEL_2 = "#0f2440"
STROKE = "#1c3f66"
STROKE_SOFT = "#15304f"
TEXT = "#e9f3ff"
MUTED = "#7e9cc0"
ACCENT = "#3bb8ff"
ACCENT_DEEP = "#1668d8"
PLAY_TOP = "#33c2ff"
PLAY_BOT = "#1d7ae8"
GREEN = "#37b06e"
RED = "#d0574a"
GOLD = "#d0a633"
KEY_COLOR = "#010203"          # Windows colour-key: the corners outside the rounded frame

FONT = "Segoe UI"
FONT_ALT = "Segoe UI Symbol"

W, H = 1180, 742                   # design size (96 dpi); scaled by the real DPI

MODE_FLAGS = {
    "challenge": [],                                   # AI vs player: the normal live assist
    "analysis": ["--movetime", "2000"],                # deep, steady analysis (2 s per move)
    "tournament": ["--eval-bar", "off", "--no-opponent-arrows"],  # clean: no bar, only your move
}
MODES = [
    ("challenge", "AI VS PLAYER", "CHALLENGE", "♟"),
    ("analysis", "AI ANALYSIS", "ALPHA", "⌕"),
    ("tournament", "TOURNAMENTS", "MULTIPLAYER", "♛"),
]
MODE_TINT = {"challenge": RED, "analysis": GREEN, "tournament": GOLD}


def launch_args(cfg: dict, mode: str | None = None) -> list[str]:
    """Arguments for the live exe: engine settings from Power of Engine + the mode flags."""
    c = engine_config.clamp(cfg)
    m = mode or c.get("mode") or "challenge"
    return engine_config.cli_args(c) + list(MODE_FLAGS.get(m, []))


def fmt_size(mb: float) -> str:
    if mb >= 1024:
        return f"{mb / 1024:.1f} GB"
    return f"{mb:.0f} MB"


def _rr(x0, y0, x1, y1, r):
    """Points of a rounded rectangle for create_polygon."""
    r = max(0.0, min(r, (x1 - x0) / 2.0, (y1 - y0) / 2.0))
    pts = []
    corners = ((x0 + r, y0 + r, 180), (x1 - r, y0 + r, 270),
               (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90))
    for cx, cy, a0 in corners:
        for i in range(7):
            a = math.radians(a0 + i * 15)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


# --------------------------------------------------------------------------- app
class LauncherApp:
    def __init__(self, root: tk.Misc, *, repo: str | None = None, autoscan: bool = True):
        self.root = root
        self.repo = repo
        self.cv = tk.Canvas(root, bg=KEY_COLOR, highlightthickness=0, bd=0)
        self.cv.pack(fill="both", expand=True)
        try:
            self.k = max(0.75, min(2.6, float(root.winfo_fpixels("1i")) / 96.0))
        except Exception:  # noqa: BLE001
            self.k = 1.0
        self.w, self.h = self.px(W), self.px(H)
        self.cfg = engine_config.load()
        self.page = "main"
        self.show_versions = False
        self.confirm_delete: str | None = None
        self.status_msg = ""
        self.status_until = 0.0
        self.installed: list[dict] = []
        self.available: list[str] = []
        self.downloads: dict[str, dict] = {}
        self.latest: str | None = None
        self.selected: str | None = None
        self._bg_img = None
        self._banner_img = None
        self._hover: str | None = None
        self._click: dict[int, str] = {}
        self._sliders: dict[str, tuple] = {}
        self._hit_boxes: list[tuple] = []       # (tag, x0, y0, x1, y1) in device px
        self._drag_from: tuple[int, int] | None = None

        self._setup_window()
        self._load_images()
        self.refresh_versions(select=self.cfg.get("selected"))
        self._bind()
        self.render()
        if autoscan:
            self.root.after(120, self._scan_github)

    # -- geometry helpers -----------------------------------------------------
    def px(self, v: float) -> int:
        return int(round(v * self.k))

    def font(self, size: int, weight: str = "normal", family: str | None = None):
        return (family or FONT, max(6, int(round(size * self.k))), weight)

    # -- window ---------------------------------------------------------------
    def _setup_window(self) -> None:
        r = self.root
        r.title("AI R1CHESS LAUNCHER")
        try:
            r.configure(bg=KEY_COLOR)
        except Exception:  # noqa: BLE001
            pass
        try:
            ico = tray.icon_file("ico")
            if ico is not None and sys.platform == "win32":
                r.iconbitmap(default=str(ico))
        except Exception:  # noqa: BLE001
            pass
        try:
            r.overrideredirect(True)
        except Exception:  # noqa: BLE001
            pass
        x = max(0, (r.winfo_screenwidth() - self.w) // 2)
        y = max(0, (r.winfo_screenheight() - self.h) // 3)
        r.geometry(f"{self.w}x{self.h}+{x}+{y}")
        r.minsize(self.w, self.h)
        if sys.platform == "win32":
            try:
                r.attributes("-transparentcolor", KEY_COLOR)   # rounded corners of the frame
            except Exception:  # noqa: BLE001
                pass
            self._win11_round()

    def _win11_round(self) -> None:  # pragma: no cover - Windows only, best effort
        try:
            import ctypes
            from ctypes import wintypes
            hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id())
            pref = ctypes.c_int(2)      # DWMWCP_ROUND
            ctypes.windll.dwmapi.DwmSetWindowAttribute(
                wintypes.HWND(hwnd), ctypes.c_uint(33), ctypes.byref(pref), ctypes.sizeof(pref))
        except Exception:  # noqa: BLE001
            pass

    def _make_photo(self, pil_image):
        """PIL image -> Tk photo (tests replace this with the picture itself)."""
        from PIL import ImageTk
        return ImageTk.PhotoImage(pil_image)

    def _load_images(self) -> None:
        try:
            from PIL import Image
        except Exception:  # noqa: BLE001
            return
        try:
            # background: vertical gradient, rounded corners painted in the colour key so the
            # window itself gets round corners (the key colour is transparent on Windows)
            w, h = self.w, self.h
            import numpy as np
            ys = np.linspace(0.0, 1.0, h)[:, None]
            top = [int(BG_TOP[i:i + 2], 16) for i in (1, 3, 5)]
            bot = [int(BG_BOT[i:i + 2], 16) for i in (1, 3, 5)]
            arr = np.zeros((h, w, 3), dtype=np.uint8)
            for i in range(3):
                arr[:, :, i] = (top[i] + (bot[i] - top[i]) * ys).astype(np.uint8)
            from PIL import ImageDraw
            key = tuple(int(KEY_COLOR[i:i + 2], 16) for i in (1, 3, 5))
            base = Image.fromarray(arr, "RGB")
            mask = Image.new("L", (w, h), 0)
            ImageDraw.Draw(mask).rounded_rectangle([0, 0, w - 1, h - 1],
                                                   radius=self.px(18), fill=255)
            base.putalpha(mask)
            flat = Image.new("RGB", (w, h), key)
            flat.paste(base, (0, 0), base)
            self._bg_img = self._make_photo(flat)
            # banner
            p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "assets", "banner.png")
            if not os.path.isfile(p):
                p = os.path.join(getattr(sys, "_MEIPASS", ""), "assets", "banner.png")
            if os.path.isfile(p):
                im = Image.open(p).convert("RGB")
                im = im.resize((self.px(900), self.px(225)), Image.LANCZOS)
                self._banner_img = self._make_photo(im)
        except Exception:  # noqa: BLE001 - a missing picture never stops the launcher
            self._bg_img = None
            self._banner_img = None

    def _bind(self) -> None:
        c = self.cv
        c.bind("<Button-1>", self._on_click)
        c.bind("<ButtonRelease-1>", self._on_release)
        c.bind("<B1-Motion>", self._on_drag)
        c.bind("<Motion>", self._on_motion)
        c.bind("<MouseWheel>", self._on_wheel)
        self.root.bind("<Escape>", self._on_escape)

    # -- data -----------------------------------------------------------------
    def refresh_versions(self, select: str | None = None) -> None:
        inst = versions.installed()
        b = versions.bundled_version()
        if b is not None and all(r["version"] != b["version"] for r in inst):
            inst.append(b)
        inst.sort(key=lambda r: updater.parse_version(r["version"]), reverse=True)
        self.installed = inst
        names = [r["version"] for r in inst]
        want = select or self.selected
        if want not in names:
            want = names[0] if names else None
        self.selected = want
        if self.selected and self.cfg.get("selected") != self.selected:
            self.cfg["selected"] = self.selected
            engine_config.save(self.cfg)

    def selected_record(self) -> dict | None:
        for r in self.installed:
            if r["version"] == self.selected:
                return r
        return None

    def _scan_github(self) -> None:
        def work() -> None:
            av = versions.available_versions(self.repo)
            lat = versions.latest_version(self.repo)
            self.root.after(0, lambda: self._on_scan(av, lat))
        threading.Thread(target=work, daemon=True, name="launcher-scan").start()

    def _on_scan(self, av: list[str], lat: str | None) -> None:
        self.available = av
        self.latest = lat
        have = [r["version"] for r in self.installed]
        if lat and all(not updater.is_newer(lat, v) for v in have):
            self.latest = None          # nothing newer than what is installed
        self.render()

    def _log(self, msg: str) -> None:
        try:
            print(msg, flush=True)
        except Exception:  # noqa: BLE001
            pass

    # -- actions --------------------------------------------------------------
    def toast(self, msg: str, seconds: float = 4.0) -> None:
        self.status_msg = msg
        self.status_until = time.time() + seconds
        self.render()
        self.root.after(int(seconds * 1000) + 50, self._expire_toast)

    def _expire_toast(self) -> None:
        if self.status_msg and time.time() >= self.status_until:
            self.status_msg = ""
            self.render()

    def set_page(self, page: str) -> None:
        self.page = page
        self.show_versions = False
        self.render()

    def select_mode(self, mode: str) -> None:
        self.cfg["mode"] = mode
        engine_config.save(self.cfg)
        self.render()

    def select_version(self, ver: str) -> None:
        if any(r["version"] == ver for r in self.installed):
            self.selected = ver
            self.cfg["selected"] = ver
            engine_config.save(self.cfg)
            self.show_versions = False
            self.render()

    def launch(self) -> None:
        rec = self.selected_record()
        if rec is None:
            self.toast("No version installed - pick one in the Version list first")
            return
        args = launch_args(self.cfg)
        try:
            kw = {}
            if sys.platform == "win32":
                kw["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            subprocess.Popen([str(rec["exe"])] + args, cwd=str(rec["exe"].parent), **kw)
            self.toast(f"Launched ChessVLM {rec['version']}  ({' '.join(args) or 'default flags'})")
        except Exception as e:  # noqa: BLE001
            self.toast(f"Could not start {rec['exe'].name}: {e}")

    def start_download(self, ver: str) -> None:
        if ver in self.downloads:
            return
        self.downloads[ver] = {"done": 0, "total": 0, "err": None}

        def prog(done: int, total: int) -> None:
            d = self.downloads.get(ver)
            if d is not None:
                d["done"], d["total"] = int(done), int(total)

        def work() -> None:
            try:
                versions.download_version(ver, repo=self.repo, log=self._log, progress=prog)
                self.downloads.pop(ver, None)
                self.root.after(0, lambda: self._after_download(ver, None))
            except Exception as e:  # noqa: BLE001
                d = self.downloads.get(ver) or {}
                d["err"] = str(e)
                self.downloads[ver] = d
                self.root.after(0, lambda: self._after_download(ver, e))

        threading.Thread(target=work, daemon=True, name=f"launcher-dl-{ver}").start()
        self.render()

    def _after_download(self, ver: str, err) -> None:
        if err is not None:
            self.toast(f"Download {ver} failed: {err}")
        else:
            self.refresh_versions(select=ver)
            self.toast(f"Version {ver} installed - it is selected")
        self.render()

    def ask_delete(self, ver: str) -> None:
        self.confirm_delete = ver
        self.render()

    def do_delete(self) -> None:
        ver = self.confirm_delete
        self.confirm_delete = None
        if not ver:
            return
        rec = next((r for r in self.installed if r["version"] == ver), None)
        if rec is not None and rec.get("bundled"):
            self.toast(f"{ver} is the copy that came with the launcher - it cannot be removed")
            self.render()
            return
        ok = versions.remove(ver)
        self.refresh_versions()
        self.show_versions = True
        self.toast(f"Version {ver} removed" if ok else f"Could not remove {ver}")
        self.render()

    def download_update(self) -> None:
        if self.latest:
            self.start_download(self.latest)

    # -- events ---------------------------------------------------------------
    def _action_at(self, x: int, y: int) -> str | None:
        for item in reversed(self.cv.find_overlapping(x - 1, y - 1, x + 1, y + 1)):
            for t in self.cv.gettags(item):
                if t.startswith("act:") and self.cv.itemcget(item, "state") != "disabled":
                    return t[4:]
        return None

    def _on_motion(self, e) -> None:
        act = self._action_at(e.x, e.y)
        want = "hand2" if act else ""
        if act != self._hover:
            self._hover = act
            self.cv.configure(cursor=want)

    def _on_click(self, e) -> None:
        # drag the window by its title bar
        if e.y <= self.px(44) and not self._action_at(e.x, e.y):
            self._drag_from = (e.x_root - self.root.winfo_x(), e.y_root - self.root.winfo_y())
            return
        self._drag_from = None
        act = self._action_at(e.x, e.y)
        if not act and self._sliders:
            act = self._slider_at(e.x, e.y)
        if not act:
            if self.show_versions:
                self.show_versions = False
                self.render()
            return
        self._run(act, e)

    def _slider_at(self, x: int, y: int) -> str | None:
        for key, (x0, y0, x1, y1, vmin, vmax, step) in self._sliders.items():
            if y0 <= y <= y1 and x0 - self.px(4) <= x <= x1 + self.px(4):
                frac = (x - x0) / max(1, (x1 - x0))
                val = vmin + (vmax - vmin) * max(0.0, min(1.0, frac))
                val = int(round((val - vmin) / step) * step + vmin)
                self._set_slider(key, val)
                return "slider"
        return None

    def _on_drag(self, e) -> None:
        if self._drag_from:

            dx, dy = self._drag_from
            self.root.geometry(f"+{e.x_root - dx}+{e.y_root - dy}")
            return
        self._slider_at(e.x, e.y)

    def _on_release(self, e) -> None:
        self._drag_from = None

    def _on_wheel(self, e) -> None:
        if self.page == "power":
            key = "threads" if e.y < self.px(330) else "hash_mb"
            step = 1 if key == "threads" else 64
            cur = int(self.cfg.get(key) or 1)
            self._set_slider(key, cur + (step if e.delta > 0 else -step))
            self.render()

    def _on_escape(self, _e) -> None:
        if self.confirm_delete:
            self.confirm_delete = None
            self.render()
        elif self.show_versions:
            self.show_versions = False
            self.render()
        else:
            self.root.destroy()

    def _set_slider(self, key: str, value: int) -> None:
        if key == "threads":
            v = max(1, min(engine_config.MAX_THREADS, int(value)))
        else:
            v = max(engine_config.MIN_HASH_MB, min(engine_config.MAX_HASH_MB, int(value)))
        self.cfg[key] = v
        engine_config.save(self.cfg)

    def _run(self, act: str, e=None) -> None:
        kind, _, arg = act.partition(":")
        if kind == "nav":
            self.set_page(arg)
        elif kind == "mode":
            self.select_mode(arg)
        elif kind == "play":
            self.launch()
        elif kind == "versions":
            self.show_versions = not self.show_versions
            self.render()
        elif kind == "pick":
            self.select_version(arg)
        elif kind == "download":
            self.start_download(arg)
        elif kind == "trash":
            self.ask_delete(arg)
        elif kind == "update":
            self.download_update()
        elif kind == "confirm_yes":
            self.do_delete()
        elif kind == "confirm_no":
            self.confirm_delete = None
            self.render()
        elif kind == "modal_bg":
            self.confirm_delete = None
            self.render()
        elif kind == "minimize":
            self._minimize()
        elif kind == "close":
            self.root.destroy()
        elif kind == "preset":
            self._apply_preset(arg)
        elif kind == "gpu":
            self.cfg["gpu"] = not self.cfg.get("gpu")
            engine_config.save(self.cfg)
            self.render()
        elif kind == "threads+" or kind == "threads-":
            self._set_slider("threads", int(self.cfg["threads"]) + (1 if kind.endswith("+") else -1))
            self.render()
        elif kind == "hash+" or kind == "hash-":
            self._set_slider("hash_mb", int(self.cfg["hash_mb"]) + (64 if kind.endswith("+") else -64))
            self.render()
        elif kind == "expand":
            self._toggle_max()

    def _minimize(self) -> None:
        try:
            self.root.overrideredirect(False)
            self.root.iconify()
        except Exception:  # noqa: BLE001
            pass

    def _toggle_max(self) -> None:
        try:
            if self.root.state() == "zoomed":
                self.root.state("normal")
            else:
                self.root.state("zoomed")
        except Exception:  # noqa: BLE001
            pass

    def _apply_preset(self, name: str) -> None:
        cpus = engine_config.cpu_count()
        ram = engine_config.ram_mb() or 8192
        if name == "light":
            self.cfg.update(threads=max(1, cpus // 4), hash_mb=64)
        elif name == "balanced":
            self.cfg.update(threads=max(1, cpus // 2), hash_mb=256)
        else:                                   # max
            self.cfg.update(threads=max(1, cpus - 1), hash_mb=max(256, min(4096, ram // 8)))
        self.cfg = engine_config.clamp(self.cfg)
        engine_config.save(self.cfg)
        self.render()

    # -- drawing primitives ---------------------------------------------------
    def _text(self, x, y, txt, *, size=11, weight="normal", fill=TEXT, anchor="nw",
              family=None, tags=(), act: str | None = None, justify=None):
        tg = list(tags)
        if act:
            tg.append("act:" + act)
        kw = {} if justify is None else {"justify": justify}
        return self.cv.create_text(self.px(x), self.px(y), text=txt,
                                   font=self.font(size, weight, family),
                                   fill=fill, anchor=anchor, tags=tuple(tg), **kw)

    def _rect(self, x0, y0, x1, y1, *, r=14, fill=None, outline=None, width=1,
              act: str | None = None, tags=()):
        pts = _rr(self.px(x0), self.px(y0), self.px(x1), self.px(y1), self.px(r))
        tg = list(tags)
        if act:
            tg.append("act:" + act)
        return self.cv.create_polygon(
            [c for p in pts for c in p], fill=fill or "", outline=outline or "",
            width=max(1, int(round(width * self.k))), tags=tuple(tg), smooth=False)

    def _line(self, x0, y0, x1, y1, color, width=1, tags=()):
        return self.cv.create_line(self.px(x0), self.px(y0), self.px(x1), self.px(y1),
                                   fill=color, width=max(1, int(round(width * self.k))),
                                   tags=tags)

    def _ring(self, cx, cy, r, pct, width=7, color=ACCENT, back=STROKE_SOFT):
        x0, y0 = self.px(cx - r), self.px(cy - r)
        x1, y1 = self.px(cx + r), self.px(cy + r)
        w = max(2, int(round(width * self.k)))
        self.cv.create_oval(x0, y0, x1, y1, outline=back, width=w)
        if pct > 0:
            self.cv.create_arc(x0, y0, x1, y1, start=90, extent=-max(4.0, 3.6 * pct),
                               style="arc", outline=color, width=w)

    # -- chrome ---------------------------------------------------------------
    def render(self) -> None:
        c = self.cv
        c.delete("all")
        self._click.clear()
        self._sliders.clear()
        if self._bg_img is not None:
            c.create_image(0, 0, image=self._bg_img, anchor="nw")
        else:
            c.create_rectangle(0, 0, self.w, self.h, fill=BG_TOP, outline="")
        self._draw_titlebar()
        self._draw_shell()
        if self.page == "main":
            self._draw_main()
        elif self.page == "settings":
            self._draw_settings()
        else:
            self._draw_power()
        if self.show_versions:
            self._draw_versions_panel()
        if self.confirm_delete:
            self._draw_confirm()
        if self.status_msg:
            self._draw_toast()

    def _draw_titlebar(self) -> None:
        self._text(24, 22, "AI R1CHESS LAUNCHER", size=13, weight="bold", anchor="w")
        for i, (glyph, act) in enumerate((("—", "minimize"), ("▢", "expand"), ("✕", "close"))):
            x = W - 34 - i * 40
            self._text(x, 22, glyph, size=13, fill=MUTED, anchor="center", act=act,
                       family=FONT_ALT)

    def _draw_shell(self) -> None:
        """The rounded frame as a whole: sidebar + a panel behind the content area."""
        # outer frame: only the rim - the gradient picture is the fill
        self._rect(1, 1, W - 1, H - 1, r=18, fill="", outline=STROKE, width=1)
        # sidebar
        self._rect(18, 56, 250, H - 20, r=16, fill=PANEL, outline=STROKE_SOFT, width=1)
        # logo
        self._text(46, 96, "♜", size=26, fill=ACCENT, anchor="center", family=FONT_ALT)
        self._text(70, 96, "AI R1CHESS", size=15, weight="bold", anchor="w")
        self._line(34, 128, 234, 128, STROKE_SOFT, 1)
        # nav
        items = [("main", "Main", "⌂"), ("settings", "Settings", "⚙"),
                 ("power", "Power of Engine", "◔")]
        y = 150
        for key, label, icon in items:
            act = self.page == key
            self._rect(30, y, 238, y + 44, r=10,
                       fill=PANEL_2 if act else PANEL,
                       outline=ACCENT if act else STROKE_SOFT, width=1.2 if act else 1,
                       act="nav:" + key)
            if act:
                self._rect(30, y, 34, y + 44, r=2, fill=ACCENT, act="nav:" + key)
            self._text(54, y + 22, icon, size=13, fill=ACCENT if act else MUTED,
                       anchor="w", family=FONT_ALT, act="nav:" + key)
            self._text(78, y + 22, label, size=12, weight="bold" if act else "normal",
                       fill=TEXT if act else MUTED, anchor="w", act="nav:" + key)
            y += 54

    # -- main page ------------------------------------------------------------
    def _draw_main(self) -> None:
        # banner
        bx, by, bw, bh = 268, 58, 900, 225
        if self._banner_img is not None:
            self.cv.create_image(self.px(bx), self.px(by), image=self._banner_img, anchor="nw")
            self.cv.create_rectangle(self.px(bx), self.px(by), self.px(bx + bw), self.px(by + bh),
                                     outline=STROKE, width=max(1, self.px(1)))
        else:
            self._rect(bx, by, bx + bw, by + bh, r=16, fill=PANEL_2, outline=STROKE)
        self._text(bx + 26, by + bh - 62, "AI R1CHESS CLIENT", size=26, weight="bold")
        sub = f"VERSION {self.selected or '—'}  •  " + (
            "UPDATE AVAILABLE" if self.latest else "SERVER ONLINE")
        self._text(bx + 28, by + bh - 26, sub, size=10, fill="#9fd6ff")

        # mode cards
        cy0, cy1 = 296, 462
        cw, gap = 286, 21
        for i, (mode, title, badge, icon) in enumerate(MODES):
            x0 = 268 + i * (cw + gap)
            x1 = x0 + cw
            on = self.cfg.get("mode") == mode
            tint = MODE_TINT[mode]
            self._rect(x0, cy0, x1, cy1, r=14, fill=PANEL if on else "#0a1828",
                       outline=tint if on else STROKE_SOFT, width=1.8 if on else 1,
                       act="mode:" + mode)
            # badge
            bw2 = 110 if len(badge) > 8 else 86
            self._rect(x1 - bw2 - 14, cy0 + 12, x1 - 14, cy0 + 36, r=11,
                       fill="#0d2338", outline=tint, width=1, act="mode:" + mode)
            self._text(x1 - 14 - bw2 / 2, cy0 + 24, badge, size=8, weight="bold",
                       fill=tint, anchor="center", act="mode:" + mode)
            self._text(x0 + 18, cy0 + 34, icon, size=18, fill=tint, anchor="w",
                       family=FONT_ALT, act="mode:" + mode)
            self._text(x0 + 18, cy1 - 44, title, size=13, weight="bold", act="mode:" + mode)
            self._text(x0 + 18, cy1 - 22, f"v{self.selected or '—'}" if mode != "tournament"
                       else "clean overlay", size=9, fill=MUTED, act="mode:" + mode)
            # arrow button
            self._rect(x1 - 54, cy1 - 46, x1 - 18, cy1 - 10, r=8, fill="#0f2a46",
                       outline=STROKE, width=1, act="mode:" + mode)
            self._text(x1 - 36, cy1 - 28, "→", size=13, fill=TEXT, anchor="center",
                       act="mode:" + mode)

        # engine status panel
        self._draw_engine_panel(268, 486, 606, 606)

        # version selector
        self._draw_version_selector(622, 522, 810, 578)

        # play button
        self._draw_play(826, 486, 1168, 606)

        # update notice (bottom-left)
        ny = 640
        if self.latest:
            txt = f"Update {self.latest} is available - click here to download it"
            self._text(272, ny, txt, size=11, weight="bold", fill=ACCENT, act="update")
            self._text(272, ny + 20, "It installs next to the current version and can be removed later",
                       size=9, fill=MUTED)
        elif self.selected:
            self._text(272, ny, f"Version {self.selected} is the latest", size=10, fill=MUTED)

    def _draw_engine_panel(self, x0, y0, x1, y1) -> None:
        self._rect(x0, y0, x1, y1, r=14, fill=PANEL, outline=STROKE_SOFT)
        self._text(x0 + 18, y0 + 18, "ENGINE STATUS", size=10, weight="bold")
        line1, line2 = engine_config.describe(self.cfg)
        self._text(x0 + 18, y0 + 46, line1, size=10, fill="#cfe6ff")
        self._text(x0 + 18, y0 + 70, line2, size=9, fill=MUTED)
        pct = engine_config.power_percent(self.cfg)
        self._ring(x1 - 60, (y0 + y1) / 2, 24, pct / 100.0, width=6)
        self._text(x1 - 60, (y0 + y1) / 2, f"{pct}%", size=9, weight="bold", anchor="center")

    def _draw_version_selector(self, x0, y0, x1, y1) -> None:
        self._rect(x0, y0, x1, y1, r=12, fill=PANEL, outline=ACCENT if self.show_versions
                   else STROKE, width=1.4 if self.show_versions else 1, act="versions")
        self._text(x0 + 16, (y0 + y1) / 2, f"Version: {self.selected or 'none'}", size=11,
                   weight="bold", anchor="w", act="versions")
        self._text(x1 - 22, (y0 + y1) / 2, "▾", size=11, fill=MUTED, anchor="center",
                   family=FONT_ALT, act="versions")

    def _draw_play(self, x0, y0, x1, y1) -> None:
        enabled = self.selected_record() is not None
        # two stacked rounded rects give the vertical gradient of the button
        self._rect(x0, y0, x1, y1, r=16, fill=PLAY_BOT, outline="#5fd2ff",
                   width=1.2, act="play" if enabled else None)
        self._rect(x0 + 3, y0 + 3, x1 - 3, (y0 + y1) / 2 + 6, r=14, fill=PLAY_TOP,
                   outline="", act="play" if enabled else None)
        cx = (x0 + x1) / 2
        cy = (y0 + y1) / 2
        self._text(cx - 34, cy - 8, "▶", size=20, fill="#062033", anchor="center",
                   family=FONT_ALT, act="play" if enabled else None)
        self._text(cx + 20, cy - 10, "PLAY", size=17, weight="bold", fill="#05203a",
                   anchor="center", act="play" if enabled else None)
        self._text(cx + 20, cy + 14, "LAUNCH GAME", size=8, fill="#0b3555", anchor="center",
                   act="play" if enabled else None)

    # -- versions panel -------------------------------------------------------
    def _draw_versions_panel(self) -> None:
        px0, width = 622, 400
        py1 = 566
        installed = self.installed
        avail = [v for v in self.available if all(r["version"] != v for r in installed)]
        rows = 7
        while True:
            h = 34 + len(installed) * 44 + 30 + max(1, rows) * 36 + 30
            if py1 - h >= 54 or rows <= 1:
                break
            rows -= 1
        avail = avail[:rows]
        py0 = max(54, py1 - h)
        self._rect(px0, py0, px0 + width, py1, r=14, fill="#0a1a2c", outline=STROKE)

        self._text(px0 + 16, py0 + 12, "INSTALLED VERSIONS", size=8, weight="bold", fill=MUTED)
        y = py0 + 32
        for rec in installed:
            ver = rec["version"]
            sel = ver == self.selected
            self._rect(px0 + 10, y, px0 + width - 10, y + 38, r=9,
                       fill=PANEL_2 if sel else "#0b1d31",
                       outline=ACCENT if sel else STROKE_SOFT, width=1.2 if sel else 1,
                       act="pick:" + ver)
            self._text(px0 + 22, y + 19, ver, size=11, weight="bold", anchor="w",
                       act="pick:" + ver)
            if sel:
                self._text(px0 + 100, y + 19, "selected", size=8, fill=ACCENT, anchor="w",
                           act="pick:" + ver)
            self._text(px0 + width - 58, y + 19, fmt_size(rec.get("size_mb") or 0), size=9,
                       fill=MUTED, anchor="e", act="pick:" + ver)
            bundled = bool(rec.get("bundled"))
            trash_act = None if bundled else "trash:" + ver
            self._rect(px0 + width - 48, y + 5, px0 + width - 16, y + 33, r=8,
                       fill="#0d2338", outline=STROKE_SOFT, act=trash_act)
            if bundled:
                self._text(px0 + width - 32, y + 19, "•", size=10, fill=MUTED,
                           anchor="center", act=trash_act)
            else:
                self._trash_icon(px0 + width - 32, y + 19, trash_act)
            y += 44

        self._text(px0 + 16, y + 6, "AVAILABLE ON GITHUB", size=8, weight="bold", fill=MUTED)
        y += 26
        if not avail:
            self._text(px0 + 16, y + 10, "no other releases found", size=9, fill=MUTED)
            y += 30
        for ver in avail:
            self._rect(px0 + 10, y, px0 + width - 10, y + 30, r=8, fill="#0b1d31",
                       outline=STROKE_SOFT)
            self._text(px0 + 22, y + 15, ver, size=10, weight="bold", anchor="w")
            dl = self.downloads.get(ver)
            if dl is None or dl.get("err"):
                label = "Download" if dl is None else "Retry"
                self._rect(px0 + width - 100, y + 3, px0 + width - 16, y + 27, r=7,
                           fill="#0f2a46", outline=ACCENT, act="download:" + ver)
                self._text(px0 + width - 58, y + 15, label, size=9, fill=ACCENT,
                           anchor="center", act="download:" + ver)
            else:
                total = dl.get("total") or 0
                frac = (dl.get("done") or 0) / total if total else 0.0
                frac = max(0.0, min(1.0, frac))
                self._rect(px0 + width - 130, y + 3, px0 + width - 16, y + 27, r=7,
                           fill="#0f2a46", outline=STROKE_SOFT)
                if frac > 0.02:
                    self._rect(px0 + width - 130, y + 3,
                               px0 + width - 130 + 114 * frac, y + 27, r=7, fill=ACCENT_DEEP,
                               outline="")
                self._text(px0 + width - 73, y + 15, f"{int(frac * 100)}%", size=9,
                           fill=TEXT, anchor="center")
            y += 36
        self._text(px0 + 16, py1 - 22, "Versions never conflict: each one has its own folder",
                   size=8, fill=MUTED)

    def _trash_icon(self, cx: float, cy: float, act: str | None) -> None:
        """A small bin drawn with lines (no emoji font needed)."""
        tg = ("act:" + act,) if act else ()
        w = max(1, int(round(1.6 * self.k)))
        self._line(cx - 5, cy - 5, cx + 5, cy - 5, RED, 1.4, tags=tg)
        self._line(cx - 2, cy - 7, cx + 2, cy - 7, RED, 1.4, tags=tg)
        self._line(cx - 4, cy - 5, cx - 3, cy + 6, RED, 1.4, tags=tg)
        self._line(cx + 4, cy - 5, cx + 3, cy + 6, RED, 1.4, tags=tg)
        self._line(cx - 3, cy + 6, cx + 3, cy + 6, RED, 1.4, tags=tg)
        self._line(cx - 1.5, cy - 2, cx - 1.5, cy + 3, RED, 1.2, tags=tg)
        self._line(cx + 1.5, cy - 2, cx + 1.5, cy + 3, RED, 1.2, tags=tg)

    def _draw_confirm(self) -> None:
        self.cv.create_rectangle(0, 0, self.w, self.h, fill="#03101c", stipple="gray50",
                                 outline="", tags=("act:modal_bg",))
        cx, cy = W / 2, H / 2
        x0, y0, x1, y1 = cx - 220, cy - 96, cx + 220, cy + 96
        self._rect(x0, y0, x1, y1, r=16, fill="#0c2136", outline=STROKE)
        self._text(cx, y0 + 38, f"Delete version {self.confirm_delete}?", size=14, weight="bold",
                   anchor="center")
        self._text(cx, y0 + 68, "Its folder will be removed from your computer.\nThis cannot be undone.",
                   size=9, fill=MUTED, anchor="center")
        self._rect(x1 - 236, y1 - 54, x1 - 126, y1 - 16, r=10, fill="#0f2a46",
                   outline=STROKE, act="confirm_no")
        self._text(x1 - 181, y1 - 35, "Cancel", size=11, anchor="center", act="confirm_no")
        self._rect(x1 - 112, y1 - 54, x1 - 20, y1 - 16, r=10, fill="#5a1a1a",
                   outline=RED, act="confirm_yes")
        self._text(x1 - 66, y1 - 35, "Delete", size=11, weight="bold", anchor="center",
                   act="confirm_yes")

    def _draw_toast(self) -> None:
        self._rect(268, 668, 1168, 706, r=10, fill="#0d2438", outline=ACCENT)
        self._text(284, 687, self.status_msg, size=10, fill="#cfe9ff", anchor="w")

    # -- settings page --------------------------------------------------------
    def _draw_settings(self) -> None:
        self._rect(268, 58, 1168, H - 58, r=16, fill=PANEL, outline=STROKE_SOFT)
        self._text(300, 92, "SETTINGS", size=16, weight="bold")
        self._text(300, 124, "This page is empty for now - options are coming in the next versions.",
                   size=10, fill=MUTED)
        self._line(300, 156, 1136, 156, STROKE_SOFT)

    # -- power of engine page -------------------------------------------------
    def _draw_power(self) -> None:
        self._rect(268, 58, 1168, H - 58, r=16, fill=PANEL, outline=STROKE_SOFT)
        self._text(300, 90, "POWER OF ENGINE", size=16, weight="bold")
        self._text(300, 120, "How much of your computer the engine may use. More threads and "
                   "hash = a stronger and faster search.", size=10, fill=MUTED)
        cpus = engine_config.cpu_count()
        ram = engine_config.ram_mb() or 0

        # threads
        self._text(300, 178, "CPU THREADS", size=10, weight="bold")
        self._text(300, 200, f"{self.cfg['threads']} of {cpus} logical cores", size=9, fill=MUTED)
        self._draw_slider("threads", 300, 226, 760, 238, self.cfg["threads"], 1, cpus, 1, cpus)
        self._text(780, 218, str(self.cfg["threads"]), size=12, weight="bold", anchor="w")
        self._small_btn(830, 208, "threads-", "−")
        self._small_btn(874, 208, "threads+", "+")

        # hash
        self._text(300, 292, "HASH MEMORY", size=10, weight="bold")
        hm = self.cfg["hash_mb"]
        self._text(300, 314, f"{hm} MB transposition table" + (
            f" (of {ram // 1024} GB RAM)" if ram else ""), size=9, fill=MUTED)
        self._draw_slider("hash_mb", 300, 340, 760, 352, hm, engine_config.MIN_HASH_MB,
                          max(256, min(engine_config.MAX_HASH_MB, (ram or 8192) // 2)),
                          64, 0)
        self._text(780, 332, f"{hm} MB", size=12, weight="bold", anchor="w")
        self._small_btn(880, 322, "hash-", "−")
        self._small_btn(924, 322, "hash+", "+")

        # gpu
        self._text(300, 406, "GPU ACCELERATION", size=10, weight="bold")
        on = bool(self.cfg.get("gpu"))
        self._rect(300, 428, 328, 456, r=6, fill=ACCENT if on else "#0d2338",
                   outline=ACCENT if on else STROKE, act="gpu")
        self._text(306, 442, "✓" if on else "", size=11, fill="#04203a", anchor="w",
                   family=FONT_ALT, act="gpu")
        self._text(338, 442, "Use the graphics card when the backend supports it" +
                   (" (on)" if on else " (off)"), size=10, anchor="w", act="gpu")
        self._text(338, 464, "Stockfish 17.1 is a CPU engine: the GPU is used by the optional "
                   "VLM (Ollama / OpenAI) backend only.", size=8, fill=MUTED)

        # presets
        self._text(300, 512, "PRESETS", size=10, weight="bold")
        for i, (key, label) in enumerate((("light", "Light"), ("balanced", "Balanced"),
                                          ("max", "Maximum"))):
            self._rect(300 + i * 130, 534, 300 + i * 130 + 118, 574, r=9, fill="#0f2a46",
                       outline=ACCENT if self._preset_active(key) else STROKE_SOFT,
                       act="preset:" + key)
            self._text(300 + i * 130 + 59, 554, label, size=10, weight="bold", anchor="center",
                       act="preset:" + key)

        # live preview
        self._rect(880, 178, 1140, 470, r=14, fill="#0a1828", outline=STROKE_SOFT)
        pct = engine_config.power_percent(self.cfg)
        self._ring(1010, 256, 44, pct / 100.0, width=9)
        self._text(1010, 256, f"{pct}%", size=15, weight="bold", anchor="center")
        line1, line2 = engine_config.describe(self.cfg)
        self._text(1010, 326, line1, size=9, fill="#cfe6ff", anchor="center")
        self._text(1010, 352, line2.replace("  •  ", "\n"), size=8, fill=MUTED, anchor="center",
                   justify="center")
        self._text(1010, 430, "The launcher passes these to the game as\n"
                   "--threads / --hash on every start.", size=8, fill=MUTED, anchor="center",
                   justify="center")

    def _preset_active(self, key: str) -> bool:
        cpus = engine_config.cpu_count()
        ram = engine_config.ram_mb() or 8192
        want = {"light": (max(1, cpus // 4), 64), "balanced": (max(1, cpus // 2), 256),
                "max": (max(1, cpus - 1), max(256, min(4096, ram // 8)))}[key]
        return (int(self.cfg["threads"]), int(self.cfg["hash_mb"])) == want

    def _draw_slider(self, key, x0, y0, x1, y1, value, vmin, vmax, step, _unused=0) -> None:
        self._rect(x0, y0, x1, y1, r=(y1 - y0) / 2, fill="#0d2338", outline=STROKE_SOFT)
        frac = max(0.0, min(1.0, (value - vmin) / max(1, (vmax - vmin))))
        if frac > 0:
            self._rect(x0, y0, x0 + max((y1 - y0), (x1 - x0) * frac), y1, r=(y1 - y0) / 2,
                       fill=ACCENT_DEEP, outline="")
        kx = self.px(x0 + (x1 - x0) * frac)
        cy = self.px((y0 + y1) / 2)
        rr = self.px(9)
        self.cv.create_oval(kx - rr, cy - rr, kx + rr, cy + rr, fill="#dff2ff", outline=ACCENT)
        # register the clickable strip (device pixels, as the events come in pixels)
        self._sliders[key] = (self.px(x0), self.px(y0 - 12), self.px(x1), self.px(y1 + 12),
                              vmin, vmax, max(1, step))

    def _small_btn(self, x, y, act: str, label: str) -> None:
        self._rect(x, y, x + 34, y + 34, r=8, fill="#0f2a46", outline=STROKE, act=act)
        self._text(x + 17, y + 17, label, size=13, weight="bold", anchor="center", act=act)


# --------------------------------------------------------------------------- run
def dpi_aware() -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:  # noqa: BLE001
            ctypes.windll.user32.SetProcessDPIAware()
    except Exception:  # noqa: BLE001
        pass


def run() -> int:
    dpi_aware()
    root = tk.Tk()
    app = LauncherApp(root)
    # poll for downloads: the worker threads only write into app.downloads
    def tick():
        if app.downloads:
            app.render()
        root.after(250, tick)
    root.after(250, tick)
    try:
        root.mainloop()
    except KeyboardInterrupt:
        pass
    return 0
