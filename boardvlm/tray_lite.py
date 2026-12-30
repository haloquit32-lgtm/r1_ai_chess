"""v3.22.1-lite: the tray icon and its glass menu (v3.22.1: the panel is a Toplevel of the
overlay's Tk root - built on the main loop thread, not in a second Tk of a worker thread).

Why a menu and not "click -> wait":
  the full build's tray only said "Check for updates" and then nothing - the user could not
  tell whether the download was running, how big it was or when the app would restart.
  Here the tray opens a small panel in the Liquid Glass style (2025/26: dark frosted panel,
  rounded corners, one accent colour, soft hover pills, switch toggles, a live progress bar):

      ● ChessVLM Lite                         v3.22.0
        Up to date · checked 2 min ago
        ──────────────────────────────────────────────
        ↻  Check for updates
        ⤓  Downloading v3.22.1
           43%  ·  1.2 MB/s  ·  0:42 left
           ▓▓▓▓▓▓▓▓▓▓░░░░░░░░░░░░░░░░
        ──────────────────────────────────────────────
        Auto-update                              (●)
        Restart when ready                       (●)
        Share games for training                 (●)
           12 games · 340 positions · 0 sent
        ──────────────────────────────────────────────
        ⤴  Open log
        ▣  Open program folder
        ⏻  Exit

The panel is a frameless Tk window: colour-keyed corners (real transparency on Windows), a
dark panel with a light top hairline, accent blue (the same #2f7df6 as the arrow), rounded
hover pills, switch toggles and a progress bar that redraws 4 times a second while the menu
is open.  Windows 11 rounds the window itself through DWM when available.

The menu CONTENT is a pure function (`menu_items(snapshot, contrib)`) -> the tests check
every state of the updater without a display.
"""
from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path
from typing import Callable

APP_NAME = "ChessVLM Lite"

# --------------------------------------------------------------------------- theme
# one accent colour (the arrow's blue), dark glass, a light hairline on top
THEME = {
    "key": "#0a0c10",          # colour-keyed corners (transparent on Windows)
    "panel": "#12161d",        # the glass itself
    "panel_hi": "#181e28",     # top of the panel (subtle gradient)
    "border": "#252d3a",
    "hairline": "#2f3a4b",
    "text": "#e9eef6",
    "muted": "#8a95a8",
    "hover": "#1b2331",
    "pressed": "#202a3a",
    "accent": "#2f7df6",
    "track": "#1c2330",
    "ok": "#3ddc84",
    "warn": "#f7a63b",
    "err": "#ff5f5f",
    "idle": "#5b6779",
}

DOT_BY_STATE = {
    "up_to_date": THEME["ok"], "idle": THEME["idle"], "checking": THEME["accent"],
    "available": THEME["accent"], "downloading": THEME["accent"],
    "verifying": THEME["accent"], "staged": THEME["warn"], "installing": THEME["warn"],
    "error": THEME["err"], "disabled": THEME["idle"],
}

# clicking these items closes the panel; the rest keep it open (you watch the progress)
CLOSE_ON_CLICK = frozenset({"exit", "log", "folder"})

_GLYPH = {"check": "\u21bb", "download": "\u2913", "restart": "\u25b6", "log": "\u25a4",
          "folder": "\u25a3", "exit": "\u23fb", "cloud": "\u2601", "reset": "\u21ba"}


# --------------------------------------------------------------------------- pure model
def fmt_bytes(n: float) -> str:
    n = float(n or 0)
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024.0 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} GB"


def fmt_duration(seconds: float) -> str:
    s = int(max(0, round(float(seconds or 0))))
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}:{s % 60:02d}"
    return f"{s // 3600}:{(s % 3600) // 60:02d}:{s % 60:02d}"


def fmt_speed(bytes_per_s: float) -> str:
    return f"{fmt_bytes(bytes_per_s)}/s"


def fmt_ago(ts: float | None) -> str:
    if not ts:
        return "never"
    d = max(0.0, time.time() - float(ts))
    if d < 60:
        return "just now"
    if d < 3600:
        return f"{int(d // 60)} min ago"
    return f"{int(d // 3600)} h ago"


def update_status_row(snap: dict) -> dict:
    """The one row that says what the updater is doing: title, subtitle, fraction 0..1."""
    st = str(snap.get("state") or "idle")
    latest = str(snap.get("latest") or "")
    prog = snap.get("progress") or {}
    err = str(snap.get("error") or "")
    if st == "checking":
        return {"title": "Checking for updates...", "sub": "", "frac": None}
    if st == "up_to_date":
        return {"title": "Up to date", "sub": f"v{snap.get('current', '')} · checked "
                                              f"{fmt_ago(snap.get('last_check'))}", "frac": None}
    if st == "available":
        return {"title": f"v{latest} is available", "sub": "press Download to get it",
                "frac": None}
    if st == "downloading":
        pct = float(prog.get("percent") or 0.0)
        total = prog.get("total") or 0
        done = prog.get("downloaded") or 0
        sub = f"{pct:.0f}% · {fmt_speed(prog.get('speed'))} · {fmt_duration(prog.get('eta'))} left"
        if total:
            sub += f" · {fmt_bytes(done)} / {fmt_bytes(total)}"
        return {"title": f"Downloading v{latest}", "sub": sub, "frac": pct / 100.0}
    if st == "verifying":
        return {"title": "Checking the archive...", "sub": "sha256", "frac": 1.0}
    if st == "staged":
        return {"title": f"v{latest} is ready", "sub": "restarting when no game is played",
                "frac": 1.0}
    if st == "installing":
        return {"title": "Restarting into the new version...", "sub": "", "frac": 1.0}
    if st == "error":
        return {"title": "Update failed", "sub": (err or "unknown error")[:64], "frac": None}
    if st == "disabled":
        return {"title": "Auto-update is off", "sub": "", "frac": None}
    return {"title": "Not checked yet", "sub": "", "frac": None}


def menu_items(snap: dict, contrib: dict | None = None) -> list[dict]:
    """The whole menu as data.  Each item: {id, kind, title, sub, glyph, enabled, value, frac,
    dot}.  Drawn by `GlassMenu`, checked by the tests."""
    st = str(snap.get("state") or "idle")
    row = update_status_row(snap)
    latest = snap.get("latest") or ""
    busy = st in ("checking", "downloading", "verifying", "installing")
    items: list[dict] = [
        {"id": "title", "kind": "header", "title": APP_NAME, "sub": f"v{snap.get('current', '')}",
         "dot": DOT_BY_STATE.get(st, THEME["idle"])},
        {"id": "status", "kind": "status", "title": row["title"], "sub": row["sub"],
         "frac": row["frac"], "dot": DOT_BY_STATE.get(st, THEME["idle"])},
    ]
    if row["frac"] is not None:
        items.append({"id": "progress", "kind": "progress", "frac": float(row["frac"]),
                      "title": f"{row['frac'] * 100:.0f}%"})

    can_install = bool(snap.get("can_install"))
    items.append({"id": "check", "kind": "action", "glyph": _GLYPH["check"],
                  "title": "Checking..." if busy else "Check for updates",
                  "enabled": not busy})
    if st == "available" and not snap.get("auto_download", True):
        items.append({"id": "download", "kind": "action", "glyph": _GLYPH["download"],
                      "title": f"Download v{latest}", "enabled": True})
    if st == "staged":
        items.append({"id": "restart", "kind": "action", "glyph": _GLYPH["restart"],
                      "title": f"Restart & install v{latest}", "enabled": can_install,
                      "accent": True})
    items.append({"id": "sep1", "kind": "separator"})

    items.append({"id": "auto_download", "kind": "toggle", "title": "Auto-update",
                  "sub": "download new versions in the background",
                  "value": bool(snap.get("auto_download", True)), "enabled": st != "disabled"})
    items.append({"id": "auto_restart", "kind": "toggle", "title": "Restart when ready",
                  "sub": "restart by itself when no game is on",
                  "value": bool(snap.get("auto_restart", True)), "enabled": st != "disabled"})

    c = contrib or {}
    items.append({"id": "contrib", "kind": "toggle", "title": "Share games for training",
                  "sub": _contrib_sub(c), "value": bool(c.get("enabled", False)),
                  "enabled": True})
    items.append({"id": "sep2", "kind": "separator"})
    items.append({"id": "log", "kind": "action", "glyph": _GLYPH["log"], "title": "Open log",
                  "enabled": True})
    items.append({"id": "folder", "kind": "action", "glyph": _GLYPH["folder"],
                  "title": "Open program folder", "enabled": True})
    items.append({"id": "exit", "kind": "action", "glyph": _GLYPH["exit"], "title": "Exit",
                  "enabled": True, "danger": True})
    return items


def _contrib_sub(c: dict) -> str:
    """One line under the contribution toggle: what this device has contributed."""
    if not c.get("enabled", False):
        return "off · your games stay on this PC"
    parts = []
    pending = int(c.get("pending_games") or 0)
    sent = int(c.get("sent_games") or 0)
    trained = int(c.get("trained_games") or 0)
    if pending:
        parts.append(f"{pending} new game{'s' if pending != 1 else ''}")
    if sent:
        parts.append(f"{sent} shared")
    if trained:
        parts.append(f"{trained} trained in")
    if not parts:
        parts.append("waiting for games")
    pos = int(c.get("pending_positions") or 0)
    if pos:
        parts.append(f"{pos} positions")
    return " · ".join(parts)


def menu_height(items: list[dict]) -> int:
    """Pixel height of the panel for the given items (pure: used by the tests)."""
    h = 10
    for it in items:
        k = it.get("kind")
        if k == "header":
            h += 46
        elif k == "status":
            h += 54
        elif k == "progress":
            h += 24
        elif k == "action":
            h += 40
        elif k == "toggle":
            h += 46
        elif k == "separator":
            h += 11
        else:
            h += 40
    return h + 8


# --------------------------------------------------------------------------- Tk panel
def _rr(cv, x0, y0, x1, y1, r, **kw):
    """Rounded rectangle on a Tk canvas (smoothed polygon)."""
    r = max(0.0, min(r, (x1 - x0) / 2.0, (y1 - y0) / 2.0))
    pts = [x0 + r, y0, x1 - r, y0, x1, y0, x1, y0 + r, x1, y1 - r, x1, y1, x1 - r, y1,
           x0 + r, y1, x0, y1, x0, y1 - r, x0, y0 + r, x0, y0]
    return cv.create_polygon(pts, smooth=True, **kw)


def _font(size: int = 10, weight: str = "normal"):
    fam = "Segoe UI" if os.name == "nt" else "Helvetica"
    return (fam, size, weight)


class GlassMenu:
    """The frameless glass panel.  `model` returns the items, `actions` maps ids to callables
    (a toggle's action gets the new value).  Never raises into the caller."""

    WIDTH = 356
    PAD = 14
    # v3.22.1: the panel may never get the keyboard focus (an override-redirect window of a
    # background process), so FocusOut alone cannot dismiss it - when the pointer has been
    # away from the panel for this long the panel closes itself
    OUT_CLOSE_S = 4.0

    def __init__(self, model: Callable[[], list[dict]], actions: dict[str, Callable], *,
                 log: Callable[[str], None] = print, master=None):
        self.model = model
        self.actions = dict(actions or {})
        self.log = log
        # v3.22.1: the Tk root of the overlay (main thread).  When it is set the panel is a
        # Toplevel of that root and must be built from the thread that owns it - a second
        # `tk.Tk()` in a worker thread is what kept the menu from appearing in the frozen exe.
        self.master = master
        self.root = None
        self.cv = None
        self._rows: list[tuple[dict, int, int]] = []
        self._hover: str | None = None
        self._closed = False
        self._opened_at = 0.0
        self._outside_since = 0.0
        self._after_id = None
        self._height = 0

    # ------------------------------------------------------------------ show
    def show_at(self, x: int = 100, y: int = 100) -> None:
        """Show the panel at (x, y).

        With `master` set this runs on the thread that owns that Tk root (the overlay's
        main loop) and returns at once - the panel is a Toplevel, the main loop drives it.
        Without `master` the panel creates its own Tk and blocks in `mainloop()`.
        """
        import tkinter as tk
        items = self._items()
        w, h = self.WIDTH, menu_height(items)
        self._height = h
        standalone = self.master is None
        root = tk.Tk() if standalone else tk.Toplevel(self.master)
        self.root = root
        root.withdraw()
        root.overrideredirect(True)
        root.configure(bg=THEME["key"])
        try:
            root.attributes("-topmost", True)
        except Exception:  # noqa: BLE001
            pass
        if os.name == "nt":
            try:
                root.wm_attributes("-transparentcolor", THEME["key"])
            except Exception:  # noqa: BLE001
                pass
        cv = tk.Canvas(root, width=w, height=h, bg=THEME["key"], highlightthickness=0, bd=0)
        cv.pack()
        self.cv = cv
        try:
            sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        except Exception:  # noqa: BLE001
            sw, sh = 1920, 1080
        px = max(8, min(int(x) - w + 26, sw - w - 8))
        py = max(8, min(int(y) - 12, sh - h - 56))
        root.geometry(f"{w}x{h}+{px}+{py}")
        root.deiconify()
        root.lift()
        if standalone:
            # only the standalone panel needs the keyboard: the Toplevel path must not take
            # the focus away from the game (the browser would think the player left)
            try:
                root.focus_force()
            except Exception:  # noqa: BLE001
                pass
        self._opened_at = time.time()
        self._outside_since = 0.0
        cv.bind("<Button-1>", self._on_click)
        cv.bind("<Motion>", self._on_move)
        cv.bind("<Leave>", lambda _e: self._set_hover(None))
        root.bind("<Escape>", lambda _e: self.close())
        root.bind("<FocusOut>", self._on_focus_out)
        self._draw()
        self._round_window()
        self._schedule()
        if not standalone:
            return                     # the overlay's main loop drives the panel (v3.22.1)
        try:
            root.mainloop()
        except Exception as e:  # noqa: BLE001
            self.log(f"[tray] menu loop: {e}")
        finally:
            self._closed = True
            try:
                root.destroy()
            except Exception:  # noqa: BLE001
                pass
            self.root = None
            self.cv = None

    def _items(self) -> list[dict]:
        try:
            return list(self.model() or [])
        except Exception as e:  # noqa: BLE001 - a broken model draws an empty panel
            self.log(f"[tray] menu model: {e}")
            return [{"id": "title", "kind": "header", "title": APP_NAME, "sub": "",
                     "dot": THEME["idle"]}]

    def close(self) -> None:
        """Hide the panel.  A Toplevel is destroyed (the main loop keeps running); our own
        Tk root only leaves `mainloop()` - `show_at` destroys it afterwards."""
        if self._closed:
            return
        self._closed = True
        root = self.root
        if root is None:
            return
        try:
            if self.master is not None:
                root.destroy()
                self.root = None
                self.cv = None
            else:
                root.quit()
        except Exception:  # noqa: BLE001
            pass

    def _round_window(self) -> None:
        """Windows 11: let DWM round the window corners (soft fallback: nothing happens)."""
        if os.name != "nt" or self.root is None:
            return
        try:
            import ctypes
            hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id()) or self.root.winfo_id()
            pref = ctypes.c_int(2)             # DWMWCP_ROUND
            ctypes.windll.dwmapi.DwmSetWindowAttribute(
                ctypes.c_void_p(hwnd), ctypes.c_uint(33), ctypes.byref(pref),
                ctypes.sizeof(pref))
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------ drawing
    def _schedule(self) -> None:
        if self._closed or self.root is None:
            return
        try:
            self._after_id = self.root.after(250, self._tick)
        except Exception:  # noqa: BLE001
            self._after_id = None

    def _tick(self) -> None:
        if self._closed or self.root is None:
            return
        try:
            self._draw()
        except Exception:  # noqa: BLE001
            pass
        if self._pointer_gone_too_long():
            self.close()
            return
        self._schedule()

    def _pointer_inside(self) -> bool:
        """Is the mouse over the panel?  True when it cannot be told (never closes by itself)."""
        root = self.root
        if root is None:
            return True
        try:
            cx, cy = cursor_pos()
            x0, y0 = root.winfo_rootx(), root.winfo_rooty()
            return (x0 - 2 <= cx <= x0 + root.winfo_width() + 2
                    and y0 - 2 <= cy <= y0 + root.winfo_height() + 2)
        except Exception:  # noqa: BLE001
            return True

    def _pointer_gone_too_long(self) -> bool:
        """True once the pointer has stayed outside the panel for `OUT_CLOSE_S` seconds."""
        try:
            if self._pointer_inside():
                self._outside_since = 0.0
                return False
            now = time.time()
            if not self._outside_since:
                self._outside_since = now
                return False
            return (now - self._outside_since) >= self.OUT_CLOSE_S
        except Exception:  # noqa: BLE001
            return False

    def _draw(self) -> None:
        cv = self.cv
        if cv is None:
            return
        items = self._items()
        h = self._height or menu_height(items)
        cv.delete("all")
        w = self.WIDTH
        # the glass panel + its top hairline
        _rr(cv, 1, 1, w - 1, h - 1, 16, fill=THEME["panel"], outline=THEME["border"], width=1)
        _rr(cv, 2, 2, w - 2, 13, 11, fill=THEME["panel_hi"], outline="")
        cv.create_line(18, 2, w - 18, 2, fill=THEME["hairline"])

        y = 8
        self._rows = []
        for it in items:
            k = it.get("kind")
            iid = str(it.get("id"))
            if k == "header":
                rh = 46
                self._draw_header(cv, it, y, rh)
            elif k == "status":
                rh = 54
                self._draw_status(cv, it, y, rh)
            elif k == "progress":
                rh = 24
                self._draw_progress(cv, it, y, rh)
            elif k == "action":
                rh = 40
                self._draw_action(cv, it, y, rh)
            elif k == "toggle":
                rh = 46
                self._draw_toggle(cv, it, y, rh)
            elif k == "separator":
                rh = 11
                cv.create_line(self.PAD, y + 5, w - self.PAD, y + 5, fill=THEME["border"])
            else:
                rh = 40
            self._rows.append((it, y, y + rh))
            y += rh

    def _hover_bg(self, cv, iid: str, x0: int, y0: int, x1: int, y1: int, enabled: bool):
        if not enabled:
            return
        if self._hover == iid:
            _rr(cv, x0, y0, x1, y1, 10, fill=THEME["hover"], outline="")

    def _draw_header(self, cv, it: dict, y: int, rh: int) -> None:
        w = self.WIDTH
        dot = str(it.get("dot") or THEME["idle"])
        cv.create_oval(self.PAD, y + 16, self.PAD + 10, y + 26, fill=dot, outline="")
        cv.create_text(self.PAD + 18, y + 21, text=str(it.get("title", "")), anchor="w",
                       fill=THEME["text"], font=_font(12, "bold"))
        cv.create_text(w - self.PAD, y + 21, text=str(it.get("sub", "")), anchor="e",
                       fill=THEME["muted"], font=_font(9))

    def _draw_status(self, cv, it: dict, y: int, rh: int) -> None:
        cv.create_text(self.PAD, y + 9, text=str(it.get("title", "")), anchor="nv",
                       fill=THEME["text"], font=_font(10, "bold"), width=w2(self.WIDTH))
        sub = str(it.get("sub") or "")
        if sub:
            cv.create_text(self.PAD, y + 28, text=sub, anchor="nv", fill=THEME["muted"],
                           font=_font(9), width=w2(self.WIDTH))

    def _draw_progress(self, cv, it: dict, y: int, rh: int) -> None:
        w = self.WIDTH
        frac = max(0.0, min(1.0, float(it.get("frac") or 0.0)))
        x0, x1 = self.PAD, w - self.PAD
        _rr(cv, x0, y + 4, x1, y + 14, 5, fill=THEME["track"], outline="")
        if frac > 0.0:
            fill_x = x0 + max(10.0, (x1 - x0) * frac)
            _rr(cv, x0, y + 4, fill_x, y + 14, 5, fill=THEME["accent"], outline="")
        cv.create_text(x1, y + 20, text=str(it.get("title", "")), anchor="e",
                       fill=THEME["muted"], font=_font(8))

    def _draw_action(self, cv, it: dict, y: int, rh: int) -> None:
        w = self.WIDTH
        iid = str(it.get("id"))
        enabled = bool(it.get("enabled", True))
        self._hover_bg(cv, iid, self.PAD - 6, y + 2, w - self.PAD + 6, y + rh - 2, enabled)
        col = THEME["text"] if enabled else THEME["muted"]
        if it.get("accent") and enabled:
            col = THEME["accent"]
        if it.get("danger") and enabled:
            col = THEME["err"]
        cv.create_text(self.PAD + 4, y + rh // 2, text=str(it.get("glyph", "")), anchor="w",
                       fill=col, font=_font(11))
        cv.create_text(self.PAD + 26, y + rh // 2, text=str(it.get("title", "")), anchor="w",
                       fill=col, font=_font(10))

    def _draw_toggle(self, cv, it: dict, y: int, rh: int) -> None:
        w = self.WIDTH
        iid = str(it.get("id"))
        enabled = bool(it.get("enabled", True))
        self._hover_bg(cv, iid, self.PAD - 6, y + 2, w - self.PAD + 6, y + rh - 2, enabled)
        col = THEME["text"] if enabled else THEME["muted"]
        cv.create_text(self.PAD + 4, y + 10, text=str(it.get("title", "")), anchor="nw",
                       fill=col, font=_font(10))
        sub = str(it.get("sub") or "")
        if sub:
            cv.create_text(self.PAD + 4, y + 27, text=sub[:52], anchor="nw",
                           fill=THEME["muted"], font=_font(8))
        val = bool(it.get("value", False))
        tx1 = w - self.PAD
        tx0 = tx1 - 38
        ty0, ty1 = y + 12, y + 32
        _rr(cv, tx0, ty0, tx1, ty1, 10, fill=(THEME["accent"] if val else THEME["track"]),
            outline="")
        kx = (tx1 - 10) if val else (tx0 + 10)
        cv.create_oval(kx - 7, ty0 + 3, kx + 7, ty1 - 3, fill="#ffffff", outline="")

    # ------------------------------------------------------------------ input
    def _row_at(self, y: int):
        for it, y0, y1 in self._rows:
            if y0 <= y < y1:
                return it
        return None

    def _set_hover(self, iid: str | None) -> None:
        if iid != self._hover:
            self._hover = iid
            try:
                self._draw()
            except Exception:  # noqa: BLE001
                pass

    def _on_move(self, ev) -> None:
        it = self._row_at(int(ev.y))
        iid = str(it.get("id")) if it else None
        if it is not None and it.get("kind") not in ("action", "toggle"):
            iid = None
        self._set_hover(iid)

    def _on_focus_out(self, ev=None) -> None:
        # Tk bindtags send the events of the canvas to the toplevel binding as well: a
        # FocusOut that comes from our own child is not the panel losing the focus (v3.22.1)
        if ev is not None and getattr(ev, "widget", None) not in (None, self.root):
            return
        # ignore the focus events of the first moments (the window is still settling)
        if time.time() - self._opened_at < 0.35:
            return
        self.close()

    def _on_click(self, ev) -> None:
        it = self._row_at(int(ev.y))
        if it is None:
            return
        iid = str(it.get("id"))
        kind = it.get("kind")
        if kind not in ("action", "toggle"):
            return
        if not it.get("enabled", True):
            return
        try:
            if kind == "toggle":
                cb = self.actions.get(iid)
                if cb is not None:
                    cb(not bool(it.get("value", False)))
                self._draw()
                return
            cb = self.actions.get(iid)
            if cb is not None:
                cb()
            if iid in CLOSE_ON_CLICK:
                self.close()
            else:
                self._draw()
        except Exception as e:  # noqa: BLE001
            self.log(f"[tray] {iid}: {e}")


def w2(width: int) -> int:
    """Text wrap width inside the panel."""
    return int(width) - 2 * GlassMenu.PAD


# --------------------------------------------------------------------------- tray icon
def icon_file(kind: str = "ico") -> Path | None:
    """Where chessvlm.ico / chessvlm.png lives (frozen build or source tree)."""
    names = ["chessvlm.ico"] if kind == "ico" else ["chessvlm.png"]
    cands: list[Path] = []
    base = getattr(sys, "_MEIPASS", None)
    if base:
        cands += [Path(base) / "assets" / n for n in names]
        cands += [Path(base) / n for n in names]
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).parent
        cands += [exe_dir / n for n in names]
        cands += [exe_dir / "assets" / n for n in names]
    here = Path(__file__).resolve().parent.parent
    cands += [here / "assets" / n for n in names]
    for p in cands:
        try:
            if p.is_file():
                return p
        except OSError:
            continue
    return None


def tray_image(size: int = 64):
    """The tray image: the app icon from disk, or a drawn blue square."""
    p = icon_file("png") or icon_file("ico")
    try:
        from PIL import Image
        if p is not None:
            im = Image.open(p)
            im.load()
            return im.convert("RGBA").resize((size, size), Image.LANCZOS)
    except Exception:  # noqa: BLE001
        pass
    from PIL import Image, ImageDraw
    im = Image.new("RGBA", (size, size), (31, 92, 208, 255))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, size - 1, size - 1], radius=int(size * 0.22),
                        fill=(47, 125, 246, 255))
    d.rectangle([size * 0.30, size * 0.24, size * 0.70, size * 0.76], fill=(255, 255, 255, 255))
    return im


def cursor_pos() -> tuple[int, int]:
    """The mouse position in screen pixels (Windows; (200, 200) elsewhere)."""
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class POINT(ctypes.Structure):
                _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]

            pt = POINT()
            if ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
                return int(pt.x), int(pt.y)
        except Exception:  # noqa: BLE001
            pass
    return 200, 200


class TrayLite:
    """The tray icon: left click opens the glass menu, right click the native mini menu.

    `model()` returns the menu items, `actions` maps item ids to callables (the menu binds
    them to clicks).  Never raises: without pystray the app simply runs without a tray.
    """

    def __init__(self, version: str, *, model: Callable[[], list[dict]],
                 actions: dict[str, Callable], tooltip: str | None = None,
                 log: Callable[[str], None] = print, root=None,
                 on_open: Callable[[], None] | None = None):
        self.version = str(version)
        self.model = model
        self.actions = dict(actions or {})
        self.tooltip = tooltip or f"{APP_NAME} {version}"
        self.log = log
        # v3.24.1: what a click on the tray icon opens.  With `on_open` set the tray shows
        # the launcher window (Play / Update / Train engine) instead of the glass menu -
        # the same window the exe opens at startup.  The glass menu stays as the fallback.
        self.on_open = on_open
        # v3.22.1: the overlay's Tk root (created and driven by the main thread).  The panel
        # is its Toplevel, so it is built from the main loop instead of a second Tk in a
        # worker thread - that is what made the menu silently dead in v3.22.0.
        self.root = root
        self._icon = None
        self.active = False
        self._menu: GlassMenu | None = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ menu
    def show_menu(self) -> bool:
        """Open the launcher window (v3.24.1) or, without one, the glass panel at the cursor."""
        if os.environ.get("CHESSVLM_NO_MENU"):
            return False
        if self.on_open is not None:
            self.show_window()
            return True
        x, y = cursor_pos()
        if self.root is not None:
            # `after` is the one cross-thread call Tkinter supports while the main loop is
            # running: the callback itself runs on the main thread
            threading.Thread(target=self._post_open, args=(x, y), daemon=True,
                             name="chessvlm-lite-menu-post").start()
            return True
        t = threading.Thread(target=self._menu_thread, args=(x, y), name="chessvlm-lite-menu",
                             daemon=True)
        t.start()
        return True

    # ------------------------------------------------------------------ the launcher window
    def show_window(self) -> bool:
        """Ask the main loop to open the launcher window (`on_open`), v3.24.1."""
        if self.on_open is None:
            return False
        if self.root is not None:
            threading.Thread(target=self._post_window, daemon=True,
                             name="chessvlm-lite-window-post").start()
        else:
            threading.Thread(target=self._open_window, daemon=True,
                             name="chessvlm-lite-window").start()
        return True

    def _post_window(self) -> None:
        """`root.after` is the one cross-thread call Tkinter allows: the callback runs on
        the main loop thread, where the Toplevel may be built."""
        root = self.root
        try:
            root.after(0, self._open_window)
        except Exception as e:  # noqa: BLE001
            self.log(f"[tray] window post: {e}")

    def _open_window(self) -> None:
        """Build the launcher window on the main thread.  Never raises."""
        cb = self.on_open
        if cb is None:
            return
        try:
            cb()
        except Exception as e:  # noqa: BLE001
            self.log(f"[tray] window: {e}")

    def _post_open(self, x: int, y: int) -> None:
        """Ask the main loop to open the panel (runs on a short-lived thread)."""
        root = self.root
        try:
            root.after(0, lambda: self._open_panel(x, y))
        except Exception as e:  # noqa: BLE001
            self.log(f"[tray] menu post: {e}")
            self._menu_thread(x, y)          # last resort: our own Tk

    def _open_panel(self, x: int, y: int) -> None:
        """Build the panel on the main thread (scheduled with `root.after`)."""
        old = self._menu
        if old is not None:
            try:
                old.close()
            except Exception:  # noqa: BLE001
                pass
        menu = GlassMenu(self.model, self._menu_actions(), log=self.log, master=self.root)
        self._menu = menu
        try:
            menu.show_at(x, y)
        except Exception as e:  # noqa: BLE001
            self.log(f"[tray] menu: {e}")
            self._menu = None

    def _menu_thread(self, x: int, y: int) -> None:
        try:
            menu = GlassMenu(self.model, self._menu_actions(), log=self.log)
            self._menu = menu
            menu.show_at(x, y)
        except Exception as e:  # noqa: BLE001
            self.log(f"[tray] menu: {e}")
        finally:
            self._menu = None

    def _menu_actions(self) -> dict[str, Callable]:
        """The actions the panel binds: same ids as `menu_items` (+ the toggle values)."""
        acts: dict[str, Callable] = {}
        for k, cb in self.actions.items():
            acts[k] = cb
        return acts

    # ------------------------------------------------------------------ tray
    def start(self) -> bool:
        """Create the tray icon (its own thread).  Returns True when the icon is up."""
        if sys.platform != "win32":
            self.log("[tray] the tray icon is Windows-only")
            return False
        if os.environ.get("CHESSVLM_NO_TRAY"):
            self.log("[tray] disabled by CHESSVLM_NO_TRAY")
            return False
        with self._lock:
            if self.active:
                return True
            try:
                import pystray
            except Exception as e:  # noqa: BLE001
                self.log(f"[tray] pystray is not installed ({e})")
                return False
            try:
                menu = pystray.Menu(
                    pystray.MenuItem("Open ChessVLM Lite", self._on_open, default=True),
                    pystray.MenuItem("Exit", self._on_exit),
                )
                self._icon = pystray.Icon("ChessVLM-Lite", tray_image(64), self.tooltip, menu)
                self._icon.run_detached()
                self.active = True
            except Exception as e:  # noqa: BLE001
                self.log(f"[tray] tray icon unavailable: {e}")
                self._icon = None
                self.active = False
                return False
        self.log("[tray] icon is up: left click -> the menu")
        return True

    def _on_open(self, _icon=None, _item=None) -> None:
        self.show_menu()

    def _on_exit(self, _icon=None, _item=None) -> None:
        cb = self.actions.get("exit")
        if cb is not None:
            try:
                cb()
            except Exception as e:  # noqa: BLE001
                self.log(f"[tray] exit: {e}")

    def set_tooltip(self, text: str) -> None:
        self.tooltip = str(text)
        icon = self._icon
        if icon is not None:
            try:
                icon.title = self.tooltip
            except Exception:  # noqa: BLE001
                pass

    def notify(self, message: str, title: str | None = None) -> bool:
        icon = self._icon
        if not self.active or icon is None:
            return False
        try:
            icon.notify(message, title or self.tooltip)
            return True
        except Exception:  # noqa: BLE001
            return False

    def stop(self) -> None:
        with self._lock:
            icon, self._icon = self._icon, None
            self.active = False
        if icon is not None:
            try:
                icon.stop()
            except Exception:  # noqa: BLE001
                pass
        menu = self._menu
        if menu is not None:
            menu.close()
