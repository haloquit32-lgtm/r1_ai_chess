"""v3.23.0-lite: the launcher window - Play, and Update when a new version is out.

The window opens when the exe starts (before the overlay is created) and holds nothing but:

    ┌──────────────────────────────────────────┐
    │  ▣  ChessVLM Lite                 v3.23  │
    │     evaluation bar & best move           │
    │                                          │
    │        You have the latest version       │
    │                                          │
    │  ┌────────────────────────────────────┐  │
    │  │              ▶  Play               │  │
    │  └────────────────────────────────────┘  │
    │  ┌────────────────────────────────────┐  │
    │  │        Update to v3.23.1           │  │   (only when an update is out)
    │  └────────────────────────────────────┘  │
    └──────────────────────────────────────────┘

While the update downloads the update slot becomes a progress block: the title row
("Downloading v3.23.1 ... 43%"), the rounded track with the filling segment and a moving
sheen, and the line "1.2 MB/s · 0:42 left · 19.1 / 43.9 MB".  When the archive is staged the
slot becomes "Restart & install v3.23.1".

Look (Raycast-like: a near-black canvas, one accent colour, one axis of light):
  * frameless window, colour-keyed rounded corners (real transparency on Windows);
  * a dark card `#0d1117` with a 1 px border and a soft top hairline;
  * one accent - the arrow's blue `#2f7df6` - used for the Play button and the progress;
  * a soft outer glow under the Play button, hover/press states, a drag handle (the header).

The CONTENT is a pure function (`launcher_state(snapshot)`) -> the tests check every state of
the updater without a display.
"""
from __future__ import annotations

import os
import sys
import time
from typing import Callable

from .tray_lite import fmt_bytes, fmt_duration, fmt_speed

APP_NAME = "ChessVLM Lite"

# --------------------------------------------------------------------------- theme
PALETTE = {
    "key": "#05070a",          # colour-keyed corners (transparent on Windows)
    "card": "#0d1117",         # the card itself
    "card_hi": "#141b26",      # the header band (one axis of light: brighter at the top)
    "border": "#1d2532",
    "hairline": "#2a3444",
    "text": "#eef3fb",
    "muted": "#7f8ba0",
    "accent": "#2f7df6",
    "accent_hi": "#4f95ff",
    "accent_lo": "#1f63e0",
    "accent_press": "#1a54c4",
    "btn": "#151c28",          # the secondary button
    "btn_hover": "#1c2637",
    "btn_border": "#2b3a52",
    "track": "#1a2230",
    "ok": "#3ddc84",
    "warn": "#f7a63b",
    "err": "#ff5f5f",
    "idle": "#5b6779",
}

DOT_BY_STATE = {
    "up_to_date": PALETTE["ok"], "idle": PALETTE["idle"], "checking": PALETTE["accent"],
    "available": PALETTE["accent"], "downloading": PALETTE["accent"],
    "verifying": PALETTE["accent"], "staged": PALETTE["warn"], "installing": PALETTE["warn"],
    "error": PALETTE["err"], "disabled": PALETTE["idle"],
}

# layout (px)
WIDTH = 420
HEIGHT = 372
PAD = 28
HEADER_H = 96
PLAY_RECT = (PAD, 132, WIDTH - PAD, 204)         # x0, y0, x1, y1
SLOT_RECT = (PAD, 218, WIDTH - PAD, 270)         # the update button / the progress block
PROGRESS_BAR_Y = (246, 258)                      # the rounded track inside the slot
# v3.24: the training slot (the "Train engine" button / its progress block) and the caption
TRAIN_RECT = (PAD, 286, WIDTH - PAD, 336)
TRAIN_BAR_Y = (312, 324)
CAPTION_Y = 352
CLOSE_RECT = (WIDTH - 46, 20, WIDTH - 20, 46)


# --------------------------------------------------------------------------- pure model
def _status_line(snap: dict) -> str:
    st = str(snap.get("state") or "idle")
    latest = str(snap.get("latest") or "")
    err = str(snap.get("error") or "")
    if st == "checking":
        return "Checking for updates..."
    if st == "up_to_date":
        return "You have the latest version"
    if st == "available":
        return f"Version {latest} is available"
    if st == "downloading":
        return f"Downloading v{latest}"
    if st == "verifying":
        return f"Checking v{latest}..."
    if st == "staged":
        return f"v{latest} is ready to install"
    if st == "installing":
        return "Restarting into the new version..."
    if st == "error":
        return ("Update failed: " + err[:48]) if err else "Update failed"
    return ""


def _train_caption(t: dict) -> str:
    """The one line under the Train button: what the pool has and what this PC learned."""
    st = str(t.get("state") or "")
    if st == "done":
        vb, va = t.get("val_before"), t.get("val_after")
        line = f"Trained on {int(t.get('games') or 0)} games \u00b7 {int(t.get('positions') or 0)} positions"
        if vb is not None and va is not None:
            line += f" \u00b7 val {float(vb):.3f} \u2192 {float(va):.3f}"
        return line
    if st == "empty":
        return "No new games to train on right now"
    if st == "error":
        return ("Training failed: " + str(t.get("error") or ""))[:64]
    parts: list[str] = []
    if not bool(t.get("pool", True)):
        parts.append("no shared pool \u00b7 this PC's games only")
    left = int(t.get("left") or 0)
    learned = int(t.get("learned") or 0)
    if left:
        parts.append(f"{left} new games for you in the pool")
    if learned:
        parts.append(f"you learned {learned}")
    return " \u00b7 ".join(parts) or "The shared pool - the same games for everyone, never twice"


def launcher_state(snap: dict | None, train: dict | None = None) -> dict:
    """Everything the launcher draws, as data (pure: no Tk, the tests check every state).

    Returns {state, version, latest, status, dot, play, update, progress, train,
    train_progress, pool_line}:
      play      - the label of the big button (always there);
      update    - the label of the slot button ("Update to vX" / "Restart & install vX") or
                  None when the slot is empty / holds the progress block;
      progress  - {frac: 0..1, percent: int, line: str} while downloading, else None;
      train     - the label of the Train button ("Train engine") or None when there is no
                  shared pool / the training is running (v3.24);
      train_progress - {frac, percent, title, line} while the engine is being trained;
      pool_line - the caption under the Train button.
    """
    snap = snap or {}
    st = str(snap.get("state") or "idle")
    latest = str(snap.get("latest") or "")
    prog = snap.get("progress") or {}
    out: dict = {
        "state": st,
        "version": str(snap.get("current") or ""),
        "latest": latest,
        "status": _status_line(snap),
        "dot": DOT_BY_STATE.get(st, PALETTE["idle"]),
        "play": "Play",
        "update": None,
        "progress": None,
        "train": None,
        "train_progress": None,
        "pool_line": "",
    }
    # v3.24 / v3.24.1: the training slot - always there when a training job was given
    if train is not None:
        tst = str(train.get("state") or "")
        out["pool_line"] = _train_caption(train)
        if tst in ("pulling", "training"):
            frac = max(0.0, min(1.0, float(train.get("frac") or 0.0)))
            out["train_progress"] = {"frac": frac, "percent": int(round(frac * 100.0)),
                                     "title": str(train.get("title") or ""),
                                     "line": str(train.get("line") or "")}
        else:
            out["train"] = "Train engine"
    if st == "available" and latest:
        out["update"] = f"Update to v{latest}"
    elif st == "staged" and latest:
        out["update"] = f"Restart & install v{latest}"
    elif st == "installing":
        out["update"] = "Restarting..."
    elif st == "downloading":
        pct = float(prog.get("percent") or 0.0)
        total = prog.get("total") or 0
        done = prog.get("downloaded") or 0
        line = f"{fmt_speed(prog.get('speed'))} · {fmt_duration(prog.get('eta'))} left"
        if total:
            line += f" · {fmt_bytes(done)} / {fmt_bytes(total)}"
        out["progress"] = {"frac": max(0.0, min(1.0, pct / 100.0)), "percent": int(round(pct)),
                           "line": line}
    elif st == "verifying":
        out["progress"] = {"frac": 1.0, "percent": 100, "line": "verifying the archive (sha256)"}
    return out


# --------------------------------------------------------------------------- drawing helpers
def _rr(cv, x0, y0, x1, y1, r, **kw):
    """Rounded rectangle on a Tk canvas (smoothed polygon, the same trick as tray_lite)."""
    r = max(0.0, min(float(r), (x1 - x0) / 2.0, (y1 - y0) / 2.0))
    pts = [x0 + r, y0, x1 - r, y0, x1, y0, x1, y0 + r, x1, y1 - r, x1, y1, x1 - r, y1,
           x0 + r, y1, x0, y1, x0, y1 - r, x0, y0 + r, x0, y0]
    return cv.create_polygon(pts, smooth=True, **kw)


def _font(size: int = 10, weight: str = "normal"):
    fam = "Segoe UI" if os.name == "nt" else "Helvetica"
    return (fam, size, weight)


def _inside(rect, x: float, y: float) -> bool:
    return rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3]


class LauncherWindow:
    """The window that opens when the exe starts.

    `manager` is an `updater_lite.UpdateManager` (or None): the launcher only reads
    `manager.snapshot()` and calls `download_now()` / `install_and_restart()` on a click.
    `show()` blocks in the Tk main loop and returns "play" or "quit".
    """

    def __init__(self, version: str, *, manager=None, trainer=None, master=None,
                 log: Callable[[str], None] = print):
        self.version = str(version)
        self.manager = manager
        # v3.24: the "Train engine" job (boardvlm.train_lite.EngineTrainer) or None
        self.trainer = trainer
        # v3.24.1: the overlay's Tk root.  With it the window is a Toplevel of that root
        # (the tray opens it while the app is already running) - no second Tk, no mainloop.
        self.master = master
        self.log = log
        self.root = None
        self.cv = None
        self._view: dict = launcher_state(None)
        self._sig: tuple | None = None
        self._hover: str | None = None
        self._pressed: str | None = None
        self._result: str = "quit"
        self._closed = False
        self._after_id = None
        self._drag = None                    # (dx, dy) while the header is being dragged
        self._opened_at = 0.0
        self._hit: dict[str, tuple[int, int, int, int]] = {}

    # ------------------------------------------------------------------ lifecycle
    def show(self) -> str:
        """Open the window and wait for Play / the close button.  Returns "play" or "quit".

        v3.24.1: with `master` set the window is a Toplevel of the overlay's Tk root and
        `show()` returns at once ("open") - the overlay's main loop drives it.
        """
        import tkinter as tk
        standalone = self.master is None
        root = tk.Tk() if standalone else tk.Toplevel(self.master)
        self.root = root
        root.withdraw()
        root.title(APP_NAME)
        root.overrideredirect(True)
        root.configure(bg=PALETTE["key"])
        try:
            root.attributes("-topmost", True)
        except Exception:  # noqa: BLE001
            pass
        if os.name == "nt":
            try:
                root.wm_attributes("-transparentcolor", PALETTE["key"])
            except Exception:  # noqa: BLE001
                pass
        cv = tk.Canvas(root, width=WIDTH, height=HEIGHT, bg=PALETTE["key"],
                       highlightthickness=0, bd=0)
        cv.pack()
        self.cv = cv
        try:
            sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        except Exception:  # noqa: BLE001
            sw, sh = 1920, 1080
        px = max(0, (sw - WIDTH) // 2)
        py = max(0, (sh - HEIGHT) // 2)
        root.geometry(f"{WIDTH}x{HEIGHT}+{px}+{py}")
        root.deiconify()
        root.lift()
        if standalone:
            # only the startup window takes the keyboard: the tray window must not make
            # the game think the player left the page
            try:
                root.focus_force()
            except Exception:  # noqa: BLE001
                pass
        self._opened_at = time.time()
        cv.bind("<Button-1>", self._on_press)
        cv.bind("<ButtonRelease-1>", self._on_release)
        cv.bind("<Motion>", self._on_move)
        cv.bind("<B1-Motion>", self._on_drag)
        cv.bind("<Leave>", lambda _e: self._set_hover(None))
        root.bind("<Escape>", lambda _e: self._close("quit"))
        root.bind("<Return>", lambda _e: self._click_play())
        root.protocol("WM_DELETE_WINDOW", lambda: self._close("quit"))
        self._round_window()
        self._draw()
        self._schedule()
        if not standalone:
            return "open"                    # the overlay's main loop drives the window
        try:
            root.mainloop()
        except Exception as e:  # noqa: BLE001
            self.log(f"[launcher] loop: {e}")
        finally:
            self._closed = True
            try:
                root.destroy()
            except Exception:  # noqa: BLE001
                pass
            self.root = None
            self.cv = None
        return self._result

    def close(self) -> None:
        """Stop the main loop from anywhere (the updater, a test)."""
        if self._closed:
            return
        self._closed = True
        root = self.root
        if root is None:
            return
        if self.master is not None:
            # a Toplevel of the overlay's root: destroying it must not quit that main loop
            try:
                root.destroy()
            except Exception:  # noqa: BLE001
                pass
            self.root = None
            self.cv = None
            return
        try:
            root.quit()
        except Exception:  # noqa: BLE001
            pass

    def _close(self, result: str) -> None:
        self._result = result
        self.close()

    def _round_window(self) -> None:
        """Windows 11: let DWM round the corners (soft fallback: nothing happens)."""
        if os.name != "nt" or self.root is None:
            return
        try:
            import ctypes
            hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id()) or self.root.winfo_id()
            pref = ctypes.c_int(2)                      # DWMWCP_ROUND
            ctypes.windll.dwmapi.DwmSetWindowAttribute(
                ctypes.c_void_p(hwnd), ctypes.c_uint(33), ctypes.byref(pref),
                ctypes.sizeof(pref))
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------ the state
    def _snapshot(self) -> dict:
        if self.manager is None:
            return {}
        try:
            return dict(self.manager.snapshot() or {})
        except Exception as e:  # noqa: BLE001 - a broken updater must not break the window
            self.log(f"[launcher] snapshot: {e}")
            return {}

    def _train_snapshot(self) -> dict | None:
        """The training job's state, or None when the window has no trainer (v3.24)."""
        if self.trainer is None:
            return None
        try:
            return dict(self.trainer.snapshot() or {})
        except Exception as e:  # noqa: BLE001 - a broken job must not break the window
            self.log(f"[launcher] train snapshot: {e}")
            return {}

    def _schedule(self) -> None:
        if self._closed or self.root is None:
            return
        try:
            # 60 ms while something is moving (the download / the training), 200 ms otherwise
            moving = bool(self._view.get("progress") or self._view.get("train_progress"))
            self._after_id = self.root.after(60 if moving else 200, self._tick)
        except Exception:  # noqa: BLE001
            self._after_id = None

    def _tick(self) -> None:
        if self._closed or self.root is None:
            return
        try:
            view = launcher_state(self._snapshot(), self._train_snapshot())
            tp = view.get("train_progress") or {}
            sig = (view["state"], view["status"], view["update"], view["version"],
                   view["latest"], (view.get("progress") or {}).get("percent"),
                   view.get("train"), tp.get("percent"), tp.get("title"), view.get("pool_line"))
            if sig != self._sig or view.get("progress") or view.get("train_progress"):
                self._view = view
                self._sig = sig
                self._draw()                      # the sheen moves every frame while downloading
        except Exception:  # noqa: BLE001
            pass
        self._schedule()

    # ------------------------------------------------------------------ drawing
    def _draw(self) -> None:
        cv = self.cv
        if cv is None:
            return
        view = self._view
        cv.delete("all")
        self._hit = {}

        # the card + the header band (one axis of light) + the top hairline
        _rr(cv, 0, 0, WIDTH, HEIGHT, 20, fill=PALETTE["card"], outline=PALETTE["border"],
            width=1)
        _rr(cv, 1, 1, WIDTH - 1, HEADER_H, 19, fill=PALETTE["card_hi"], outline="")
        cv.create_line(20, HEADER_H, WIDTH - 20, HEADER_H, fill=PALETTE["border"])

        # logo: the accent tile with the knight
        _rr(cv, PAD, 26, PAD + 44, 70, 12, fill=PALETTE["accent"], outline="")
        _rr(cv, PAD + 1, 27, PAD + 43, 52, 11, fill=PALETTE["accent_hi"], outline="")
        cv.create_text(PAD + 22, 48, text="\u265e", fill="#ffffff", font=_font(18, "bold"))

        # title + version
        cv.create_text(PAD + 58, 38, text=APP_NAME, anchor="w", fill=PALETTE["text"],
                       font=_font(14, "bold"))
        cv.create_text(PAD + 58, 60, text=f"v{self.version}  ·  evaluation bar & best move",
                       anchor="w", fill=PALETTE["muted"], font=_font(9))

        # the close button
        _rr(cv, *CLOSE_RECT, 9, fill=(PALETTE["btn_hover"] if self._hover == "close"
                                      else PALETTE["card_hi"]), outline="")
        cv.create_text((CLOSE_RECT[0] + CLOSE_RECT[2]) / 2.0, (CLOSE_RECT[1] + CLOSE_RECT[3]) / 2.0,
                       text="\u2715", fill=PALETTE["muted"], font=_font(9, "bold"))
        self._hit["close"] = CLOSE_RECT

        # status line: a dot + the text
        st = view.get("status") or ""
        if st:
            cv.create_oval(WIDTH / 2 - 92, 106, WIDTH / 2 - 84, 114,
                           fill=view.get("dot") or PALETTE["idle"], outline="")
            cv.create_text(WIDTH / 2 - 76, 110, text=st, anchor="w", fill=PALETTE["muted"],
                           font=_font(10))

        # the big Play button
        x0, y0, x1, y1 = PLAY_RECT
        self._glow(cv, x0, y0, x1, y1, 16)
        body = PALETTE["accent"]
        if self._pressed == "play":
            body = PALETTE["accent_press"]
        elif self._hover == "play":
            body = PALETTE["accent_hi"]
        _rr(cv, x0, y0, x1, y1, 16, fill=body, outline="")
        if self._pressed != "play":
            _rr(cv, x0 + 2, y0 + 2, x1 - 2, y0 + 30, 14, fill=PALETTE["accent_hi"], outline="")
        cv.create_text(WIDTH / 2, (y0 + y1) / 2, text="\u25b6  " + str(view.get("play") or "Play"),
                       fill="#ffffff", font=_font(17, "bold"))
        self._hit["play"] = PLAY_RECT

        # the slot: the update button or the progress block
        prog = view.get("progress")
        upd = view.get("update")
        if prog is not None:
            self._draw_progress(cv, prog)
        elif upd:
            self._draw_button(cv, str(upd), accent=(view.get("state") == "staged"))

        # v3.24: the training slot - the Train button or the training progress, + the caption
        tp = view.get("train_progress")
        tl = view.get("train")
        if tp is not None:
            self._draw_train_progress(cv, tp)
        elif tl:
            self._draw_train_button(cv, str(tl))
        cap = str(view.get("pool_line") or "")
        if cap:
            cv.create_text(WIDTH / 2, CAPTION_Y, text=cap, anchor="center",
                           fill=PALETTE["muted"], font=_font(9))

    def _glow(self, cv, x0, y0, x1, y1, r) -> None:
        """A soft outer glow under the accent button (Tk has no alpha: dark blue rings)."""
        for i, colour in enumerate(("#0f1c30", "#122340", "#152b4e")):
            pad = 6 - i * 2
            _rr(cv, x0 - pad, y0 + 2, x1 + pad, y1 + pad, r + pad, fill=colour, outline="")

    def _draw_button(self, cv, label: str, accent: bool = False) -> None:
        x0, y0, x1, y1 = SLOT_RECT
        if accent:
            body = PALETTE["accent_press"] if self._pressed == "update" else (
                PALETTE["accent_hi"] if self._hover == "update" else PALETTE["accent"])
            _rr(cv, x0, y0, x1, y1, 14, fill=body, outline="")
            fg, weight = "#ffffff", "bold"
        else:
            body = PALETTE["btn_hover"] if self._hover == "update" else PALETTE["btn"]
            _rr(cv, x0, y0, x1, y1, 14, fill=body, outline=PALETTE["btn_border"], width=1)
            fg, weight = PALETTE["accent_hi"], "bold"
        cv.create_text(WIDTH / 2, (y0 + y1) / 2, text=label, fill=fg, font=_font(11, weight))
        self._hit["update"] = SLOT_RECT

    def _draw_progress(self, cv, prog: dict) -> None:
        """The rounded track, the filling segment with a moving sheen, the numbers."""
        x0, x1 = SLOT_RECT[0], SLOT_RECT[2]
        y0, y1 = PROGRESS_BAR_Y
        frac = max(0.0, min(1.0, float(prog.get("frac") or 0.0)))
        pct = int(prog.get("percent") or 0)
        # the title row: the state on the left, the percent on the right
        cv.create_text(x0, y0 - 16, text=self._view.get("status") or "", anchor="w",
                       fill=PALETTE["text"], font=_font(10, "bold"))
        cv.create_text(x1, y0 - 16, text=f"{pct}%", anchor="e", fill=PALETTE["accent_hi"],
                       font=_font(10, "bold"))
        # the track + the fill
        _rr(cv, x0, y0, x1, y1, 6, fill=PALETTE["track"], outline="")
        fill_x1 = x0 + max(12.0, (x1 - x0) * frac)
        _rr(cv, x0, y0, fill_x1, y1, 6, fill=PALETTE["accent"], outline="")
        # the sheen: a lighter segment sweeping across the filled part
        if frac > 0.0:
            span = fill_x1 - x0
            w = min(46.0, span)
            phase = (time.time() * 0.9) % 1.0
            sx0 = x0 + phase * max(1.0, span - w)
            _rr(cv, sx0, y0 + 1, sx0 + w, y1 - 1, 5, fill=PALETTE["accent_hi"], outline="")
        # the line under the bar: speed / time left / bytes
        cv.create_text(x0, y1 + 14, text=str(prog.get("line") or ""), anchor="w",
                       fill=PALETTE["muted"], font=_font(9))

    # ------------------------------------------------------------------ the train slot
    def _draw_train_button(self, cv, label: str) -> None:
        """The secondary button under the update slot (v3.24)."""
        x0, y0, x1, y1 = TRAIN_RECT
        body = PALETTE["btn_hover"] if self._hover == "train" else PALETTE["btn"]
        _rr(cv, x0, y0, x1, y1, 14, fill=body, outline=PALETTE["btn_border"], width=1)
        cv.create_text(WIDTH / 2, (y0 + y1) / 2, text="\u21bb  " + label,
                       fill=PALETTE["text"], font=_font(11, "bold"))
        self._hit["train"] = TRAIN_RECT

    def _draw_train_progress(self, cv, tp: dict) -> None:
        """The same rounded track + sheen as the update progress, inside the train slot."""
        x0, x1 = TRAIN_RECT[0], TRAIN_RECT[2]
        y0, y1 = TRAIN_BAR_Y
        frac = max(0.0, min(1.0, float(tp.get("frac") or 0.0)))
        pct = int(tp.get("percent") or 0)
        cv.create_text(x0, y0 - 16, text=str(tp.get("title") or ""), anchor="w",
                       fill=PALETTE["text"], font=_font(10, "bold"))
        cv.create_text(x1, y0 - 16, text=f"{pct}%", anchor="e", fill=PALETTE["accent_hi"],
                       font=_font(10, "bold"))
        _rr(cv, x0, y0, x1, y1, 6, fill=PALETTE["track"], outline="")
        fill_x1 = x0 + max(12.0, (x1 - x0) * frac)
        _rr(cv, x0, y0, fill_x1, y1, 6, fill=PALETTE["accent"], outline="")
        if frac > 0.0:
            span = fill_x1 - x0
            w = min(46.0, span)
            phase = (time.time() * 0.9) % 1.0
            sx0 = x0 + phase * max(1.0, span - w)
            _rr(cv, sx0, y0 + 1, sx0 + w, y1 - 1, 5, fill=PALETTE["accent_hi"], outline="")
        cv.create_text(x0, y1 + 14, text=str(tp.get("line") or ""), anchor="w",
                       fill=PALETTE["muted"], font=_font(9))

    # ------------------------------------------------------------------ input
    def _set_hover(self, name: str | None) -> None:
        if name != self._hover:
            self._hover = name
            try:
                self._draw()
            except Exception:  # noqa: BLE001
                pass

    def _name_at(self, x: float, y: float) -> str | None:
        for name in ("close", "play", "update", "train"):
            rect = self._hit.get(name)
            if rect is not None and _inside(rect, x, y):
                return name
        return None

    def _on_move(self, ev) -> None:
        self._set_hover(self._name_at(float(ev.x), float(ev.y)))

    def _on_press(self, ev) -> None:
        x, y = float(ev.x), float(ev.y)
        name = self._name_at(x, y)
        if name is not None:
            self._pressed = name
            self._draw()
            return
        # the header is the drag handle
        if y < HEADER_H and self.root is not None:
            try:
                self._drag = (int(x), int(y), self.root.winfo_x(), self.root.winfo_y())
            except Exception:  # noqa: BLE001
                self._drag = None

    def _on_drag(self, ev) -> None:
        if self._drag is None or self.root is None:
            return
        x0, y0, wx, wy = self._drag
        try:
            self.root.geometry(f"+{int(wx + float(ev.x) - x0)}+{int(wy + float(ev.y) - y0)}")
        except Exception:  # noqa: BLE001
            pass

    def _on_release(self, ev) -> None:
        name = self._name_at(float(ev.x), float(ev.y))
        pressed, self._pressed = self._pressed, None
        self._drag = None
        if pressed is None:
            return
        self._draw()
        if name != pressed:
            return
        if pressed == "close":
            self._close("quit")
        elif pressed == "play":
            self._click_play()
        elif pressed == "update":
            self._click_update()
        elif pressed == "train":
            self._click_train()

    # ------------------------------------------------------------------ actions
    def _click_play(self) -> None:
        self._close("play")

    def _click_train(self) -> None:
        """v3.24: start the training pass (it runs in its own thread, the bar follows it)."""
        if self.trainer is None:
            return
        try:
            if not self.trainer.start():
                self.log("[launcher] training is already running or there is no pool")
        except Exception as e:  # noqa: BLE001
            self.log(f"[launcher] train: {e}")

    def _click_update(self) -> None:
        st = str(self._view.get("state") or "")
        if self.manager is None:
            return
        try:
            if st == "staged" or st == "installing":
                self.manager.install_and_restart()
                self._close("quit")          # the swap script waits for our PID
            elif st == "available":
                self.manager.set_auto(download=True)
                if not self.manager.download_now():
                    self.manager.check_now()
        except Exception as e:  # noqa: BLE001
            self.log(f"[launcher] update: {e}")


# --------------------------------------------------------------------------- smoke run
if __name__ == "__main__":                              # pragma: no cover
    from . import updater_lite as UL
    from .lite import LITE_BASE
    m = UL.UpdateManager(LITE_BASE, auto_download=False, auto_restart=False)
    m.start()
    print("launcher ->", LauncherWindow(f"{LITE_BASE}-lite", manager=m).show())
    m.stop()
    sys.exit(0)
