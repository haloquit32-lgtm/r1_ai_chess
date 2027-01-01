"""System-tray icon (Windows notification area) for the live overlay (v3.7.1).

Why: the overlay is a frameless (`overrideredirect`) click-through window with WS_EX_NOACTIVATE,
so it never receives keyboard focus - Esc could not reach it and the ONLY way out of the app was
Task Manager.  The tray icon is the way out now: left- or right-click it -> "Exit".

Menu:
    ChessVLM 3.7.1                   (title, greyed out)
    Check for updates                (asks GitHub right now)
    Open the log file                (%LOCALAPPDATA%/ChessVLM/chessvlm.log)
    Open the program folder
    Exit                             (closes the overlay, the update is applied on the way out)

pystray is optional on purpose: if it is missing or the icon cannot be created, `start()`
returns False, the app keeps working and `--exit-hotkey` (Ctrl+Alt+Q by default) still quits it.
"""
from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Callable

APP_NAME = "ChessVLM"


def _noop(_msg: str) -> None:
    pass


def icon_file(kind: str = "ico") -> Path | None:
    """Where chessvlm.ico / chessvlm.png lives: in the frozen build (assets/ next to the exe's
    _internal) or in the source tree (assets/ next to live.py)."""
    names = ["chessvlm.ico"] if kind == "ico" else ["chessvlm.png"]
    cands: list[Path] = []
    base = getattr(sys, "_MEIPASS", None)
    if base:
        cands += [Path(base) / "assets" / n for n in names]
        cands += [Path(base) / n for n in names]
    exe_dir = Path(sys.executable).parent if getattr(sys, "frozen", False) else None
    if exe_dir is not None:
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
    """The image for the tray: the app icon if it is on disk, else a drawn blue square."""
    p = icon_file("png") or icon_file("ico")
    try:
        from PIL import Image
        if p is not None:
            im = Image.open(p)
            im.load()
            # the tray expects a square RGBA; a .ico holds several sizes, PIL gives the biggest
            return im.convert("RGBA").resize((size, size), Image.LANCZOS)
    except Exception:  # noqa: BLE001 - a missing picture must not stop the app
        pass
    from PIL import Image, ImageDraw
    im = Image.new("RGBA", (size, size), (31, 92, 208, 255))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, size - 1, size - 1], radius=int(size * 0.22), fill=(37, 104, 226, 255))
    w = max(2, size // 8)
    d.rectangle([size * 0.30, size * 0.24, size * 0.70, size * 0.76], fill=(255, 255, 255, 255))
    for i in range(3):                       # three merlons
        x0 = size * (0.30 + i * 0.16)
        d.rectangle([x0, size * 0.12, x0 + size * 0.10, size * 0.24], fill=(255, 255, 255, 255))
    d.rectangle([size * 0.24, size * 0.74, size * 0.76, size * 0.88], fill=(255, 255, 255, 255))
    d.ellipse([size * 0.44, size * 0.42, size * 0.56, size * 0.54], fill=(31, 95, 214, 255))
    return im


class TrayIcon:
    """The notification-area icon.  `start()` is cheap and safe: it never raises."""

    def __init__(self, version: str, *, on_exit: Callable[[], None],
                 on_restore=None, on_pause=None, on_resume=None,
                 on_check_update: Callable[[], None] | None = None,
                 on_open_log: Callable[[], None] | None = None,
                 on_open_folder: Callable[[], None] | None = None,
                 log: Callable[[str], None] | None = None):
        self.version = str(version)
        self.on_exit = on_exit
        self.controls = [("restore", "Restore Launcher", on_restore),
                         ("pause", "Pause and hide overlay", on_pause),
                         ("resume", "Resume overlay only", on_resume)]
        self.on_check_update = on_check_update
        self.on_open_log = on_open_log
        self.on_open_folder = on_open_folder
        self.log = log or _noop
        self._icon = None
        self._lock = threading.Lock()
        self.active = False

    # ------------------------------------------------------------------ menu
    def menu_spec(self) -> list[tuple[str, str, Callable[[], None] | None, bool]]:
        """(key, label, callback, enabled).  Pure data: tests check the wiring without a tray."""
        items: list[tuple[str, str, Callable[[], None] | None, bool]] = [
            ("title", f"{APP_NAME} {self.version}", None, False),
        ]
        items.extend((k, label, cb, True) for k, label, cb in self.controls if cb)
        if self.on_check_update is not None:
            items.append(("update", "Check for updates", self.on_check_update, True))
        if self.on_open_log is not None:
            items.append(("log", "Open the log file", self.on_open_log, True))
        if self.on_open_folder is not None:
            items.append(("folder", "Open the program folder", self.on_open_folder, True))
        items.append(("exit", "Exit", self.on_exit, True))
        return items

    def _safe(self, key: str, cb: Callable[[], None]):
        """pystray calls the action from its own thread: an exception there kills the tray."""
        def run(*_a, **_kw):
            try:
                cb()
            except Exception as e:  # noqa: BLE001
                self.log(f"[tray] {key}: {e}")
        return run

    def _pystray_menu(self, lib):
        entries = []
        for key, label, cb, enabled in self.menu_spec():
            action = self._safe(key, cb) if cb is not None else None
            entries.append(lib.MenuItem(label, action, enabled=enabled, default=True)
                           if key == "restore" else lib.MenuItem(label, action, enabled=enabled))
            if key == "title":
                entries.append(lib.Menu.SEPARATOR)
        return lib.Menu(*entries)

    # ------------------------------------------------------------------ life
    def start(self) -> bool:
        """Create the tray icon in its own thread.  Returns True when the icon is up."""
        if sys.platform != "win32":
            self.log("[tray] the tray icon is Windows-only (use --exit-hotkey to quit)")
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
                self.log(f"[tray] pystray is not installed ({e}) - press the exit hotkey to quit")
                return False
            try:
                self._icon = pystray.Icon(APP_NAME, tray_image(64),
                                          f"{APP_NAME} {self.version}",
                                          self._pystray_menu(pystray))
                self._icon.run_detached()
                self.active = True
            except Exception as e:  # noqa: BLE001
                self.log(f"[tray] tray icon unavailable: {e}")
                self._icon = None
                self.active = False
                return False
        self.log("[tray] icon is up: click it -> Exit closes the program")
        return True

    def notify(self, message: str, title: str | None = None) -> bool:
        """Balloon notification (silently ignored when the tray is not running)."""
        icon = self._icon
        if not self.active or icon is None:
            return False
        try:
            icon.notify(message, title or f"{APP_NAME} {self.version}")
            return True
        except Exception:  # noqa: BLE001
            return False

    def stop(self) -> None:
        """Remove the icon; safe to call twice or before start()."""
        with self._lock:
            icon, self._icon = self._icon, None
            self.active = False
        if icon is not None:
            try:
                icon.stop()
            except Exception:  # noqa: BLE001
                pass


def open_path(path, log: Callable[[str], None] | None = None) -> bool:
    """Open a file/folder in the desktop (explorer / default app).  Windows: os.startfile."""
    log = log or _noop
    p = Path(path)
    try:
        if not p.exists():
            log(f"[tray] nothing to open: {p}")
            return False
        if sys.platform == "win32":
            os.startfile(str(p))          # noqa: S606 - launching the user's own file
            return True
        if sys.platform == "darwin":
            import subprocess
            subprocess.Popen(["open", str(p)])
            return True
        import subprocess
        subprocess.Popen(["xdg-open", str(p)])
        return True
    except Exception as e:  # noqa: BLE001
        log(f"[tray] cannot open {p}: {e}")
        return False
