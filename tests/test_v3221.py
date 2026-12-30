#!/usr/bin/env python3
"""Tests for v3.22.1-lite -- the tray menu actually opens.

What went wrong in v3.22.0:
  the glass panel was built as `tk.Tk()` inside the tray's worker thread.  The overlay
  already owns a Tk interpreter in the main thread (it runs the main loop), and a second
  Tk in another thread is not something Tk on Windows supports - the click on the icon
  produced nothing at all.

What is checked here (no display needed - `tkinter` is replaced with a recorder):
  * GlassMenu with `master` creates a Toplevel of the overlay's root and returns at once
    (no `Tk()`, no blocking `mainloop()`), and `close()` destroys the Toplevel instead of
    quitting the main loop;
  * GlassMenu without `master` still works standalone (own Tk + mainloop);
  * TrayLite with `root` hands the panel to the main loop through `root.after(0, ...)`,
    so the panel is built on the thread that owns the Tk root;
  * TrayLite without `root` keeps the old worker-thread path (fallback);
  * a FocusOut that comes from the panel's own canvas does not close the panel;
  * the panel dismisses itself when the pointer stays away for OUT_CLOSE_S seconds
    (an override-redirect window of a background process may never get the focus);
  * lite.py passes the overlay's Tk root into the tray.
"""
from __future__ import annotations

import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from boardvlm import tray_lite as TL  # noqa: E402

TAG = "3.22.1-lite"


def _silent(*_a, **_kw) -> None:
    pass


def _model() -> list[dict]:
    return TL.menu_items({"state": "up_to_date", "current": "3.22.1", "last_check": time.time()})


# --------------------------------------------------------------------------- fake tkinter
class _FakeWidget:
    """Records every Tk call.  `after` stores the callbacks so a test can 'run the loop'."""

    def __init__(self, kind: str, master=None):
        self.kind = kind
        self.master = master
        self.calls: list[tuple[str, tuple, dict]] = []
        self.after_calls: list[tuple[int, object]] = []
        self.destroyed = False
        self.quit_called = False

    def __getattr__(self, name: str):
        def _rec(*a, **kw):
            self.calls.append((name, a, kw))
            if name == "winfo_screenwidth":
                return 1920
            if name == "winfo_screenheight":
                return 1080
            if name == "winfo_rootx":
                return 100
            if name == "winfo_rooty":
                return 100
            if name == "winfo_width":
                return 356
            if name == "winfo_height":
                return 420
            if name == "winfo_id":
                return 0
            return None
        return _rec

    def after(self, delay: int, fn=None):
        self.after_calls.append((int(delay), fn))
        return f"after#{len(self.after_calls)}"

    def destroy(self) -> None:
        self.destroyed = True

    def quit(self) -> None:
        self.quit_called = True

    def names(self) -> list[str]:
        return [c[0] for c in self.calls]


class _FakeTkModule:
    def __init__(self):
        self.created: list[tuple[str, object]] = []
        self.last: _FakeWidget | None = None

    def Tk(self):
        w = _FakeWidget("Tk")
        self.created.append(("Tk", None))
        self.last = w
        return w

    def Toplevel(self, master=None):
        w = _FakeWidget("Toplevel", master)
        self.created.append(("Toplevel", master))
        self.last = w
        return w

    def Canvas(self, master=None, **_kw):
        return _FakeWidget("Canvas", master)


class _PatchedTk:
    """`import tkinter` inside the panel gets the recorder instead of the real module."""

    def __init__(self, fake: _FakeTkModule):
        self.fake = fake
        self._saved = None

    def __enter__(self):
        self._saved = sys.modules.get("tkinter")
        sys.modules["tkinter"] = self.fake
        return self.fake

    def __exit__(self, *_exc):
        if self._saved is None:
            sys.modules.pop("tkinter", None)
        else:
            sys.modules["tkinter"] = self._saved
        return False


def _wait(pred, timeout: float = 3.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.01)
    return bool(pred())


# --------------------------------------------------------------------------- 1. the panel
def test_panel_is_a_toplevel_of_the_overlay_root():
    fake = _FakeTkModule()
    master = _FakeWidget("Tk")
    with _PatchedTk(fake):
        menu = TL.GlassMenu(_model, {}, log=_silent, master=master)
        menu.show_at(1200, 900)
    assert fake.created == [("Toplevel", master)], fake.created
    panel = menu.root
    assert panel is not None and panel.kind == "Toplevel" and panel.master is master
    assert "mainloop" not in panel.names(), "the main loop is already running in the main thread"
    assert not panel.quit_called
    assert panel.after_calls, "the panel must schedule its redraw on the main loop"
    assert menu.cv is not None and menu.cv.kind == "Canvas"
    print("   panel: Toplevel of the overlay root, no second Tk, no blocking mainloop")


def test_toplevel_close_destroys_instead_of_quitting_the_mainloop():
    fake = _FakeTkModule()
    master = _FakeWidget("Tk")
    with _PatchedTk(fake):
        menu = TL.GlassMenu(_model, {}, log=_silent, master=master)
        menu.show_at(1200, 900)
        panel = menu.root
        menu.close()
        menu.close()                      # idempotent: the second call must not raise
    assert panel.destroyed and not panel.quit_called, "closing the panel must not stop the loop"
    assert menu.root is None and menu.cv is None
    print("   close(): Toplevel is destroyed, the overlay's main loop keeps running")


def test_standalone_panel_still_uses_its_own_tk():
    fake = _FakeTkModule()
    with _PatchedTk(fake):
        menu = TL.GlassMenu(_model, {}, log=_silent)
        menu.show_at(300, 300)            # blocks in mainloop - the recorder returns at once
    assert fake.created == [("Tk", None)], fake.created
    assert "mainloop" in fake.last.names()
    assert menu.root is None, "a standalone panel destroys its Tk on exit"
    print("   standalone: own Tk + mainloop (no overlay root) still works")


# --------------------------------------------------------------------------- 2. the tray
def test_tray_hands_the_panel_to_the_main_loop():
    fake = _FakeTkModule()
    master = _FakeWidget("Tk")
    tray = TL.TrayLite(TAG, model=_model, actions={}, root=master, log=_silent)
    with _PatchedTk(fake):
        assert tray.show_menu() is True
        assert _wait(lambda: bool(master.after_calls)), "show_menu did not post anything"
        delay, fn = master.after_calls[0]
        assert delay == 0, delay
        assert callable(fn)
        fn()                              # what the main loop does
    assert fake.created and fake.created[0] == ("Toplevel", master), fake.created
    assert tray._menu is not None
    print("   tray: show_menu -> root.after(0, ...) -> panel built on the main thread")


def test_tray_without_root_keeps_the_thread_fallback():
    made: list[object] = []

    class _SpyMenu:
        def __init__(self, model, actions, *, log=print, master=None):
            self.master = master
            made.append(self)

        def show_at(self, x, y):
            self.shown = (x, y)

        def close(self):
            pass

    old = TL.GlassMenu
    TL.GlassMenu = _SpyMenu
    try:
        tray = TL.TrayLite(TAG, model=_model, actions={}, root=None, log=_silent)
        assert tray.show_menu() is True
        assert _wait(lambda: bool(made)), "the fallback thread never built the panel"
    finally:
        TL.GlassMenu = old
    assert made[0].master is None
    print("   tray: without an overlay root the panel falls back to its own Tk thread")


# --------------------------------------------------------------------------- 3. dismissal
def test_focus_out_from_the_canvas_does_not_close_the_panel():
    fake = _FakeTkModule()
    master = _FakeWidget("Tk")
    with _PatchedTk(fake):
        menu = TL.GlassMenu(_model, {}, log=_silent, master=master)
        menu.show_at(1200, 900)
        panel = menu.root
        menu._opened_at -= 1.0            # the settling window is over

        class _Ev:
            widget = None

        ev = _Ev()
        ev.widget = menu.cv               # Tk bindtags send the canvas events to the toplevel
        menu._on_focus_out(ev)
        assert not panel.destroyed, "a FocusOut of our own canvas must not close the panel"

        ev.widget = panel
        menu._on_focus_out(ev)
        assert panel.destroyed, "the panel must close when it really loses the focus"
    print("   FocusOut: only the panel's own event closes it, the canvas one is ignored")


def test_panel_closes_when_the_pointer_stays_away():
    fake = _FakeTkModule()
    master = _FakeWidget("Tk")
    old_pos = TL.cursor_pos
    try:
        with _PatchedTk(fake):
            menu = TL.GlassMenu(_model, {}, log=_silent, master=master)
            menu.show_at(1200, 900)
            panel = menu.root

            TL.cursor_pos = lambda: (200, 200)          # inside: 100..456 x 100..520
            assert menu._pointer_inside() is True
            assert menu._pointer_gone_too_long() is False

            TL.cursor_pos = lambda: (1000, 1000)        # away from the panel
            assert menu._pointer_inside() is False
            assert menu._pointer_gone_too_long() is False, "first sighting only marks the time"
            menu._outside_since -= TL.GlassMenu.OUT_CLOSE_S + 0.5
            assert menu._pointer_gone_too_long() is True

            menu._tick()                                # the timer asks again -> it closes
            assert panel.destroyed

            TL.cursor_pos = lambda: (200, 200)          # back inside resets the timer
            assert menu._pointer_gone_too_long() is False
            assert menu._outside_since == 0.0
    finally:
        TL.cursor_pos = old_pos
    print(f"   dismissal: the pointer away for {TL.GlassMenu.OUT_CLOSE_S:.0f}s closes the panel")


# --------------------------------------------------------------------------- 4. wiring
def test_lite_passes_the_overlay_root_to_the_tray():
    with open(os.path.join(ROOT, "lite.py"), encoding="utf-8") as fh:
        src = fh.read()
    assert 'root=getattr(overlay, "root", None)' in src, \
        "lite.py must hand the overlay's Tk root to TrayLite (v3.22.1)"
    print("   lite.py: the overlay's Tk root reaches the tray")


def _main() -> int:
    tests = [
        test_panel_is_a_toplevel_of_the_overlay_root,
        test_toplevel_close_destroys_instead_of_quitting_the_mainloop,
        test_standalone_panel_still_uses_its_own_tk,
        test_tray_hands_the_panel_to_the_main_loop,
        test_tray_without_root_keeps_the_thread_fallback,
        test_focus_out_from_the_canvas_does_not_close_the_panel,
        test_panel_closes_when_the_pointer_stays_away,
        test_lite_passes_the_overlay_root_to_the_tray,
    ]
    for t in tests:
        print(f"[{t.__name__}]")
        t()
    print(f"\nV{TAG} TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
