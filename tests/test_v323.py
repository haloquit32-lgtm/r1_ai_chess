#!/usr/bin/env python3
"""Tests for v3.23.0-lite -- a steady board capture and the launcher window.

Two things are checked here.

1. The board capture does not jump back and forth (v3.23):
     * a new detection that is "almost the same" quad (or not clearly better) does NOT
       replace the quad we already have - the crop, the arrow and the bar stay put;
     * a board covered for a moment (a dragged piece, a tooltip, the site's chooser) is
       kept for BOARD_GRACE_MS instead of blinking away and back;
     * a warp whose checkerboard score is below the minimum is never fed to the reader -
       a misread frame is what moved the arrow to a wrong square and back;
     * while a piece is being dragged (the mouse button is held) the board is not searched
       again at all.

2. The launcher window that opens when the exe starts (v3.23):
     * `launcher_state()` - the pure model: Play always, "Update to vX" only when an update
       is out, the progress block with percent / speed / time left while downloading,
       "Restart & install vX" when the archive is staged;
     * the window itself (driven through a fake tkinter, no display needed): the Play button
       returns "play", the Update button starts the download, the staged button calls
       install_and_restart, the progress block is drawn while downloading;
     * lite.py shows the launcher before the overlay and honours --no-launcher.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from boardvlm import cv_board  # noqa: E402
from boardvlm import launcher as LN  # noqa: E402
from boardvlm import lite  # noqa: E402
from boardvlm.cnn_vision import CnnVision  # noqa: E402
from test_lite import _board_warp, _screen, _session  # noqa: E402
from test_v311 import QUAD  # noqa: E402

TAG = "3.23.0-lite"
FEN_OPENING = "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"


def _silent(*_a, **_kw) -> None:
    pass


def _frame() -> np.ndarray:
    """A 1080p screen with the board at QUAD."""
    return _screen(_board_warp(FEN_OPENING), QUAD)


# --------------------------------------------------------------------------- 1. the board
def test_quad_does_not_jump_when_the_detection_wobbles():
    print("\n[v3.23] the quad is not replaced by 'almost the same' one")
    frame = _frame()
    sess, grab = _session(frame)
    assert sess._detect(0.0, force=True), sess.status
    quad0 = sess.quad.copy()
    assert quad0 is not None and sess._crop_rect is not None

    real = cv_board.find_board
    calls = {"n": 0}

    def wobble(img, bbox=None):
        """The same board found 2 px off with a perfect score (what a highlight does)."""
        calls["n"] += 1
        det = real(img, bbox)
        q = np.asarray(det["quad"], dtype=np.float32).copy()
        q[:, 0] += 2.0
        return {**det, "quad": q, "score": 1.0}

    cv_board.find_board = wobble
    try:
        for i in range(3):
            assert sess._detect(1.0 + i, force=True)
            assert np.abs(sess.quad - quad0).max() < 1e-6, \
                f"the quad jumped to {np.round(sess.quad, 1).tolist()}"
    finally:
        cv_board.find_board = real
    assert calls["n"] == 3
    assert sess.stats["board_lost"] == 0
    print("   the quad stayed put over 3 detections that were 2 px off")

    # a clearly better quad DOES replace a mediocre old one
    sess.quad = (quad0 + 6.0).astype(np.float32)          # 6 px off: the score drops
    sess._set_crop()
    old_score = sess._quad_score(frame, sess.quad)
    assert old_score < 0.999, old_score
    assert sess._detect(5.0, force=True)
    assert np.abs(sess.quad - quad0).max() <= 1.0, sess.quad
    print(f"   a quad that scores better ({old_score:.3f} -> 1.0) does replace the old one")


def test_covered_board_is_kept_for_a_grace_period():
    print("\n[v3.23] a covered board is not dropped at once")
    frame = _frame()
    sess, _grab = _session(frame)
    assert sess._detect(0.0, force=True)
    quad0 = sess.quad.copy()

    # a real cover: the board area of the screen turns into a flat white panel
    covered = frame.copy()
    x0, y0 = int(QUAD[0][0]), int(QUAD[0][1])
    x1, y1 = int(QUAD[2][0]), int(QUAD[2][1])
    covered[y0:y1, x0:x1] = 245
    _grab.frame = covered

    real = cv_board.find_board
    cv_board.find_board = lambda img, bbox=None: {
        "quad": np.asarray(QUAD, dtype=np.float32), "score": 0.41, "method": "test"}
    try:
        t0 = 10.0
        assert sess._detect(t0, force=True) is True
        assert np.abs(sess.quad - quad0).max() < 1e-6, "the board blinked away at once"
        assert sess._lost_at == t0
        # inside the grace window: still kept
        assert sess._detect(t0 + 0.3, force=True) is True
        assert sess.quad is not None and sess.stats["board_lost"] == 0
        # past the grace window: the board really is gone
        assert sess._detect(t0 + 1.2, force=True) is False
        assert sess.quad is None and sess.stats["board_lost"] == 1
    finally:
        cv_board.find_board = real
    print(f"   kept for {lite.LiteSession.BOARD_GRACE_MS} ms, dropped after 1.2 s")


def test_a_warp_that_is_not_the_board_is_never_read():
    print("\n[v3.23] a covered / mid-drag warp never reaches the reader")
    frame = _frame()
    sess, grab = _session(frame, settle_ms=0)
    assert sess._detect(0.0, force=True)
    sess.step()
    reads0 = sess.stats["reads"]
    analyses0 = sess.stats["analyses"]

    # cover the board with a flat white panel (the warp is no longer a checkerboard)
    covered = frame.copy()
    x0, y0 = int(QUAD[0][0]), int(QUAD[0][1])
    x1, y1 = int(QUAD[2][0]), int(QUAD[2][1])
    covered[y0:y1, x0:x1] = 245
    grab.frame = covered
    sess._detect_at = 0.0                  # the throttle is not what is being tested
    sess._lost_at = 0.0
    for _ in range(3):
        sess.step()
        time.sleep(0.01)
    assert sess.stats["reads"] == reads0, "a garbage warp was read"
    assert sess.stats["analyses"] == analyses0, "the engine was restarted on a garbage warp"
    assert sess.quad is not None, "the board was dropped during the grace window"
    print("   the covered frame was skipped: no read, no analysis, the quad is kept")


def test_detection_is_skipped_while_a_piece_is_dragged():
    print("\n[v3.23] no board search while the mouse button is held")
    frame = _frame()
    held = {"v": False}
    sess, grab = _session(frame, mouse_down=lambda: held["v"])
    assert sess._detect(0.0, force=True)
    grabs0 = grab.grabs
    sess._detect_at = 0.0
    held["v"] = True
    assert sess._detect(5.0) is True
    assert grab.grabs == grabs0, "the screen was searched while a piece was in the air"
    held["v"] = False
    assert sess._detect(6.0) is True
    assert grab.grabs == grabs0 + 1, "the search must resume once the piece is dropped"
    print("   held mouse -> no search; released -> the search resumes")


# --------------------------------------------------------------------------- 2. the launcher
BASE = {"current": TAG, "can_install": True, "auto_download": True, "auto_restart": True,
        "progress": None, "error": None, "latest": None, "last_check": time.time()}


def test_launcher_state_covers_every_state():
    print("\n[v3.23] the launcher model: Play / Update / progress / Restart & install")
    s = LN.launcher_state(None)
    assert s["play"] == "Play" and s["update"] is None and s["progress"] is None

    # up to date: Play only
    s = LN.launcher_state({**BASE, "state": "up_to_date"})
    assert s["play"] == "Play" and s["update"] is None and s["progress"] is None, s
    assert s["status"] == "You have the latest version", s["status"]
    assert s["dot"] == LN.PALETTE["ok"]

    # an update is out: the Update button appears, Play stays
    s = LN.launcher_state({**BASE, "state": "available", "latest": "3.24.0"})
    assert s["update"] == "Update to v3.24.0", s
    assert s["play"] == "Play" and s["progress"] is None
    assert "3.24.0" in s["status"]

    # downloading: the progress block replaces the button
    s = LN.launcher_state({**BASE, "state": "downloading", "latest": "3.24.0",
                           "progress": {"percent": 43.0, "speed": 1_258_291.0, "eta": 42.0,
                                        "downloaded": 20_000_000, "total": 46_000_000}})
    p = s["progress"]
    assert s["update"] is None and p is not None
    assert abs(p["frac"] - 0.43) < 1e-6 and p["percent"] == 43, p
    assert "1.2 MB/s" in p["line"] and "42s" in p["line"], p["line"]
    assert "19.1 MB" in p["line"] and "43.9 MB" in p["line"], p["line"]

    # staged: Restart & install
    s = LN.launcher_state({**BASE, "state": "staged", "latest": "3.24.0"})
    assert s["update"] == "Restart & install v3.24.0", s
    assert s["progress"] is None

    # error: a line that says what happened, no button
    s = LN.launcher_state({**BASE, "state": "error", "error": "timed out"})
    assert s["update"] is None and "timed out" in s["status"], s

    # checking: just the status
    s = LN.launcher_state({**BASE, "state": "checking"})
    assert s["status"] == "Checking for updates..." and s["update"] is None
    print("   idle / up_to_date / available / downloading / staged / error / checking")


class _FakeWidget:
    def __init__(self, kind: str, master=None):
        self.kind = kind
        self.master = master
        self.calls: list[str] = []
        self.after_calls: list[tuple[int, object]] = []

    def __getattr__(self, name: str):
        def _rec(*a, **kw):
            self.calls.append(name)
            if name == "winfo_screenwidth":
                return 1920
            if name == "winfo_screenheight":
                return 1080
            if name in ("winfo_x", "winfo_y", "winfo_id"):
                return 0
            return None
        return _rec

    def after(self, delay: int, fn=None):
        self.after_calls.append((int(delay), fn))
        return f"after#{len(self.after_calls)}"

    def destroy(self) -> None:
        self.calls.append("destroy")

    def quit(self) -> None:
        self.calls.append("quit")


class _FakeTkModule:
    """A recorder instead of tkinter; `on_mainloop` plays the user for one click."""

    def __init__(self, on_mainloop=None):
        self.created: list[tuple[str, object]] = []
        self.on_mainloop = on_mainloop
        self.last = None

    def Tk(self):
        w = _FakeWidget("Tk")
        w.mainloop = self._mainloop
        self.created.append(("Tk", None))
        self.last = w
        return w

    def Toplevel(self, master=None):
        w = _FakeWidget("Toplevel", master)
        w.mainloop = self._mainloop
        self.created.append(("Toplevel", master))
        self.last = w
        return w

    def Canvas(self, master=None, **_kw):
        return _FakeWidget("Canvas", master)

    def _mainloop(self):
        if self.on_mainloop is not None:
            self.on_mainloop()


class _PatchedTk:
    def __init__(self, fake):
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


class _Ev:
    def __init__(self, x: float, y: float):
        self.x = x
        self.y = y


class _FakeManager:
    """Just enough of UpdateManager for the window: a snapshot and the two actions."""

    def __init__(self, snap: dict):
        self.snap = dict(snap)
        self.calls: list[str] = []

    def snapshot(self) -> dict:
        return dict(self.snap)

    def set_auto(self, *, download=None, restart=None) -> None:
        self.calls.append(f"set_auto(download={download},restart={restart})")
        if download is not None:
            self.snap["auto_download"] = bool(download)

    def download_now(self) -> bool:
        self.calls.append("download_now")
        return True

    def check_now(self) -> None:
        self.calls.append("check_now")

    def install_and_restart(self) -> bool:
        self.calls.append("install_and_restart")
        return True


def _click(win, x: float, y: float) -> None:
    """One press + release at (x, y), the way the canvas reports them."""
    win._on_press(_Ev(x, y))
    win._on_release(_Ev(x, y))


def test_launcher_play_button_returns_play():
    print("\n[v3.23] the launcher: Play returns 'play'")
    man = _FakeManager({**BASE, "state": "up_to_date"})
    win = LN.LauncherWindow(TAG, manager=man, log=_silent)
    fake = _FakeTkModule(on_mainloop=lambda: _click(win, 200, 168))   # inside PLAY_RECT
    with _PatchedTk(fake):
        res = win.show()
    assert res == "play", res
    assert fake.created == [("Tk", None)], fake.created
    assert "play" in win._hit, win._hit
    print("   Play -> 'play'; the window is its own Tk root")


def test_launcher_close_button_returns_quit():
    print("\n[v3.23] the launcher: the close button returns 'quit'")
    man = _FakeManager({**BASE, "state": "up_to_date"})
    win = LN.LauncherWindow(TAG, manager=man, log=_silent)
    cx = (LN.CLOSE_RECT[0] + LN.CLOSE_RECT[2]) / 2.0
    cy = (LN.CLOSE_RECT[1] + LN.CLOSE_RECT[3]) / 2.0
    fake = _FakeTkModule(on_mainloop=lambda: _click(win, cx, cy))
    with _PatchedTk(fake):
        res = win.show()
    assert res == "quit", res
    print("   close (X) -> 'quit'")


def test_launcher_shows_update_only_when_a_version_is_out():
    print("\n[v3.23] the launcher: Update appears only when an update is available")
    # up to date: no update slot, no progress
    man = _FakeManager({**BASE, "state": "up_to_date"})
    win = LN.LauncherWindow(TAG, manager=man, log=_silent)
    fake = _FakeTkModule(on_mainloop=lambda: win._tick())
    with _PatchedTk(fake):
        win.show()
    assert win._view["state"] == "up_to_date" and win._view["update"] is None
    assert "update" not in win._hit

    # an update is out: the slot button is there and a click starts the download
    man = _FakeManager({**BASE, "state": "available", "latest": "3.24.0"})
    win = LN.LauncherWindow(TAG, manager=man, log=_silent)
    sx = (LN.SLOT_RECT[0] + LN.SLOT_RECT[2]) / 2.0
    sy = (LN.SLOT_RECT[1] + LN.SLOT_RECT[3]) / 2.0

    def _play_user():
        win._tick()                       # the window reads the snapshot (the real timer)
        win._on_press(_Ev(sx, sy))
        win._on_release(_Ev(sx, sy))

    fake = _FakeTkModule(on_mainloop=_play_user)
    with _PatchedTk(fake):
        res = win.show()
    assert res == "quit" or res == "play"          # the window stays open after Update
    assert win._view["update"] == "Update to v3.24.0", win._view
    assert "update" in win._hit
    assert "set_auto(download=True,restart=None)" in man.calls, man.calls
    assert "download_now" in man.calls, man.calls
    print("   up_to_date -> no slot; available -> 'Update to v3.24.0' -> download_now()")


def test_launcher_progress_and_restart():
    print("\n[v3.23] the launcher: the progress block and Restart & install")
    # downloading: the progress block is drawn, no button
    man = _FakeManager({**BASE, "state": "downloading", "latest": "3.24.0",
                        "progress": {"percent": 43.0, "speed": 1_258_291.0, "eta": 42.0,
                                     "downloaded": 20_000_000, "total": 46_000_000}})
    win = LN.LauncherWindow(TAG, manager=man, log=_silent)
    fake = _FakeTkModule(on_mainloop=lambda: win._tick())
    with _PatchedTk(fake):
        win.show()
    assert win._view["progress"] is not None
    assert "update" not in win._hit, "the button must be replaced by the progress block"
    assert win._view["progress"]["percent"] == 43
    print("   43% -> the rounded track + the filling segment, no button")

    # staged: the button calls install_and_restart and the window closes
    man = _FakeManager({**BASE, "state": "staged", "latest": "3.24.0"})
    win = LN.LauncherWindow(TAG, manager=man, log=_silent)
    sx = (LN.SLOT_RECT[0] + LN.SLOT_RECT[2]) / 2.0
    sy = (LN.SLOT_RECT[1] + LN.SLOT_RECT[3]) / 2.0

    def _play_user():
        win._tick()
        win._on_press(_Ev(sx, sy))
        win._on_release(_Ev(sx, sy))

    fake = _FakeTkModule(on_mainloop=_play_user)
    with _PatchedTk(fake):
        res = win.show()
    assert "install_and_restart" in man.calls, man.calls
    assert res == "quit", "the swap script waits for our PID: the window has to close"
    print("   staged -> 'Restart & install v3.24.0' -> install_and_restart() -> quit")


def test_lite_shows_the_launcher_before_the_overlay():
    print("\n[v3.23] lite.py: the launcher comes before the overlay, --no-launcher skips it")
    with open(os.path.join(ROOT, "lite.py"), encoding="utf-8") as fh:
        src = fh.read()
    i_launch = src.find("LauncherWindow(")
    i_overlay = src.find("overlay = make_lite_overlay(")
    assert i_launch > 0 and i_overlay > 0, (i_launch, i_overlay)
    assert i_launch < i_overlay, "the launcher must be shown before the overlay is created"
    assert '"--no-launcher"' in src
    assert 'if LN.LauncherWindow(' in src
    print("   launcher -> Play -> overlay; --no-launcher skips the window")


def _main() -> int:
    tests = [
        test_quad_does_not_jump_when_the_detection_wobbles,
        test_covered_board_is_kept_for_a_grace_period,
        test_a_warp_that_is_not_the_board_is_never_read,
        test_detection_is_skipped_while_a_piece_is_dragged,
        test_launcher_state_covers_every_state,
        test_launcher_play_button_returns_play,
        test_launcher_close_button_returns_quit,
        test_launcher_shows_update_only_when_a_version_is_out,
        test_launcher_progress_and_restart,
        test_lite_shows_the_launcher_before_the_overlay,
    ]
    for t in tests:
        t()
    print(f"\nV{TAG} TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
