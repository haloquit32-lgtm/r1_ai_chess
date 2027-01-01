#!/usr/bin/env python3
"""Tests for v3.7.1 -- a way out of the app (tray + exit hotkey), the deferred update swap
and the blue app icon.

    * icon: assets/chessvlm.ico holds 16..256 px frames, chessvlm.png is 256x256 RGBA,
      the background is really blue (B >> R) and darker than the old pale one, the rook is
      near white and the keyhole is the background blue again
    * tray: menu order/labels/enabled/disabled, the Exit item is wired to on_exit, a raising
      callback does not escape into pystray's thread, start() is safe without a tray,
      notify()/stop() before start() are no-ops, tray_image() gives a 64x64 RGBA picture
    * updater: stage_update() records the version, pending_staged() counts attempts and stops
      after max_attempts, a staging older than the running version is thrown away,
      apply_pending() starts the .bat with restart=True, auto_update(apply_now=False) stages
      without launching anything, the .bat waits a day instead of an hour
    * overlay: request_quit() flips the flag and the next _tick() closes the window
    * live.py: --tray / --exit-hotkey are in --help, finish_process() exists
"""
from __future__ import annotations

import hashlib
import http.server
import io
import json
import os
import socketserver
import subprocess
import sys
import tempfile
import threading
import types
import zipfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from boardvlm import tray, updater  # noqa: E402
from boardvlm.version import __version__  # noqa: E402

ASSETS = Path(ROOT) / "assets"
EXE = updater.EXE_NAME


# --------------------------------------------------------------------------- icon
def test_icon():
    from PIL import Image

    ico_p, png_p = ASSETS / "chessvlm.ico", ASSETS / "chessvlm.png"
    assert ico_p.is_file() and png_p.is_file(), "icon files are missing"
    ico = Image.open(ico_p)
    sizes = set(ico.info.get("sizes") or {ico.size})
    for need in (16, 24, 32, 48, 64, 128, 256):
        assert (need, need) in sizes, f"ico has no {need}px frame: {sorted(sizes)}"
    im = Image.open(png_p).convert("RGBA")
    assert im.size == (256, 256), im.size

    def px(x, y):
        return im.getpixel((x, y))

    # background: clearly blue and not pale any more
    bg = [px(20, 20), px(235, 20), px(20, 235), px(235, 235)]
    for r, g, b, a in bg:
        assert a == 255, "the rounded square must be opaque inside"
        assert b > 180 and b - r > 90, f"background is not blue enough: {(r, g, b)}"
    mean_b = sum(c[2] for c in bg) / len(bg)
    mean_r = sum(c[0] for c in bg) / len(bg)
    assert mean_b - mean_r > 110, (mean_r, mean_b)
    luma = sum(0.299 * r + 0.587 * g + 0.114 * b for r, g, b, _ in bg) / len(bg)
    assert luma < 185, f"the background is still too light (luma {luma:.0f})"
    # top of the gradient is lighter than the bottom
    assert sum(px(128, 12)[:3]) > sum(px(128, 244)[:3])

    # the rook is near white, the keyhole is the blue of the background again
    rook = px(128, 108)
    assert min(rook[:3]) > 230, f"the rook is not white: {rook}"
    key = px(128, 140)
    assert key[2] > 170 and key[2] - key[0] > 90, f"the keyhole is not blue: {key}"
    # the corners are transparent (a rounded square, not a hard 256x256 block)
    assert px(1, 1)[3] < 40 and px(254, 254)[3] < 40
    print("   icon ok")


def test_icon_in_spec_and_bundle():
    spec = (Path(ROOT) / "chessvlm.spec").read_text(encoding="utf-8")
    assert "icon=os.path.join(ROOT, \"assets\", \"chessvlm.ico\")" in spec, "the exe has no icon"
    for mod in ("boardvlm.tray", "pystray._win32"):
        assert f'"{mod}"' in spec, f"{mod} is not in hiddenimports"
    assert "chessvlm.png" in spec, "the tray picture is not bundled"
    req = (Path(ROOT) / "requirements.txt").read_text(encoding="utf-8")
    assert "pystray" in req
    print("   spec/bundle ok")


# --------------------------------------------------------------------------- tray
class _FakeMenuItem:
    def __init__(self, text, action, enabled=True):
        self.text, self.action, self.enabled = text, action, enabled


class _FakeMenu:
    SEPARATOR = object()

    def __init__(self, *items):
        self.items = list(items)


def _fake_lib():
    return types.SimpleNamespace(MenuItem=_FakeMenuItem, Menu=_FakeMenu)


def test_tray_menu_spec():
    calls = []
    t = tray.TrayIcon("3.7.1", on_exit=lambda: calls.append("exit"),
                      on_check_update=lambda: calls.append("update"),
                      on_open_log=lambda: calls.append("log"),
                      on_open_folder=lambda: calls.append("folder"))
    spec = t.menu_spec()
    keys = [k for k, *_ in spec]
    assert keys == ["title", "update", "log", "folder", "exit"], keys
    labels = {k: (text, en) for k, text, _cb, en in spec}
    assert labels["title"] == ("ChessVLM 3.7.1", False), labels["title"]
    assert labels["exit"] == ("Exit", True)
    assert all(en for k, _t, _c, en in spec if k in ("update", "log", "folder", "exit"))
    by_key = {k: cb for k, _t, cb, _e in spec}
    assert by_key["title"] is None
    for k in ("update", "log", "folder", "exit"):
        by_key[k]()
    assert calls == ["update", "log", "folder", "exit"], calls

    # only on_exit is required: the others disappear from the menu
    minimal = tray.TrayIcon("3.7.1", on_exit=lambda: None)
    assert [k for k, *_ in minimal.menu_spec()] == ["title", "exit"]
    print("   tray menu spec ok")


def test_tray_pystray_menu_and_safety():
    lib = _fake_lib()
    calls = []

    def boom():
        raise RuntimeError("nope")

    t = tray.TrayIcon("3.7.1", on_exit=lambda: calls.append("exit"), on_check_update=boom,
                      log=calls.append)
    menu = t._pystray_menu(lib)
    assert isinstance(menu, _FakeMenu)
    kinds = [type(i).__name__ for i in menu.items]
    assert kinds == ["_FakeMenuItem", "object", "_FakeMenuItem", "_FakeMenuItem"], kinds
    assert menu.items[0].text == "ChessVLM 3.7.1" and menu.items[0].enabled is False
    assert menu.items[0].action is None
    update_item, exit_item = menu.items[2], menu.items[3]
    assert update_item.text == "Check for updates" and update_item.enabled is True
    assert exit_item.text == "Exit"
    # pystray calls action(icon, item): the wrapper must call our callback and swallow errors
    update_item.action(None, update_item)
    exit_item.action(None, exit_item)
    assert "exit" in calls
    assert any(isinstance(c, str) and "nope" in c for c in calls), calls
    print("   tray menu wrapper ok")


def test_tray_without_a_tray():
    t = tray.TrayIcon("3.7.1", on_exit=lambda: None)
    assert t.notify("hello") is False          # before start(): a quiet no-op
    t.stop()                                   # stopping before start() must not raise
    assert t.active is False
    logs = []
    t.log = logs.append
    if sys.platform == "win32":
        os.environ["CHESSVLM_NO_TRAY"] = "1"
    try:
        assert t.start() is False, "start() must fail gracefully without a tray"
    finally:
        os.environ.pop("CHESSVLM_NO_TRAY", None)
    assert t.active is False and logs, logs
    t.stop()
    im = tray.tray_image(64)
    assert im.size == (64, 64) and im.mode == "RGBA", (im.size, im.mode)
    assert tray.icon_file("ico") is not None and tray.icon_file("png") is not None
    assert tray.open_path(Path(ROOT) / "definitely-not-here-xyz") is False
    print("   tray fallback ok")


# --------------------------------------------------------------------------- updater
def _make_zip(path: Path) -> None:
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"ChessVLM/{EXE}", b"MZ fake exe")
        zf.writestr("ChessVLM/_internal/base_library.zip", b"x")


def test_stage_records_version_and_pending_flow():
    td = Path(tempfile.mkdtemp())
    install = td / "ChessVLM"
    install.mkdir()
    (install / EXE).write_bytes(b"MZ old")
    zp = td / "new.zip"
    _make_zip(zp)

    stage = updater.stage_update(zp, install, version="3.8.0", wait_pid=1234)
    data = json.loads((Path(stage) / "pending.json").read_text(encoding="utf-8"))
    assert data["version"] == "3.8.0" and data["attempts"] == 0, data
    assert Path(data["new_root"]).name == "ChessVLM"

    # newer than what runs -> offered, and every look counts as an attempt
    p1 = updater.pending_staged(install_dir=install, current="3.7.1")
    assert p1 and p1["version"] == "3.8.0", p1
    assert json.loads((Path(stage) / "pending.json").read_text(encoding="utf-8"))["attempts"] == 1
    p2 = updater.pending_staged(install_dir=install, current="3.7.1")
    p3 = updater.pending_staged(install_dir=install, current="3.7.1")
    assert p2 and p3
    assert updater.pending_staged(install_dir=install, current="3.7.1") is None, "no attempt cap"

    # stale staging: the running version is already newer -> discarded
    updater.stage_update(zp, install, version="3.7.0")
    assert updater.pending_staged(install_dir=install, current="3.7.1") is None
    assert not (Path(stage) / "pending.json").exists(), "the stale staging must be removed"

    # apply_pending starts the .bat with restart=True and the given pid
    updater.stage_update(zp, install, version="3.8.0")
    seen = {}

    def fake_launch(stage_dir, wait_pid=None, restart=False):
        seen.update(stage=str(stage_dir), wait_pid=wait_pid, restart=restart)
        return True

    got = updater.apply_pending("3.7.1", install_dir=install, wait_pid=4242, restart=True,
                                launch=fake_launch)
    assert got and got["version"] == "3.8.0", got
    assert seen == {"stage": str(stage), "wait_pid": 4242, "restart": True}, seen
    # a launcher that refuses -> no pending result
    assert updater.apply_pending("3.7.1", install_dir=install, wait_pid=1,
                                 launch=lambda *a, **k: False) is None
    assert updater.discard_staged(install) is True
    assert not Path(stage).exists()
    print("   pending update flow ok")


def test_auto_update_apply_now_false():
    td = Path(tempfile.mkdtemp())
    install = td / "ChessVLM"
    install.mkdir()
    (install / EXE).write_bytes(b"MZ old")
    zp = td / "new.zip"
    _make_zip(zp)
    calls = []

    # a release with no download at all: checks the "staged, not launched" branch of auto_update
    rel = updater.Release(version="3.8.0", tag="v3.8.0", asset_url="http://x/y.zip",
                          asset_name=updater.ASSET_NAME, sha256=updater.sha256_file(zp), sha_url=None)

    real_stage = updater.stage_update

    def fake_stage(zip_path, install_dir, exe_name=EXE, log=None, wait_pid=None, version=None):
        return real_stage(zp, install_dir, exe_name=exe_name, log=log,
                          wait_pid=wait_pid, version=version)

    saved = (updater.latest_release, updater.download_asset, updater.stage_update)
    try:
        updater.latest_release = lambda *a, **k: rel
        updater.download_asset = lambda *a, **k: str(zp)
        updater.stage_update = fake_stage
        res = updater.auto_update("3.7.1", repo="me/x", install_dir=install,
                                  state_path=td / "state.json", force=True, log=calls.append,
                                  apply_now=False, launch=lambda *a, **k: calls.append("LAUNCH"))
    finally:
        updater.latest_release, updater.download_asset, updater.stage_update = saved
    assert res["status"] == "staged", res
    assert res["version"] == "3.8.0" and res["stage"]
    assert "LAUNCH" not in calls, "apply_now=False must not start the .bat"
    pend = updater.pending_staged(install_dir=install, current="3.7.1")
    assert pend and pend["version"] == "3.8.0", pend
    print("   apply_now=False ok")


def test_bat_waits_a_day():
    bat = updater.apply_bat_text(r"C:\x\.chessvlm-update\new\ChessVLM", r"C:\x\ChessVLM")
    assert "if %WAITN% GEQ 86400 goto wait" in bat
    assert "3600" not in bat, "the bat must not give up after an hour"
    print("   bat wait window ok")


# --------------------------------------------------------------------------- download resume
class _RangeServer:
    """A tiny HTTP server: serves `payload`, can honour Range, can cut the FIRST answer short."""

    def __init__(self, payload: bytes, *, cut: bool = False, honour_range: bool = True):
        outer = self
        self.payload = payload
        self.honour_range = honour_range
        self.cut = cut
        self.cut_left = 1 if cut else 0
        self.requests: list[str | None] = []

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):  # noqa: D401 - silence
                pass

            def do_GET(self):
                rng = self.headers.get("Range")
                outer.requests.append(rng)
                data = outer.payload
                start = 0
                if rng and outer.honour_range:
                    start = int(rng.split("=")[1].split("-")[0] or 0)
                    body = data[start:]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
                else:
                    body = data
                    self.send_response(200)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if outer.cut_left > 0:
                    outer.cut_left -= 1
                    self.wfile.write(body[: max(1, len(body) // 2)])   # ... and die mid-answer
                    self.wfile.flush()
                    self.close_connection = True
                    return
                self.wfile.write(body)

        self.httpd = socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/ChessVLM-win64.zip"
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *a):
        self.httpd.shutdown()
        self.httpd.server_close()


def test_download_resumes_after_a_drop():
    payload = bytes(range(256)) * 4000          # ~1 MB
    sha = hashlib.sha256(payload).hexdigest()
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        # 1) the first answer is cut in half: the retry must ask for the rest and finish
        with _RangeServer(payload, cut=True) as srv:
            out = td / "a.zip"
            got = updater.download_asset(srv.url, out, sha256=sha, tries=3, retry_pause=0.05,
                                         log=lambda *_: None)
            assert Path(got) == out and updater.sha256_file(out) == sha
            assert any(r and r.startswith("bytes=") for r in srv.requests), srv.requests
            assert srv.requests[0] is None, "the first request must be a plain GET"
            assert not out.with_suffix(".zip.part").exists()
        # 2) a server that ignores Range (answers 200 with the whole file) still works
        with _RangeServer(payload, cut=True, honour_range=False) as srv:
            out2 = td / "b.zip"
            got2 = updater.download_asset(srv.url, out2, sha256=sha, tries=3, retry_pause=0.05,
                                          log=lambda *_: None)
            assert updater.sha256_file(out2) == sha and got2 == str(out2)
        # 3) tries=1: a cut transfer fails at once and leaves only the .part (no fake "done")
        with _RangeServer(payload, cut=True) as srv:
            out3 = td / "c.zip"
            try:
                updater.download_asset(srv.url, out3, sha256=sha, tries=1, retry_pause=0.05,
                                       log=lambda *_: None)
                raise AssertionError("expected UpdateError")
            except updater.UpdateError as e:
                assert "interrupted" in str(e) or "14" in str(e), e
            assert not out3.exists()
    print("   download resume ok")


# --------------------------------------------------------------------------- overlay quit
def test_overlay_request_quit():
    from boardvlm import live
    assert callable(getattr(live.TkOverlay, "request_quit", None))
    ov = object.__new__(live.TkOverlay)          # no Tk needed: only the flag logic
    ov._quit = False
    ov._closed = False
    closed = []
    ov.close = lambda: closed.append(1)
    ov.request_quit()
    assert ov._quit is True
    ov._tick()
    assert closed == [1], "the tick loop must close the overlay after request_quit()"
    # a closed overlay ignores the quit flag
    ov2 = object.__new__(live.TkOverlay)
    ov2._quit = True
    ov2._closed = True
    ov2.close = lambda: closed.append(2)
    ov2._tick()
    assert closed == [1], closed
    print("   overlay quit ok")


def test_live_cli_flags():
    env = dict(os.environ)
    env["CHESSVLM_UPDATE_REPO"] = ""
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    kw = dict(capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120, env=env)
    h = subprocess.run([sys.executable, os.path.join(ROOT, "live.py"), "--help"], **kw)
    assert h.returncode == 0, h.stderr
    for flag in ("--tray", "--exit-hotkey"):
        assert flag in h.stdout, flag
    v = subprocess.run([sys.executable, os.path.join(ROOT, "live.py"), "--version"], **kw)
    assert v.stdout.strip() == f"chess-vlm {__version__}", v.stdout
    import importlib
    lv = importlib.import_module("live")
    assert callable(getattr(lv, "finish_process", None))
    print("   live CLI flags ok")


if __name__ == "__main__":
    test_icon()
    test_icon_in_spec_and_bundle()
    test_tray_menu_spec()
    test_tray_pystray_menu_and_safety()
    test_tray_without_a_tray()
    test_stage_records_version_and_pending_flow()
    test_auto_update_apply_now_false()
    test_bat_waits_a_day()
    test_download_resumes_after_a_drop()
    test_overlay_request_quit()
    test_live_cli_flags()
    print("\nV3.7.1 TESTS PASSED")
