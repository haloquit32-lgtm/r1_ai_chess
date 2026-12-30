#!/usr/bin/env python3
"""Tests for v3.25.0-lite.

What is checked here:

  * updates really restart from a staged version: the swap script leaves the install folder
    before moving it (`cd /d "%TEMP%"`), starts the new exe with /D, and `launch_apply`
    starts cmd with a neutral current directory; the manager starts the restart waiter as
    soon as a download is staged (not on the next check hours later);
  * the update progress bar: without Content-Length the release asset size is the total, so
    percent / bar still move; the launcher draws the block inside the slot (constants) and
    the fill is exactly `frac` (no stub at 0%);
  * the launcher is dragged by SCREEN coordinates (x_root / y_root) - canvas coordinates
    moved the window under the pointer and the drag ran crooked; hover redraws are off while
    dragging;
  * the "Train engine" button is gone: no train slot in `launcher_state`, no trainer in lite;
  * boardvlm.engine_sync: manifest parsing, check_and_fetch (updated / unchanged / bad sha /
    no manifest / error), the state file, the background loop calling `apply`;
  * online_learn.resolve_weights prefers the published shared model over the local one;
  * the manifest that ships with the bundled weights matches the bundled file;
  * tools/publish_weights.py builds a valid manifest and refuses a non-network file.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from boardvlm import engine_sync as ES  # noqa: E402
from boardvlm import launcher as LN  # noqa: E402
from boardvlm import online_learn as OL  # noqa: E402
from boardvlm import updater_lite as UL  # noqa: E402
from test_v323 import _FakeManager, _FakeTkModule, _FakeWidget, _PatchedTk  # noqa: E402

TAG = "3.25.0-lite"
BASE = {"state": "up_to_date", "current": "3.25.0", "latest": None, "progress": None}
BUNDLED = Path(ROOT) / "boardvlm" / "data" / "play_net.npz"
MANIFEST = Path(ROOT) / "boardvlm" / "data" / "play_net.json"


def _silent(*_a, **_kw) -> None:
    pass


def _wait(pred, timeout: float = 10.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.01)
    return bool(pred())


# --------------------------------------------------------------------------- 1. the swap .bat
def test_swap_script_leaves_the_install_folder_before_moving_it():
    print("\n[v3.25] the swap .bat: cd /d %TEMP% before the move, start /D in the new folder")
    bat = UL.apply_bat_text(r"C:\Users\u\AppData\Local\.chessvlm-lite-update\new",
                            r"C:\Users\u\Downloads\ChessVLM-Lite", exe_name="chessvlm-lite.exe")
    assert 'cd /d "%TEMP%"' in bat, "the script must not keep the install folder as its cwd"
    i_cd = bat.index('cd /d "%TEMP%"')
    i_move = bat.index('move "%INSTALL%" "%OLD%"')
    assert i_cd < i_move, "cd /d %TEMP% must come BEFORE the folder is moved"
    assert r'start "" /D "%INSTALL%" "%INSTALL%\%EXE%"' in bat, bat
    assert "waitpid" in bat and "tasklist" in bat

    # launch_apply starts cmd with a neutral cwd (never inside the install folder)
    seen: dict = {}

    class _FakePopen:
        def __init__(self, args, **kw):
            seen["args"] = list(args)
            seen["kw"] = dict(kw)

    class _NtOs:
        name = "nt"

    saved_popen = UL.subprocess.Popen
    saved_os = UL.os
    try:
        UL.subprocess.Popen = _FakePopen            # type: ignore[assignment]
        UL.os = _NtOs()                              # type: ignore[assignment]
        stage = Path(tempfile.mkdtemp()) / "stage"
        stage.mkdir()
        (stage / "apply_update.bat").write_text("@echo off", encoding="utf-8")
        ok = UL.launch_apply(stage, wait_pid=4242, restart=True)
    finally:
        UL.subprocess.Popen = saved_popen            # type: ignore[assignment]
        UL.os = saved_os                             # type: ignore[assignment]
    assert ok is True, "launch_apply must start the bat"
    assert seen["kw"].get("cwd") == tempfile.gettempdir(), seen["kw"]
    assert seen["args"][:4] == ["cmd", "/c", str(stage / "apply_update.bat"), "1"], seen["args"]
    assert seen["args"][4] == "4242", seen["args"]
    print("   cd /d %TEMP% -> move -> start /D %INSTALL%; launch_apply cwd=%TEMP%")


# --------------------------------------------------------------------------- 2. the manager
class _FakeSwap:
    def __init__(self, stage: Path):
        self.stage_dir = stage          # NB: not `stage` - that is the method name
        self.downloaded: list[dict] = []
        self.launched: list[dict] = []

    def fetch(self):
        return UL.LiteRelease(version="3.25.1", tag="v3.25.1-lite", asset_url="http://h/z.zip",
                              sha256="b" * 64, size=4096)

    def download(self, url, dest, *, sha256=None, on_progress=None, cancel=None, timeout=30.0,
                 total_hint=None):
        self.downloaded.append({"url": url, "total_hint": total_hint})
        if on_progress:
            on_progress({"downloaded": 2048, "total": 4096, "percent": 50.0, "speed": 1024.0,
                         "eta": 2.0, "elapsed": 1.0})
            on_progress({"downloaded": 4096, "total": 4096, "percent": 100.0, "speed": 1024.0,
                         "eta": 0.0, "elapsed": 2.0})
        Path(dest).write_bytes(b"z" * 4096)
        return sha256 or "c" * 64

    def stage(self, zip_path, install_dir, exe_name, *, version=None, args=None, log=None):
        self.stage_dir.mkdir(parents=True, exist_ok=True)
        (self.stage_dir / "apply_update.bat").write_text("rem test", encoding="utf-8")
        return self.stage_dir

    def launch(self, stage, wait_pid=None, restart=True):
        self.launched.append({"stage": str(stage), "pid": wait_pid, "restart": restart})
        return True


def test_staged_update_starts_the_restart_waiter_immediately():
    print("\n[v3.25] a staged update restarts right away (no waiting for the next check)")
    tmp = Path(tempfile.mkdtemp())
    install = tmp / "ChessVLM-Lite"
    install.mkdir()
    fake = _FakeSwap(tmp / "stage")
    exits: list[int] = []
    mgr = UL.UpdateManager(TAG, install_dir=str(install), fetcher=fake.fetch,
                           downloader=fake.download, stager=fake.stage, launcher=fake.launch,
                           auto_download=True, auto_restart=True, busy=lambda: False,
                           exit_cb=lambda: exits.append(1), log=_silent,
                           idle_s=0.01, poll_s=0.01)
    mgr._cycle()                       # check -> download -> stage -> restart waiter -> install
    assert _wait(lambda: mgr.state == "installing"), mgr.state
    assert fake.launched and fake.launched[0]["restart"] is True, fake.launched
    assert _wait(lambda: bool(exits)), "the app was not asked to exit for the restart"
    assert fake.downloaded[0]["total_hint"] == 4096, fake.downloaded

    # the launcher button path (`download_now`, its own thread) also spawns the waiter
    tmp2 = Path(tempfile.mkdtemp())
    install2 = tmp2 / "ChessVLM-Lite"
    install2.mkdir()
    fake2 = _FakeSwap(tmp2 / "stage")
    man = UL.UpdateManager(TAG, install_dir=str(install2), fetcher=fake2.fetch,
                           downloader=fake2.download, stager=fake2.stage, launcher=fake2.launch,
                           auto_download=False, auto_restart=True, busy=lambda: False,
                           log=_silent, idle_s=0.01, poll_s=0.01)
    man._cycle()
    assert man.state == "available", man.state
    man.set_auto(download=True)
    assert man.download_now() is True
    assert _wait(lambda: man.state == "installing"), man.state
    assert fake2.launched, "download_now -> staged -> the restart waiter must run"
    print("   worker path and download_now path both end in installing + exit")


# --------------------------------------------------------------------------- 3. the progress
def test_download_progress_survives_without_content_length():
    print("\n[v3.25] the download bar: no Content-Length -> the release size is the total")
    data = bytes(range(256)) * 400                        # 100 KB

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"                     # no Content-Length on the wire

        def do_GET(self):                                 # noqa: N802
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.end_headers()
            for i in range(0, len(data), 16384):
                self.wfile.write(data[i:i + 16384])

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port = srv.server_address[1]
    tmp = Path(tempfile.mkdtemp())
    try:
        prog: list[dict] = []
        sha = hashlib.sha256(data).hexdigest()
        got = UL.download_file(f"http://127.0.0.1:{port}/z.zip", tmp / "z.zip", sha256=sha,
                               on_progress=prog.append, chunk=16384, total_hint=len(data))
        assert got == sha
        assert prog and prog[-1]["total"] == len(data), prog[-1]
        assert prog[-1]["percent"] == 100.0, prog[-1]
        assert any(0.0 < p["percent"] < 100.0 for p in prog), "the bar must move, not jump"
        # without a hint the total stays 0 (old behaviour, still no crash)
        prog2: list[dict] = []
        UL.download_file(f"http://127.0.0.1:{port}/z.zip", tmp / "z2.zip",
                         on_progress=prog2.append, chunk=16384)
        assert prog2[-1]["total"] == 0 and prog2[-1]["percent"] == 0.0, prog2[-1]
    finally:
        srv.shutdown()
    print(f"   {len(prog)} reports, the last one 100% of {len(data)} bytes; hint-less stays 0")


def test_launcher_progress_block_geometry():
    print("\n[v3.25] the launcher: the progress block sits inside the slot, the fill is exact")
    x0, y0, x1, y1 = LN.SLOT_RECT
    t, (by0, by1), line = LN.PROGRESS_TITLE_Y, LN.PROGRESS_BAR_Y, LN.PROGRESS_LINE_Y
    assert y0 < t < by0 < by1 < line < y1, (y0, t, by0, by1, line, y1)
    assert LN.HEIGHT == 300 and LN.HEIGHT > y1, (LN.HEIGHT, y1)
    # the fill is `frac`, and 0% draws no fill at all
    src = open(os.path.join(ROOT, "boardvlm", "launcher.py"), encoding="utf-8").read()
    assert "max(12.0" not in src, "the 12px stub at 0% (the wrong bar) must be gone"
    assert "fill_x1 = x0 + max(2.0, span * frac)" in src
    assert "if frac > 0.0:" in src
    # launcher_state: the percent and the fraction agree
    s = LN.launcher_state({**BASE, "state": "downloading", "latest": "3.25.1",
                           "progress": {"percent": 37.0, "total": 100, "downloaded": 37,
                                        "speed": 2048.0, "eta": 10.0}})
    assert s["progress"]["percent"] == 37 and abs(s["progress"]["frac"] - 0.37) < 1e-9, s
    print("   title / bar / line all inside SLOT_RECT; 37% -> 0.37 of the track")


# --------------------------------------------------------------------------- 4. dragging
class _EvR:
    """A Tk event with both widget and screen coordinates."""

    def __init__(self, x: float, y: float, x_root: float, y_root: float):
        self.x, self.y = x, y
        self.x_root, self.y_root = x_root, y_root


class _GeoWidget(_FakeWidget):
    """Records `geometry("...")` strings."""

    def __init__(self, kind: str, master=None):
        super().__init__(kind, master)
        self.geoms: list[str] = []

    def geometry(self, spec=None):
        if spec is not None:
            self.geoms.append(str(spec))
        return None


class _TkMod(_FakeTkModule):
    def Tk(self):
        w = _GeoWidget("Tk")
        w.mainloop = self._mainloop
        self.created.append(("Tk", None))
        self.last = w
        return w


def test_launcher_drag_uses_screen_coordinates():
    print("\n[v3.25] the launcher drag: screen coordinates -> the window follows the cursor 1:1")
    man = _FakeManager({**BASE})
    win = LN.LauncherWindow(TAG, manager=man, log=_silent)
    seen: dict = {}

    def _drag_user():
        """Runs while the window is alive (inside the main loop)."""
        root = win.root
        seen["root"] = root
        root.geoms.clear()
        # press on the header (y=80 < HEADER_H, not on the close button); the window is at 0,0
        win._on_press(_EvR(100, 80, 1100, 580))
        seen["drag0"] = win._drag
        # the pointer moved +40/+20 on SCREEN; the canvas coordinates changed as well (the
        # window moved under it) - only the screen delta may be used
        win._on_drag(_EvR(60, 60, 1140, 600))
        seen["g1"] = root.geoms[-1]
        win._on_drag(_EvR(20, 40, 1160, 620))
        seen["g2"] = root.geoms[-1]
        # dragging is not hovering: no redraw while the pointer is on the move
        hover = win._hover
        win._on_move(_EvR(60, 60, 1140, 600))
        seen["hover_same"] = (win._hover == hover)
        # an event without x_root (old test doubles / odd platforms) still works
        win._drag = None
        win._on_press(_EvR(100, 80, 1100, 580))
        win._on_drag(_EvR(130, 95, 1130, 595))
        seen["g3"] = root.geoms[-1]
        win._on_release(_EvR(130, 95, 1130, 595))
        seen["drag_after_release"] = win._drag

    fake = _TkMod(on_mainloop=_drag_user)
    with _PatchedTk(fake):
        win.show()
    assert seen.get("drag0") == (1100, 580, 0, 0), seen.get("drag0")
    assert seen.get("g1") == "+40+20", seen.get("g1")
    assert seen.get("g2") == "+60+40", seen.get("g2")
    assert seen.get("hover_same") is True, "hover redraws during a drag made it lag"
    assert seen.get("g3") == "+30+15", seen.get("g3")
    assert seen.get("drag_after_release") is None
    print("   screen delta -> +40+20 / +60+40 exactly; no hover redraws while dragging")


# --------------------------------------------------------------------------- 5. engine sync
def _tiny_weights(path: Path, value: float = 1.0) -> Path:
    """A minimal npz with the 12 arrays (not a usable model, only for hashing / loading)."""
    payload = {"W1": np.full((4, 4), value, np.float32), "b1": np.zeros(4, np.float32)}
    for k in ("W2", "W3", "Wv", "Wt0", "Wt1"):
        payload[k] = np.zeros((4, 4), np.float32)
    for k in ("b2", "b3", "bv", "bt0", "bt1"):
        payload[k] = np.zeros(4, np.float32)
    np.savez_compressed(path, **payload)
    return path


def test_engine_sync_manifest_and_fetch():
    print("\n[v3.25] engine_sync: manifest -> compare -> download -> sha256 -> state")
    tmp = Path(tempfile.mkdtemp())
    home = tmp / "home"
    home.mkdir()
    weights = _tiny_weights(tmp / "new.npz", 2.0)
    sha = ES.sha256_file(weights)
    man = {"version": "play-net-2", "sha256": sha, "size": weights.stat().st_size}

    served = {ES.manifest_url("own/repo"): json.dumps(man).encode(),
              ES.weights_url("own/repo"): weights.read_bytes()}

    def fetch(url: str, timeout: float = 8.0) -> bytes:
        if url not in served:
            raise OSError(f"404 {url}")
        return served[url]

    res = ES.check_and_fetch("own/repo", home=home, fetch=fetch, log=_silent)
    assert res["state"] == "updated" and res["version"] == "play-net-2", res
    target = ES.shared_path(home)
    assert target.is_file() and ES.sha256_file(target) == sha, target
    st = json.loads(ES.state_path(home).read_text(encoding="utf-8"))
    assert st["sha256"] == sha and st["version"] == "play-net-2", st

    # second run: the sha is the same -> nothing is downloaded
    def boom(url: str, timeout: float = 8.0) -> bytes:
        if url.endswith(".npz"):
            raise AssertionError("the weights must not be downloaded twice")
        return served[url]

    res2 = ES.check_and_fetch("own/repo", home=home, fetch=boom, log=_silent)
    assert res2["state"] == "unchanged", res2

    # a new version with a wrong sha is refused and the old file stays
    bad = {"version": "play-net-3", "sha256": "0" * 64, "size": 10}
    served[ES.manifest_url("own/repo")] = json.dumps(bad).encode()
    res3 = ES.check_and_fetch("own/repo", home=home, fetch=fetch, log=_silent)
    assert res3["state"] == "error" and "sha256" in res3["error"], res3
    assert ES.sha256_file(target) == sha, "a refused download must not touch the shared file"

    # a broken / missing manifest is "no_manifest", never an exception
    served[ES.manifest_url("own/repo")] = b"not json"
    assert ES.check_and_fetch("own/repo", home=home, fetch=fetch, log=_silent)["state"] == \
        "no_manifest"
    assert ES.parse_manifest({"version": "x", "sha256": "zz"}) is None
    assert ES.parse_manifest({"version": "x"}) is None
    res4 = ES.check_and_fetch("own/repo", home=tmp / "home2",
                              fetch=lambda u, t=8.0: (_ for _ in ()).throw(OSError("offline")),
                              log=_silent)
    assert res4["state"] == "no_manifest", res4
    print("   updated -> unchanged -> bad sha refused -> broken/absent manifest is no_manifest")


def test_engine_sync_loop_calls_apply():
    print("\n[v3.25] EngineSync: the background loop calls apply(path) on a new model")
    calls: list[Path] = []
    results = [{"state": "updated", "path": "/tmp/x/play_net_shared.npz", "version": "v2"},
               {"state": "unchanged"}]

    def checker():
        return results.pop(0) if results else {"state": "unchanged"}

    sync = ES.EngineSync("own/repo", home=Path(tempfile.mkdtemp()), interval_s=0.05,
                         log=_silent, checker=checker)
    sync.set_apply(calls.append)
    sync.start()
    assert _wait(lambda: len(calls) == 1), calls
    assert calls[0] == Path("/tmp/x/play_net_shared.npz"), calls
    assert _wait(lambda: sync.last.get("state") == "unchanged"), sync.last   # loop kept going
    sync.stop()
    print("   apply() got the new file once; the loop kept polling")


def test_resolve_weights_prefers_the_published_model():
    print("\n[v3.25] resolve_weights: --weights > shared (published) > local fine-tune > bundled")
    tmp = Path(tempfile.mkdtemp())
    params = OL.load_params(str(BUNDLED))

    # a "local fine-tune" of this PC (v3.22 layout): meta local_positions > 0
    user = OL.user_weights_path(tmp)
    OL.save_params(params, user, meta={"local_positions": 64, "local_games": 4})
    assert OL.resolve_weights(None, home=tmp) == str(user), "without a shared model the user file wins"

    # the published model arrives -> it wins over the local one
    shared = ES.shared_path(tmp)
    OL.save_params(params, shared, meta={"version": "play-net-2"})
    assert OL.resolve_weights(None, home=tmp) == str(shared), "the published model must win"
    assert OL.resolve_weights("/x/y.npz", home=tmp) == "/x/y.npz", "--weights is still first"

    # a broken shared file is ignored (falls back to the local fine-tune)
    shared.write_bytes(b"not an npz")
    assert OL.resolve_weights(None, home=tmp) == str(user), "a broken shared file must be ignored"
    print("   explicit > shared > local > bundled; a broken shared file falls back")


# --------------------------------------------------------------------------- 6. the shipped data
def test_manifest_matches_the_bundled_weights():
    print("\n[v3.25] boardvlm/data/play_net.json matches the bundled play_net.npz")
    assert MANIFEST.is_file(), "the manifest is what the app polls - it must be in the repo"
    man = ES.parse_manifest(MANIFEST.read_bytes())
    assert man is not None, MANIFEST.read_text(encoding="utf-8")[:200]
    assert man["sha256"] == ES.sha256_file(BUNDLED), "the manifest sha must be the shipped file"
    assert man["size"] == BUNDLED.stat().st_size
    assert man["version"], man

    # tools/publish_weights.py builds the same kind of manifest and refuses junk
    import publish_weights as PW
    tmp = Path(tempfile.mkdtemp())
    man2 = PW.publish(BUNDLED, version="play-net-test", data_dir=tmp, log=_silent)
    assert man2["sha256"] == ES.sha256_file(tmp / "play_net.npz") == man["sha256"]
    parsed = ES.parse_manifest((tmp / "play_net.json").read_bytes())
    assert parsed and parsed["version"] == "play-net-test", parsed
    junk = tmp / "junk.npz"
    junk.write_bytes(b"junk")
    try:
        PW.check_weights(junk)
        raise AssertionError("a non-network file must be refused")
    except SystemExit:
        pass
    print(f"   manifest {man['version']} sha ok; publish_weights builds the same one, junk refused")


# --------------------------------------------------------------------------- 7. wiring
def test_lite_builds_the_brain_from_the_published_weights():
    print("\n[v3.25] lite.py: --engine-sync on, startup check, background swap of the brain")
    with open(os.path.join(ROOT, "lite.py"), encoding="utf-8") as fh:
        src = fh.read()
    assert '"--engine-sync"' in src and 'choices=["on", "off"], default="on"' in src
    i_sync = src.index('a.engine_sync == "on"')
    i_brain = src.index("brain = LiteBrain(a.weights)")
    assert i_sync < i_brain, "the weights are checked BEFORE the brain loads them"
    assert "check_and_fetch" in src
    assert "ES.EngineSync(" in src and "engine_sync.set_apply(" in src
    assert "session.brain = new_brain" in src and "session.engine = new_brain" in src
    assert "trainer" not in src, "no trainer in the app (the model is trained offline)"
    # the exe carries the sync module, not the trainer
    spec = open(os.path.join(ROOT, "chessvlm_lite.spec"), encoding="utf-8").read()
    assert "boardvlm.engine_sync" in spec and "boardvlm.train_lite" not in spec
    print("   startup check before LiteBrain; EngineSync swaps brain/engine; spec carries it")


def test_lite_import_graph_stays_clean():
    print("\n[v3.25] engine_sync imports: stdlib + contrib only (no requests / numpy at import)")
    src = open(os.path.join(ROOT, "boardvlm", "engine_sync.py"), encoding="utf-8").read()
    for bad in ("import requests", "import pystray", "import numpy", "from .lite import"):
        assert bad not in src, bad
    print("   graph clean")


def _main() -> int:
    tests = [
        test_swap_script_leaves_the_install_folder_before_moving_it,
        test_staged_update_starts_the_restart_waiter_immediately,
        test_download_progress_survives_without_content_length,
        test_launcher_progress_block_geometry,
        test_launcher_drag_uses_screen_coordinates,
        test_engine_sync_manifest_and_fetch,
        test_engine_sync_loop_calls_apply,
        test_resolve_weights_prefers_the_published_model,
        test_manifest_matches_the_bundled_weights,
        test_lite_builds_the_brain_from_the_published_weights,
        test_lite_import_graph_stays_clean,
    ]
    for t in tests:
        t()
    print("\nV3.25.0-lite TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
