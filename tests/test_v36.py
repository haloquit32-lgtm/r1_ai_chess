#!/usr/bin/env python3
"""Tests for v3.6 -- auto-update from GitHub Releases.

    * version compare: 3.7 > 3.6, 3.6.1 > 3.6, 3.6 == 3.6, 'v3.7' == '3.7'
    * parse_release: picks ChessVLM-win64.zip, reads `digest` sha256, falls back to `.sha256`,
      returns None when the release has no zip asset
    * a real HTTP round-trip against a local server: latest release -> download -> sha256 check
      (a wrong hash must fail and leave no file) -> stage -> apply bat text
    * stage_update unpacks ChessVLM/chessvlm-live.exe from the zip, rejects zip-slip paths,
      rejects a zip without the exe
    * the apply .bat: quotes paths, retries the move, restores the old folder on failure
    * auto_update: no_repo / not_frozen / up_to_date / scheduled / cooldown / error
    * live.py: --version prints the version, --help lists the update flags
"""
from __future__ import annotations

import functools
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
import zipfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from boardvlm import updater  # noqa: E402
from boardvlm.version import __version__  # noqa: E402

EXE = updater.EXE_NAME
ASSET = updater.ASSET_NAME


# --------------------------------------------------------------------------- helpers
def _make_zip(path: Path, exe_name: str = EXE, prefix: str = "ChessVLM", extra: dict | None = None) -> str:
    """A zip shaped like the CI build: ChessVLM/chessvlm-live.exe + _internal/...; returns sha256."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{prefix}/{exe_name}", b"MZ fake exe " + b"x" * 1000)
        zf.writestr(f"{prefix}/_internal/base_library.zip", b"fake internal")
        zf.writestr(f"{prefix}/_internal/boardvlm/data/cnn.npz", b"fake weights")
        for k, v in (extra or {}).items():
            zf.writestr(f"{prefix}/{k}", v)
    data = buf.getvalue()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


class _Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):  # noqa: D401
        pass


class _Server:
    """Serve a temp folder over HTTP on a free port."""

    def __init__(self, folder: Path):
        self.folder = folder
        handler = functools.partial(_Quiet, directory=str(folder))
        self.httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
        self.httpd.allow_reuse_address = True
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *a):
        self.httpd.shutdown()
        self.httpd.server_close()

    def url(self, name: str) -> str:
        return f"http://127.0.0.1:{self.port}/{name}"


def _release_json(port_url, tag="v3.7", digest=True, sha_name="ChessVLM-win64.zip.sha256",
                  asset_name=ASSET, size=1234, with_asset=True):
    base = port_url.rstrip("/")
    assets = []
    if with_asset:
        a = {"name": asset_name, "browser_download_url": f"{base}/{asset_name}",
             "size": size}
        if digest:
            a["digest"] = "sha256:" + "a" * 64
        assets.append(a)
        assets.append({"name": sha_name, "browser_download_url": f"{base}/{sha_name}", "size": 80})
    return {"tag_name": tag, "name": tag, "html_url": f"{base}/releases/tag/{tag}",
            "body": "notes " + tag, "assets": assets}


# --------------------------------------------------------------------------- tests
def test_versions():
    assert updater.parse_version("v3.7") == (3, 7)
    assert updater.parse_version("3.7.0") == (3, 7, 0)
    assert updater.parse_version("V3.7-rc1") == (3, 7)
    assert updater.parse_version("v10.2") == (10, 2)
    assert updater.is_newer("3.7", "3.6")
    assert updater.is_newer("v3.7", "3.6")
    assert updater.is_newer("3.6.1", "3.6")
    assert updater.is_newer("3.10", "3.9")
    assert not updater.is_newer("3.6", "3.6")
    assert not updater.is_newer("3.6.0", "3.6")
    assert not updater.is_newer("3.5", "3.6")
    assert not updater.is_newer("3.6.1", "3.7")
    try:
        updater.parse_version("nightly")
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
    assert updater.parse_version(__version__) >= (3, 6)
    print("   versions ok")


def test_parse_release():
    rel = updater.parse_release(_release_json("http://x"), repo="me/chess-vlm")
    assert rel is not None
    assert rel.version == "3.7" and rel.tag == "v3.7"
    assert rel.asset_name == ASSET and rel.asset_url == f"http://x/{ASSET}"
    assert rel.sha256 == "a" * 64                     # from `digest`
    assert rel.sha_url == f"http://x/{ASSET}.sha256"
    assert rel.notes == "notes v3.7"
    # no digest -> sha256 stays None, sha_url is there as a fallback
    rel2 = updater.parse_release(_release_json("http://x", digest=False))
    assert rel2 is not None and rel2.sha256 is None and rel2.sha_url
    # tolerant asset name matching
    rel3 = updater.parse_release(_release_json("http://x", asset_name="ChessVLM-v3.7-win64.zip"))
    assert rel3 is not None and rel3.asset_name == "ChessVLM-v3.7-win64.zip"
    # no zip in the release -> None
    assert updater.parse_release(_release_json("http://x", with_asset=False)) is None
    # a non-version tag -> None
    assert updater.parse_release({"tag_name": "nightly", "assets": []}) is None
    print("   parse_release ok")


def test_http_roundtrip_and_stage():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        srv_dir = td / "srv"
        srv_dir.mkdir()
        zip_path = srv_dir / ASSET
        good_sha = _make_zip(zip_path)
        (srv_dir / (ASSET + ".sha256")).write_text(f"{good_sha}  {ASSET}\n", encoding="utf-8")
        with _Server(srv_dir) as srv:
            payload = _release_json(srv.url(""), digest=False)
            (srv_dir / "latest.json").write_text(json.dumps(payload), encoding="utf-8")
            api = srv.url("latest.json")
            rel = updater.latest_release("me/chess-vlm", api_url=api)
            assert rel is not None and rel.version == "3.7"
            assert rel.sha256 is None and rel.sha_url == srv.url(ASSET + ".sha256")
            # check_for_update: newer -> Release, same -> None
            assert updater.check_for_update("3.6", repo="me/chess-vlm", api_url=api) is not None
            assert updater.check_for_update("3.7", repo="me/chess-vlm", api_url=api) is None
            # sha from the .sha256 file
            sha = updater.fetch_sha256(rel.sha_url)
            assert sha == good_sha
            # download + verify
            out = td / "dl" / "v37.zip"
            got = updater.download_asset(rel.asset_url, out, sha256=sha)
            assert Path(got) == out and updater.sha256_file(out) == good_sha
            assert not out.with_suffix(".zip.part").exists()
            # a wrong hash must fail and leave nothing behind
            bad = td / "dl" / "bad.zip"
            try:
                updater.download_asset(rel.asset_url, bad, sha256="0" * 64)
                raise AssertionError("expected UpdateError")
            except updater.UpdateError as e:
                assert "sha256" in str(e)
            assert not bad.exists() and not bad.with_suffix(".zip.part").exists()
            # stage into a fake install dir
            install = td / "apps" / "ChessVLM"
            install.mkdir(parents=True)
            (install / EXE).write_bytes(b"old exe")
            (install / "_internal").mkdir()
            (install / "_internal" / "old.txt").write_text("old")
            stage = updater.stage_update(out, install)
            new_root = stage / "new" / "ChessVLM"
            assert (new_root / EXE).is_file()
            assert (new_root / "_internal" / "boardvlm" / "data" / "cnn.npz").is_file()
            bat = (stage / "apply_update.bat").read_text(encoding="utf-8")
            assert str(new_root) in bat and str(install) in bat
            assert str(install) + ".old" in bat
            assert "TRIES" in bat and "goto swap" in bat
            assert ':restore' in bat and "goto fail" in bat
            assert "failed.txt" in bat
            assert "RESTART" in bat
            assert 'set "WAITPID=%~2"' in bat and "tasklist" in bat
            pend = json.loads((stage / "pending.json").read_text(encoding="utf-8"))
            assert pend["new_root"] == str(new_root) and pend["exe"] == EXE
            assert pend["wait_pid"] is None
            # staging with a PID: the .bat waits for it and pending.json records it
            stage_pid = updater.stage_update(out, install, wait_pid=4242)
            bat_pid = (stage_pid / "apply_update.bat").read_text(encoding="utf-8")
            assert 'set "WAITPID=%~2"' in bat_pid
            assert 'tasklist /FI "PID eq %WAITPID%" /FI "IMAGENAME eq %EXE%"' in bat_pid
            assert "if errorlevel 1 goto wait" in bat_pid
            assert json.loads((stage_pid / "pending.json").read_text(encoding="utf-8"))["wait_pid"] == 4242
            # staging again wipes the previous attempt
            stage2 = updater.stage_update(out, install)
            assert stage2 == stage and (stage2 / "new" / "ChessVLM" / EXE).is_file()
            # zip without the exe -> UpdateError
            badzip = td / "noexe.zip"
            with zipfile.ZipFile(badzip, "w") as zf:
                zf.writestr("ChessVLM/readme.txt", "no exe here")
            try:
                updater.stage_update(badzip, install)
                raise AssertionError("expected UpdateError")
            except updater.UpdateError as e:
                assert "chessvlm-live.exe" in str(e)
            # zip-slip -> UpdateError
            slip = td / "slip.zip"
            with zipfile.ZipFile(slip, "w") as zf:
                zf.writestr("../evil.exe", b"x")
                zf.writestr(f"ChessVLM/{EXE}", b"MZ")
            try:
                updater.stage_update(slip, install)
                raise AssertionError("expected UpdateError")
            except updater.UpdateError as e:
                assert "path" in str(e)
            assert not (td / "evil.exe").exists()
    print("   http roundtrip + stage ok")


def test_auto_update_flow():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        srv_dir = td / "srv"
        srv_dir.mkdir()
        zip_path = srv_dir / ASSET
        sha = _make_zip(zip_path)
        with _Server(srv_dir) as srv:
            payload = _release_json(srv.url(""), digest=False)
            payload["assets"][0]["digest"] = "sha256:" + sha
            payload["assets"][0]["size"] = (srv_dir / ASSET).stat().st_size
            (srv_dir / "latest.json").write_text(json.dumps(payload), encoding="utf-8")
            api = srv.url("latest.json")
            install = td / "apps" / "ChessVLM"
            install.mkdir(parents=True)
            (install / EXE).write_bytes(b"old exe")
            state = td / "state.json"
            logs: list[str] = []
            calls: list[dict] = []

            def fake_launch(stage, wait_pid=None, restart=False):
                calls.append({"stage": str(stage), "restart": restart, "wait_pid": wait_pid})
                return True

            res = updater.auto_update("3.6", repo="me/chess-vlm", install_dir=install, api_url=api,
                                      state_path=state, force=True, log=logs.append, launch=fake_launch)
            assert res["status"] == "scheduled", res
            assert res["version"] == "3.7"
            assert calls and calls[0]["restart"] is False
            assert calls[0]["wait_pid"] == os.getpid(), calls[0]     # the .bat waits for the running app
            assert Path(calls[0]["stage"]).is_dir()
            assert any("3.7" in m for m in logs)
            st = json.loads(state.read_text(encoding="utf-8"))
            assert st["attempted"] == "3.7" and st["last_attempt"] > 0
            # second call within the cooldown: no HTTP, no download
            res2 = updater.auto_update("3.6", repo="me/chess-vlm", install_dir=install, api_url=api,
                                       state_path=state, log=logs.append, launch=fake_launch)
            assert res2["status"] == "cooldown", res2
            assert len(calls) == 1
            # force=True overrides the cooldown
            res3 = updater.auto_update("3.6", repo="me/chess-vlm", install_dir=install, api_url=api,
                                       state_path=state, force=True, log=logs.append, launch=fake_launch)
            assert res3["status"] == "scheduled"
            # already up to date
            res4 = updater.auto_update("3.7", repo="me/chess-vlm", install_dir=install, api_url=api,
                                       state_path=state, force=True, log=logs.append, launch=fake_launch)
            assert res4["status"] == "up_to_date", res4
            # launcher not available (non-Windows): staged, not scheduled
            res5 = updater.auto_update("3.6", repo="me/chess-vlm", install_dir=install, api_url=api,
                                       state_path=state, force=True, log=logs.append,
                                       launch=lambda *a, **k: False)
            assert res5["status"] == "staged", res5
            # 404 -> error, not a crash
            res6 = updater.auto_update("3.6", repo="me/chess-vlm", install_dir=install,
                                       api_url=srv.url("nope.json"), state_path=state, force=True,
                                       log=logs.append, launch=fake_launch)
            assert res6["status"] == "error" and ("found" in res6["error"] or "404" in res6["error"]), res6
        # repo not configured / not frozen
        res7 = updater.auto_update("3.6", repo="OWNER/chess-vlm", install_dir=td, force=True,
                                   log=lambda *_: None)
        assert res7["status"] == "no_repo"
        res8 = updater.auto_update("3.6", repo="me/chess-vlm", install_dir=None, force=True,
                                   log=lambda *_: None)
        if not updater.is_frozen():
            assert res8["status"] == "not_frozen"
    print("   auto_update flow ok")


def test_update_thread():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        srv_dir = td / "srv"
        srv_dir.mkdir()
        sha = _make_zip(srv_dir / ASSET)
        with _Server(srv_dir) as srv:
            payload = _release_json(srv.url(""))
            payload["assets"][0]["digest"] = "sha256:" + sha
            payload["assets"][0]["size"] = (srv_dir / ASSET).stat().st_size
            (srv_dir / "latest.json").write_text(json.dumps(payload), encoding="utf-8")
            install = td / "apps" / "ChessVLM"
            install.mkdir(parents=True)
            (install / EXE).write_bytes(b"old exe")
            t = updater.UpdateThread("3.6", repo="me/chess-vlm", install_dir=install,
                                     log=lambda *_: None, api_url=srv.url("latest.json"),
                                     state_path=td / "state.json", force=True,
                                     launch=lambda *a, **k: True)
            t.start()
            t.join(timeout=20)
            assert t.result and t.result["status"] == "scheduled", t.result
            t.finish()          # must not raise
    print("   update thread ok")


def test_bat_text_quoting():
    bat = updater.apply_bat_text(r"C:\new dir\ChessVLM", r"C:\Program Files\ChessVLM")
    assert 'set "NEW=C:\\new dir\\ChessVLM"' in bat
    assert 'set "INSTALL=C:\\Program Files\\ChessVLM"' in bat
    assert 'set "OLD=C:\\Program Files\\ChessVLM.old"' in bat
    assert bat.count('move "%INSTALL%" "%OLD%"') == 1
    assert bat.count('move "%NEW%" "%INSTALL%"') == 1
    assert "ping -n 2 127.0.0.1" in bat
    assert "@echo off" in bat.splitlines()[0]
    # the folders are touched only after the running app has exited
    for part in (':waitpid', 'set "WAITPID=%~2"', 'if "%WAITPID%"=="" goto wait',
                 'tasklist /FI "PID eq %WAITPID%"', 'find /I "%WAITPID%"',
                 "if errorlevel 1 goto wait", "WAITN", 'cd /d "%TEMP%"'):
        assert part in bat, part
    assert bat.index(":waitpid") < bat.index(":swap") < bat.index('move "%INSTALL%" "%OLD%"')
    print("   bat text ok")


def test_live_cli():
    env = dict(os.environ)
    env["CHESSVLM_UPDATE_REPO"] = ""
    # the text is ASCII; on Windows a pipe is not UTF-8 by default, so force UTF-8 on both sides
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    kw = dict(capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120, env=env)
    out = subprocess.run([sys.executable, os.path.join(ROOT, "live.py"), "--version"], **kw)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == f"chess-vlm {__version__}", out.stdout
    h = subprocess.run([sys.executable, os.path.join(ROOT, "live.py"), "--help"], **kw)
    assert h.returncode == 0, h.stderr
    for flag in ("--update-now", "--update-check", "--update-restart", "--repo", "--version"):
        assert flag in h.stdout, flag
    print("   live CLI ok")


if __name__ == "__main__":
    test_versions()
    test_parse_release()
    test_http_roundtrip_and_stage()
    test_auto_update_flow()
    test_update_thread()
    test_bat_text_quoting()
    test_live_cli()
    print("\nV3.6 TESTS PASSED")
