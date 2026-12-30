"""v3.22.0-lite: self-update for the lite build - check, download with a live progress,
install and RESTART on its own.

Why it is better than the full build's updater:
  * the lite releases are PRE-releases (`v<version>-lite`), and `/releases/latest` never
    returns a pre-release - the release LIST is filtered by the `-lite` tag suffix instead;
  * the download reports its progress (bytes, percent, speed, ETA) to the tray menu, so the
    user sees exactly what is happening instead of "wait and hope";
  * when the new version is staged the app restarts itself (`install_and_restart`) as soon
    as no game is being played - the swap script waits for our PID, replaces the folder and
    starts the new exe with the SAME command line;
  * stdlib only (urllib): no `requests`, so the lite import graph stays clean.

Flow
    check     GET /repos/<repo>/releases?per_page=50  ->  newest `v*-lite` tag with an asset
    download  stream ChessVLM-Lite-win64.zip to %TEMP%; sha256 from the release asset
              (`digest`) or from the sibling `<asset>.sha256` file
    stage     unpack into <install>/.chessvlm-lite-update/new + write apply_update.bat
    install   run that .bat: it waits for OUR pid, swaps the folders, rolls back on failure
              and starts the exe again with the saved command line
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

# --------------------------------------------------------------------------- config
DEFAULT_REPO = "haloquit32-lgtm/r1_ai_chess"
LITE_SUFFIX = "-lite"
ASSET_NAME = "ChessVLM-Lite-win64.zip"
SHA_NAME = ASSET_NAME + ".sha256"
EXE_NAME = "chessvlm-lite.exe"
STAGE_DIRNAME = ".chessvlm-lite-update"
USER_AGENT = "chess-vlm-lite-updater"
API_RELEASES = "https://api.github.com/repos/{repo}/releases?per_page=50"

CHECK_INTERVAL_S = 6 * 3600        # look for a new version every 6 hours
RETRY_INTERVAL_S = 15 * 60         # after a failed download/check try again in 15 minutes
IDLE_FOR_RESTART_S = 5.0           # no board change for this long = the game is over
RESTART_POLL_S = 1.0               # how often the idle check is repeated
CHUNK = 64 * 1024
_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


class UpdateError(RuntimeError):
    """Anything that went wrong on the way to a new version."""


# --------------------------------------------------------------------------- versions
def parse_version(v) -> tuple[int, ...]:
    """'v3.7', '3.22.0', 'V3.22-rc1' -> (3, 7) / (3, 22, 0) / (3, 22)."""
    s = str(v or "").strip().lstrip("vV")
    m = re.match(r"(\d+(?:\.\d+)*)", s)
    if not m:
        raise ValueError(f"not a version: {v!r}")
    return tuple(int(x) for x in m.group(1).split("."))


def is_newer(latest, current) -> bool:
    """True when `latest` is strictly newer than `current` (3.22.1 > 3.22.0)."""
    a, b = parse_version(latest), parse_version(current)
    n = max(len(a), len(b))
    return a + (0,) * (n - len(a)) > b + (0,) * (n - len(b))


def parse_lite_tag(tag) -> str | None:
    """'v3.22.1-lite' -> '3.22.1'; anything else (the main build's tags) -> None."""
    m = re.match(r"^v?(\d+(?:\.\d+)+)-lite$", str(tag or "").strip())
    return m.group(1) if m else None


# --------------------------------------------------------------------------- release
@dataclass
class LiteRelease:
    version: str                      # "3.22.1"
    tag: str                          # "v3.22.1-lite"
    asset_url: str                    # direct download of ChessVLM-Lite-win64.zip
    asset_name: str = ASSET_NAME
    size: int = 0
    sha256: str | None = None         # from the asset `digest` (GitHub) when present
    sha_url: str | None = None        # else: URL of <asset>.sha256
    notes: str = ""
    page_url: str = ""
    repo: str = ""


def _digest_sha(digest) -> str | None:
    """GitHub's `digest` is 'sha256:<hex>' (or None)."""
    s = str(digest or "").strip().lower()
    if s.startswith("sha256:"):
        s = s[7:]
    return s if re.fullmatch(r"[0-9a-f]{64}", s) else None


def _pick_asset(assets: list[dict], name: str = ASSET_NAME) -> dict | None:
    for a in assets or []:
        if str(a.get("name", "")).lower() == name.lower():
            return a
    return None


def pick_lite_release(releases, current: str | None = None, repo: str = "",
                      asset_name: str = ASSET_NAME) -> LiteRelease | None:
    """The newest `v*-lite` release that has the Windows zip and is newer than `current`."""
    best: LiteRelease | None = None
    for rel in releases or []:
        if rel.get("draft"):
            continue
        ver = parse_lite_tag(rel.get("tag_name"))
        if not ver:
            continue
        assets = rel.get("assets") or []
        asset = _pick_asset(assets, asset_name)
        if asset is None or not asset.get("browser_download_url"):
            continue
        sha_asset = _pick_asset(assets, asset_name + ".sha256")
        cand = LiteRelease(
            version=ver, tag=str(rel.get("tag_name")), asset_url=str(asset["browser_download_url"]),
            asset_name=str(asset.get("name") or asset_name), size=int(asset.get("size") or 0),
            sha256=_digest_sha(asset.get("digest")),
            sha_url=str(sha_asset.get("browser_download_url")) if sha_asset else None,
            notes=str(rel.get("body") or ""), page_url=str(rel.get("html_url") or ""), repo=repo)
        if best is None or is_newer(cand.version, best.version):
            best = cand
    if best is None:
        return None
    if current and not is_newer(best.version, current):
        return None
    return best


def _get_json(url: str, timeout: float = 6.0) -> object:
    req = urllib.request.Request(url, headers={
        "User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _get_text(url: str, timeout: float = 6.0) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read(4096).decode("utf-8", "replace")


def check_for_update(current: str, *, repo: str | None = None, timeout: float = 6.0,
                     api_url: str | None = None, fetch_json: Callable[[str], object] | None = None,
                     ) -> LiteRelease | None:
    """Ask GitHub for the releases and return the newest lite one (None = up to date)."""
    repo = (repo or DEFAULT_REPO).strip()
    url = (api_url or API_RELEASES).format(repo=repo)
    payload = (fetch_json or (lambda u: _get_json(u, timeout=timeout)))(url)
    if not isinstance(payload, list):
        msg = ""
        if isinstance(payload, dict):
            msg = str(payload.get("message") or "")
        raise UpdateError(f"unexpected answer from GitHub: {msg or type(payload).__name__}")
    return pick_lite_release(payload, current=current, repo=repo)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest().lower()


def fetch_sha256(url: str, timeout: float = 10.0) -> str | None:
    """Read the `<asset>.sha256` file ('<hex>  ChessVLM-Lite-win64.zip')."""
    try:
        txt = _get_text(url, timeout=timeout).strip()
    except Exception:  # noqa: BLE001 - a missing sidecar is not fatal: the digest may exist
        return None
    m = re.match(r"([0-9a-fA-F]{64})", txt)
    return m.group(1).lower() if m else None


# --------------------------------------------------------------------------- download
def download_file(url: str, dest, *, sha256: str | None = None,
                  on_progress: Callable[[dict], None] | None = None,
                  cancel: threading.Event | None = None, timeout: float = 30.0,
                  chunk: int = CHUNK, total_hint: int | None = None) -> str:
    """Stream `url` to `dest`; sha256 is checked when given.  Returns the sha256.

    `on_progress` gets a dict every chunk:
        {"downloaded", "total", "percent", "speed" (bytes/s), "eta" (s), "elapsed" (s)}
    """
    dest = Path(dest)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT,
                                               "Accept": "application/octet-stream"})
    h = hashlib.sha256()
    done = 0
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            total = int(r.headers.get("Content-Length") or 0)
            if total <= 0 and total_hint:
                # v3.25: some mirrors answer without Content-Length - the release asset size
                # from the GitHub API is the same number, so the bar still moves
                total = int(total_hint)
            with open(dest, "wb") as f:
                while True:
                    if cancel is not None and cancel.is_set():
                        raise UpdateError("download cancelled")
                    block = r.read(chunk)
                    if not block:
                        break
                    f.write(block)
                    h.update(block)
                    done += len(block)
                    if on_progress is not None:
                        el = max(1e-3, time.time() - t0)
                        speed = done / el
                        on_progress({
                            "downloaded": done, "total": total,
                            "percent": (100.0 * done / total) if total else 0.0,
                            "speed": speed,
                            "eta": ((total - done) / speed) if (total and speed > 0) else 0.0,
                            "elapsed": el})
    except urllib.error.HTTPError as e:
        raise UpdateError(f"download failed: HTTP {e.code}") from e
    except urllib.error.URLError as e:
        raise UpdateError(f"download failed: {e.reason}") from e
    got = h.hexdigest().lower()
    if total and done < total:
        raise UpdateError(f"download truncated: {done} of {total} bytes")
    if sha256 and got != str(sha256).strip().lower():
        try:
            dest.unlink()
        except OSError:
            pass
        raise UpdateError(f"sha256 mismatch: expected {sha256}, got {got}")
    return got


# --------------------------------------------------------------------------- install
def default_install_dir() -> Path | None:
    """The folder of the running exe, or None when we are running from source."""
    if not getattr(sys, "frozen", False):
        return None
    return Path(sys.executable).resolve().parent


def state_path_default() -> Path:
    base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"))
    folder = os.path.join(base, "ChessVLM") if os.environ.get("LOCALAPPDATA") \
        else os.path.join(base, ".chessvlm-lite")
    return Path(folder) / "lite_update.json"


def read_state(path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def write_state(data: dict, path) -> None:
    try:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


def _safe_extract(zf: zipfile.ZipFile, dest: Path) -> None:
    dest = dest.resolve()
    for info in zf.infolist():
        name = info.filename.replace("\\", "/")
        if name.startswith("/") or re.match(r"^[A-Za-z]:", name) or ".." in name.split("/"):
            raise UpdateError(f"suspicious path in the archive: {info.filename!r}")
        target = (dest / name).resolve()
        if not str(target).startswith(str(dest)):
            raise UpdateError(f"suspicious path in the archive: {info.filename!r}")
    zf.extractall(dest)


def apply_bat_text(new_dir, install_dir, exe_name: str = EXE_NAME,
                   wait_pid: int | None = None, args_file: str = "args.txt") -> str:
    """The .bat that swaps the folders after the app exits (pure text -> testable).

    `%1` = 1 -> start the new exe after the swap.
    `%2` = PID of the running app: the script waits until that process is gone (Windows keeps
    the exe locked while it runs).  `%3` = extra arguments of the new process, read from
    `args.txt` next to the script (the command line the user started the old version with).
    If anything fails, the old folder is restored.
    """
    new_dir = str(Path(new_dir))
    install_dir = str(Path(install_dir))
    old_dir = str(Path(install_dir).parent / (Path(install_dir).name + ".old"))
    return "\r\n".join([
        "@echo off",
        "chcp 65001 >nul",
        "setlocal EnableExtensions",
        "rem chess-vlm lite self-update (generated by boardvlm/updater_lite.py)",
        'set "RESTART=%~1"',
        'set "WAITPID=%~2"',
        f'set "NEW={new_dir}"',
        f'set "INSTALL={install_dir}"',
        f'set "OLD={old_dir}"',
        f'set "EXE={exe_name}"',
        # v3.25: the swap script is started by the app, so its current folder may BE the
        # install folder - Windows refuses to rename a folder that is some process's current
        # directory ("being used by another process"), the swap failed 20 times and the app
        # never came back.  Leave first, then swap.
        'cd /d "%TEMP%"',
        'set "ARGS="',
        f'if exist "%~dp0{args_file}" for /f "usebackq delims=" %%A in ("%~dp0{args_file}") do set "ARGS=%%A"',
        'set "TRIES=0"',
        'set "WAITN=0"',
        "",
        ":waitpid",
        'if "%WAITPID%"=="" goto wait',
        'tasklist /FI "PID eq %WAITPID%" /FI "IMAGENAME eq %EXE%" /NH 2>nul | find /I "%WAITPID%" >nul',
        "if errorlevel 1 goto wait",
        "set /a WAITN+=1",
        "if %WAITN% GEQ 86400 goto wait",
        "ping -n 2 127.0.0.1 >nul",
        "goto waitpid",
        "",
        ":wait",
        'if exist "%INSTALL%\\%EXE%" goto swap',
        "goto fail",
        "",
        ":swap",
        'if exist "%OLD%" rmdir /s /q "%OLD%"',
        'move "%INSTALL%" "%OLD%" >nul 2>nul',
        "if not errorlevel 1 goto moved",
        "set /a TRIES+=1",
        "if %TRIES% GEQ 20 goto fail",
        "ping -n 2 127.0.0.1 >nul",
        "goto swap",
        "",
        ":moved",
        'move "%NEW%" "%INSTALL%" >nul 2>nul',
        "if errorlevel 1 goto restore",
        'if not exist "%INSTALL%\\%EXE%" goto restore',
        'if "%RESTART%"=="1" start "" /D "%INSTALL%" "%INSTALL%\\%EXE%" %ARGS%',
        'rmdir /s /q "%OLD%" >nul 2>nul',
        'cd /d "%TEMP%"',
        'rmdir /s /q "%~dp0" >nul 2>nul',
        "exit /b 0",
        "",
        ":restore",
        'if exist "%INSTALL%" rmdir /s /q "%INSTALL%"',
        'move "%OLD%" "%INSTALL%" >nul 2>nul',
        ":fail",
        'echo failed > "%~dp0failed.txt"',
        "exit /b 1",
        "",
    ])


def stage_dir(install_dir) -> Path:
    """Where the unpacked new version waits (next to the install folder, same drive)."""
    install = Path(install_dir)
    return install.parent / STAGE_DIRNAME


def stage_update(zip_path, install_dir, exe_name: str = EXE_NAME, *,
                 version: str | None = None, args: list[str] | None = None,
                 log: Callable[[str], None] | None = None) -> Path:
    """Unpack the new zip into the staging folder and write apply_update.bat there."""
    install = Path(install_dir).resolve()
    stage = stage_dir(install)
    for name in ("new", "failed.txt", "apply_update.bat", "pending.json", "args.txt"):
        p = stage / name
        try:
            if p.is_dir():
                shutil.rmtree(p)
            elif p.exists():
                p.unlink()
        except OSError:
            pass
    new = stage / "new"
    new.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(zip_path) as zf:
            _safe_extract(zf, new)
    except zipfile.BadZipFile as e:
        raise UpdateError(f"corrupt update archive: {e}") from e
    exe = next((p for p in new.rglob(exe_name) if p.is_file()), None)
    if exe is None:
        raise UpdateError(f"the archive does not contain {exe_name}")
    if exe.parent != new:
        # the zip has a top folder (ChessVLM-Lite/...): flatten it so `new` is the folder
        top = new
        tmp = stage / "flat"
        shutil.move(str(exe.parent), str(tmp))
        shutil.rmtree(new, ignore_errors=True)
        shutil.move(str(tmp), str(new))
        if log:
            log(f"[update] flattened {top.name} -> new/")
    (stage / "apply_update.bat").write_text(
        apply_bat_text(new, install, exe_name=exe_name, args_file="args.txt"),
        encoding="utf-8")
    if args is not None:
        (stage / "args.txt").write_text(subprocess.list2cmdline(list(args)), encoding="utf-8")
    (stage / "pending.json").write_text(json.dumps(
        {"version": version or "", "exe": exe_name, "created": time.time()}), encoding="utf-8")
    if log:
        log(f"[update] staged {version or ''} in {stage}")
    return stage


def launch_apply(stage, wait_pid: int | None = None, restart: bool = True) -> bool:
    """Start apply_update.bat (detached, no console window).  Windows only."""
    bat = Path(stage) / "apply_update.bat"
    if os.name != "nt" or not bat.is_file():
        return False
    try:
        subprocess.Popen(["cmd", "/c", str(bat), "1" if restart else "0",
                          str(wait_pid if wait_pid is not None else "")],
                         creationflags=_NO_WINDOW, close_fds=True,
                         cwd=tempfile.gettempdir())     # v3.25: never inside %INSTALL%
        return True
    except Exception:  # noqa: BLE001
        return False


# --------------------------------------------------------------------------- the manager
class UpdateManager:
    """Thread-safe state machine behind the tray menu.

    states: idle | checking | up_to_date | available | downloading | verifying | staged |
            installing | error | disabled

    `snapshot()` is what the menu draws; `check_now()` wakes the worker; `install_and_restart()`
    launches the swap script.  `busy()` (a callable) tells whether a game is being played -
    the restart waits until it is safe.
    """

    def __init__(self, current: str, *, repo: str | None = None, install_dir=None,
                 exe_name: str = EXE_NAME, log: Callable[[str], None] | None = print,
                 api_url: str | None = None, interval_s: float = CHECK_INTERVAL_S,
                 retry_s: float = RETRY_INTERVAL_S, state_path=None,
                 auto_download: bool = True, auto_restart: bool = True,
                 busy: Callable[[], bool] | None = None, exit_cb: Callable[[], None] | None = None,
                 on_change: Callable[[dict], None] | None = None,
                 fetcher: Callable[[], LiteRelease | None] | None = None,
                 downloader: Callable[..., str] | None = None,
                 stager: Callable[..., Path] | None = None,
                 launcher: Callable[..., bool] | None = None,
                 idle_s: float = IDLE_FOR_RESTART_S, poll_s: float = RESTART_POLL_S,
                 args: list[str] | None = None, enabled: bool = True):
        self.current = str(current)
        self.repo = repo or DEFAULT_REPO
        self.install_dir = Path(install_dir) if install_dir else default_install_dir()
        self.exe_name = exe_name
        self._log = log or (lambda *_: None)
        self.state_path = Path(state_path) if state_path else state_path_default()
        self.interval_s = float(interval_s)
        self.retry_s = float(retry_s)
        self.auto_download = bool(auto_download)
        self.auto_restart = bool(auto_restart)
        self.busy = busy
        self.exit_cb = exit_cb
        self.on_change = on_change
        self.idle_s = float(idle_s)
        self.poll_s = float(poll_s)
        self.args = list(args or [])

        # injectables (tests replace them; the defaults are the real GitHub / disk ones)
        self._fetch = fetcher or (lambda: check_for_update(
            self.current, repo=self.repo, api_url=api_url))
        self._downloader = downloader or download_file      # NB: not `_download` (a method)
        self._stage = stager or stage_update
        self._launch = launcher or launch_apply

        self.state: str = "idle" if enabled else "disabled"
        self.release: LiteRelease | None = None
        self.progress: dict | None = None
        self.error: str | None = None
        self.last_check: float = 0.0
        self.stage: Path | None = None
        self._lock = threading.RLock()
        self._cancel = threading.Event()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._restart_thread: threading.Thread | None = None   # waits for an idle screen
        self._force = False
        self._installing = False

    # ------------------------------------------------------------------ state
    def snapshot(self) -> dict:
        with self._lock:
            rel = self.release
            return {
                "state": self.state, "current": self.current,
                "latest": rel.version if rel is not None else None,
                "tag": rel.tag if rel is not None else None,
                "notes": rel.notes if rel is not None else "",
                "page": rel.page_url if rel is not None else "",
                "progress": dict(self.progress) if self.progress else None,
                "error": self.error, "last_check": self.last_check,
                "auto_download": self.auto_download, "auto_restart": self.auto_restart,
                "can_install": self.install_dir is not None,
                "install_dir": str(self.install_dir) if self.install_dir else "",
                "staged": self.state == "staged",
            }

    def _set_state(self, state: str, log: str | None = None) -> None:
        with self._lock:
            self.state = state
        if log:
            self._log(log)
        if self.on_change is not None:
            try:
                self.on_change(self.snapshot())
            except Exception:  # noqa: BLE001 - a broken listener must not break the update
                pass

    # ------------------------------------------------------------------ worker
    def start(self) -> None:
        """Start the background loop: check, download, stage, restart when idle."""
        if self.state == "disabled":
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="chessvlm-lite-update",
                                        daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._cancel.set()
        self._wake.set()

    def set_auto(self, *, download: bool | None = None, restart: bool | None = None) -> None:
        """The menu toggles: auto-download / auto-restart."""
        with self._lock:
            if download is not None:
                self.auto_download = bool(download)
            if restart is not None:
                self.auto_restart = bool(restart)
        self._wake.set()
        if self.on_change is not None:
            try:
                self.on_change(self.snapshot())
            except Exception:  # noqa: BLE001
                pass

    def download_now(self) -> bool:
        """Download an already found version (the menu's 'Download vX' entry)."""
        with self._lock:
            if self.state != "available" or self.release is None:
                return False
        threading.Thread(target=self._download, name="chessvlm-lite-download",
                         daemon=True).start()
        return True

    def check_now(self) -> None:
        """Ask the worker to look for an update right now (the menu button)."""
        self._force = True
        self._wake.set()
        if self._thread is None or not self._thread.is_alive():
            threading.Thread(target=self._cycle, name="chessvlm-lite-check",
                             daemon=True).start()

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.clear()
            try:
                self._cycle()
            except Exception as e:  # noqa: BLE001 - the worker must survive anything
                with self._lock:
                    self.error = str(e)
                self._set_state("error", f"[update] {e}")
            wait = self.retry_s if self.state in ("error", "available") else self.interval_s
            self._wake.wait(wait)

    def _cycle(self) -> None:
        """One full pass: check -> download -> stage -> wait for an idle screen -> install.

        The wait for an idle screen is NOT done here (v3.22.0: it runs in its own thread) -
        `_cycle()` returns at once, so the worker keeps answering the tray menu
        ("Check for updates" / "Download now") while a game is still being played.
        """
        if self.state == "disabled" or self._stop.is_set():
            return
        if self.state in ("staged", "installing"):
            self._spawn_restart_wait()
            return
        if self.state in ("downloading", "verifying", "checking"):
            return
        self._check()
        if self.state == "available" and self.auto_download:
            self._download()
        if self.state == "staged":
            self._spawn_restart_wait()

    def _spawn_restart_wait(self) -> None:
        """Start (once) the thread that waits for the game to end and then restarts.

        One waiter at a time: the worker loop calls `_cycle()` every few hours and must not
        pile up restart threads.  The waiter itself is `_maybe_restart` (blocking on purpose).
        """
        if self.state != "staged" or not self.auto_restart or self._stop.is_set():
            return
        t = self._restart_thread
        if t is not None and t.is_alive():
            return
        self._restart_thread = threading.Thread(target=self._maybe_restart,
                                               name="chessvlm-lite-restart", daemon=True)
        self._restart_thread.start()

    def _check(self) -> None:
        with self._lock:
            self._force = False
        self._set_state("checking")
        try:
            rel = self._fetch()
        except Exception as e:  # noqa: BLE001 - no network is a normal situation
            with self._lock:
                self.error = str(e)
                self.last_check = time.time()
            self._set_state("error", f"[update] check failed: {e}")
            return
        with self._lock:
            self.last_check = time.time()
            self.release = rel
            self.error = None
        if rel is None:
            self._set_state("up_to_date", f"[update] up to date ({self.current})")
            return
        self._set_state("available", f"[update] {rel.version} is available (you have "
                                     f"{self.current})")

    def _download(self) -> None:
        rel = self.release
        if rel is None:
            return
        self._cancel.clear()
        self._set_state("downloading", f"[update] downloading {rel.version}...")
        tmp = Path(tempfile.gettempdir()) / f"chessvlm-lite-{rel.version}.zip"
        sha = rel.sha256 or (fetch_sha256(rel.sha_url) if rel.sha_url else None)

        def on_progress(p: dict) -> None:
            with self._lock:
                self.progress = dict(p)
            if self.on_change is not None:
                try:
                    self.on_change(self.snapshot())
                except Exception:  # noqa: BLE001
                    pass

        try:
            self._downloader(rel.asset_url, tmp, sha256=sha, on_progress=on_progress,
                             cancel=self._cancel, total_hint=(rel.size or None))
            self.progress = {"downloaded": rel.size or tmp.stat().st_size,
                             "total": rel.size or tmp.stat().st_size, "percent": 100.0,
                             "speed": 0.0, "eta": 0.0, "elapsed": 0.0}
            self._set_state("verifying")
            if self.install_dir is None:
                self.error = "not a frozen build: get the zip from the release page"
                self._set_state("available", "[update] running from source: nothing to install")
                return
            self.stage = self._stage(tmp, self.install_dir, self.exe_name,
                                     version=rel.version, args=self.args, log=self._log)
            try:
                tmp.unlink()
            except OSError:
                pass
            self.error = None
            self._set_state("staged", f"[update] {rel.version} is ready - restarting when idle")
            # v3.25: the download may have been started by the launcher button (`download_now`)
            # in its own thread - the worker loop has to see "staged" right away, otherwise the
            # auto-restart only happened on the next check (hours later)
            self._wake.set()
            self._spawn_restart_wait()
        except Exception as e:  # noqa: BLE001
            with self._lock:
                self.error = str(e)
            self._set_state("error", f"[update] {e}")

    def _maybe_restart(self) -> None:
        """Restart into the new version once no game is being played."""
        if self.state != "staged" or not self.auto_restart:
            return
        if not self._wait_idle():
            return
        if not self.auto_restart:
            return                     # the menu switch was turned off while we were waiting
        self.install_and_restart()

    def _wait_idle(self) -> bool:
        """Block while the screen is busy (a game is live).  False when stopped meanwhile."""
        if self.busy is None:
            return True
        while not self._stop.is_set():
            try:
                if not self.busy():
                    return True
            except Exception:  # noqa: BLE001 - an unclear state is "not busy"
                return True
            self._stop.wait(self.poll_s)
        return False

    def install_and_restart(self) -> bool:
        """Launch the swap script (wait for our PID -> replace -> start the new exe)."""
        with self._lock:
            if self.state != "staged" or self.stage is None or self._installing:
                return False
            self._installing = True
        ok = False
        try:
            ok = bool(self._launch(self.stage, wait_pid=os.getpid(), restart=True))
        except Exception as e:  # noqa: BLE001
            with self._lock:
                self.error = str(e)
            self._set_state("error", f"[update] restart failed: {e}")
            self._installing = False
            return False
        if not ok:
            with self._lock:
                self.error = "the restart script could not be started"
            self._set_state("error", "[update] restart is not available on this system")
            self._installing = False
            return False
        self._set_state("installing", "[update] restarting into the new version...")
        self._stop.set()
        if self.exit_cb is not None:
            threading.Thread(target=self._call_exit, daemon=True).start()
        return True

    def _call_exit(self) -> None:
        time.sleep(0.4)            # let the log line flush before the process goes away
        try:
            self.exit_cb()          # type: ignore[misc]
        except Exception:  # noqa: BLE001
            os._exit(0)


def write_pending_report(stage, path=None) -> None:
    """(kept for symmetry with the main build's updater: not needed for the auto-restart)"""
    if not stage:
        return
    data = read_state(stage / "pending.json")
    if path:
        write_state(data, path)
