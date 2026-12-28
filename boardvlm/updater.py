#!/usr/bin/env python3
"""Self-update from GitHub Releases (v3.6).

How it works
    1. `latest_release(repo)` asks GitHub for the newest published release:
       GET https://api.github.com/repos/<owner>/<repo>/releases/latest
       If the API is rate-limited (HTTP 403, 60 requests/hour per IP) or unreachable, it falls
       back to `version.txt` on the main branch and builds the asset URL from the tag.
    2. `check_for_update(current)` compares the tag (`v3.7` -> 3.7) with the running version.
    3. `download_asset()` streams the Windows zip (ChessVLM-win64.zip) and checks its SHA-256
       (the `digest` field of the GitHub asset, or the `<asset>.sha256` file next to it).
    4. `stage_update()` unpacks the zip next to the installed folder (.chessvlm-update/new)
       and writes `apply_update.bat`.
    5. `launch_apply()` starts that .bat: it waits until THIS process exits, then swaps
       `ChessVLM` -> `ChessVLM.old`, `new` -> `ChessVLM`, rolls back if anything went wrong,
       and (optionally) restarts the exe. The old folder is deleted.

Nothing is installed silently in the middle of a game: the download happens in a background
thread, the swap happens only after the user closes the app, so the next start is the new
version.  The folder layout must be the PyInstaller one-dir build (`dist/ChessVLM`):
    ChessVLM/chessvlm-live.exe
    ChessVLM/_internal/...
i.e. exactly what `.github/workflows/release.yml` uploads as `ChessVLM-win64.zip`.

No extra dependencies: requests (already in requirements.txt) + stdlib.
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
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

# --------------------------------------------------------------------------- config
# CHANGE THIS to your repository, e.g. "vasya/chess-vlm".  The repo must be PUBLIC:
# the app asks the unauthenticated GitHub API (60 requests/hour per IP is plenty).
# Can also be overridden with --repo owner/name or the env var CHESSVLM_UPDATE_REPO.
DEFAULT_REPO = "haloquit32-lgtm/r1_ai_chess"

API_LATEST = "https://api.github.com/repos/{repo}/releases/latest"
# fallback when the API is rate-limited / blocked: the plain version file on the main branch
RAW_VERSION_URL = "https://raw.githubusercontent.com/{repo}/main/version.txt"
RELEASE_DOWNLOAD = "https://github.com/{repo}/releases/download/{tag}/{asset}"
ASSET_NAME = "ChessVLM-win64.zip"
EXE_NAME = "chessvlm-live.exe"
USER_AGENT = "chess-vlm-updater"
STAGING_NAME = ".chessvlm-update"
STATE_FILE = "update_state.json"
COOLDOWN_S = 6 * 3600          # do not retry a failed/staged update more often than this


class UpdateError(RuntimeError):
    pass


# --------------------------------------------------------------------------- version
def parse_version(v) -> tuple[int, ...]:
    """'v3.7', '3.7.0', 'V3.7-rc1' -> (3, 7) / (3, 7, 0) / (3, 7)."""
    s = str(v or "").strip().lstrip("vV")
    m = re.match(r"(\d+(?:\.\d+)*)", s)
    if not m:
        raise ValueError(f"not a version: {v!r}")
    return tuple(int(x) for x in m.group(1).split("."))


def is_newer(latest, current) -> bool:
    """True if `latest` is strictly newer than `current` (3.7 > 3.6, 3.6.1 > 3.6)."""
    a, b = parse_version(latest), parse_version(current)
    n = max(len(a), len(b))
    return a + (0,) * (n - len(a)) > b + (0,) * (n - len(b))


def _clean_tag(tag) -> str:
    return str(tag or "").strip().lstrip("vV")


# --------------------------------------------------------------------------- release
@dataclass
class Release:
    version: str                 # "3.7"
    tag: str                     # "v3.7"
    asset_url: str               # direct download URL of the zip
    asset_name: str              # "ChessVLM-win64.zip"
    sha256: str | None = None    # from the asset `digest` (GitHub) if present
    sha_url: str | None = None   # fallback: URL of `<asset>.sha256`
    size: int = 0
    notes: str = ""
    page_url: str = ""
    repo: str = ""


def _pick_asset(assets: list[dict], asset_name: str = ASSET_NAME) -> dict | None:
    """Find the Windows zip among release assets (exact name first, then a tolerant match)."""
    for a in assets:
        if str(a.get("name", "")).lower() == asset_name.lower():
            return a
    for a in assets:
        n = str(a.get("name", "")).lower()
        if n.endswith(".zip") and "chessvlm" in n and ("win" in n or "windows" in n):
            return a
    for a in assets:
        n = str(a.get("name", "")).lower()
        if n.endswith(".zip") and "chessvlm" in n:
            return a
    return None


def parse_release(payload: dict, repo: str = "", asset_name: str = ASSET_NAME) -> Release | None:
    """GitHub `releases/latest` JSON -> Release (None if the release has no zip asset)."""
    tag = str(payload.get("tag_name") or payload.get("name") or "").strip()
    version = _clean_tag(tag)
    if not version:
        return None
    try:
        parse_version(version)
    except ValueError:
        return None
    assets = payload.get("assets") or []
    asset = _pick_asset(assets, asset_name)
    if asset is None:
        return None
    sha = None
    digest = str(asset.get("digest") or "").strip().lower()
    if digest.startswith("sha256:"):
        sha = digest.split(":", 1)[1].strip() or None
    sha_url = None
    for a in assets:
        n = str(a.get("name", ""))
        if n == str(asset.get("name", "")) + ".sha256":
            sha_url = a.get("browser_download_url")
            break
    return Release(
        version=version,
        tag=tag,
        asset_url=str(asset.get("browser_download_url") or ""),
        asset_name=str(asset.get("name") or ""),
        sha256=sha,
        sha_url=sha_url,
        size=int(asset.get("size") or 0),
        notes=str(payload.get("body") or ""),
        page_url=str(payload.get("html_url") or ""),
        repo=repo,
    )


def default_repo() -> str:
    return (os.environ.get("CHESSVLM_UPDATE_REPO") or DEFAULT_REPO or "").strip()


def repo_configured(repo: str | None) -> bool:
    r = (repo or default_repo()).strip()
    return bool(r) and "/" in r and not r.upper().startswith("OWNER/") and "YOUR_" not in r.upper()


def _headers(token: str | None = None) -> dict:
    h = {"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"}
    if token:
        h["Authorization"] = f"Bearer {token}"
    return h


def latest_from_raw(repo: str, timeout: float = 6.0, raw_url: str | None = None) -> Release | None:
    """Newest release WITHOUT the GitHub API: read `version.txt` from the main branch.

    The release asset URL is deterministic, so the API is not needed at all:
        https://raw.githubusercontent.com/<repo>/main/version.txt
        https://github.com/<repo>/releases/download/v<version>/ChessVLM-win64.zip
    This is the fallback for the GitHub API rate limit (HTTP 403, 60 requests/hour per IP)
    and for networks where api.github.com is blocked while github.com works.
    """
    import requests

    url = raw_url or RAW_VERSION_URL.format(repo=repo.strip())
    try:
        r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
    except Exception as e:  # noqa: BLE001
        raise UpdateError(f"version.txt is unreachable: {e}") from e
    if r.status_code >= 400:
        raise UpdateError(f"version.txt: HTTP {r.status_code}")
    m = re.search(r"\b(\d+(?:\.\d+)*)\b", r.text)
    if not m:
        raise UpdateError("version.txt has no version number")
    version = m.group(1)
    tag = "v" + version
    zip_url = RELEASE_DOWNLOAD.format(repo=repo.strip(), tag=tag, asset=ASSET_NAME)
    return Release(version=version, tag=tag, asset_url=zip_url, asset_name=ASSET_NAME,
                   sha256=None, sha_url=zip_url + ".sha256", size=0, notes="",
                   page_url=f"https://github.com/{repo.strip()}/releases/tag/{tag}", repo=repo)


def latest_release(repo: str, timeout: float = 6.0, token: str | None = None,
                   api_url: str | None = None, raw_url: str | None = None) -> Release | None:
    """Newest published release: the GitHub API first, `version.txt` as the fallback.

    Raises UpdateError on HTTP / network problems.
    """
    import requests

    url = api_url or API_LATEST.format(repo=repo.strip())
    try:
        r = requests.get(url, headers=_headers(token), timeout=timeout)
    except Exception as e:  # noqa: BLE001
        api_err: Exception = UpdateError(f"GitHub is unreachable: {e}")
    else:
        if r.status_code == 404:
            api_err = UpdateError(f"no releases found: {repo} (is the repository public? is there a Release?)")
        elif r.status_code == 403:
            api_err = UpdateError("GitHub API: rate limit exceeded (60 requests/hour per IP), try again later")
        elif r.status_code >= 400:
            api_err = UpdateError(f"GitHub API {r.status_code}: {r.text[:120]}")
        else:
            try:
                payload = r.json()
            except Exception as e:  # noqa: BLE001
                api_err = UpdateError(f"invalid JSON from GitHub: {e}")
            else:
                return parse_release(payload, repo=repo)
    if api_url is not None:
        raise api_err            # a custom API URL (tests, a mirror): no fallback
    try:
        return latest_from_raw(repo, timeout=timeout, raw_url=raw_url)
    except Exception:            # noqa: BLE001 - report the API error: it is the main path
        raise api_err


def check_for_update(current: str, repo: str | None = None, timeout: float = 6.0,
                     token: str | None = None, api_url: str | None = None,
                     raw_url: str | None = None) -> Release | None:
    """Newest release if it is newer than `current`, else None."""
    rel = latest_release(repo or default_repo(), timeout=timeout, token=token,
                         api_url=api_url, raw_url=raw_url)
    if rel is None:
        return None
    return rel if is_newer(rel.version, current) else None

# --------------------------------------------------------------------------- download
def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_sha256(url: str, timeout: float = 10.0) -> str | None:
    """Read a `<asset>.sha256` file ('<hex>  name.zip' or just '<hex>') -> hex or None."""
    import requests

    try:
        r = requests.get(url, headers=_headers(), timeout=timeout)
        if r.status_code >= 400:
            return None
        m = re.search(r"\b([0-9a-fA-F]{64})\b", r.text)
        return m.group(1).lower() if m else None
    except Exception:  # noqa: BLE001
        return None


def download_asset(url: str, dest, sha256: str | None = None, timeout: float = 30.0,
                   progress: Callable[[int, int], None] | None = None) -> str:
    """Stream the zip to `dest`, verify SHA-256 when given, return the path.

    The file is written to `<dest>.part` and renamed only after the hash matches, so a
    broken download never looks like a finished one.
    """
    import requests

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    h = hashlib.sha256()
    done = 0
    try:
        with requests.get(url, headers=_headers(), stream=True, timeout=timeout) as r:
            if r.status_code >= 400:
                raise UpdateError(f"download failed: HTTP {r.status_code}")
            total = int(r.headers.get("Content-Length") or 0)
            with open(part, "wb") as f:
                for chunk in r.iter_content(1 << 16):
                    if not chunk:
                        continue
                    f.write(chunk)
                    h.update(chunk)
                    done += len(chunk)
                    if progress:
                        progress(done, total)
    except UpdateError:
        try:
            part.unlink()
        except OSError:
            pass
        raise
    except Exception as e:  # noqa: BLE001
        try:
            part.unlink()
        except OSError:
            pass
        raise UpdateError(f"download interrupted: {e}") from e
    got = h.hexdigest().lower()
    if sha256 and got != sha256.strip().lower():
        try:
            part.unlink()
        except OSError:
            pass
        raise UpdateError(f"sha256 mismatch: expected {sha256[:12]}, got {got[:12]}")
    os.replace(part, dest)
    return str(dest)


# --------------------------------------------------------------------------- paths
def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def exe_path() -> Path | None:
    return Path(sys.executable) if is_frozen() else None


def default_install_dir() -> Path | None:
    """Folder that contains chessvlm-live.exe (the PyInstaller one-dir build)."""
    p = exe_path()
    return p.parent if p is not None else None


def state_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_CACHE_HOME") or os.path.join(
        os.path.expanduser("~"), ".cache")
    return Path(base) / "ChessVLM"


def state_path_default() -> Path:
    return state_dir() / STATE_FILE


def read_state(path=None) -> dict:
    p = Path(path) if path else state_path_default()
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def write_state(data: dict, path=None) -> None:
    p = Path(path) if path else state_path_default()
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass


def staging_dir(install_dir) -> Path:
    """Staging folder next to the install dir (same drive -> instant move); temp as fallback."""
    install = Path(install_dir)
    cand = install.parent / STAGING_NAME
    try:
        cand.mkdir(parents=True, exist_ok=True)
        probe = cand / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return cand
    except Exception:  # noqa: BLE001
        d = Path(tempfile.gettempdir()) / "ChessVLM-update"
        d.mkdir(parents=True, exist_ok=True)
        return d


# --------------------------------------------------------------------------- staging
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
                   wait_pid: int | None = None) -> str:
    """The .bat that swaps the folders after the app exits (pure text -> testable).

    `%1` = 1 -> start the new exe after the swap.
    `%2` = PID of the running app: the script waits until that process is gone before it
    touches the folders.  Windows keeps the exe locked while the app is running, so the
    swap can only happen AFTER the exit - doing it when the download finishes fails.
    After that the swap is retried for ~40 seconds (Windows may keep the exe locked for a
    moment longer).  If anything fails, the old folder is restored.
    """
    new_dir = str(Path(new_dir))
    install_dir = str(Path(install_dir))
    old_dir = str(Path(install_dir).parent / (Path(install_dir).name + ".old"))
    return "\r\n".join([
        "@echo off",
        "chcp 65001 >nul",
        "setlocal EnableExtensions",
        "rem chess-vlm self-update (generated by boardvlm/updater.py)",
        'set "RESTART=%~1"',
        'set "WAITPID=%~2"',
        f'set "NEW={new_dir}"',
        f'set "INSTALL={install_dir}"',
        f'set "OLD={old_dir}"',
        f'set "EXE={exe_name}"',
        'set "TRIES=0"',
        'set "WAITN=0"',
        "",
        ":waitpid",
        'if "%WAITPID%"=="" goto wait',
        'tasklist /FI "PID eq %WAITPID%" /FI "IMAGENAME eq %EXE%" /NH 2>nul | find /I "%WAITPID%" >nul',
        "if errorlevel 1 goto wait",
        "set /a WAITN+=1",
        "if %WAITN% GEQ 3600 goto wait",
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
        'if "%RESTART%"=="1" start "" "%INSTALL%\\%EXE%"',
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


def stage_update(zip_path, install_dir, exe_name: str = EXE_NAME, log=None,
                 wait_pid: int | None = None) -> Path:
    """Unpack `zip_path` into the staging folder and write apply_update.bat there.

    Returns the staging folder (it contains `new/` with the new version and the .bat).
    """
    install = Path(install_dir)
    stage = staging_dir(install)
    # wipe a previous attempt
    for name in ("new", "failed.txt", "apply_update.bat", "pending.json"):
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
        raise UpdateError(f"the archive has no {exe_name} - this is not a ChessVLM build")
    new_root = exe.parent
    bat = stage / "apply_update.bat"
    bat.write_text(apply_bat_text(new_root, install, exe_name, wait_pid=wait_pid),
                   encoding="utf-8")
    try:
        (stage / "pending.json").write_text(json.dumps({
            "new_root": str(new_root), "install": str(install), "exe": exe_name,
            "wait_pid": wait_pid,
        }, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass
    if log:
        log(f"[update] unpacked to {new_root}")
    return stage


def launch_apply(stage, wait_pid: int | None = None, restart: bool = False) -> bool:
    """Start apply_update.bat detached and without a console window (Windows).

    Returns True if it was started.  `wait_pid` goes to the .bat as `%2`: the script polls
    tasklist until that process has exited and only then swaps the folders.
    """
    bat = Path(stage) / "apply_update.bat"
    if not bat.is_file():
        return False
    if sys.platform != "win32":
        return False
    # CREATE_NO_WINDOW only: DETACHED_PROCESS must not be combined with it (Windows
    # rejects the pair and a console window would flash on screen)
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        subprocess.Popen(
            ["cmd", "/c", str(bat), "1" if restart else "0",
             "" if wait_pid is None else str(int(wait_pid))],
            creationflags=flags, close_fds=True, cwd=str(stage),
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        return True
    except Exception:  # noqa: BLE001
        return False


# --------------------------------------------------------------------------- orchestration
def auto_update(current: str, *, repo: str | None = None, install_dir=None,
                api_url: str | None = None, state_path=None, cooldown_s: float = COOLDOWN_S,
                force: bool = False, restart: bool = False, pid: int | None = None,
                timeout: float = 6.0, log: Callable[[str], None] | None = print,
                launch: Callable[..., bool] | None = None) -> dict:
    """Check GitHub, download the new zip, stage it and schedule the swap on exit.

    Returns {"status": ..., ...} with status one of:
        up_to_date | scheduled | staged | cooldown | not_frozen | no_repo | no_asset | error
    """
    log = log or (lambda *_: None)
    res: dict = {"status": "unknown", "current": current}
    repo = (repo or default_repo()).strip()
    if not repo_configured(repo):
        res["status"] = "no_repo"
        log("[update] the repository is not configured: set DEFAULT_REPO in boardvlm/updater.py "
            "or pass --repo owner/name")
        return res
    install = Path(install_dir) if install_dir else default_install_dir()
    if install is None:
        res["status"] = "not_frozen"
        log("[update] running from source - auto-update works only for the exe (use git pull)")
        return res
    sp = Path(state_path) if state_path else state_path_default()
    state = read_state(sp)
    now = time.time()
    if not force:
        last = float(state.get("last_attempt") or 0)
        if now - last < cooldown_s:
            res.update(status="cooldown", next_in=int(cooldown_s - (now - last)))
            return res
    try:
        rel = latest_release(repo, timeout=timeout, api_url=api_url)
    except Exception as e:  # noqa: BLE001
        res.update(status="error", error=str(e))
        log(f"[update] {e}")
        return res
    if rel is None:
        res["status"] = "no_asset"
        log("[update] the latest release has no zip build")
        return res
    res["latest"] = rel.version
    if not is_newer(rel.version, current):
        res["status"] = "up_to_date"
        write_state({**state, "last_check": now}, sp)
        return res
    log(f"[update] version {rel.version} is available (you have {current}) - downloading...")
    wait_pid = pid if pid is not None else os.getpid()
    try:
        sha = rel.sha256 or (fetch_sha256(rel.sha_url) if rel.sha_url else None)
        tmp_zip = Path(tempfile.gettempdir()) / f"chessvlm-{rel.version}.zip"
        download_asset(rel.asset_url, tmp_zip, sha256=sha, timeout=max(timeout, 30.0))
        stage = stage_update(tmp_zip, install, log=log, wait_pid=wait_pid)
        try:
            tmp_zip.unlink()          # the unpacked copy lives in the staging folder now
        except OSError:
            pass
    except Exception as e:  # noqa: BLE001
        res.update(status="error", error=str(e))
        write_state({**state, "last_attempt": now, "attempted": rel.version}, sp)
        log(f"[update] {e}")
        return res
    write_state({**state, "last_check": now, "last_attempt": now, "attempted": rel.version}, sp)
    res.update(status="staged", version=rel.version, stage=str(stage), notes=rel.notes,
               page=rel.page_url)
    launcher = launch or launch_apply
    if launcher(stage, wait_pid=wait_pid, restart=restart):
        res["status"] = "scheduled"
        log(f"[update] version {rel.version} will be installed after the app is closed")
    else:
        log(f"[update] version {rel.version} unpacked to {stage}; the swap is not available on this OS")
    return res


class UpdateThread(threading.Thread):
    """Background check + download + stage.  Call `finish()` when the app is about to exit."""

    def __init__(self, current: str, *, repo: str | None = None, install_dir=None,
                 restart: bool = False, log=print, **kw):
        super().__init__(daemon=True, name="chessvlm-update")
        self.current = current
        self.repo = repo
        self.install_dir = install_dir
        self.restart = restart
        self.log = log
        self.kw = kw
        self.result: dict | None = None

    def run(self) -> None:  # pragma: no cover - thin wrapper, covered via auto_update tests
        try:
            self.result = auto_update(self.current, repo=self.repo, install_dir=self.install_dir,
                                      restart=self.restart, log=self.log, **self.kw)
        except Exception as e:  # noqa: BLE001
            self.result = {"status": "error", "error": str(e)}
            self.log(f"[update] {e}")

    def finish(self) -> dict | None:
        """Called on exit: wait a moment for a finishing download, report what will happen."""
        if self.is_alive():
            self.join(timeout=0.2)
        r = self.result or {}
        st = r.get("status")
        if st == "scheduled":
            self.log(f"[update] the next start will be version {r.get('version')}")
        elif st == "staged":
            self.log(f"[update] the new version {r.get('version')} is in {r.get('stage')}")
        return self.result


def start_update_thread(current: str, *, repo: str | None = None, restart: bool = False,
                        log=print) -> UpdateThread:
    t = UpdateThread(current, repo=repo, restart=restart, log=log)
    t.start()
    return t
