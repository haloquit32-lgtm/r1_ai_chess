#!/usr/bin/env python3
"""Version manager for the launcher (v3.8).

Every release lives in its own folder, so any number of versions can be installed side by
side and never touch each other:

    %LOCALAPPDATA%/ChessVLM/versions/3.7.1/chessvlm-live.exe
    %LOCALAPPDATA%/ChessVLM/versions/3.6.1/chessvlm-live.exe

* `install_zip(zip_path, version)` unpacks a `ChessVLM-win64.zip` into that folder (the zip
  has a top-level `ChessVLM/` folder - it is flattened).
* `download_version(version)` pulls `https://github.com/<repo>/releases/download/v<ver>/
  ChessVLM-win64.zip`, verifies SHA-256 when the release API gives one, then installs it.
  Any version that has a release can be installed: 3.6, 3.7.0, 1.0 ...
* `available_versions()` lists the tags GitHub has (newest first); `latest_version()` is the
  newest one - the launcher uses it for the "update available" hint.
* `remove(version)` deletes the folder (the launcher asks first).

Nothing here touches the running app: the launcher only runs the exe of the chosen folder.
"""
from __future__ import annotations

import os
import re
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

from . import updater

RELEASES_API = "https://api.github.com/repos/{repo}/releases?per_page=50"
EXE_STEM = "chessvlm-live"


def exe_name() -> str:
    return EXE_STEM + (".exe" if sys.platform == "win32" else "")


def versions_root() -> Path:
    """Where installed versions live.  CHESSVLM_VERSIONS_DIR overrides (tests, portable mode)."""
    env = os.environ.get("CHESSVLM_VERSIONS_DIR")
    if env:
        return Path(env)
    return updater.state_dir() / "versions"


def _ver_key(v: str) -> tuple[int, ...]:
    try:
        return updater.parse_version(v)
    except Exception:  # noqa: BLE001
        return (0,)


def find_exe(folder: Path) -> Path | None:
    """The live exe inside an installed version folder (it may sit one level down)."""
    name = exe_name()
    cands = [folder / name]
    try:
        cands += sorted(folder.rglob(name))
    except OSError:
        pass
    for p in cands:
        try:
            if p.is_file():
                return p
        except OSError:
            continue
    return None


def folder_size_mb(path: Path) -> float:
    total = 0
    try:
        for root, _dirs, files in os.walk(path):
            for f in files:
                try:
                    total += os.path.getsize(os.path.join(root, f))
                except OSError:
                    pass
    except OSError:
        pass
    return round(total / (1024 * 1024), 1)


def installed(root: Path | None = None) -> list[dict]:
    """Installed versions, newest first: [{"version", "dir", "exe", "size_mb"}]."""
    root = Path(root) if root else versions_root()
    out: list[dict] = []
    if not root.is_dir():
        return out
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        exe = find_exe(d)
        if exe is None:
            continue
        out.append({"version": d.name, "dir": d, "exe": exe,
                    "size_mb": folder_size_mb(d)})
    out.sort(key=lambda r: _ver_key(r["version"]), reverse=True)
    return out


def bundled_version() -> dict | None:
    """The exe sitting next to the launcher (the copy that came with the zip), if any."""
    if not getattr(sys, "frozen", False):
        return None
    here = Path(sys.executable).parent
    exe = find_exe(here)
    if exe is None:
        return None
    from .version import __version__
    return {"version": __version__, "dir": here, "exe": exe, "size_mb": folder_size_mb(here),
            "bundled": True}


def install_zip(zip_path, version: str, root: Path | None = None, log=print) -> dict:
    """Unpack a release zip into versions/<version>/ (flattened) and return its record."""
    version = str(version).strip().lstrip("vV")
    if not re.fullmatch(r"[0-9A-Za-z._-]+", version):
        raise ValueError(f"bad version: {version!r}")
    root = Path(root) if root else versions_root()
    root.mkdir(parents=True, exist_ok=True)
    dest = root / version
    tmp = root / f".{version}.tmp"
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        with zipfile.ZipFile(zip_path) as zf:
            _safe_extract(zf, tmp)
        exe = find_exe(tmp)
        if exe is None:
            raise updater.UpdateError(
                f"the archive has no {exe_name()} - this is not a ChessVLM build")
        # flatten: everything next to the exe goes to the version folder root
        src_root = exe.parent
        if dest.exists():
            shutil.rmtree(dest, ignore_errors=True)
        if src_root == tmp:
            tmp.rename(dest)
        else:
            shutil.move(str(src_root), str(dest))
        exe2 = find_exe(dest)
        if exe2 is None:
            raise updater.UpdateError("the unpacked version has no exe")
        rec = {"version": version, "dir": dest, "exe": exe2, "size_mb": folder_size_mb(dest)}
        log(f"[versions] installed {version} -> {dest}")
        return rec
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _safe_extract(zf: zipfile.ZipFile, dest: Path) -> None:
    dest = dest.resolve()
    for info in zf.infolist():
        name = info.filename.replace("\\", "/")
        target = (dest / name).resolve()
        if not str(target).startswith(str(dest)):
            raise updater.UpdateError(f"unsafe path in the archive: {name}")
    zf.extractall(dest)


def remove(version: str, root: Path | None = None, log=print) -> bool:
    """Delete an installed version folder."""
    root = Path(root) if root else versions_root()
    d = root / str(version)
    if not d.is_dir():
        return False
    shutil.rmtree(d, ignore_errors=True)
    log(f"[versions] removed {version}")
    return not d.exists()


# --------------------------------------------------------------------------- github
def _headers() -> dict:
    return {"User-Agent": updater.USER_AGENT, "Accept": "application/vnd.github+json"}


def available_versions(repo: str | None = None, timeout: float = 10.0,
                       api_url: str | None = None) -> list[str]:
    """Release tags from GitHub, newest first.  [] when offline / no releases."""
    import requests
    repo = (repo or updater.default_repo()).strip()
    url = api_url or RELEASES_API.format(repo=repo)
    try:
        r = requests.get(url, headers=_headers(), timeout=timeout)
        if r.status_code >= 400:
            return []
        data = r.json()
    except Exception:  # noqa: BLE001
        return []
    out: list[str] = []
    for rel in data if isinstance(data, list) else []:
        if not isinstance(rel, dict) or rel.get("draft"):
            continue
        tag = str(rel.get("tag_name") or "").strip().lstrip("vV")
        if tag and re.match(r"^\d", tag):
            out.append(tag)
    out.sort(key=_ver_key, reverse=True)
    return out


def latest_version(repo: str | None = None, timeout: float = 8.0) -> str | None:
    """Newest published release version, or None when it cannot be asked."""
    try:
        rel = updater.latest_release(repo or updater.default_repo(), timeout=timeout)
    except Exception:  # noqa: BLE001
        return None
    return rel.version if rel else None


def update_available(have: list[str], repo: str | None = None) -> str | None:
    """Newest release that is NOT installed yet, or None."""
    latest = latest_version(repo)
    if not latest:
        return None
    if latest in set(have):
        return None
    for v in have:
        try:
            if not updater.is_newer(latest, v):
                return None
        except Exception:  # noqa: BLE001
            continue
    return latest


def zip_url(version: str, repo: str | None = None) -> str:
    repo = (repo or updater.default_repo()).strip()
    tag = "v" + str(version).strip().lstrip("vV")
    return updater.RELEASE_DOWNLOAD.format(repo=repo, tag=tag, asset=updater.ASSET_NAME)


def release_sha256(version: str, repo: str | None = None, timeout: float = 8.0) -> str | None:
    """SHA-256 of the zip asset from the release API (None when unavailable)."""
    import requests
    repo = (repo or updater.default_repo()).strip()
    tag = "v" + str(version).strip().lstrip("vV")
    url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
    try:
        r = requests.get(url, headers=_headers(), timeout=timeout)
        if r.status_code >= 400:
            return None
        payload = r.json()
    except Exception:  # noqa: BLE001
        return None
    rel = updater.parse_release(payload, repo=repo)
    return rel.sha256 if rel else None


def download_version(version: str, repo: str | None = None, root: Path | None = None,
                     log=print, progress=None) -> dict:
    """Download the release zip of ANY version and install it side by side with the rest."""
    version = str(version).strip().lstrip("vV")
    if not re.fullmatch(r"\d+(\.\d+)*", version):
        raise ValueError(f"bad version: {version!r} (expected something like 3.6 or 3.7.1)")
    url = zip_url(version, repo)
    sha = release_sha256(version, repo)
    tmp = Path(tempfile.gettempdir()) / f"chessvlm-{version}.zip"
    log(f"[versions] downloading {version} ...")
    updater.download_asset(url, tmp, sha256=sha, timeout=30.0, progress=progress, log=log)
    try:
        return install_zip(tmp, version, root=root, log=log)
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass
