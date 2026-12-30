"""v3.25.0-lite: the shared engine weights - a newly trained model reaches everybody at once.

The play network (`boardvlm/data/play_net.npz`) is trained offline, on the owner's PC, and
published to the repository.  The app itself now and then asks for the small manifest

    boardvlm/data/play_net.json   {"version", "sha256", "size", "updated", "url"?}

and, when the published sha256 is not the one this PC already has, downloads the weights to
`%LOCALAPPDATA%/ChessVLM/play_net_shared.npz` (atomic: temp file -> sha256 check -> replace).
`online_learn.resolve_weights` then prefers that file over both the bundled and the locally
fine-tuned weights, so an update of the model does NOT need a new exe / a restart.

Flow
    check     GET https://raw.githubusercontent.com/<repo>/main/boardvlm/data/play_net.json
    compare   state file (`engine_state.json`): same sha256 + the file is really that file?
    fetch     GET .../boardvlm/data/play_net.npz (or the manifest `url`) -> sha256 -> replace
    apply     the app's callback (the running session swaps `brain` / `engine`)

stdlib + numpy only; the import graph of the lite build stays clean.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
import urllib.request
from pathlib import Path
from typing import Callable

from .contrib import user_home

DEFAULT_REPO = "haloquit32-lgtm/r1_ai_chess"
RAW_BASE = "https://raw.githubusercontent.com/{repo}/main/"
MANIFEST_PATH = "boardvlm/data/play_net.json"
WEIGHTS_PATH = "boardvlm/data/play_net.npz"
SHARED_NAME = "play_net_shared.npz"        # in user_home(): what the app actually loads
STATE_NAME = "engine_state.json"
USER_AGENT = "chess-vlm-lite-engine"
CHECK_INTERVAL_S = 30 * 60.0               # look for a new model every half an hour
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")


# --------------------------------------------------------------------------- paths
def shared_path(home=None) -> Path:
    """Where the downloaded (published) weights live."""
    return (Path(home) if home else user_home()) / SHARED_NAME


def state_path(home=None) -> Path:
    """What this PC already downloaded: {version, sha256, size, updated}."""
    return (Path(home) if home else user_home()) / STATE_NAME


def manifest_url(repo: str | None = None) -> str:
    return RAW_BASE.format(repo=(repo or DEFAULT_REPO).strip()) + MANIFEST_PATH


def weights_url(repo: str | None = None) -> str:
    return RAW_BASE.format(repo=(repo or DEFAULT_REPO).strip()) + WEIGHTS_PATH


# --------------------------------------------------------------------------- io helpers
def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest().lower()


def _http_get(url: str, timeout: float = 8.0, limit: int | None = None) -> bytes:
    """GET the url (stdlib only).  `limit` truncates the read (the manifest is tiny)."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read(limit) if limit else r.read()


def _read_state(home=None) -> dict:
    try:
        d = json.loads(state_path(home).read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except Exception:  # noqa: BLE001 - no state file = nothing was ever downloaded
        return {}


def _write_state(data: dict, home=None) -> None:
    try:
        p = state_path(home)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass


# --------------------------------------------------------------------------- the manifest
def parse_manifest(raw: bytes | str | dict) -> dict | None:
    """Validate the manifest: {version, sha256, size?, url?, updated?}.  None = unusable."""
    if isinstance(raw, dict):
        d = raw
    else:
        try:
            text = raw.decode("utf-8", "replace") if isinstance(raw, (bytes, bytearray)) else str(raw)
            d = json.loads(text)
        except Exception:  # noqa: BLE001 - a broken manifest is "no manifest", never a crash
            return None
    if not isinstance(d, dict):
        return None
    sha = str(d.get("sha256") or "").strip().lower()
    ver = str(d.get("version") or "").strip()
    if not _SHA_RE.match(sha) or not ver:
        return None
    out = {"version": ver, "sha256": sha,
           "size": int(d.get("size") or 0),
           "updated": d.get("updated"),
           "url": str(d.get("url") or "").strip() or ""}
    return out


def read_manifest(repo: str | None = None, *, timeout: float = 6.0,
                  fetch: Callable[[str], bytes] | None = None) -> dict | None:
    """The published manifest dict, or None when there is none / it is unreadable."""
    getter = fetch or (lambda u: _http_get(u, timeout=timeout, limit=65536))
    try:
        raw = getter(manifest_url(repo))
    except Exception:  # noqa: BLE001 - offline is a normal situation
        return None
    return parse_manifest(raw)


# --------------------------------------------------------------------------- one pass
def _default_fetch(url: str, timeout: float) -> bytes:
    return _http_get(url, timeout=timeout)


def check_and_fetch(repo: str | None = None, home=None, *, timeout: float = 8.0,
                    log: Callable[[str], None] | None = None,
                    fetch: Callable[[str, float], bytes] | None = None) -> dict:
    """Look for a new published model and download it.  Never raises.

    Returns {state, version?, sha256?, path?, error?} with state:
        updated | unchanged | no_manifest | error
    """
    try:
        man = read_manifest(repo, timeout=min(timeout, 6.0),
                            fetch=((lambda u: fetch(u, timeout)) if fetch else None))
        if man is None:
            return {"state": "no_manifest"}
        sha, ver = man["sha256"], man["version"]
        target = shared_path(home)
        state = _read_state(home)
        if target.is_file() and str(state.get("sha256") or "") == sha:
            try:
                if sha256_file(target) == sha:
                    return {"state": "unchanged", "version": ver, "sha256": sha,
                            "path": str(target)}
            except OSError:
                pass
        url = man["url"] or weights_url(repo)
        getter = fetch or _default_fetch
        data = getter(url, timeout)
        got = hashlib.sha256(data).hexdigest().lower()
        if got != sha:
            return {"state": "error", "version": ver, "sha256": sha,
                    "error": f"sha256 mismatch: expected {sha}, got {got}"}
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".download")
        tmp.write_bytes(data)
        tmp.replace(target)
        _write_state({"version": ver, "sha256": sha, "size": len(data),
                      "updated": time.time(), "url": url}, home)
        if log is not None:
            log(f"[engine] new weights {ver} ({len(data)} bytes) -> {target}")
        return {"state": "updated", "version": ver, "sha256": sha, "path": str(target)}
    except Exception as e:  # noqa: BLE001 - a network problem must never hurt the app
        return {"state": "error", "error": str(e)}


# --------------------------------------------------------------------------- the background job
class EngineSync:
    """Checks for new published weights in the background and tells the app to swap them.

    `apply(path)` is called (from this thread) after a successful download - the lite app
    swaps `session.brain` / `session.engine` there, so the very next position is analysed
    by the new model.
    """

    def __init__(self, repo: str | None = None, home=None, *,
                 interval_s: float = CHECK_INTERVAL_S, timeout: float = 8.0,
                 log: Callable[[str], None] = print, checker=None):
        self.repo = repo or DEFAULT_REPO
        self.home = Path(home) if home else None
        self.interval_s = float(interval_s)
        self.timeout = float(timeout)
        self.log = log
        self._checker = checker                # tests inject one
        self._apply: Callable[[Path], None] | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self.last: dict = {"state": "idle"}

    # -- wiring
    def set_apply(self, cb: Callable[[Path], None] | None) -> None:
        self._apply = cb

    # -- one pass
    def check_now(self) -> dict:
        """One blocking check.  On "updated" the `apply` callback is called."""
        if self._checker is not None:
            res = dict(self._checker() or {})
        else:
            res = check_and_fetch(self.repo, self.home, timeout=self.timeout, log=self.log)
        with self._lock:
            self.last = dict(res)
        if res.get("state") == "updated" and self._apply is not None:
            try:
                self._apply(Path(str(res.get("path") or "")))
            except Exception as e:  # noqa: BLE001 - a broken callback must not kill the loop
                self.log(f"[engine] apply failed: {e}")
        return res

    # -- the loop
    def start(self) -> None:
        """Start the background thread (checks at once, then every `interval_s`)."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="chessvlm-lite-engine-sync",
                                        daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.check_now()
            except Exception as e:  # noqa: BLE001 - the worker must survive anything
                self.log(f"[engine] sync: {e}")
            if self._stop.wait(self.interval_s):
                break
