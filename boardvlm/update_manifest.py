"""v4.0.0: update manifest — separate channels, SHA-256, atomic swap, rollback.

The manifest is a plain JSON file published next to the release assets:

    {
      "version": "4.0.0",
      "channel": "stable",
      "components": {
        "launcher":  {"url": "...", "sha256": "...", "size": 123},
        "model":     {"url": "...", "sha256": "...", "size": 456},
        "stockfish": {"url": "...", "sha256": "...", "size": 789}
      }
    }

`choose(manifest, channel)` filters by channel; `verify(path, sha)` checks a download;
`install_atomic(src, dst)` replaces a file with a backup and rolls back on error.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

STABLE, BETA = "stable", "beta"
CHANNELS = (STABLE, BETA)
COMPONENTS = ("launcher", "model", "stockfish")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse(text_or_dict) -> dict:
    """Manifest text or dict -> a validated dict (raises ValueError when it is broken)."""
    d = text_or_dict
    if isinstance(d, (str, bytes)):
        try:
            d = json.loads(d)
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"manifest is not JSON: {e}") from e
    if not isinstance(d, dict):
        raise ValueError("manifest must be an object")
    version = str(d.get("version") or "").strip()
    if not version:
        raise ValueError("manifest has no version")
    channel = str(d.get("channel") or STABLE).lower()
    if channel not in CHANNELS:
        raise ValueError(f"unknown channel: {channel}")
    comps = d.get("components") or {}
    out = {}
    for name, rec in comps.items():
        if not isinstance(rec, dict):
            continue
        rec = dict(rec)
        rec["url"] = str(rec.get("url") or "")
        rec["sha256"] = str(rec.get("sha256") or "").lower()
        try:
            rec["size"] = int(rec.get("size") or 0)
        except (TypeError, ValueError):
            rec["size"] = 0
        out[str(name)] = rec
    return {"version": version, "channel": channel, "components": out}


def choose(manifest: dict, channel: str = STABLE, component: str | None = None) -> dict:
    """The component records for a channel (the whole manifest if the channel differs)."""
    m = parse(manifest)
    if m["channel"] != str(channel).lower():
        return {}
    if component:
        rec = m["components"].get(component)
        return dict(rec) if rec else {}
    return m["components"]


def verify(path: str | Path, sha256: str, size: int | None = None) -> tuple[bool, str]:
    """Check a downloaded file against the manifest record."""
    p = Path(path)
    if not p.is_file():
        return False, "file missing"
    if size and p.stat().st_size != int(size):
        return False, f"size mismatch ({p.stat().st_size} != {size})"
    want = str(sha256 or "").lower()
    if not want:
        return False, "no sha256 in manifest"
    got = sha256_file(p)
    if got != want:
        return False, f"sha256 mismatch ({got[:12]}.. != {want[:12]}..)"
    return True, "ok"


def install_atomic(src: str | Path, dst: str | Path) -> tuple[bool, str]:
    """Replace `dst` with `src` atomically, keeping a `.bak` for rollback."""
    src, dst = Path(src), Path(dst)
    if not src.is_file():
        return False, "source missing"
    dst.parent.mkdir(parents=True, exist_ok=True)
    bak = dst.with_suffix(dst.suffix + ".bak")
    tmp = dst.with_suffix(dst.suffix + ".new")
    try:
        if dst.exists():
            shutil.copy2(dst, bak)             # keep the previous version for rollback
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)                   # atomic on the same filesystem
        return True, "installed"
    except Exception as e:  # noqa: BLE001
        try:
            if tmp.exists():
                tmp.unlink()
        except Exception:  # noqa: BLE001
            pass
        return False, f"install failed: {e}"


def rollback(dst: str | Path) -> tuple[bool, str]:
    """Restore `dst` from its `.bak` (after a failed start)."""
    dst = Path(dst)
    bak = dst.with_suffix(dst.suffix + ".bak")
    if not bak.is_file():
        return False, "no backup"
    try:
        tmp = dst.with_suffix(dst.suffix + ".rollback")
        shutil.copy2(bak, tmp)
        os.replace(tmp, dst)
        return True, "rolled back"
    except Exception as e:  # noqa: BLE001
        return False, f"rollback failed: {e}"


def update_available(manifest: dict, current_version: str) -> bool:
    """A newer version is published on this channel (semantic x.y.z compare)."""
    m = parse(manifest)
    cur = [int(x) for x in str(current_version or "0").split(".") if x.isdigit()][:3]
    new = [int(x) for x in m["version"].split(".") if x.isdigit()][:3]
    cur += [0] * (3 - len(cur))
    new += [0] * (3 - len(new))
    return new > cur
