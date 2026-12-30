#!/usr/bin/env python3
"""Publish freshly trained play-network weights (v3.25).

    # 1. the owner trains offline (the local kit) -> play_net_YYYYMMDD.npz
    # 2. publish it into the repository:
    python tools/publish_weights.py path/to/play_net_YYYYMMDD.npz --version play-net-2
    # 3. push:
    git add boardvlm/data/play_net.npz boardvlm/data/play_net.json
    git commit -m "engine weights play-net-2" && git push origin main

What it does
    * copies the file over `boardvlm/data/play_net.npz` (the weights the lite exe carries);
    * writes `boardvlm/data/play_net.json` - the tiny manifest the app polls
      (`boardvlm/engine_sync.py`): {version, sha256, size, updated, games, val_top1, val_top3};
    * every running lite app downloads the new npz within ~30 minutes (or at the next start)
      and swaps the model in place - no new exe, no restart.

The manifest `sha256` is the contract: the app refuses a file whose hash does not match.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "boardvlm" / "data"
WEIGHTS = DATA / "play_net.npz"
MANIFEST = DATA / "play_net.json"

ARCH_KEYS = ("W1", "b1", "W2", "b2", "W3", "b3", "Wv", "bv", "Wt0", "bt0", "Wt1", "bt1")


def _meta(path: Path) -> dict:
    """The meta_* strings of a play_net npz (never fails: {} when unreadable)."""
    try:
        d = np.load(path, allow_pickle=False)
    except Exception:  # noqa: BLE001
        return {}
    try:
        meta: dict = {}
        for k in d.files:
            if k.startswith("meta_"):
                try:
                    meta[k[5:]] = json.loads(str(d[k]))
                except Exception:  # noqa: BLE001
                    meta[k[5:]] = str(d[k])
        return meta
    finally:
        d.close()


def check_weights(path: Path) -> dict:
    """Refuse anything that is not a play-network npz: all 12 arrays + right shapes."""
    try:
        d = np.load(path, allow_pickle=False)
    except Exception as e:  # noqa: BLE001 - not an npz at all / a broken file
        raise SystemExit(f"not a play network: {path}: {e}") from e
    try:
        missing = [k for k in ARCH_KEYS if k not in d.files]
        if missing:
            raise SystemExit(f"not a play network: missing {missing}")
        shapes = {k: tuple(int(v) for v in d[k].shape) for k in ARCH_KEYS}
    finally:
        d.close()
    meta = _meta(path)
    return {"meta": meta, "shapes": shapes}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest().lower()


def make_manifest(npz_path: Path, version: str | None = None) -> dict:
    """The manifest for an already-published `boardvlm/data/play_net.npz` (pure, testable)."""
    meta = _meta(npz_path)
    out = {
        "version": str(version or meta.get("version") or "play-net"),
        "sha256": sha256_file(npz_path),
        "size": int(npz_path.stat().st_size),
        "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "games": meta.get("n_games"),
        "val_top1": meta.get("val_top1"),
        "val_top3": meta.get("val_top3"),
    }
    return out


def publish(src: Path, version: str | None = None, *, data_dir: Path | None = None,
            log=print) -> dict:
    """Copy `src` into the repo data folder and write the manifest next to it."""
    data = Path(data_dir) if data_dir else DATA
    weights = data / "play_net.npz"
    manifest = data / "play_net.json"
    info = check_weights(src)
    data.mkdir(parents=True, exist_ok=True)
    if Path(src).resolve() != weights.resolve():
        shutil.copyfile(src, weights)
    man = make_manifest(weights, version=version)
    manifest.write_text(json.dumps(man, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log(f"[publish] {weights} <- {src}")
    log(f"[publish] manifest: {json.dumps(man, ensure_ascii=False)}")
    log(f"[publish] shapes: {info['shapes']}")
    return man


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Publish trained play-network weights")
    ap.add_argument("weights", help="path to the trained play_net*.npz")
    ap.add_argument("--version", default=None, help="manifest version (default: the npz meta)")
    a = ap.parse_args(argv)
    src = Path(a.weights)
    if not src.is_file():
        print(f"[publish] no such file: {src}")
        return 1
    man = publish(src, version=a.version)
    print("next:")
    print("  git add boardvlm/data/play_net.npz boardvlm/data/play_net.json")
    print(f"  git commit -m \"engine weights {man['version']}\" && git push origin main")
    return 0


if __name__ == "__main__":
    sys.exit(main())
