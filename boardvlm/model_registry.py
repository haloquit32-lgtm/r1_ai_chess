"""v4.0.0: model registry — versions of the ONNX/NPZ weights with metrics and rollback.

    registry/
        models.json            the index
        play_net_v4_0_0.npz    the weights themselves
        onnx/chess_v4_0_0.onnx (exported model, when onnxruntime/torch are installed)

    register(path, metrics) -> id
    rollback()              -> switch `active` to the previous version and return it

Everything is a small JSON file operation (atomic write), so the rollback is safe and the
tests can exercise it in a temp folder.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path

INDEX = "models.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class ModelRegistry:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root / INDEX
        self.data = self._load()

    def _load(self) -> dict:
        try:
            d = json.loads(self.index_path.read_text(encoding="utf-8"))
            if isinstance(d, dict) and isinstance(d.get("versions"), list):
                return d
        except Exception:  # noqa: BLE001
            pass
        return {"active": "", "previous": "", "versions": []}

    def _save(self) -> None:
        tmp = self.index_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.index_path)

    # ------------------------------------------------------------------ queries
    def versions(self) -> list[dict]:
        return list(self.data.get("versions") or [])

    def active(self) -> dict | None:
        aid = self.data.get("active") or ""
        for v in self.versions():
            if v.get("id") == aid:
                return v
        return self.versions()[-1] if self.versions() else None

    def get(self, vid: str) -> dict | None:
        return next((v for v in self.versions() if v.get("id") == vid), None)

    # ------------------------------------------------------------------ mutations
    def register(self, model_path: str | Path, metrics: dict | None = None,
                 version: str | None = None) -> str:
        src = Path(model_path)
        if not src.is_file():
            raise FileNotFoundError(f"model not found: {src}")
        ver = str(version or time.strftime("%Y.%m.%d-%H%M%S"))
        vid = f"v{ver}"
        n = 2
        while self.get(vid) is not None:          # same second twice: keep the ids unique
            vid = f"v{ver}-{n}"
            n += 1
        dst = self.root / f"{src.stem}_{vid.replace('.', '_')}{src.suffix}"
        shutil.copy2(src, dst)
        rec = {"id": vid, "file": dst.name, "sha256": _sha256(dst),
               "size": dst.stat().st_size, "metrics": dict(metrics or {}),
               "created_at": time.time(), "format": src.suffix.lstrip(".")}
        self.data["versions"] = [v for v in self.versions() if v.get("id") != vid] + [rec]
        self.data["previous"] = self.data.get("active") or ""
        self.data["active"] = vid
        self._save()
        return vid

    def activate(self, vid: str) -> bool:
        rec = self.get(vid)
        if rec is None:
            return False
        prev = self.data.get("active")
        if prev and prev != vid:
            self.data["previous"] = prev
        self.data["active"] = vid
        self._save()
        return True

    def rollback(self) -> dict | None:
        prev = self.data.get("previous") or ""
        rec = self.get(prev)
        if rec is None:
            # no previous pointer: take the version before the active one
            vs = self.versions()
            act = self.data.get("active")
            idx = next((i for i, v in enumerate(vs) if v.get("id") == act), len(vs))
            rec = vs[idx - 1] if idx > 0 else None
        if rec is None:
            return None
        self.data["active"] = rec["id"]
        self.data["previous"] = ""
        self._save()
        return rec

    def path(self, vid: str | None = None) -> Path | None:
        rec = self.get(vid) if vid else self.active()
        if rec is None:
            return None
        p = self.root / str(rec.get("file") or "")
        return p if p.is_file() else None

    def verify(self, vid: str | None = None) -> bool:
        rec = self.get(vid) if vid else self.active()
        p = self.path(rec["id"]) if rec else None
        if rec is None or p is None:
            return False
        return _sha256(p) == rec.get("sha256")
