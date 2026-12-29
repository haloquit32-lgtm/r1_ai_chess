#!/usr/bin/env python3
"""Launcher settings: how much of the machine the engine may use (v3.8).

The "Power of Engine" page edits this file; the launcher passes the result to the app as
`--threads N --hash M` (Stockfish: threads = search threads, hash = transposition table in
MB).  Stockfish is a CPU engine: there is no GPU option in it, the GPU checkbox is stored for
the optional VLM backend and shown with that note.

    %LOCALAPPDATA%/ChessVLM/launcher.json
    {"threads": 4, "hash_mb": 512, "gpu": false, "selected": "3.7.1"}
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from . import updater

MAX_THREADS = 32
MIN_HASH_MB = 16
MAX_HASH_MB = 32768


def config_path() -> Path:
    env = os.environ.get("CHESSVLM_LAUNCHER_CONFIG")
    if env:
        return Path(env)
    return updater.state_dir() / "launcher.json"


def default_config() -> dict:
    return {"threads": max(1, min(4, cpu_count() // 2 or 1)), "hash_mb": 256,
            "gpu": False, "selected": None, "mode": "challenge"}


def load(path=None) -> dict:
    p = Path(path) if path else config_path()
    cfg = default_config()
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            cfg.update({k: data[k] for k in cfg if k in data})
    except Exception:  # noqa: BLE001
        pass
    return clamp(cfg)


def save(cfg: dict, path=None) -> Path:
    p = Path(path) if path else config_path()
    cfg = clamp(dict(cfg))
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    except OSError:
        pass
    return p


def clamp(cfg: dict) -> dict:
    """Keep the numbers inside what this machine can do."""
    c = default_config()
    c.update(cfg or {})
    threads = int(c.get("threads") or 1)
    c["threads"] = max(1, min(MAX_THREADS, threads, max(1, cpu_count())))
    hash_mb = int(c.get("hash_mb") or MIN_HASH_MB)
    c["hash_mb"] = max(MIN_HASH_MB, min(MAX_HASH_MB, hash_mb))
    c["gpu"] = bool(c.get("gpu"))
    if c.get("selected") is not None:
        c["selected"] = str(c["selected"])
    mode = str(c.get("mode") or "challenge")
    c["mode"] = mode if mode in ("challenge", "analysis", "tournament") else "challenge"
    return c


def cli_args(cfg: dict) -> list[str]:
    """Arguments for chessvlm-live.exe from the settings."""
    c = clamp(cfg)
    return ["--threads", str(c["threads"]), "--hash", str(c["hash_mb"])]


# --------------------------------------------------------------------------- machine
def cpu_count() -> int:
    try:
        return max(1, os.cpu_count() or 1)
    except Exception:  # noqa: BLE001
        return 1


def ram_mb() -> int:
    """Total physical RAM in MB (0 when it cannot be read)."""
    if sys.platform == "win32":
        try:
            import ctypes

            class _Mem(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = _Mem()
            m.dwLength = ctypes.sizeof(_Mem)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return int(m.ullTotalPhys // (1024 * 1024))
        except Exception:  # noqa: BLE001
            return 0
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) // 1024
    except Exception:  # noqa: BLE001
        pass
    return 0


def ram_used_mb() -> int:
    """Used RAM in MB (best effort: 0 when it cannot be read)."""
    total = ram_mb()
    if not total:
        return 0
    if sys.platform == "win32":
        try:
            import ctypes
            # psapi: process list is overkill - use the system perf counter through ctypes
            class _Mem(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = _Mem()
            m.dwLength = ctypes.sizeof(_Mem)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return int((m.ullTotalPhys - m.ullAvailPhys) // (1024 * 1024))
        except Exception:  # noqa: BLE001
            return 0
    try:
        info = {}
        with open("/proc/meminfo", encoding="utf-8") as f:
            for line in f:
                k, _sp, v = line.partition(":")
                info[k] = int(v.split()[0]) // 1024
        return int(info.get("MemTotal", 0) - info.get("MemAvailable", 0))
    except Exception:  # noqa: BLE001
        return 0


def power_percent(cfg: dict) -> int:
    """0..100 "how much of the machine the engine may use" - the ring on the Main page."""
    c = clamp(cfg)
    cpus = cpu_count()
    t_share = min(1.0, c["threads"] / max(1, cpus))
    ram = ram_mb() or 8192
    h_share = min(1.0, c["hash_mb"] / max(1, ram * 0.25))
    return int(round(100 * (0.7 * t_share + 0.3 * h_share)))


def describe(cfg: dict) -> tuple[str, str]:
    """The two text lines of the ENGINE STATUS panel."""
    c = clamp(cfg)
    pct = power_percent(c)
    state = "Optimized" if pct >= 50 else ("Balanced" if pct >= 25 else "Light")
    line1 = f"Power of Engine: {pct}% - {state}"
    total = ram_mb()
    used = ram_used_mb()
    res = f"{c['threads']} threads  •  {c['hash_mb']} MB hash"
    if total:
        line2 = f"{used / 1024:.1f} / {total / 1024:.1f} GB RAM  •  {res}"
    else:
        line2 = res
    return line1, line2
