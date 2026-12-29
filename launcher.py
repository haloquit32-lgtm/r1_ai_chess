#!/usr/bin/env python3
"""AI R1CHESS Launcher -- the blue window that starts any installed version (v3.8).

    python launcher.py              # open the window
    python launcher.py --list       # print the installed versions and exit
    python launcher.py --version    # print the launcher version

The window (boardvlm/launcher_ui.py):
    Main              banner, mode cards, ENGINE STATUS, version picker, PLAY, update hint
    Settings          empty for now
    Power of Engine   CPU threads, hash memory, GPU switch, presets

Versions live in %LOCALAPPDATA%/ChessVLM/versions/<version>/ (boardvlm/versions.py), so any
number of them can be installed side by side; the version picker downloads any GitHub
release and deletes an installed one after a confirmation.
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from boardvlm import engine_config, versions  # noqa: E402
from boardvlm.version import __version__ as VERSION  # noqa: E402


def _fix_streams() -> None:
    """A windowed exe (console=False) has no stdout/stderr: prints go to launcher.log.

    %LOCALAPPDATA%/ChessVLM/launcher.log - the CI smoke test and bug reports read it.
    """
    if sys.stdout is not None and sys.stderr is not None:
        return
    try:
        from boardvlm import updater
        path = updater.state_dir() / "launcher.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        f = open(path, "w", encoding="utf-8", buffering=1)
    except Exception:  # noqa: BLE001
        class _Null:
            def write(self, s):
                return len(s)

            def flush(self):
                pass
        f = _Null()
    if sys.stdout is None:
        sys.stdout = f
    if sys.stderr is None:
        sys.stderr = f


def main(argv: list[str] | None = None) -> int:
    _fix_streams()
    p = argparse.ArgumentParser(description="AI R1CHESS Launcher")
    p.add_argument("--version", action="version", version=f"chess-vlm launcher {VERSION}")
    p.add_argument("--repo", default=None, help="GitHub repository for version downloads")
    p.add_argument("--list", action="store_true", help="print the installed versions and exit")
    p.add_argument("--no-scan", action="store_true", help="do not ask GitHub on start (offline)")
    a = p.parse_args(argv)

    if a.list:
        for rec in versions.installed():
            print(f"{rec['version']}  {rec['size_mb']} MB  {rec['exe']}")
        b = versions.bundled_version()
        if b is not None:
            print(f"{b['version']}  {b['size_mb']} MB  {b['exe']}  (bundled)")
        return 0

    from boardvlm import launcher_ui

    launcher_ui.dpi_aware()
    import tkinter as tk

    root = tk.Tk()
    launcher_ui.LauncherApp(root, repo=a.repo, autoscan=not a.no_scan)
    try:
        root.mainloop()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
