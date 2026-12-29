# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for chess-vlm 3.8 -- Windows build: the live app + the launcher window.

Build (on Windows, from the project folder):

    pip install -r requirements.txt pyinstaller
    pyinstaller --noconfirm chessvlm.spec        (or just double-click build_exe.bat)

Result:  dist/ChessVLM/
    chessvlm-live.exe      live mode: screen -> CNN -> Stockfish -> arrows  (windowed, no console)
    ChessVLM Launcher.exe  the blue launcher window (v3.8): versions, Power of Engine, PLAY
    ChessVLM.ico           the icon for a desktop shortcut (the exes carry it already)
    _internal/             python runtime, boardvlm code, CNN weights, Stockfish, ...

The weights (boardvlm/data/*.npz) are bundled under `boardvlm/data` (cnn_vision.py / synth.py
look for them next to their own __file__) and Stockfish is bundled under `bin/stockfish`
(cli.find_engine looks there).
"""
import os
import sys

ROOT = SPECPATH  # noqa: F821 - provided by PyInstaller

DATA_DIR = os.path.join(ROOT, "boardvlm", "data")
SF_DIR = os.path.join(ROOT, "bin", "stockfish")


def _datas() -> list[tuple[str, str]]:
    out = []
    for name in ("cnn.npz", "human_policy.npz", "sprites.npz", "styles.npz", "styles2.npz"):
        p = os.path.join(DATA_DIR, name)
        if os.path.isfile(p):
            out.append((p, os.path.join("boardvlm", "data")))
    for name in ("chessvlm.ico", "chessvlm.png", "banner.png"):   # icons + the launcher banner
        p = os.path.join(ROOT, "assets", name)
        if os.path.isfile(p):
            out.append((p, "assets"))
    # Stockfish for THIS platform only (the Windows build bundles the .exe)
    if os.path.isdir(SF_DIR):
        for name in sorted(os.listdir(SF_DIR)):
            low = name.lower()
            if not low.startswith("stockfish"):
                continue
            is_win = low.endswith(".exe")
            if sys.platform == "win32" and is_win:
                out.append((os.path.join(SF_DIR, name), os.path.join("bin", "stockfish")))
            elif sys.platform != "win32" and not is_win and not low.endswith((".txt", ".md", ".yml", ".json")):
                p = os.path.join(SF_DIR, name)
                if os.path.isfile(p):
                    out.append((p, os.path.join("bin", "stockfish")))
    return out


DATAS = _datas()

# ----------------------------------------------------------------- live mode
a_live = Analysis(  # noqa: F821
    [os.path.join(ROOT, "live.py")],
    pathex=[ROOT],
    binaries=[],
    datas=DATAS,
    hiddenimports=["cli", "boardvlm", "boardvlm.cnn_vision", "boardvlm.live", "boardvlm.engine",
                   "boardvlm.cv_board", "boardvlm.arrow_reader", "boardvlm.arrow_style",
                   "boardvlm.hotkeys", "boardvlm.human_engine", "boardvlm.autoplay",
                   "boardvlm.think", "boardvlm.synth", "boardvlm.vision",
                   "boardvlm.updater", "boardvlm.version", "boardvlm.tray",
                   # v3.7.1: the notification-area icon (optional at runtime, bundled when pip
                   # has it; pystray picks its Win32 backend through an importlib lookup that
                   # PyInstaller cannot see)
                   "pystray", "pystray._win32", "pystray._util", "pystray._util.win32", "six"],
    # v3.8: the live app does not open a window manager of its own, tkinter only for the overlay
    hookspath=[],
    runtime_hooks=[],
    excludes=["matplotlib", "pandas", "scipy", "PyQt5", "PySide2", "PySide6", "tkinter.test"],
    noarchive=False,
)
pyz_live = PYZ(a_live.pure)  # noqa: F821
exe_live = EXE(  # noqa: F821
    pyz_live,
    a_live.scripts,
    [],
    exclude_binaries=True,
    name="chessvlm-live",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    # v3.7.1: the exe carries the blue rook icon - Explorer, the taskbar and a desktop shortcut
    # take it from here
    icon=os.path.join(ROOT, "assets", "chessvlm.ico"),
    console=False,          # windowed: no console window, the log goes to %LOCALAPPDATA%\ChessVLM\chessvlm.log
)

# ----------------------------------------------------------------- launcher (v3.8)
a_launch = Analysis(  # noqa: F821
    [os.path.join(ROOT, "launcher.py")],
    pathex=[ROOT],
    binaries=[],
    datas=DATAS,
    hiddenimports=["boardvlm", "boardvlm.launcher_ui", "boardvlm.versions",
                   "boardvlm.engine_config", "boardvlm.updater", "boardvlm.version",
                   "boardvlm.tray", "tkinter", "tkinter.ttk", "tkinter.font",
                   "PIL.Image", "PIL.ImageTk", "PIL.ImageDraw", "numpy"],
    hookspath=[],
    runtime_hooks=[],
    excludes=["matplotlib", "pandas", "scipy", "PyQt5", "PySide2", "PySide6",
              "cv2", "boardvlm.cnn_vision", "boardvlm.live", "boardvlm.engine"],
    noarchive=False,
)
pyz_launch = PYZ(a_launch.pure)  # noqa: F821
exe_launch = EXE(  # noqa: F821
    pyz_launch,
    a_launch.scripts,
    [],
    exclude_binaries=True,
    name="ChessVLM Launcher",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    icon=os.path.join(ROOT, "assets", "chessvlm.ico"),
    console=False,
)

coll = COLLECT(  # noqa: F821
    exe_live,
    a_live.binaries,
    a_live.datas,
    exe_launch,
    a_launch.binaries,
    a_launch.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="ChessVLM",
)
