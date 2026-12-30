# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for chess-vlm lite 3.20.1 -- Windows build (the bar + the arrow only).

    pip install -r requirements.txt pyinstaller
    pyinstaller --noconfirm chessvlm_lite.spec

Result:  dist/ChessVLM-Lite/
    chessvlm-lite.exe     screen -> CNN -> Stockfish -> the evaluation bar and the best move
    _internal/            python runtime, boardvlm.lite + the board reader, cnn.npz, Stockfish

Only what the lite build imports goes in: boardvlm.lite, cv_board, cnn_vision, synth,
arrow_style, think, engine, and cli.find_engine.  No auto-play, premoves, puzzles, site
widgets, hotkeys, tray or updater - those modules are excluded from the bundle.
"""
import os
import sys

ROOT = SPECPATH  # noqa: F821 - provided by PyInstaller

DATA_DIR = os.path.join(ROOT, "boardvlm", "data")
SF_DIR = os.path.join(ROOT, "bin", "stockfish")


def _datas() -> list[tuple[str, str]]:
    out = []
    # the CNN weights are the only data file the lite build reads (sprites/styles are for
    # training the CNN, the human policy is not part of lite)
    p = os.path.join(DATA_DIR, "cnn.npz")
    if os.path.isfile(p):
        out.append((p, os.path.join("boardvlm", "data")))
    for name in ("chessvlm.ico", "chessvlm.png"):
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

# ----------------------------------------------------------------- lite build
a_lite = Analysis(  # noqa: F821
    [os.path.join(ROOT, "lite.py")],
    pathex=[ROOT],
    binaries=[],
    datas=DATAS,
    hiddenimports=["boardvlm", "boardvlm.lite", "boardvlm.cnn_vision",
                   "boardvlm.engine", "boardvlm.cv_board", "boardvlm.arrow_style",
                   "boardvlm.synth", "boardvlm.think", "boardvlm.vision",
                   "boardvlm.fen_utils", "boardvlm.version"],
    hookspath=[],
    runtime_hooks=[],
    excludes=["matplotlib", "pandas", "scipy", "PyQt5", "PySide2", "PySide6", "tkinter.test",
              # not part of lite (never imported by boardvlm.lite / lite.py)
              "boardvlm.live", "boardvlm.autoplay", "boardvlm.premove",
              "boardvlm.premove_verify", "boardvlm.puzzle", "boardvlm.site_ui",
              "boardvlm.hotkeys", "boardvlm.tray", "boardvlm.updater", "boardvlm.arrow_reader",
              "boardvlm.human_engine", "boardvlm.pipeline", "boardvlm.render", "boardvlm.scene",
              "cli"],
    noarchive=False,
)
pyz_lite = PYZ(a_lite.pure)  # noqa: F821
exe_lite = EXE(  # noqa: F821
    pyz_lite,
    a_lite.scripts,
    [],
    exclude_binaries=True,
    name="chessvlm-lite",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    icon=os.path.join(ROOT, "assets", "chessvlm.ico"),
    console=False,          # windowed: no console window
)

coll = COLLECT(  # noqa: F821
    exe_lite,
    a_lite.binaries,
    a_lite.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="ChessVLM-Lite",
)
