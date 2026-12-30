# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for chess-vlm lite 3.25.0 -- Windows build (the bar + the arrow only).

    pip install -r requirements.txt pyinstaller
    pyinstaller --noconfirm chessvlm_lite.spec

Result:  dist/ChessVLM-Lite/
    chessvlm-lite.exe     screen -> CNN -> our play network -> the bar and the move
    _internal/            python runtime, boardvlm.lite + the board reader, cnn.npz,
                          play_net.npz (our own move/eval/time network), contrib_bloom.bin
                          (the signature filter of the shared dataset)

v3.21: NO Stockfish.  The move, the evaluation and the thinking time come from
boardvlm.play_net (numpy only); the auto-play mouse is boardvlm.human_mouse.
v3.22: + boardvlm.tray_lite (the tray glass menu), boardvlm.updater_lite (self-update from the
`v*-lite` releases), boardvlm.contrib (the shared dataset: queue + shards + the Bloom index)
and boardvlm.online_learn (the local fine-tune the app then plays with).  Still no premoves,
puzzles, site widgets or hotkeys.
"""
import os
import sys

ROOT = SPECPATH  # noqa: F821 - provided by PyInstaller

DATA_DIR = os.path.join(ROOT, "boardvlm", "data")


def _datas() -> list[tuple[str, str]]:
    out = []
    # the CNN weights + the play network + the signature filter of the shared dataset
    for name in ("cnn.npz", "play_net.npz", "contrib_bloom.bin"):
        p = os.path.join(DATA_DIR, name)
        if os.path.isfile(p):
            out.append((p, os.path.join("boardvlm", "data")))
    for name in ("chessvlm.ico", "chessvlm.png"):
        p = os.path.join(ROOT, "assets", name)
        if os.path.isfile(p):
            out.append((p, "assets"))
    return out


DATAS = _datas()

# ----------------------------------------------------------------- lite build
a_lite = Analysis(  # noqa: F821
    [os.path.join(ROOT, "lite.py")],
    pathex=[ROOT],
    binaries=[],
    datas=DATAS,
    hiddenimports=["boardvlm", "boardvlm.lite", "boardvlm.cnn_vision",
                   "boardvlm.play_net", "boardvlm.human_mouse",
                   "boardvlm.cv_board", "boardvlm.arrow_style",
                   "boardvlm.synth", "boardvlm.think", "boardvlm.vision",
                   "boardvlm.fen_utils", "boardvlm.version",
                   # v3.22: the tray menu, the self-update and the shared dataset
                   "boardvlm.tray_lite", "boardvlm.updater_lite",
                   "boardvlm.contrib", "boardvlm.online_learn",
                   # v3.23: the launcher window (Play / Update + the update progress)
                   "boardvlm.launcher",
                   # v3.25: the published engine weights (trained offline, fetched at runtime)
                   "boardvlm.engine_sync"],
    hookspath=[],
    runtime_hooks=[],
    excludes=["matplotlib", "pandas", "scipy", "PyQt5", "PySide2", "PySide6", "tkinter.test",
              # not part of lite (never imported by boardvlm.lite / lite.py)
              "boardvlm.live", "boardvlm.autoplay", "boardvlm.premove",
              "boardvlm.premove_verify", "boardvlm.puzzle", "boardvlm.site_ui",
              "boardvlm.hotkeys", "boardvlm.tray", "boardvlm.updater", "boardvlm.arrow_reader",
              "boardvlm.human_engine", "boardvlm.pipeline", "boardvlm.render", "boardvlm.scene",
              "boardvlm.engine", "cli"],          # v3.21: no Stockfish in lite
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
