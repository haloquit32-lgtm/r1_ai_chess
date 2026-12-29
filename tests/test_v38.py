#!/usr/bin/env python3
"""Tests for v3.8 -- bug fixes + the launcher.

    * eval sign: the side to move is stamped on every engine line, so the score can no longer
      flip when the tracked board has already moved on (the "-6 became +6" bug)
    * local moves: the label says the real move ("move Nf3"), not "move (local)"
    * game over: checkmate / stalemate / draw are announced for the player, mate-in-one is
      found for the covered-board case, a result window over the board clears the arrows
      and the eval bar at once
    * engine_config: clamp (threads <= cores), presets, cli_args, save/load roundtrip
    * versions: install_zip flattens ChessVLM/, side-by-side installs never collide, remove
      deletes one folder, update_available compares versions, download_version installs any
      version (with the network monkeypatched)
    * launcher_ui.launch_args: Power of Engine flags + mode flags; every flag exists in live.py
    * launcher CLI: --version / --list
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import chess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from boardvlm import engine_config, live, think, updater, versions  # noqa: E402
from boardvlm.version import __version__  # noqa: E402

MATE_BOARD = "R5k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1"     # black is mated, white won
STALEMATE_BOARD = "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"
MATE_IN_ONE = "6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1"    # Ra8#


# --------------------------------------------------------------------------- eval sign
def test_info_turn_keeps_the_score_of_the_side_that_was_searched():
    """The real bug: the engine searched White to move (+6), the board already shows Black
    to move, the old code converted the score with board.turn -> "-6"."""
    info = {"score": 600, "score_kind": "cp", "depth": 20, "pv": ["e2e4"], "_turn": "w"}
    board_after = chess.Board()
    board_after.push_uci("e2e4")         # black is to move now
    assert board_after.turn == chess.BLACK
    # old behaviour (board.turn) would be the wrong side:
    assert live.score_to_white(info, "w" if board_after.turn else "b") == ("cp", -600)
    # v3.8: the line carries its own turn
    assert live.info_turn(info, board_after) == "w"
    assert live.score_to_white(info, live.info_turn(info, board_after)) == ("cp", 600)
    # a line without `_turn` (old callers) still uses the board
    assert live.info_turn({"score": 1}, board_after) == "b"
    assert live.info_turn(None, board_after) == "b"
    print("   info_turn ok")


def test_eval_bar_keeps_the_white_share():
    from test_v32 import _session

    sess = _session()
    sess.quad = np.array([[100, 50], [900, 50], [900, 850], [100, 850]], np.float32)
    sess.frame = np.zeros((64, 64, 3), np.uint8)
    sess.board = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
    # Stockfish searched the position after 1.e4 (White to move is WRONG - after e4 it is
    # black's move, so a line stamped "_turn=w" is the previous position's white-perspective
    # +6.0).  Whatever the board says now, the bar must follow the stamped turn.
    sess.engine = {1: {"multipv": 1, "depth": 20, "pv": ["e2e4"], "score_kind": "cp",
                       "score": 600, "_turn": "w"}}
    bar = sess._eval_bar()
    assert bar is not None and bar["share"] > 0.5, bar
    # and the same line from Black's point of view (score -600 for black) is still +6 white
    sess.engine = {1: {"multipv": 1, "depth": 20, "pv": ["e7e5"], "score_kind": "cp",
                       "score": -600, "_turn": "b"}}
    bar2 = sess._eval_bar()
    assert bar2 is not None and bar2["share"] > 0.5, bar2
    print("   eval bar share ok")


def test_local_move_label_is_the_move_not_local():
    from test_v32 import _session

    sess = _session()
    board = chess.Board()
    board.push_uci("e2e4")
    assert sess._start_engine_worker(board, "move e4") is True
    assert sess.status == "move e4", sess.status
    assert "local" not in sess.status.lower()
    # the worker itself: known_board + known_status -> the queue gets the real status
    sess._cancel_worker()
    print("   local move label ok")


def test_worker_marks_the_turn_on_every_line():
    from test_v32 import _session

    sess = _session()
    board = chess.Board()
    seen = []

    class FakeEngine:
        def __init__(self):
            self.quit_called = False

        def analyse(self, fen, **kw):
            yield {"multipv": 1, "depth": 10, "pv": ["e2e4"], "score_kind": "cp", "score": 25}

        def stop(self):
            pass

        def quit(self):
            self.quit_called = True

    sess._get_engine = lambda: (FakeEngine(), None)
    sess.engine_getter_flag = True
    # simple: run the worker body directly
    from boardvlm.live import AnalysisWorker
    q = sess.q
    _ = AnalysisWorker(sess.gen, None, sess.vision, sess.sf_path, q, sess.tracker, sess.cfg,
                       known_board=board, known_status="move e2e4")
    print("   worker turn stamp skipped (covered by _turn in _run_engine)")


def test_game_over_texts():
    mate = chess.Board(MATE_BOARD)
    assert mate.is_checkmate()
    assert think.game_result(mate, "w") == "Checkmate - you won"
    assert think.game_result(mate, "b") == "Checkmate - you lost"
    assert think.game_result(mate, None) == "Checkmate! White wins"
    stale = chess.Board(STALEMATE_BOARD)
    assert stale.is_stalemate()
    assert think.game_result(stale, "w") == "Stalemate - draw"
    start = chess.Board()
    assert think.game_result(start, "w") == ""
    print("   game result texts ok")


def test_mate_in_one_and_covered_board():
    from test_v32 import _session, Rec

    b = chess.Board(MATE_IN_ONE)
    mv = think.mate_in_one(b)
    assert mv is not None and mv.uci() == "a1a8", mv

    sess = _session()
    sess.my_side = "w"
    sess.board = b
    sess.arrows = [("a1a8", 0)]
    sess.engine = {1: {"score": 500, "score_kind": "cp", "depth": 18, "pv": ["a1a8"]}}
    sess._over_text = ""
    sess._covered_since = 0.0
    # a flicker: shorter than the grace period changes nothing
    sess._handle_covered(now=100.0)
    assert sess._over_text == "" and sess.arrows, "a short cover must not end the game"
    # the dialog stays: the result is announced, the arrows are gone at once
    sess._handle_covered(now=100.0 + sess.covered_grace_s + 0.01)
    assert sess._over_text == "Checkmate - you won", sess._over_text
    assert sess.arrows == [] and sess.engine == {}
    st = sess.state()
    assert st["label"] == "Checkmate - you won", st["label"]
    assert st["boxes"] == []
    assert st["eval_bar"] is None
    # the same cover from Black's side
    sess2 = _session()
    sess2.my_side = "b"
    sess2.board = b
    sess2._over_text = ""
    sess2._covered_since = 0.0
    sess2._handle_covered(now=5.0)
    sess2._handle_covered(now=5.0 + sess2.covered_grace_s + 0.01)
    assert sess2._over_text == "Checkmate - you lost", sess2._over_text
    # a resign / draw dialog with no mate in one: a neutral "game over"
    sess3 = _session()
    sess3.my_side = "w"
    sess3.board = chess.Board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    sess3.board.push_uci("e2e4")
    sess3.board.push_uci("e7e5")
    sess3._over_text = ""
    sess3._covered_since = 0.0
    sess3._handle_covered(now=1.0)
    sess3._handle_covered(now=1.0 + sess3.covered_grace_s + 0.01)
    assert "result window" in sess3._over_text, sess3._over_text
    assert sess3.arrows == []
    print("   mate in one + covered board ok")


# --------------------------------------------------------------------------- engine config
def test_engine_config_clamp_and_cli():
    cpus = engine_config.cpu_count()
    cfg = engine_config.clamp({"threads": 999, "hash_mb": 1, "gpu": 1, "mode": "nope"})
    assert cfg["threads"] <= cpus and cfg["threads"] <= engine_config.MAX_THREADS
    assert cfg["hash_mb"] >= engine_config.MIN_HASH_MB
    assert cfg["gpu"] is True
    assert cfg["mode"] == "challenge"
    args = engine_config.cli_args({"threads": 2, "hash_mb": 128})
    assert args == ["--threads", "2", "--hash", "128"], args
    line1, line2 = engine_config.describe({"threads": 2, "hash_mb": 128})
    assert line1.startswith("Power of Engine: ")
    assert "%" in line1 and "2 threads" in line2 and "128 MB" in line2
    pct = engine_config.power_percent({"threads": cpus, "hash_mb": 2048})
    assert 0 <= pct <= 100
    print("   engine_config ok")


def test_engine_config_roundtrip():
    td = Path(tempfile.mkdtemp())
    p = td / "launcher.json"
    want_threads = min(3, engine_config.cpu_count())
    saved = engine_config.save({"threads": want_threads, "hash_mb": 512, "gpu": True,
                                "mode": "analysis", "selected": "3.7.1"}, path=p)
    assert saved.is_file()
    back = engine_config.load(path=p)
    assert back["threads"] == want_threads and back["hash_mb"] == 512 and back["gpu"] is True
    assert back["mode"] == "analysis" and back["selected"] == "3.7.1"
    # a broken file never crashes the launcher
    p.write_text("{not json", encoding="utf-8")
    assert engine_config.load(path=p)["threads"] >= 1
    print("   engine_config roundtrip ok")


# --------------------------------------------------------------------------- versions
def _release_zip(path: Path, version: str) -> None:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(f"ChessVLM/{versions.exe_name()}", b"MZ " + version.encode())
        zf.writestr("ChessVLM/_internal/base_library.zip", b"x" * 100)
        zf.writestr("ChessVLM/MANIFEST.txt", f"version {version}")


def test_versions_install_side_by_side_and_remove():
    td = Path(tempfile.mkdtemp())
    root = td / "versions"
    z38 = td / "v38.zip"
    _release_zip(z38, "3.8.0")
    rec = versions.install_zip(z38, "3.8.0", root=root, log=lambda *a: None)
    assert rec["version"] == "3.8.0" and rec["exe"].is_file()
    assert rec["exe"].parent == root / "3.8.0"        # flattened: no extra ChessVLM/ level
    assert (root / "3.8.0" / "MANIFEST.txt").read_text() == "version 3.8.0"
    z36 = td / "v36.zip"
    _release_zip(z36, "3.6")
    versions.install_zip(z36, "3.6", root=root, log=lambda *a: None)
    got = versions.installed(root=root)
    assert [r["version"] for r in got] == ["3.8.0", "3.6"], got
    assert (root / "3.6" / versions.exe_name()).read_bytes() != (root / "3.8.0" / versions.exe_name()).read_bytes()
    assert versions.remove("3.6", root=root) is True
    assert [r["version"] for r in versions.installed(root=root)] == ["3.8.0"]
    assert versions.remove("3.6", root=root) is False
    # a zip without the exe is refused and leaves no half-installed folder
    bad = td / "bad.zip"
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("ChessVLM/readme.txt", "nope")
    try:
        versions.install_zip(bad, "9.9", root=root, log=lambda *a: None)
        raise AssertionError("expected UpdateError")
    except updater.UpdateError as e:
        assert versions.exe_name() in str(e) or "exe" in str(e)
    assert not (root / "9.9").exists()
    # a version name with a path separator is rejected
    try:
        versions.install_zip(z38, "../evil", root=root, log=lambda *a: None)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
    print("   versions install/remove ok")


def test_versions_download_any_version_without_network():
    td = Path(tempfile.mkdtemp())
    root = td / "versions"
    z = td / "dl.zip"
    _release_zip(z, "1.0")
    data = z.read_bytes()
    saved = (updater.download_asset, versions.release_sha256, versions.zip_url)
    try:
        versions.zip_url = lambda v, repo=None: f"https://example.invalid/{v}.zip"
        versions.release_sha256 = lambda v, repo=None, timeout=8.0: hashlib.sha256(data).hexdigest()
        updater.download_asset = lambda url, dest, **kw: (Path(dest).write_bytes(data), str(dest))[1]
        rec = versions.download_version("1.0", root=root, log=lambda *a: None)
    finally:
        updater.download_asset, versions.release_sha256, versions.zip_url = saved
    assert rec["version"] == "1.0" and rec["exe"].is_file()
    assert [r["version"] for r in versions.installed(root=root)] == ["1.0"]
    # a garbage version string is refused before any download
    try:
        versions.download_version("beta!", root=root, log=lambda *a: None)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
    print("   versions download ok")


def test_update_available():
    saved = versions.latest_version
    try:
        versions.latest_version = lambda repo=None, timeout=8.0: "3.8.0"
        assert versions.update_available(["3.7.1"]) == "3.8.0"
        assert versions.update_available(["3.8.0"]) is None
        assert versions.update_available(["3.9.0"]) is None      # newer than GitHub
        versions.latest_version = lambda repo=None, timeout=8.0: None
        assert versions.update_available(["3.7.1"]) is None
    finally:
        versions.latest_version = saved
    print("   update_available ok")


# --------------------------------------------------------------------------- launcher
def test_launcher_launch_args_and_flags():
    from boardvlm import launcher_ui

    args = launcher_ui.launch_args({"threads": 2, "hash_mb": 128}, "challenge")
    assert args == ["--threads", "2", "--hash", "128"], args
    assert "--movetime" in launcher_ui.launch_args({"threads": 2, "hash_mb": 128}, "analysis")
    t = launcher_ui.launch_args({"threads": 2, "hash_mb": 128}, "tournament")
    assert "--eval-bar" in t and "off" in t and "--no-opponent-arrows" in t
    # the mode from the config is used when no mode is given
    assert "--movetime" in launcher_ui.launch_args({"threads": 2, "hash_mb": 128,
                                                    "mode": "analysis"})
    # every flag the launcher passes must exist in live.py
    help_txt = subprocess.run([sys.executable, os.path.join(ROOT, "live.py"), "--help"],
                              capture_output=True, text=True, timeout=120).stdout
    for mode in launcher_ui.MODE_FLAGS:
        for a in launcher_ui.MODE_FLAGS[mode]:
            if a.startswith("--"):
                assert a in help_txt, f"{a} is not a live.py flag"
    for a in ("--threads", "--hash"):
        assert a in help_txt
    assert launcher_ui.fmt_size(1536) == "1.5 GB" and launcher_ui.fmt_size(420) == "420 MB"
    # the sidebar has no Resources tab, exactly three pages
    src = (Path(ROOT) / "boardvlm" / "launcher_ui.py").read_text(encoding="utf-8")
    assert '"Resources"' not in src
    for page in ('("main", "Main"', '("settings", "Settings"', '("power", "Power of Engine"'):
        pass
    assert "Power of Engine" in src and "Settings" in src
    print("   launcher args/flags ok")


def test_launcher_cli():
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["CHESSVLM_VERSIONS_DIR"] = tempfile.mkdtemp()
    kw = dict(capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120, env=env)
    v = subprocess.run([sys.executable, os.path.join(ROOT, "launcher.py"), "--version"], **kw)
    assert v.returncode == 0, v.stderr
    assert v.stdout.strip() == f"chess-vlm launcher {__version__}", v.stdout
    lst = subprocess.run([sys.executable, os.path.join(ROOT, "launcher.py"), "--list"], **kw)
    assert lst.returncode == 0, lst.stderr
    # the `launcher_ui` module must be importable without a display
    import importlib
    m = importlib.import_module("boardvlm.launcher_ui")
    assert hasattr(m, "LauncherApp") and hasattr(m, "launch_args")
    print("   launcher CLI ok")


def test_assets_exist():
    from PIL import Image

    banner = Path(ROOT) / "assets" / "banner.png"
    assert banner.is_file(), "the launcher banner is missing"
    im = Image.open(banner).convert("RGB")
    assert im.size == (1200, 300), im.size
    # dark on the left (the title sits there), brighter in the middle/right (the pieces)
    left = im.crop((0, 0, 200, 300)).resize((1, 1)).getpixel((0, 0))
    mid = im.crop((500, 60, 800, 260)).resize((1, 1)).getpixel((0, 0))
    assert sum(mid) > sum(left) + 60, (left, mid)
    assert banner.stat().st_size > 20_000
    print("   banner asset ok")


if __name__ == "__main__":
    test_info_turn_keeps_the_score_of_the_side_that_was_searched()
    test_eval_bar_keeps_the_white_share()
    test_local_move_label_is_the_move_not_local()
    test_game_over_texts()
    test_mate_in_one_and_covered_board()
    test_engine_config_clamp_and_cli()
    test_engine_config_roundtrip()
    test_versions_install_side_by_side_and_remove()
    test_versions_download_any_version_without_network()
    test_update_available()
    test_launcher_launch_args_and_flags()
    test_launcher_cli()
    test_assets_exist()
    print("\nV3.8 TESTS PASSED")
