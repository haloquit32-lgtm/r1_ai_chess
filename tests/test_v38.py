#!/usr/bin/env python3
"""Tests for v3.8 -- the engine fixes (the launcher was dropped again in v3.8.1).

    * eval sign: the side to move is stamped on every engine line, so the score can no longer
      flip when the tracked board has already moved on (the "-6 became +6" bug)
    * local moves: the label says the real move ("move Nf3"), not "move (local)"
    * game over: checkmate / stalemate / draw are announced for the player, mate-in-one is
      found for the covered-board case, a result window over the board clears the arrows
      and the eval bar at once
    * no launcher: launcher.py / boardvlm/launcher_ui.py stay gone (the 3.8.0 window was
      removed - the tray icon from 3.7.1 is the only control again)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import chess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from boardvlm import live, think  # noqa: E402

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


def test_no_launcher_in_the_build():
    """v3.8.1: the launcher window added in 3.8.0 is gone - the tray icon is the control."""
    import importlib.util
    root = Path(ROOT)
    for name in ("launcher.py", "boardvlm/launcher_ui.py", "boardvlm/versions.py",
                 "boardvlm/engine_config.py", "start_launcher.bat", "assets/banner.png"):
        assert not (root / name).exists(), f"{name} must not be in the build"
    for mod in ("boardvlm.launcher_ui", "boardvlm.versions", "boardvlm.engine_config"):
        assert importlib.util.find_spec(mod) is None, f"{mod} must be gone"
    spec = (root / "chessvlm.spec").read_text(encoding="utf-8")
    assert "Launcher" not in spec and "banner.png" not in spec
    flow = (root / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "Launcher.exe" not in flow
    print("   no launcher ok")


if __name__ == "__main__":
    test_info_turn_keeps_the_score_of_the_side_that_was_searched()
    test_eval_bar_keeps_the_white_share()
    test_local_move_label_is_the_move_not_local()
    test_game_over_texts()
    test_mate_in_one_and_covered_board()
    test_no_launcher_in_the_build()
    print("\nV3.8 TESTS PASSED")
