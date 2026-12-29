#!/usr/bin/env python3
"""Tests for v3.18 -- puzzle mode and the promotion drag.

Puzzles (the board is not a game):
    * a puzzle start is a board that JUMPED to a new position (no single move of the last
      picture explains it), that is not the initial position, with the solver to move;
    * in a puzzle there are no premoves: the site plays the puzzle's reply itself, and a
      premove was played the instant that reply appeared - when the reply was not the one the
      engine predicted, the premove was a wrong move and the puzzle was lost;
    * the next puzzle: chess.com / lichess load it by themselves (a new reset - the session
      just reads it); rochess (Roblox) needs a click on its "Next" button -- `--puzzle-next
      x,y` -- and the session clicks it once the puzzle has stopped answering;
    * the initial position drops the puzzle flag (a normal game started).

Promotion:
    * the best move is a promotion (e7e8q): the arrow and the box point to the last rank;
    * auto-play drags the pawn to the last rank (the site opens its piece chooser) instead of
      doing nothing, and does not drag it again for PROMO_WAIT_S (the board does not change
      until a piece is picked);
    * `--no-promo-drag` keeps the old "arrow only" behaviour.
"""
from __future__ import annotations

import os
import sys
import time

import chess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from boardvlm import live, puzzle, synth  # noqa: E402
from boardvlm.autoplay import NullMouse  # noqa: E402
from test_v311 import QUAD, _info, _labels, _session  # noqa: E402

PUZZLE_FEN = "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 3 3"
OTHER_FEN = "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4"
PROMO_FEN = "8/4P1k1/8/8/8/8/8/4K3 w - - 0 1"
AFTER_E4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"


# --------------------------------------------------------------------------- 1. detection
def test_puzzle_start_is_a_jump_to_a_new_position_with_me_to_move():
    print("\n[v3.18] a puzzle start: a jump to a new, non-initial position, my move")
    start = chess.Board()
    puz = chess.Board(PUZZLE_FEN)
    black_turn = chess.Board("4k3/8/8/8/8/8/8/4K3 b - - 0 1")

    assert puzzle.is_puzzle_start(None, puz, "w", "reset (no single-move transition)")
    assert not puzzle.is_puzzle_start(None, puz, "w", "move Nf3")          # a normal move
    assert not puzzle.is_puzzle_start(None, start, "w", "reset")           # the initial position
    assert not puzzle.is_puzzle_start(None, black_turn, "w", "reset")      # he is to move

    pm = puzzle.PuzzleMode("auto")
    assert pm.observe(None, puz, "w", "reset (no single-move transition)") is True
    assert pm.on and pm.active
    # a move inside the puzzle keeps the flag
    assert pm.observe(puz, chess.Board(PUZZLE_FEN).copy(), "w", "move Nf3") is True
    # the initial position again: a normal game started -> the flag is dropped
    assert pm.observe(None, start, "w", "reset") is False
    assert not pm.on

    assert puzzle.PuzzleMode("on").on is True
    assert puzzle.PuzzleMode("off").on is False
    assert puzzle.parse_mode("ALWAYS") == "on" and puzzle.parse_mode("") == "auto"
    for text in ("640,700", "640, 700", "640 700", "640x700", "640;700", (640, 700)):
        assert puzzle.parse_point(text) == (640.0, 700.0), text
    for bad in ("", None, "-", "abc", "640", "640,700,800"):
        assert puzzle.parse_point(bad) is None, bad
    print("   jump + my move + not the initial position -> puzzle; a normal game -> not")


def test_puzzle_detected_by_the_live_reader():
    print("\n[v3.18] the live reader: a jumped position turns puzzle mode on, the start off")
    rng = np.random.default_rng(318)
    r = synth.Renderer()
    prev = chess.Board(OTHER_FEN)
    frame = r.render(synth.board_to_labels(chess.Board(PUZZLE_FEN)), rng, aug=False)
    sess = _session(frame)
    try:
        sess.board = prev.copy()
        sess.tracker.board = prev.copy()
        sess.quad = QUAD
        sess.origin = (0, 0)
        sess.flipped = False
        sess._start_engine_worker = lambda board, status="": None
        # the frame is a JUMP (no single move explains it), not the initial position, my move
        handled, moved = sess._cnn_sync(frame, allow_reset=True)
        assert handled and moved, (handled, moved)
        assert sess.puzzle.on, "a jump to a new position with me to move is a puzzle"
        assert sess.state().get("puzzle") is True
    finally:
        sess.close()

    # now the initial position: a normal game -> the flag is off again
    frame0 = r.render(synth.board_to_labels(chess.Board()), rng, aug=False)
    sess2 = _session(frame0)
    try:
        sess2.board = chess.Board(PUZZLE_FEN)
        sess2.tracker.board = chess.Board(PUZZLE_FEN)
        sess2.quad = QUAD
        sess2.origin = (0, 0)
        sess2._start_engine_worker = lambda board, status="": None
        sess2.puzzle.active = True
        sess2._cnn_sync(frame0, allow_reset=True)
        assert not sess2.puzzle.on, sess2.puzzle
    finally:
        sess2.close()
    print("   reset + my move -> puzzle mode on; the initial position -> off")


# --------------------------------------------------------------------------- 2. no premove
def _premove_setup(mouse):
    rng = np.random.default_rng(318)
    r = synth.Renderer()
    b = chess.Board(AFTER_E4)                        # Black to move, we are White
    sess = _session(r.render(_labels(b), rng, aug=False), play=True, play_mouse=mouse,
                    play_depth=12, play_delay_ms=0, premove=True, premove_slack_cp=200,
                    auto_budget_ms=1)
    sess.board = b.copy()
    sess.tracker.board = b.copy()
    sess.quad = QUAD
    sess.origin = (0, 0)
    sess.flipped = False
    sess._start_engine_worker = lambda board, status="": None
    sess.gen = 1
    sess.q.put(("engine", 1, (b.copy(), _info(8, ["e7e5", "g1f3"], mpv=1))))
    sess._drain()
    return sess


def test_no_premove_in_a_puzzle():
    print("\n[v3.18] in a puzzle the session waits for the puzzle's reply (no premove)")
    mouse = NullMouse()
    sess = _premove_setup(mouse)
    try:
        sess.puzzle.active = True                    # auto-detected puzzle
        assert sess.puzzle.on
        sess._play_move()
        assert sess.premove is None, sess.premove
        assert mouse.events == [], mouse.events[:4]
        assert sess.stats["premoves"] == 0

        # the same position outside a puzzle: the premove is put on the board (v3.11)
        sess.puzzle.active = False
        sess._play_move()
        assert sess.premove == "g1f3", (sess.premove, sess.stats)
        assert [e for e in mouse.events if e[0] == "down"], mouse.events[:4]
    finally:
        sess.close()
    print("   puzzle: nothing dragged; normal game: the premove is dragged")


# --------------------------------------------------------------------------- 3. the Next button
def _puzzle_session(mouse, **kw):
    kw.setdefault("puzzle_mode", "on")
    kw.setdefault("puzzle_next", (640, 700))
    return _session(np.zeros((10, 10, 3), np.uint8), play_mouse=mouse, **kw)


def test_next_button_is_clicked_when_the_puzzle_stops_answering():
    print("\n[v3.18] rochess: Next is clicked once the puzzle has been silent")
    mouse = NullMouse()
    sess = _puzzle_session(mouse)
    try:
        # our move was played, the puzzle is to answer (it is the opponent's turn)
        sess.board = chess.Board(AFTER_E4)
        sess.tracker.board = sess.board.copy()
        sess.quad = QUAD
        sess._board_changed_at = time.time()          # the reply just arrived: no click
        sess._puzzle_tick()
        assert mouse.events == [], mouse.events

        sess._board_changed_at = time.time() - 5.0    # 5 s of silence: the puzzle is over
        sess._puzzle_tick()
        assert mouse.events[-1] == ("up",), mouse.events
        assert mouse.events[0] == ("move", 640, 700), mouse.events[:3]
        assert sess.stats["puzzle_next_clicks"] == 1, sess.stats

        # a second click waits for the cooldown
        n = len(mouse.events)
        sess._puzzle_tick()
        assert len(mouse.events) == n, "no second click inside the cooldown"
        sess._puzzle_click_at -= 2.0
        sess._puzzle_tick()
        assert len(mouse.events) > n and sess.stats["puzzle_next_clicks"] == 2, sess.stats
    finally:
        sess.close()

    # it is MY move: the puzzle is waiting for me, not for Next
    mouse2 = NullMouse()
    sess2 = _puzzle_session(mouse2)
    try:
        sess2.board = chess.Board(PUZZLE_FEN)          # White (me) to move
        sess2.tracker.board = sess2.board.copy()
        sess2._board_changed_at = time.time() - 5.0
        sess2._puzzle_tick()
        assert mouse2.events == [], mouse2.events
    finally:
        sess2.close()
    print("   silent + his turn -> one click at the point; my turn -> none; cooldown respected")


def test_next_is_never_clicked_without_a_point_or_outside_puzzles():
    print("\n[v3.18] no point / puzzle mode off / not a puzzle: nothing is clicked")
    b = chess.Board(AFTER_E4)
    for kw in ({"puzzle_mode": "on", "puzzle_next": None},        # no point (chess.com, lichess)
               {"puzzle_mode": "off", "puzzle_next": (640, 700)},  # puzzles off
               {"puzzle_mode": "auto", "puzzle_next": (640, 700)}):  # auto, no jump seen
        mouse = NullMouse()
        sess = _puzzle_session(mouse, **kw)
        try:
            sess.board = b.copy()
            sess.tracker.board = b.copy()
            sess._board_changed_at = time.time() - 5.0
            sess._puzzle_tick()
            if kw["puzzle_mode"] == "auto":
                # auto: a puzzle that was not detected -> no click either
                assert sess.puzzle_next == (640.0, 700.0)
            assert mouse.events == [], (kw, mouse.events)
        finally:
            sess.close()
    print("   no point / mode off / auto without a detected puzzle -> no click")


# --------------------------------------------------------------------------- 4. promotion
def _promo_session(mouse, **kw):
    rng = np.random.default_rng(318)
    r = synth.Renderer()
    b = chess.Board(PROMO_FEN)
    logs: list[str] = []
    sess = _session(r.render(_labels(b), rng, aug=False), play=True, play_mouse=mouse,
                    play_depth=12, play_delay_ms=0, premove=False, auto_budget_ms=1, **kw)
    sess.board = b.copy()
    sess.tracker.board = b.copy()
    sess.quad = QUAD
    sess.origin = (0, 0)
    sess.flipped = False
    sess._start_engine_worker = lambda board, status="": None
    sess.log = lambda msg, *a: logs.append(str(msg))
    sess.gen = 1
    sess.q.put(("engine", 1, (b.copy(), _info(14, ["e7e8q", "e1e2"], mpv=1))))
    sess._drain()
    return sess, logs, b


def test_promotion_is_dragged_to_the_last_rank():
    print("\n[v3.18] promotion: the arrow and the drag both go to the last rank")
    mouse = NullMouse()
    sess, logs, b = _promo_session(mouse)
    try:
        st = sess.state()
        assert "e7e8q" in st["arrows"], st["arrows"]
        box = [x for x in st["boxes"] if x["uci"] == "e7e8q"]
        assert box, st["boxes"]
        assert "e8=Q" in st["label"], st["label"]

        sess._play_move()
        moves = [e for e in mouse.events if e[0] == "move"]
        assert moves[0] == ("move",) + live.square_center_screen(chess.E7, QUAD), moves[:2]
        assert moves[-1] == ("move",) + live.square_center_screen(chess.E8, QUAD), moves[-2:]
        assert [e for e in mouse.events if e[0] == "down"], mouse.events[:4]
        assert mouse.events[-1] == ("up",)
        assert sess.stats["promotions"] == 1, sess.stats
        assert any("piece chooser" in m for m in logs), logs[-3:]

        # the pawn stays on e7 until a piece is picked: no second drag for a while
        n = len(mouse.events)
        sess._play_move()
        assert len(mouse.events) == n, "the promotion drag must not be repeated at once"
    finally:
        sess.close()
    print("   pawn dragged e7 -> e8, the arrow already points there, no repeat drag")


def test_promotion_arrow_only_without_the_drag():
    print("\n[v3.18] --no-promo-drag: the arrow still points to the last rank")
    mouse = NullMouse()
    sess, logs, _b = _promo_session(mouse, promo_drag=False)
    try:
        st = sess.state()
        assert "e7e8q" in st["arrows"], st["arrows"]
        sess._play_move()
        assert [e for e in mouse.events if e[0] == "down"] == [], mouse.events[:4]
        assert any("promotion - play this move yourself" in m for m in logs), logs[-3:]
    finally:
        sess.close()
    print("   no drag, the arrow to e8 stays on the board")


def _main() -> int:
    test_puzzle_start_is_a_jump_to_a_new_position_with_me_to_move()
    test_puzzle_detected_by_the_live_reader()
    test_no_premove_in_a_puzzle()
    test_next_button_is_clicked_when_the_puzzle_stops_answering()
    test_next_is_never_clicked_without_a_point_or_outside_puzzles()
    test_promotion_is_dragged_to_the_last_rank()
    test_promotion_arrow_only_without_the_drag()
    print("\nV3.18 TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
