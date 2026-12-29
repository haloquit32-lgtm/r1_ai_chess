#!/usr/bin/env python3
"""Tests for v3.17 -- a premove is never a move.

Two bugs the user reported:

  1. the eval bar dropped sharply the moment the bot premoved: the engine was evaluating the
     picture WITH the premove on it (the site shows the premove, but his move has not happened
     yet) instead of the position before the premove;
  2. a premove that was never played was taken as played: the arrows were drawn from a square
     the piece had only just left on the screen.

Root cause (one for both): the quick path `_detect_with_other_side` accepted "my piece moved
while he is to move" as a real move whenever the site tinted the premove squares, and it
flipped the tracked turn to MY colour.  The CNN read that followed then saw "my turn + my piece
on the premove square": `detect_premove` refused (it is my turn!) and the tracker applied the
premove as a move - the engine started on the position with the premove played.

    * the fast path now registers the premove and leaves the tracked board (and its turn) alone;
    * `BoardTracker.update(..., my_side=...)` returns "premove <uci>" and keeps the position -
      even when the site tints the premove squares (a tint is not a played move);
    * `_cnn_sync` after the fast path keeps the position: the premove stays, the engine is not
      restarted, the eval bar keeps the score of the real position;
    * the worker path (a full re-read of the frame with the premove on it) does the same;
    * the position before the premove is remembered (`_premove_base`) while the premove waits.
"""
from __future__ import annotations

import os
import sys

import chess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from boardvlm import live, synth  # noqa: E402
from test_v311 import QUAD, _info, _labels, _session  # noqa: E402

G1 = (7, 6)      # (row, col) of g1 on a board with white at the bottom
F3 = (5, 5)      # ... and f3: the two squares of the premove Nf3


def _frames():
    """(board before, his-turn), (board with our premove on it), the two warped pictures."""
    rng = np.random.default_rng(317)
    r = synth.Renderer()
    b = chess.Board()
    b.push_san("e4")                      # Black to move, we are White
    pre = b.copy()
    pre.turn = chess.WHITE
    pre.push_san("Nf3")                   # what the site shows for the premove
    return b, pre, r.render(_labels(b), rng, aug=False), r.render(_labels(pre), rng, aug=False)


def _wired(b, warp_b, **kw):
    sess = _session(warp_b, premove=True, **kw)
    sess.board = b.copy()
    sess.tracker.board = b.copy()
    sess.tracker.my_side = "w"
    sess.quad = QUAD
    sess.origin = (0, 0)
    sess.flipped = False
    sess.last_warp = warp_b.copy()
    return sess


# --------------------------------------------------------------------------- 1. the fast path
def test_fast_path_never_takes_a_premove_for_a_move():
    print("\n[v3.17] my piece moved while he is to move (site tints the premove): a premove")
    b, pre, warp_b, warp_pre = _frames()
    sess = _wired(b, warp_b)
    started = []
    sess._start_engine_worker = lambda board, status="": started.append((board.fen(), status))
    try:
        mv = sess._detect_with_other_side(warp_pre, set(), {G1, F3})   # the premove is tinted
        assert mv is None, f"the premove was taken as a real move: {mv}"
        assert sess.premove == "g1f3", sess.premove
        assert sess.tracker.board.turn == chess.BLACK, "the tracked turn must not flip to mine"
        assert sess.tracker.board.board_fen() == b.board_fen()
        assert not started
        print("   the fast path registers the premove, the tracked position stays his-turn")
    finally:
        sess.close()


def test_fast_path_premove_without_a_tint():
    print("\n[v3.17] the same premove with no tint at all is a premove too")
    b, pre, warp_b, warp_pre = _frames()
    sess = _wired(b, warp_b)
    sess._start_engine_worker = lambda board, status="": None
    try:
        mv = sess._detect_with_other_side(warp_pre, set(), set())
        assert mv is None and sess.premove == "g1f3", (mv, sess.premove)
        assert sess.tracker.board.turn == chess.BLACK
        print("   no highlight -> still a premove, never a move")
    finally:
        sess.close()


# --------------------------------------------------------------------------- 2. the eval bar
def test_the_engine_never_sees_the_position_with_the_premove():
    print("\n[v3.17] after the fast path the CNN read keeps the position BEFORE the premove")
    b, pre, warp_b, warp_pre = _frames()
    sess = _wired(b, warp_b)
    started = []
    sess._start_engine_worker = lambda board, status="": started.append((board.fen(), status))
    try:
        assert sess._detect_with_other_side(warp_pre, set(), {G1, F3}) is None
        handled, moved = sess._cnn_sync(warp_pre, allow_reset=False)
        assert handled and not moved, (handled, moved)
        assert sess.board.board_fen() == b.board_fen(), sess.board.fen()
        assert sess.board.turn == chess.BLACK
        assert sess.premove == "g1f3"
        assert not started, f"the engine was started on the premove position: {started}"
        assert sess._premove_base is not None
        assert sess._premove_base.fen() == b.fen(), sess._premove_base.fen()
        print("   tracked board = the position before the premove; engine not restarted")
    finally:
        sess.close()


def test_eval_bar_keeps_the_real_score_while_the_premove_waits():
    print("\n[v3.17] the eval bar shows the real position's score while the premove is on")
    b, pre, warp_b, warp_pre = _frames()
    sess = _wired(b, warp_b)
    sess._start_engine_worker = lambda board, status="": None
    sess.frame = np.zeros((900, 1000, 3), np.uint8)
    try:
        sess.gen = 1
        sess.q.put(("engine", 1, (b.copy(), _info(8, ["e7e5", "g1f3"], score=40, mpv=1))))
        sess._drain()
        before = sess.state()["eval_bar"]
        assert before is not None, "the eval bar must be there for the test"
        sess._detect_with_other_side(warp_pre, set(), {G1, F3})
        sess._cnn_sync(warp_pre, allow_reset=False)
        after = sess.state()["eval_bar"]
        assert after is not None and after["share"] == before["share"], (before, after)
        assert after["text"] == before["text"], (before["text"], after["text"])
        print(f"   eval bar {before['text']} before and after the premove: {after['text']}")
    finally:
        sess.close()


# --------------------------------------------------------------------------- 3. the tracker
def test_tracker_names_the_premove_and_keeps_the_board():
    print("\n[v3.17] BoardTracker: a move of my colour while he is to move is 'premove <uci>'")
    b, pre, _warp_b, _warp_pre = _frames()
    t = live.BoardTracker()
    t.my_side = "w"
    board, st = t.update(b)
    assert st == "first frame"
    rec = pre.copy()
    rec.turn = chess.BLACK                 # what the CNN reads: the picture with the premove
    board, st = t.update(rec)
    assert st == "premove g1f3", st
    assert board.board_fen() == b.board_fen() and board.turn == chess.BLACK, board.fen()
    assert t.premove_seen == "g1f3"
    # his real move still advances the game
    after = b.copy()
    after.push_san("e5")
    board, st = t.update(after)
    assert st == "move e5" and board.board_fen() == after.board_fen(), (st, board.fen())
    # a capture premove (dxc5) is named the same way
    b2 = chess.Board()
    for san in ("e4", "c5", "Nf3", "d6", "d4"):
        b2.push_san(san)                    # black to move; White premoves dxc5
    t2 = live.BoardTracker()
    t2.my_side = "w"
    t2.update(b2)
    shown = b2.copy()
    shown.turn = chess.WHITE
    shown.push_san("dxc5")                  # the site shows the premove on the board
    board, st = t2.update(shown)
    assert st == "premove d4c5", (st, board.fen(), t2.premove_seen)
    assert board.board_fen() == b2.board_fen() and board.turn == chess.BLACK
    print("   premove kept the position (Nf3 and the capture dxc5); his move still applies")


def test_the_premove_is_remembered_and_cleared():
    print("\n[v3.17] the position before the premove is remembered and dropped with it")
    b, pre, warp_b, warp_pre = _frames()
    sess = _wired(b, warp_b)
    sess._start_engine_worker = lambda board, status="": None
    try:
        sess._set_premove("g1f3", source="board")
        assert sess._premove_base is not None and sess._premove_base.fen() == b.fen()
        sess._clear_premove("the test dropped it")
        assert sess.premove is None and sess._premove_base is None
        print("   _premove_base is the board before the premove, gone with the premove")
    finally:
        sess.close()


# --------------------------------------------------------------------------- 4. the worker path
def test_worker_read_of_the_premove_keeps_the_engine():
    print("\n[v3.17] the worker reads the picture with the premove: no restart, no arrows lost")
    b, pre, warp_b, _warp_pre = _frames()
    sess = _wired(b, warp_b)
    try:
        sess.gen = 1
        sess.q.put(("engine", 1, (b.copy(), _info(8, ["e7e5", "g1f3"], score=40, mpv=1))))
        sess._drain()
        arrows_before = list(sess.arrows)
        assert arrows_before, "the test needs an arrow before the worker message"
        # the worker read the frame with the premove on it and kept the tracked position
        sess.tracker.premove_seen = "g1f3"
        sess.q.put(("recognized", 1, (None, b.copy(), "premove g1f3")))
        sess._drain()
        assert sess.premove == "g1f3", sess.premove
        assert sess.board.board_fen() == b.board_fen(), sess.board.fen()
        assert sess.arrows == arrows_before, (sess.arrows, arrows_before)
        assert sess.engine, "the engine lines of the real position must stay"
        print("   premove remembered, the tracked position and its arrows untouched")
    finally:
        sess.close()


def test_premove_executes_when_he_moves():
    print("\n[v3.17] his move + our premove at once: both applied, the premove cleared")
    b, _pre, warp_b, _warp_pre = _frames()
    sess = _wired(b, warp_b)
    started = []
    sess._start_engine_worker = lambda board, status="": started.append((board.fen(), status))
    try:
        sess._set_premove("g1f3", source="board")
        both = b.copy()
        both.push_san("Nc6")
        both.push_san("Nf3")
        rng = np.random.default_rng(7)
        r = synth.Renderer()
        handled, moved = sess._cnn_sync(r.render(_labels(both), rng, aug=False), allow_reset=False)
        assert handled and moved, (handled, moved)
        assert sess.tracker.board.board_fen() == both.board_fen(), sess.tracker.board.fen()
        assert sess.tracker.board.turn == chess.BLACK
        assert sess.premove is None and sess._premove_base is None
        assert started and started[-1][1].startswith("move Nc6 Nf3"), started
        print("   after ...Nc6 Nf3: the board is his move + our premove, engine restarted")
    finally:
        sess.close()


def test_premove_dropped_by_the_site_is_cleared():
    print("\n[v3.17] he plays a move that kills the premove: only his move is applied")
    # Black to move; ...Bb4+ checks the king on e1 and a premoved Nf3 does not answer it -
    # the site drops the premove and the board shows his move only
    check = chess.Board("4k3/8/8/2b5/8/8/5PPP/4K1N1 b - - 0 1")
    rng = np.random.default_rng(7)
    r = synth.Renderer()
    sess = _wired(check, r.render(_labels(check), rng, aug=False))
    started = []
    sess._start_engine_worker = lambda board, status="": started.append((board.fen(), status))
    try:
        sess._set_premove("g1f3", source="board")
        after = check.copy()
        after.push_san("Bb4+")
        handled, moved = sess._cnn_sync(r.render(_labels(after), rng, aug=False), allow_reset=False)
        assert handled and moved, (handled, moved)
        assert sess.tracker.board.board_fen() == after.board_fen(), sess.tracker.board.fen()
        assert sess.tracker.board.turn == chess.WHITE
        assert sess.premove is None and sess._premove_base is None
        assert started and started[-1][1].startswith("move Bb4"), started
        print(f"   ...Bb4+ (the premove is dropped): {started[-1][1]}, premove cleared")
    finally:
        sess.close()


def _main() -> int:
    test_fast_path_never_takes_a_premove_for_a_move()
    test_fast_path_premove_without_a_tint()
    test_the_engine_never_sees_the_position_with_the_premove()
    test_eval_bar_keeps_the_real_score_while_the_premove_waits()
    test_tracker_names_the_premove_and_keeps_the_board()
    test_the_premove_is_remembered_and_cleared()
    test_worker_read_of_the_premove_keeps_the_engine()
    test_premove_executes_when_he_moves()
    test_premove_dropped_by_the_site_is_cleared()
    print("\nV3.17 TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
