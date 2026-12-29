#!/usr/bin/env python3
"""Tests for v3.15 -- every premove is confirmed by Stockfish before it is dragged.

The static scan (`premove.quick_eval`: material + piece-square) is blind to tactics.  In a game
the user stood at +5, the scan said "this premove costs 0 cp", the premove went on the board
and the position was lost.  The test position is exactly that shape: his knight is en prise
(Qxc3) but the scan only counts his captures and checks, so a premove that ignores the knight
is "free" for it - the engine sees ...Ne2+ forking the king and the queen and says -6.

    * `premove.worst_answers` names his most punishing answers to one premove;
    * `premove_verify.PremoveVerifier.confirm` refuses the fork premove (big loss) and confirms
      a normal one (<= slack);
    * no engine -> no verdict -> the session does not drag a premove it could not check;
    * the live session: with `premove_verify=True` nothing is dragged on the fork position,
      with it off the very same call drags it (the v3.14 behaviour).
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

from boardvlm import live, premove as pm, premove_verify as pv, synth  # noqa: E402
from boardvlm.autoplay import NullMouse  # noqa: E402
from test_pipeline import ENGINE  # noqa: E402
from test_v311 import QUAD, _info, _labels, _session  # noqa: E402

# his knight on b1 is hanging to Qxc3; a premove that does not take it lets ...Ne2+ fork the
# king on g1 and the queen on d4.  The static scan sees none of that (the fork is a CHECK).
FORK_FEN = "6k1/8/8/8/3Q4/8/5PPP/1n4K1 b - - 0 1"
FORK_PREMOVE = "h2h3"
OPENING_FEN = "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 3 3"


# --------------------------------------------------------------------------- 1. the gap
def test_the_static_scan_is_blind_to_the_fork():
    print("\n[v3.15] the static scan accepts the fork premove, the engine refuses it")
    b = chess.Board(FORK_FEN)
    d = pm.decide(b, "w", ["g8h8"], [FORK_PREMOVE], evaluate=pm.quick_eval, max_loss=60)
    assert d is not None and d.uci == FORK_PREMOVE, d
    assert d.loss <= 60, d.loss

    v = pv.PremoveVerifier(ENGINE, depth=10)
    try:
        ans = pm.worst_answers(b, FORK_PREMOVE, "w", k=3)
        assert ans, "his worst answers must be named"
        res = v.confirm(b, FORK_PREMOVE, "w", ans + ["g8h8"], 60)
        assert res is not None, "the verifier must answer when Stockfish is there"
        ok, loss, worst_o = res
        assert not ok and loss >= 300, res
        assert worst_o == "b1c3", res              # ...Nc3, and after our premove ...Ne2+ forks
    finally:
        v.close()
    print(f"   static scan: cost {d.loss} cp -> premove allowed; engine: {loss} cp after "
          f"{worst_o} -> refused")


def test_a_normal_premove_is_confirmed():
    print("\n[v3.15] a premove that holds up is confirmed (cost within the slack)")
    b = chess.Board(OPENING_FEN)
    d = pm.decide(b, "w", ["g8f6", "e7e6"], ["d2d3"], evaluate=pm.quick_eval, max_loss=60)
    assert d is not None and d.uci == "d2d3", d
    v = pv.PremoveVerifier(ENGINE, depth=10)
    try:
        res = v.confirm(b, "d2d3", "w", pm.worst_answers(b, "d2d3", "w", 3) + ["g8f6"], 60)
        assert res is not None
        ok, loss, _worst = res
        assert ok and loss <= 60, res
    finally:
        v.close()
    print(f"   d2d3: engine cost {loss} cp <= 60 -> premove confirmed")


# --------------------------------------------------------------------------- 2. fail closed
def test_no_engine_means_no_verdict():
    print("\n[v3.15] without an engine there is no verdict (the session then refuses)")
    v = pv.PremoveVerifier("/nonexistent/stockfish", depth=8)
    try:
        b = chess.Board(OPENING_FEN)
        assert v.confirm(b, "d2d3", "w", ["g8f6"], 60) is None
        assert v.score(b) is None
    finally:
        v.close()
    # a premove whose position it is to move: nothing to confirm
    v2 = pv.PremoveVerifier(ENGINE, depth=6)
    try:
        b = chess.Board()                       # white to move, we are white -> no premove
        assert v2.confirm(b, "g1f3", "w", ["e7e5"], 60) is None
    finally:
        v2.close()
    print("   broken binary -> None; my own turn -> None")


# --------------------------------------------------------------------------- 3. the session
def _premove_session(mouse, verify: bool):
    sess = _session(np.zeros((100, 100, 3), np.uint8), play=True, play_mouse=mouse,
                    play_depth=12, play_delay_ms=0, premove=True, premove_slack_cp=60,
                    verify_premoves=verify, premove_verify_depth=8, auto_budget_ms=1)
    return sess


def test_session_drags_no_fork_premove():
    print("\n[v3.15] the live session: the fork premove is refused before the drag")
    rng = np.random.default_rng(315)
    r = synth.Renderer()
    b = chess.Board(FORK_FEN)
    frame = r.render(_labels(b), rng, aug=False)
    logs: list[str] = []
    mouse = NullMouse()
    sess = _session(frame, play=True, play_mouse=mouse, play_depth=12, play_delay_ms=0,
                    premove=True, premove_slack_cp=60, verify_premoves=True,
                    premove_verify_depth=8, auto_budget_ms=1)
    try:
        assert sess.premove_verifier is not None, "the verifier must be built"
        sess.board = b.copy()
        sess.tracker.board = b.copy()
        sess.quad = QUAD
        sess.origin = (0, 0)
        sess.flipped = False
        sess._start_engine_worker = lambda board, status="": None
        sess.log = lambda msg, *a: logs.append(str(msg))
        sess.gen = 1
        sess.q.put(("engine", 1, (b.copy(), _info(8, ["g8h8", FORK_PREMOVE], mpv=1))))
        sess._drain()
        sess._play_move()
        assert sess.premove is None, sess.premove
        assert not [e for e in mouse.events if e[0] == "down"], mouse.events[:4]
        assert any("refused by the engine" in m for m in logs), logs[-3:]
        assert sess.stats["premoves"] == 0, sess.stats
    finally:
        sess.close()
    print("   " + [m for m in logs if "refused by the engine" in m][0])


def test_session_without_the_check_drags_it():
    print("\n[v3.15] the same call with --no-premove-verify drags it (the v3.14 behaviour)")
    rng = np.random.default_rng(315)
    r = synth.Renderer()
    b = chess.Board(FORK_FEN)
    mouse = NullMouse()
    sess = _session(r.render(_labels(b), rng, aug=False), play=True, play_mouse=mouse,
                    play_depth=12, play_delay_ms=0, premove=True, premove_slack_cp=60,
                    verify_premoves=False, auto_budget_ms=1)
    try:
        assert sess.premove_verifier is None
        sess.board = b.copy()
        sess.tracker.board = b.copy()
        sess.quad = QUAD
        sess.origin = (0, 0)
        sess.flipped = False
        sess._start_engine_worker = lambda board, status="": None
        sess.gen = 1
        sess.q.put(("engine", 1, (b.copy(), _info(8, ["g8h8", FORK_PREMOVE], mpv=1))))
        sess._drain()
        sess._play_move()
        assert sess.premove == FORK_PREMOVE, (sess.premove, sess.stats)
        assert [e for e in mouse.events if e[0] == "down"], mouse.events[:4]
    finally:
        sess.close()
    print("   without the engine check the very same premove is dragged")


def _main() -> int:
    test_the_static_scan_is_blind_to_the_fork()
    test_a_normal_premove_is_confirmed()
    test_no_engine_means_no_verdict()
    test_session_drags_no_fork_premove()
    test_session_without_the_check_drags_it()
    print("\nV3.15 TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
