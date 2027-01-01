#!/usr/bin/env python3
"""Tests for v4.0.1: the move badge is sticky (stays next to the piece until the next move),
works without a pre-move engine eval (static fallback) and is cleared on a new game.

No display, no Stockfish needed.
"""
from __future__ import annotations

import sys
import time
import types
from pathlib import Path

import chess
import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from boardvlm import live as LV          # noqa: E402
from boardvlm import move_marks as MM    # noqa: E402


# --------------------------------------------------------------------------- sticky badge
def test_sticky_badge_lives_forever_and_pops_in():
    assert MM.badge_alive(0.0, sticky=True)
    assert MM.badge_alive(60.0, sticky=True)
    assert MM.badge_alive(10_000.0, sticky=True)
    assert not MM.badge_alive(-0.01, sticky=True)
    # the classic (non-sticky) life is untouched
    assert MM.badge_alive(0.5) and not MM.badge_alive(MM.BADGE_LIFE_S + 0.01)
    # sticky: pops in and then stays fully visible (no fade, no float)
    s0, a0, r0 = MM.badge_frame(0.0, sticky=True)
    s1, a1, r1 = MM.badge_frame(0.10, sticky=True)
    s2, a2, r2 = MM.badge_frame(30.0, sticky=True)
    assert s0 < s1 and s2 == pytest.approx(1.0, abs=0.08)
    assert a0 == 1.0 and a1 == 1.0 and a2 == 1.0
    assert r0 == 0.0 and r2 == 0.0


def test_sticky_age_freezes_after_pop_and_loops_pulse():
    a, ph = MM.sticky_age(10.0, "best")
    assert a <= MM.STICKY_POP_S + 0.05 and ph == 0.0
    # pulsing classes (!! and !) keep a moving phase, the pop age stays past the pop
    a1, ph1 = MM.sticky_age(1.0, "brilliant")
    a2, ph2 = MM.sticky_age(1.1, "brilliant")
    assert a1 >= MM.STICKY_POP_S and a2 >= MM.STICKY_POP_S
    assert ph1 != ph2 and 0.0 <= ph1 < MM.PULSE_PERIOD_S


# --------------------------------------------------------------------------- stub session
def _stub():
    s = types.SimpleNamespace()
    s.game_detect = False
    s.puzzle = types.SimpleNamespace(on=False)
    s.move_marks = True
    s.move_history = []
    s.engine = {}
    s._eng_fast = {}
    s._cp_cache = {}
    s._v4_cache = {}
    s.graph = LV.AN.EvalGraph()
    s._mark = None
    s._mark_pending = None
    s.log = lambda *a, **k: None
    for name in ("_v327_observe", "_v327_static", "_v327_finish", "_v327_mark_state",
                 "_v327_engine"):
        setattr(s, name, types.MethodType(getattr(LV.LiveSession, name), s))
    for name in ("_material", "_white_cp"):          # staticmethods: no `self` to bind
        setattr(s, name, getattr(LV.LiveSession, name))
    return s


def test_observe_sets_badge_without_engine():
    s = _stub()
    prev = chess.Board()
    after = prev.copy(stack=False)
    after.push_uci("e2e4")
    s._v327_observe(prev, after, "game")
    assert s._mark is not None, "a badge must appear even when the engine said nothing"
    st = s._v327_mark_state()
    assert st and st["sticky"] is True and st["sq"] == chess.E4
    assert st["gid"] in MM.ALL_ORDER
    assert s.move_history and s.move_history[-1].get("mark") == st["gid"]


def test_observe_with_engine_marks_best_move():
    s = _stub()
    prev = chess.Board()
    s.engine = {1: {"score_kind": "cp", "score": 20, "depth": 18, "pv": ["e2e4"]}}
    after = prev.copy(stack=False)
    after.push_uci("e2e4")
    s._v327_observe(prev, after, "game")
    # the pre-move eval is known -> the badge waits for the eval of the NEW position
    assert s._mark_pending is not None and s._mark is None
    s.engine = {1: {"score_kind": "cp", "score": 25, "depth": 18, "pv": ["e7e5"]}}
    s._v327_engine()
    assert s._mark is not None and s._mark["sq"] == chess.E4
    # e2e4 is the engine's first choice on ply 1 -> book (theory) in the chess.com classes
    assert s._mark["gid"] in (MM.BK, MM.BE)
    assert s._mark.get("static") is False


def test_engine_upgrade_turns_static_badge_into_blunder():
    s = _stub()
    prev = chess.Board()
    after = prev.copy(stack=False)
    after.push_uci("e2e4")
    s._v327_observe(prev, after, "game")        # static fallback -> some badge
    assert s._mark is not None
    # the engine says: after e2e4 black is +4 for black => white lost ~4 pawns with e2e4
    s.engine = {1: {"score_kind": "cp", "score": 400, "depth": 18, "pv": ["e7e5"]}}
    s._v327_engine()
    assert s._mark["gid"] in (MM.BL, MM.MI)
    assert s._mark.get("static") is False


def test_mark_state_persists_until_next_move_and_clears_on_reset():
    s = _stub()
    prev = chess.Board()
    after = prev.copy(stack=False)
    after.push_uci("e2e4")
    s._v327_observe(prev, after, "game")
    # pretend the move happened 60 seconds ago: the badge is still on screen
    s._mark["at"] = time.time() - 60.0
    st = s._v327_mark_state()
    assert st is not None and st["gid"] == s._mark["gid"]
    assert st["age"] <= MM.STICKY_POP_S + 0.05          # frozen after the pop
    # the next move replaces it
    b2 = after.copy(stack=False)
    b2.push_uci("e7e5")
    s._v327_observe(after, b2, "game")
    st2 = s._v327_mark_state()
    assert st2 and st2["sq"] == chess.E5
    # a reset (board changed without a move) clears the badge
    s._v327_observe(b2, chess.Board(), "reset")
    assert s._mark is None and s._v327_mark_state() is None


def test_miss_win_detection_in_finish():
    s = _stub()
    prev = chess.Board()
    after = prev.copy(stack=False)
    after.push_uci("e2e4")
    # before the move the mover (white) had a forced win, after it the win is gone
    pend = {"uci": "e2e4", "sq": chess.E4, "best": "e2e4x", "cp_before_white": 900.0,
            "prev": prev, "board": after, "at": time.time(), "ply": 30}
    s._v327_finish(pend, 50.0)
    assert s._mark["gid"] == MM.MS


def test_badge_draw_functions_accept_sticky_kwarg():
    src = (ROOT / "boardvlm" / "move_marks.py").read_text(encoding="utf-8")
    assert "sticky: bool = False" in src and "phase_s" in src
    lv = (ROOT / "boardvlm" / "live.py").read_text(encoding="utf-8")
    for token in ("sticky=True", "phase_s=mark.get(\"phase\")", "MM.sticky_age(",
                  "def _v327_finish", "def _v327_static", "_cp_cache"):
        assert token in lv, token
    from boardvlm.version import __version__
    assert (ROOT / "version.txt").read_text(encoding="utf-8").strip() == __version__
    assert tuple(map(int, __version__.split("."))) >= (4, 0, 1)
