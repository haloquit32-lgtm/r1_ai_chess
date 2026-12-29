#!/usr/bin/env python3
"""Tests for v3.12 -- a premove is checked against EVERY answer of his.

What was wrong in v3.11: the worst case was taken over the engine's top lines only, while the
site plays a premove after ANY move of his that leaves it legal.  1.e4 c5 2.Nf3 Nc6 3.Bb5:
the engine's lines were happy with a premoved castle, the human played 3...a6! (a move no
engine line had) and the bishop on b5 was gone after ...axb5.

Now:
    * every legal answer of his is scored: the position after our premove with his best reply;
    * the cost is measured PER LINE against his move alone: a move of his that wins material is
      not the premove's fault, and an answer that makes the premove illegal drops it on the site
      (no premove, no cost);
    * `max_loss` (--premove-slack, 60 cp) is the bar: a premove that may cost more is never
      dragged; a recapture that only becomes legal after his capture still costs 0 and is used;
    * a mate GUESS (mate only after his likely answer) goes through the same check - a guess is
      not a promise;
    * his best reply is only his captures and checks, plus our recapture on the same square
      (…Bb4 2.Nc3 Bxc3+ 3.bxc3 trades bishop for knight and loses nothing).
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

from boardvlm import live, premove as pm, synth  # noqa: E402
from boardvlm.autoplay import NullMouse  # noqa: E402
from test_v311 import QUAD, _info, _labels, _session  # noqa: E402


def _cost_over(board, uci, answers, side="w"):
    """The worst cost of a premove over the given answers only - what v3.11 measured."""
    place = board.copy()
    mv = chess.Move.from_uci(uci)
    worst = 0
    for u in answers:
        place.push(chess.Move.from_uci(u))
        quiet = pm.quick_eval(place, side)
        mm = pm._same_move(place, mv)
        if mm is None:
            sc = quiet
        else:
            place.push(mm)
            sc = pm._answer_score(place, side, pm.quick_eval)
            place.pop()
        place.pop()
        worst = max(worst, quiet - sc)
    return worst


# --------------------------------------------------------------------------- 1. the game
def test_castle_premove_is_refused_after_bb5():
    print("\n[v3.12] the game: 1.e4 c5 2.Nf3 Nc6 3.Bb5, ...a6! - the castle is not premoved")
    b = chess.Board()
    for san in ("e4", "c5", "Nf3", "Nc6", "Bb5"):
        b.push_san(san)
    assert b.turn == chess.BLACK and not b.is_game_over()
    answers = ["g8f6", "d7d6"]              # the engine's lines: ...Nf6 and ...d6
    replies = ["b5a4", "b5c6", "e1g1"]      # our replies from MultiPV, O-O among them

    # v3.11 looked at the engine's answers only: the castle looked playable
    cheap_old = _cost_over(b, "e1g1", answers)
    # the human move nobody predicted: 3...a6! attacks the bishop, O-O hangs it to ...axb5
    after_a6 = _cost_over(b, "e1g1", ["a7a6"])
    assert after_a6 >= 300, after_a6

    # v3.12: every legal answer is scored, so the castle is never dragged
    assert pm.safe_premove(b, "w", answers, ["e1g1"], max_loss=60) is None
    d = pm.decide(b, "w", answers, replies, evaluate=pm.quick_eval, max_loss=60)
    assert d is None or d.uci != "e1g1", d

    # with no bar at all the cost is right there in the decision (and the worst answer is not
    # one of the engine's two lines)
    bare = pm.decide(b, "w", answers, ["e1g1"], evaluate=pm.quick_eval)
    assert bare is not None and bare.uci == "e1g1", bare
    assert bare.loss >= 300 and bare.answer not in answers, bare
    print(f"   the engine lines alone: {cheap_old} cp; 3...a6: {after_a6} cp -> "
          f"worst {bare.loss} cp after {bare.answer}: O-O refused")


def test_session_never_drags_the_castle():
    print("\n[v3.12] the live session: the engine's line ...Nf6/Ba4, slack 60 -> nothing is dragged")
    rng = np.random.default_rng(312)
    r = synth.Renderer()
    b = chess.Board()
    for san in ("e4", "c5", "Nf3", "Nc6", "Bb5"):
        b.push_san(san)
    mouse = NullMouse()
    sess = _session(r.render(_labels(b), rng, aug=False), play=True, play_mouse=mouse,
                    play_depth=12, play_delay_ms=0, premove=True, premove_slack_cp=60,
                    auto_budget_ms=1)
    try:
        sess.board = b.copy()
        sess.tracker.board = b.copy()
        sess.quad = QUAD
        sess.origin = (0, 0)
        sess.flipped = False
        sess._start_engine_worker = lambda board, status="": None
        sess.gen = 1
        sess.q.put(("engine", 1, (b.copy(), _info(8, ["g8f6", "b5a4"], mpv=1))))
        sess._drain()
        sess._play_move()
        assert sess.premove is None, sess.premove
        assert not [e for e in mouse.events if e[0] == "down"], mouse.events
        assert sess.stats["premoves"] == 0, sess.stats
    finally:
        sess.close()
    print("   no premove was set: the bishop on b5 was not left to ...a6")


# --------------------------------------------------------------------------- 2. what still works
def test_recapture_premove_is_still_allowed():
    print("\n[v3.12] recapture premove survives: Nxd4 is legal only after ...cxd4, cost 0")
    b = chess.Board()
    for san in ("e4", "c5", "Nf3", "d6", "d4"):
        b.push_san(san)
    assert b.turn == chess.BLACK
    # f3d4 is pinned to one answer: it exists only when he takes on d4
    place = b.copy()
    legal_after = []
    for o in list(place.legal_moves):
        place.push(o)
        if pm._same_move(place, chess.Move.from_uci("f3d4")) is not None:
            legal_after.append(o.uci())
        place.pop()
    assert legal_after == ["c5d4"], legal_after

    d = pm.decide(b, "w", ["c5d4"], ["f3d4"], evaluate=pm.quick_eval, max_loss=60)
    assert d is not None and d.uci == "f3d4" and d.loss == 0, d
    # the speculative moves around it are refused: ...cxd4 punishes Nc3, ...c4 punishes Bd3
    assert pm.safe_premove(b, "w", ["c5d4"], ["b1c3"], max_loss=60) is None
    assert pm.safe_premove(b, "w", ["c5d4"], ["f1d3"], max_loss=60) is None
    w, wo, loss = pm._premove_worst(b, chess.Move.from_uci("b1c3"), "w", pm.quick_eval)
    assert loss >= 150, (w, wo, loss)
    print(f"   f3d4 ({d.loss} cp) is dragged; b1c3 would cost {loss} cp and is refused")


def test_loss_is_measured_per_line():
    print("\n[v3.12] his own move may win material - that is not the premove's fault")
    b = chess.Board()
    for san in ("e4", "c5", "Nf3", "d6", "d4"):
        b.push_san(san)
    base = pm.quick_eval(pm.my_turn_copy(b, "w"), "w")
    d = pm.decide(b, "w", ["c5d4"], ["f3d4"], evaluate=pm.quick_eval, max_loss=60)
    assert d is not None and d.uci == "f3d4", d
    # the worst-case SCORE is below the standing (his quiet ...Nf6 is better for him than the
    # position was) - but the premove itself costs nothing
    assert d.score < base, (d.score, base)
    assert d.loss == 0, d
    # and the cost is what the bar looks at: a 1 cp bar still lets this premove through,
    # a 0 cp bar with a move that really loses something does not
    assert pm.safe_premove(b, "w", ["c5d4"], ["f3d4"], max_loss=1) is not None
    print(f"   worst score {d.score} cp is below the standing {base} cp, yet the cost is {d.loss} cp")


# --------------------------------------------------------------------------- 3. the pieces
def test_answer_score_counts_our_recapture():
    print("\n[v3.12] his capture is not a loss when we take the piece back on the same square")
    # ...Bb4 2.Nc3 Bxc3+ 3.bxc3+: a bishop for a knight, nothing is lost
    b = chess.Board("4k3/8/8/2b5/8/8/PPPPPPPP/RNBQKBNR b KQ - 0 1")
    w, wo, loss = pm._premove_worst(b, chess.Move.from_uci("b1c3"), "w", pm.quick_eval)
    assert loss <= 60, (w, wo, loss)
    d = pm.decide(b, "w", ["e8d8"], ["b1c3"], evaluate=pm.quick_eval, max_loss=60)
    assert d is not None and d.uci == "b1c3", d
    print(f"   b1c3 costs {loss} cp after ...Bb4 Bxc3+ bxc3 (320 cp before the recapture ply)")


def test_premove_after_a_forced_answer():
    print("\n[v3.12] a forced answer of his is the best case: the premove is taken")
    # ...Rb8 is the ONLY legal move (a check), and Rxb8 is mate
    b = chess.Board("R5k1/5ppp/1r6/8/8/8/8/4K3 b - - 0 1")
    assert b.is_check() and b.legal_moves.count() == 1
    d = pm.decide(b, "w", ["b6b8"], ["a8b8"], evaluate=pm.quick_eval, max_loss=60)
    assert d is not None and d.uci == "a8b8" and d.kind == "mate", d

    # a quiet forced answer: ...Kxf7 leaves us a queen down - his own move did that
    b2 = chess.Board("rnbqkb1r/pppp1Qpp/8/4p3/6n1/4P2N/PPPP1PPP/RNB1KB1R b KQkq - 0 4")
    assert b2.is_check() and b2.legal_moves.count() == 1
    d2 = pm.decide(b2, "w", ["e8f7"], ["b1c3"], evaluate=pm.quick_eval, max_loss=60)
    assert d2 is not None and d2.uci == "b1c3" and d2.loss == 0, d2
    print("   ...Rb8 (only move) -> Rxb8# premoved;  ...Kxf7 (only move) -> Nc3 premoved, cost 0")


def test_mate_guess_is_checked_too():
    print("\n[v3.12] a mate guess is checked like any premove: after another answer it must hold")
    # 1...Kg8 2.Qb8# is mate; after 1...Kg6 the same Qb8 loses to ...h1=Q
    b = chess.Board("8/1R3k2/1p6/8/5Q2/8/7p/3K4 b - - 0 1")
    assert pm.premove_mate(b, "w", ["f7g8"]) == "f4b8"
    with_bar = pm.decide(b, "w", ["f7g8"], evaluate=pm.quick_eval, max_loss=60)
    assert with_bar is None or not (with_bar.kind == "mate" and with_bar.uci == "f4b8"), with_bar
    # without a bar the guess is still offered - and its cost is reported
    guess = pm.decide(b, "w", ["f7g8"], evaluate=pm.quick_eval)
    assert guess is not None and guess.kind == "mate" and guess.uci == "f4b8", guess
    assert guess.loss >= 300, guess
    print(f"   the guess Qb8 costs {guess.loss} cp after ...Kg6 -> refused with the 60 cp bar")


def test_no_premove_on_a_finished_game():
    print("\n[v3.12] a finished game and my own turn are never premoved")
    g = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
    assert g.is_game_over()
    assert pm.safe_premove(g, "w", ["h8g8"], ["f7g8"], max_loss=60) is None
    assert pm.decide(g, "w", ["h8g8"], ["f7g8"], evaluate=pm.quick_eval, max_loss=60) is None
    b = chess.Board()                       # White to move, we are White: a normal move
    assert pm.safe_premove(b, "w", ["e7e5"], ["g1f3"], max_loss=60) is None
    assert pm.decide(b, "w", ["e7e5"], ["g1f3"], evaluate=pm.quick_eval, max_loss=60) is None
    print("   stalemate / my turn -> None")


def main() -> int:
    test_castle_premove_is_refused_after_bb5()
    test_session_never_drags_the_castle()
    test_recapture_premove_is_still_allowed()
    test_loss_is_measured_per_line()
    test_answer_score_counts_our_recapture()
    test_premove_after_a_forced_answer()
    test_mate_guess_is_checked_too()
    test_no_premove_on_a_finished_game()
    print("\nV3.12 TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
