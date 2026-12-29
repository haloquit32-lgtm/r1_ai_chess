#!/usr/bin/env python3
"""Tests for v3.11 -- auto-play on a bind, and premoves (recognise / choose / mate).

    * the autoplay bind: one press turns automatic play on, the next one off; a bare letter
      is polled (not registered), so it keeps typing in every other window
    * auto-play does not wait for --play-depth: when the budget has run out the best move
      known at that moment is dragged (engine lines below min_depth are kept for it)
    * premove recognition on any site: a move of MY colour that appears while the opponent is
      to move is a premove - the tracked position does not change, the premove is remembered
      and drawn as an orange arrow; when his move + the premove appear the tracker applies
      both at once; when his move makes the premove illegal the site drops it and the premove
      is cleared
    * safe premoves: the candidate is scored in the worst case over his likely answers, with
      his best reply included ("has he an answer at all"); a premove that costs more than the
      slack is refused; a capture that only becomes legal after his move (exd5 after ...d5)
      is a candidate
    * mate premoves: a forced mate premove (every answer mated) is found and beats every
      safe move; a mate that only works after his likely answer is taken as a guess
"""
from __future__ import annotations

import os
import random
import sys
import time

import chess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from boardvlm import hotkeys, live, premove as pm, synth  # noqa: E402
from boardvlm import autoplay as ap  # noqa: E402
from boardvlm.autoplay import NullMouse, drag_move  # noqa: E402
from boardvlm.cnn_vision import CnnVision  # noqa: E402
from test_pipeline import ENGINE  # noqa: E402

QUAD = np.array([[100, 50], [900, 50], [900, 850], [100, 850]], np.float32)


class _Grabber(live.BaseGrabber):
    def __init__(self, frame):
        self.frame = frame

    def set(self, frame):
        self.frame = frame

    def grab(self):
        return self.frame


class _Rec:
    def update(self, st):
        pass

    def close(self):
        pass


def _session(frame, **kw):
    kw.setdefault("log", lambda *a: None)
    return live.LiveSession(_Grabber(frame), CnnVision(), ENGINE, tiles=1, multipv=1,
                            movetime_ms=50, poll_ms=5, settle_ms=0, overlay=_Rec(), **kw)


def _info(depth, pv, score=20, mpv=1):
    return {"multipv": mpv, "depth": depth, "pv": pv, "score_kind": "cp", "score": score}


def _labels(board):
    return synth.board_to_labels(board)


# --------------------------------------------------------------------------- 1. recognition
def test_detect_premove_any_position():
    print("\n[v3.11] premove = a move of my colour on the board while the opponent is to move")
    rnd = random.Random(11)
    hits = 0
    for _ in range(25):
        b = chess.Board()
        for _ in range(rnd.choice([4, 10, 20])):
            moves = list(b.legal_moves)
            if not moves or b.is_game_over():
                break
            b.push(rnd.choice(moves))
        if b.is_game_over():
            continue
        side = "w" if b.turn else "b"          # the side to move = the opponent
        mine = "b" if side == "w" else "w"     # we are the other colour -> opponent's turn
        # his own move is NOT a premove
        for o in rnd.sample(list(b.legal_moves), min(4, b.legal_moves.count())):
            after = b.copy()
            after.push(o)
            assert pm.detect_premove(b, after.board_fen(), mine) is None, (b.fen(), o.uci())
        # a move of MY colour while he is to move IS a premove
        base = pm.my_turn_copy(b, mine)
        cands = list(base.legal_moves)
        for mv in rnd.sample(cands, min(4, len(cands))):
            c = base.copy()
            c.push(mv)
            got = pm.detect_premove(b, c.board_fen(), mine)
            assert got == mv.uci(), (b.fen(), mine, mv.uci(), got)
            hits += 1
        # the same position, two moves, and my own turn are never a premove
        assert pm.detect_premove(b, b.board_fen(), mine) is None
        assert pm.detect_premove(b, b.board_fen(), side) is None
        if len(cands) >= 2:
            two = base.copy()
            two.push(cands[0])
            two.turn = chess.BLACK if two.turn == chess.WHITE else chess.WHITE
            if two.is_valid():
                mv2 = next(iter(two.legal_moves), None)
                if mv2 is not None:
                    two.push(mv2)
                    assert pm.detect_premove(b, two.board_fen(), mine) is None
    print(f"   {hits} premove pictures recognised, his own moves / repeats / my turn rejected")


# --------------------------------------------------------------------------- 2. mate premoves
def _forced_mate_premove():
    """A position with a mate premove that works after EVERY opponent move."""
    rnd = random.Random(7)
    for _ in range(8000):
        sqs = rnd.sample(range(64), 4)
        board = chess.Board(None)
        board.set_piece_at(sqs[0], chess.Piece(chess.KING, chess.WHITE))
        board.set_piece_at(sqs[1], chess.Piece(chess.KING, chess.BLACK))
        board.set_piece_at(sqs[2], chess.Piece(rnd.choice([chess.QUEEN, chess.ROOK]), chess.BLACK))
        board.set_piece_at(sqs[3], chess.Piece(rnd.choice([chess.PAWN, chess.KNIGHT]),
                                                chess.WHITE))
        board.turn = chess.WHITE
        if not board.is_valid() or board.is_check() or board.is_game_over():
            continue
        if board.legal_moves.count() < 2:
            continue
        mv = pm.premove_mate(board, "b", None)
        if mv:
            return board, mv
    return None, None


def test_mate_premove_forced():
    print("\n[v3.11] mate premove: one drag, and every answer of his is checkmate")
    board, uci = _forced_mate_premove()
    assert board is not None, "no test position with a forced mate premove"
    mv = chess.Move.from_uci(uci)
    answers = list(board.legal_moves)
    for o in answers:
        c = board.copy()
        c.push(o)
        assert mv in c.legal_moves, (o.uci(), "the mate premove must stay legal after it")
        c.push(mv)
        assert c.is_checkmate(), o.uci()
    d = pm.decide(board, "b", opponent_moves=[answers[0].uci()])
    assert d is not None and d.kind == "mate" and d.uci == uci, d
    assert d.score == pm.MATE
    # an ordinary position has no mate premove
    b = chess.Board()
    b.push_san("e4")
    assert pm.premove_mate(b, "w", None) is None
    assert pm.decide(b, "w", ["e7e5", "c7c5"]) is None or pm.decide(b, "w", ["e7e5"], ["g1f3"])
    print(f"   {uci}: mate after all {len(answers)} answers; decide() picks it as kind='mate'")


def test_mate_premove_guess_after_his_likely_answer():
    print("\n[v3.11] mate premove for his LIKELY answer (a guess): found only when he plays it")
    # Black to move: 1...Kg8 loses to 2.Qb8#, but the other three king moves do not mate at
    # once -> there is no forced premove, only a guess on his most likely answer
    b = chess.Board("8/1R3k2/1p6/8/5Q2/8/7p/3K4 b - - 0 1")
    assert b.turn == chess.BLACK and not b.is_game_over()
    assert pm.premove_mate(b, "w", None) is None, "no forced mate premove in this position"
    assert pm.premove_mate(b, "w", ["f7g8"]) == "f4b8"
    d = pm.decide(b, "w", ["f7g8"])
    assert d is not None and d.kind == "mate" and d.uci == "f4b8", d
    # ... and the mate is real: after his move the premove is checkmate
    c = b.copy()
    c.push(chess.Move.from_uci("f7g8"))
    c.push(chess.Move.from_uci("f4b8"))
    assert c.is_checkmate()
    # the guess is NOT taken for his other moves: ...Kg6 / ...Ke6 give no mate at once
    assert pm.premove_mate(b, "w", ["f7g6"]) is None
    assert pm.premove_mate(b, "w", ["f7e6"]) is None
    assert pm.decide(b, "w", ["f7g6"]) is None or pm.decide(b, "w", ["f7g6"]).kind != "mate"
    print("   after ...Kg8 the premove Qb8# is mate; it is taken as a guess, not as a forced mate")


# --------------------------------------------------------------------------- 3. safe premoves
def test_safe_premove_capture_only_legal_after_his_move():
    print("\n[v3.11] safe premove: exd5 is a candidate although it is illegal before ...d5")
    b = chess.Board()
    b.push_san("e4")                       # Black to move, we are White
    assert b.turn == chess.BLACK
    # exd5 is not a legal move in the position before his move
    assert chess.Move.from_uci("e4d5") not in b.legal_moves
    d = pm.safe_premove(b, "w", ["d7d5"], ["e4d5", "a2a3"])
    assert d is not None and d.uci == "e4d5", d
    assert d.score > -50, d
    # a2a3 alone would lose a pawn to ...dxe4 -> a much worse worst case, and the slack
    # (current standing - 60) refuses it
    base = pm.quick_eval(pm.my_turn_copy(b, "w"), "w")
    bad = pm.safe_premove(b, "w", ["d7d5"], ["a2a3"], min_score=base - 60)
    assert bad is None, (bad, base)
    good = pm.safe_premove(b, "w", ["d7d5"], ["e4d5"], min_score=base - 60)
    assert good is not None and good.uci == "e4d5", (good, base)
    print(f"   exd5 ({d.score} cp worst case) beats a2a3; the slack refuses the pawn loss")


def test_safe_premove_worst_case_includes_his_answer():
    print("\n[v3.11] safe premove: the score is the worst case AFTER his best reply")
    b = chess.Board()
    b.push_san("e4")                       # Black to move, we are White
    # after 1.e4 ...d5 2.exd5 Black recaptures 2...Qxd5: the premove must not be counted as a
    # won pawn - the worst case is roughly equal, not +100
    d = pm.safe_premove(b, "w", ["d7d5"], ["e4d5"])
    assert d is not None and d.uci == "e4d5"
    assert d.score < 50, f"the recapture was not counted: {d}"
    c = b.copy()
    c.push(chess.Move.from_uci("d7d5"))
    c.push(chess.Move.from_uci("e4d5"))
    worst = min(pm.quick_eval((lambda x: (x.push(r), x)[1])(c.copy()), "w")
                for r in c.legal_moves)
    assert abs(d.score - worst) <= 1, (d.score, worst)
    print(f"   worst case {d.score} cp = his best recapture (not a free pawn)")


def test_safe_premove_no_premove_on_my_turn():
    print("\n[v3.11] no premove when it is my move, no candidate -> None")
    b = chess.Board()                      # White to move, we are White
    assert pm.safe_premove(b, "w", ["e7e5"], ["g1f3"]) is None
    assert pm.decide(b, "w", ["e7e5"]) is None
    b2 = chess.Board()
    b2.push_san("e4")
    assert pm.safe_premove(b2, "w", ["d7d5"], ["a1a8"], min_score=10_000) is None
    print("   my turn -> None; a candidate below the bar -> None")


def test_likely_lines_from_multipv():
    print("\n[v3.11] the engine MultiPV lines are the premove prediction (pv[0], pv[1])")
    infos = {1: _info(10, ["e7e5", "g1f3", "b8c6"], mpv=1),
             2: _info(10, ["c7c5", "g1f3"], mpv=2)}
    opp, rep = pm.likely_lines(infos)
    assert opp == ["e7e5", "c7c5"] and rep == ["g1f3", "g1f3"], (opp, rep)
    assert pm.likely_lines(None) == ([], [])
    print("   pv[0] = his move, pv[1] = our reply")


# --------------------------------------------------------------------------- 4. the bind
def test_autoplay_bind_toggles():
    print("\n[v3.11] bind 'a': one press -> auto-play on, the next -> off (polled, not stolen)")
    sess = _session(np.zeros((100, 100, 3), np.uint8))
    logs = []
    sess.log = lambda *a: logs.append(" ".join(str(x) for x in a))
    try:
        assert sess.play is False
        assert sess.toggle_autoplay() is True and sess.play is True
        assert sess.toggle_autoplay() is False and sess.play is False
        assert any("Auto-play ON" in ln for ln in logs) and any("Auto-play OFF" in ln for ln in logs)
        # the poller: a fake key reader, one callback per press
        pressed = {"v": False}
        fired = []
        kp = hotkeys.KeyPoller("a", callback=lambda: fired.append(1),
                               reader=lambda: pressed["v"], log=lambda *a: None)
        assert kp.poll() is False                       # key up: nothing
        pressed["v"] = True
        assert kp.poll() is True and len(fired) == 1
        assert kp.poll() is True and len(fired) == 2     # every press is reported once
        kp.stop()                                       # never started: harmless
        # the right watcher for a bind: a bare key is polled, a chord is registered
        assert isinstance(hotkeys.make_watcher("a", None, log=lambda *a: None), hotkeys.KeyPoller)
        assert isinstance(hotkeys.make_watcher("ctrl+shift+p", None, log=lambda *a: None),
                          hotkeys.GlobalHotkey)
        assert isinstance(hotkeys.make_watcher("off", None, log=lambda *a: None), hotkeys._NoKey)
        assert hotkeys.parse_bind("a") == (0, ord("A"))
        print("   toggle on/off; the poller fires once per press; 'a' is polled, chords registered")
    finally:
        sess.close()


# --------------------------------------------------------------------------- 5. fast auto-play
def test_auto_play_moves_as_soon_as_it_sees_a_move():
    print("\n[v3.11] auto-play: the move is dragged after the budget, not after play-depth 12")
    mouse = NullMouse()
    sess = _session(np.zeros((100, 100, 3), np.uint8), play=True, play_mouse=mouse,
                    play_depth=18, play_delay_ms=0, auto_budget_ms=60)
    try:
        sess.board = chess.Board()
        sess.quad = QUAD
        sess.origin = (0, 0)
        # a shallow engine line (depth 3) arrives: it is below min_depth (12), so the shown
        # lines stay empty - but the quick lines keep it for auto-play
        sess.min_depth = 12
        sess.gen = 1
        sess.q.put(("engine", 1, (sess.board.copy(), _info(3, ["g1f3"], mpv=1))))
        sess._drain()
        assert not sess.engine, "a depth-3 line must not be shown as the best move"
        assert sess._eng_fast.get(1), "the quick line must be kept"
        sess._play_move()
        assert mouse.events == [], "the budget has not run out yet"
        sess._eng_fast_at = time.time() - 0.5
        sess._play_move()
        assert mouse.events and mouse.events[0] == ("move",) + live.square_center_screen(
            chess.G1, QUAD), mouse.events[:2]
        last = [e for e in mouse.events if e[0] == "move"][-1]
        assert last == ("move",) + live.square_center_screen(chess.F3, QUAD), last
        assert mouse.events[-1] == ("up",)
        print("   depth 3 + 60 ms budget -> dragged g1->f3 at once (no wait for depth 18)")
    finally:
        sess.close()


def test_auto_play_still_needs_the_bind_when_not_playing():
    print("\n[v3.11] with auto-play off nothing is dragged (the bind switches it on)")
    mouse = NullMouse()
    sess = _session(np.zeros((100, 100, 3), np.uint8), play=False, play_mouse=mouse,
                    play_depth=10, play_delay_ms=0, premove=True)
    try:
        sess.board = chess.Board()
        sess.quad = QUAD
        sess.engine = {1: _info(14, ["g1f3"])}
        sess._eng_fast = {1: _info(14, ["g1f3"])}
        sess._eng_first_at = sess._eng_fast_at = time.time() - 1.0
        sess._play_move()
        assert mouse.events == []
        sess.toggle_autoplay()
        sess._play_move()
        assert mouse.events and mouse.events[-1] == ("up",)
        print("   off -> no drag; after the toggle -> the move is dragged")
    finally:
        sess.close()


# --------------------------------------------------------------------------- 6. premove drag
def _drag_from_events(mouse):
    moves = [e for e in mouse.events if e[0] == "move"]
    return moves[0], moves[-1]


def test_premove_drag_then_recognition():
    print("\n[v3.11] premove: dragged while he thinks, shown on the board, applied after his move")
    rng = np.random.default_rng(101)
    r = synth.Renderer()
    b = chess.Board()
    b.push_san("e4")                                  # Black to move, we are White
    mouse = NullMouse()
    sess = _session(r.render(_labels(b), rng, aug=False), play=True, play_mouse=mouse,
                    play_depth=12, play_delay_ms=0, premove=True, premove_slack_cp=200,
                    auto_budget_ms=1)
    started = []
    try:
        sess.board = b.copy()
        sess.tracker.board = b.copy()
        sess.quad = QUAD
        sess.origin = (0, 0)
        sess.flipped = False
        sess._start_engine_worker = lambda board, status="": started.append((board.fen(), status))
        # the engine's line for the opponent's move: ...e5, our reply Nf3
        sess.gen = 1
        sess.q.put(("engine", 1, (b.copy(), _info(8, ["e7e5", "g1f3"], mpv=1))))
        sess._drain()
        assert sess._eng_fast.get(1), "the quick line must be kept"
        sess._play_move()                              # the opponent's turn -> premove
        assert sess.premove == "g1f3", (sess.premove, sess.stats)
        assert sess.stats["premoves"] == 1
        first, last = _drag_from_events(mouse)
        assert first == ("move",) + live.square_center_screen(chess.G1, QUAD), first
        assert last == ("move",) + live.square_center_screen(chess.F3, QUAD), last
        assert mouse.events[-1] == ("up",)
        n = len(mouse.events)
        sess._play_move()                              # already premoved: no second drag
        assert len(mouse.events) == n
        # the site shows the premove on the board (our knight on f3, he is still to move)
        after_pre = b.copy()
        after_pre.turn = chess.WHITE
        after_pre.push_san("Nf3")
        img_pre = r.render(_labels(after_pre), rng, aug=False)
        handled, moved = sess._cnn_sync(img_pre, allow_reset=False)
        assert handled and not moved, (handled, moved)
        assert sess.premove == "g1f3", "the premove must stay remembered"
        assert sess.tracker.board.board_fen() == b.board_fen(), "his turn must not change"
        assert sess.tracker.board.turn == chess.BLACK
        # the displayed state has the premove arrow
        st = sess.state()
        assert st.get("premove") == "g1f3"
        box = [x for x in st["boxes"] if x.get("premove")]
        assert box and box[0]["uci"] == "g1f3" and box[0]["hex"] == live.rgb_to_hex(live.PREMOVE_RGB)
        # he plays ...Nc6 and the site plays our premove: the board shows both moves at once
        after_both = b.copy()
        after_both.push_san("Nc6")
        after_both.push_san("Nf3")
        img_both = r.render(_labels(after_both), rng, aug=False)
        handled, moved = sess._cnn_sync(img_both, allow_reset=False)
        assert handled and moved, (handled, moved)
        assert sess.premove is None, "the executed premove must be cleared"
        assert sess.tracker.board.board_fen() == after_both.board_fen(), sess.tracker.board.fen()
        # the premove was OUR move, so it is the opponent's turn again -> the next premove can
        # be set while he thinks (that is the whole loop of a premoving player)
        assert sess.tracker.board.turn == chess.BLACK, "after our premove he is to move again"
        assert started, "the engine must be restarted on the new position"
        print("   dragged g1->f3 while he thinks; both moves applied; premove cleared")
    finally:
        sess.close()


def test_premove_dropped_when_his_move_makes_it_illegal():
    print("\n[v3.11] premove dropped: his move gives check, the site cancels it, we play on")
    rng = np.random.default_rng(202)
    r = synth.Renderer()
    # white to move? no: BLACK to move (the opponent), we are White. Black's queen on h4 can
    # check on e4; our premove b1c3 does not answer the check -> the site drops it.
    b = chess.Board("4k3/8/8/8/7q/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
    assert b.turn == chess.BLACK and not b.is_check()
    mouse = NullMouse()
    sess = _session(r.render(_labels(b), rng, aug=False), play=True, play_mouse=mouse,
                    play_depth=12, play_delay_ms=0, premove=True, premove_slack_cp=500)
    try:
        sess.board = b.copy()
        sess.tracker.board = b.copy()
        sess.quad = QUAD
        sess.origin = (0, 0)
        sess.flipped = False
        sess._start_engine_worker = lambda board, status="": None
        sess.gen = 1
        # the engine predicts a quiet king move, so Nc3 is a fine premove for that answer
        sess.q.put(("engine", 1, (b.copy(), _info(8, ["e8d8", "b1c3"], mpv=1))))
        sess._drain()
        sess._play_move()
        assert sess.premove == "b1c3", (sess.premove, sess.stats)
        # he plays ...Qe4+ -> our premove is illegal (it does not stop the check) -> dropped
        after = b.copy()
        after.push_san("Qe4+")
        img = r.render(_labels(after), rng, aug=False)
        handled, moved = sess._cnn_sync(img, allow_reset=False)
        assert handled and moved, (handled, moved)
        assert sess.premove is None, "a premove that became illegal is gone"
        assert sess.tracker.board.board_fen() == after.board_fen(), sess.tracker.board.fen()
        assert sess.tracker.board.turn == chess.WHITE
        assert sess.tracker.board.is_check()
        print("   ...Qe4+ dropped the premove: his move applied, the side is ours again")
    finally:
        sess.close()


def test_premove_cleared_when_the_board_goes_back():
    print("\n[v3.11] premove cancelled by hand: the picture is the old position again")
    rng = np.random.default_rng(303)
    r = synth.Renderer()
    b = chess.Board()
    b.push_san("e4")
    sess = _session(r.render(_labels(b), rng, aug=False), premove=True)
    try:
        sess.board = b.copy()
        sess.tracker.board = b.copy()
        sess.flipped = False
        sess._start_engine_worker = lambda board, status="": None
        sess._set_premove("g1f3", source="board")
        assert sess.premove == "g1f3"
        handled, moved = sess._cnn_sync(r.render(_labels(b), rng, aug=False), allow_reset=False)
        assert handled and not moved, (handled, moved)
        assert sess.premove is None, "the premove disappeared from the board"
        print("   the board is back to the tracked position -> premove cleared")
    finally:
        sess.close()


def test_no_premove_when_disabled():
    print("\n[v3.11] --no-premove: auto-play only plays on our own turn")
    mouse = NullMouse()
    sess = _session(np.zeros((100, 100, 3), np.uint8), play=True, play_mouse=mouse,
                    play_depth=12, play_delay_ms=0, premove=False)
    try:
        b = chess.Board()
        b.push_san("e4")
        sess.board = b.copy()
        sess.quad = QUAD
        sess.engine = {1: _info(14, ["e7e5", "g1f3"])}
        sess._eng_fast = {1: _info(14, ["e7e5", "g1f3"])}
        sess._eng_first_at = sess._eng_fast_at = time.time() - 1.0
        sess._play_move()
        assert mouse.events == [] and sess.premove is None
        print("   premove off -> nothing is dragged on the opponent's turn")
    finally:
        sess.close()


# --------------------------------------------------------------------------- 7. hardening
def test_autoplay_key_ignores_auto_repeat():
    print("\n[v3.11] holding the autoplay key down is ONE press (no toggle storm)")
    fired = []
    kp = hotkeys.KeyPoller("a", callback=lambda: fired.append(1), reader=lambda: True,
                           log=lambda *a: None, debounce_ms=300)
    assert kp.poll() is True and len(fired) == 1
    assert kp.poll() is False and len(fired) == 1, "auto-repeat must not toggle again"
    kp._last_fire = time.time() - 1.0            # a real second press later
    assert kp.poll() is True and len(fired) == 2
    # a bare-key watcher from make_watcher is debounced, an explicit 0 keeps the old behaviour
    w = hotkeys.make_watcher("a", None, log=lambda *a: None)
    assert isinstance(w, hotkeys.KeyPoller) and w.debounce_ms > 0
    kp0 = hotkeys.KeyPoller("a", callback=lambda: fired.append(2), reader=lambda: True,
                            log=lambda *a: None)
    assert kp0.poll() and kp0.poll(), "debounce_ms=0 -> every poll fires (used by the tests)"
    kp.stop(); kp0.stop()
    print("   held key -> one callback; the watcher debounces by %d ms" % w.debounce_ms)


def test_no_premove_on_a_finished_game():
    print("\n[v3.11] no premove on a finished position (checkmate / result on the board)")
    b = chess.Board("7k/6Q1/5K2/8/8/8/8/8 b - - 0 1")
    assert b.is_checkmate() and b.turn == chess.BLACK
    mouse = NullMouse()
    sess = _session(np.zeros((100, 100, 3), np.uint8), play=True, play_mouse=mouse,
                    play_depth=12, play_delay_ms=0, premove=True, premove_slack_cp=500,
                    auto_budget_ms=1)
    try:
        sess.board = b.copy()
        sess.tracker.board = b.copy()
        sess.quad = QUAD
        sess.origin = (0, 0)
        sess.engine = {1: _info(14, ["h8g8", "f6g5"], mpv=1)}
        sess._eng_fast = {1: _info(14, ["h8g8", "f6g5"], mpv=1)}
        sess._eng_first_at = sess._eng_fast_at = time.time() - 1.0
        sess._opp_turn = lambda: True
        sess._premove_now()
        assert mouse.events == [] and sess.premove is None, (mouse.events, sess.premove)
        assert sess.stats["premoves"] == 0
        print("   mate on the board -> the opponent's turn does not drag anything")
    finally:
        sess.close()


def test_premove_restored_when_the_tint_names_his_move():
    print("\n[v3.11] his move + our premove at once, even when the tint shows HIS move")
    rng = np.random.default_rng(404)
    r = synth.Renderer()
    b = chess.Board()
    b.push_san("e4")                                  # Black to move, we are White
    sess = _session(r.render(_labels(b), rng, aug=False), premove=True)
    inner = sess.vision

    class _Tinted:
        """A reader whose last-move tint names HIS move, not our premove."""

        def __init__(self, vision, uci):
            self._v = vision
            self._uci = uci
            self.last_move = uci

        def __getattr__(self, name):
            return getattr(self._v, name)

        def read_labels(self, *a, **k):
            labels, conf = self._v.read_labels(*a, **k)
            self.last_move = self._uci
            return labels, conf

    try:
        sess.board = b.copy()
        sess.tracker.board = b.copy()
        sess.quad = QUAD
        sess.origin = (0, 0)
        sess.flipped = False
        sess._start_engine_worker = lambda board, status="": None
        sess.vision = _Tinted(inner, "b8c6")          # the site tints the knight move
        sess._set_premove("g1f3", source="board")
        both = b.copy()
        both.push_san("Nc6")
        both.push_san("Nf3")                          # the site played our premove
        handled, moved = sess._cnn_sync(r.render(_labels(both), rng, aug=False), allow_reset=False)
        assert handled and moved, (handled, moved, sess.tracker.board.fen())
        assert sess.tracker.board.board_fen() == both.board_fen(), sess.tracker.board.fen()
        assert sess.tracker.board.turn == chess.BLACK
        assert sess.premove is None
        print("   the two-ply jump was restored by the premove hint, premove cleared")
    finally:
        sess.close()


def test_dry_run_premove_spends_no_attempt():
    print("\n[v3.11] --play-dry-run: the premove is printed, no drag and no attempt spent")
    logs = []
    rng = np.random.default_rng(505)
    r = synth.Renderer()
    b = chess.Board()
    b.push_san("e4")
    sess = _session(r.render(_labels(b), rng, aug=False), play=True, play_dry_run=True,
                    play_depth=12, play_delay_ms=0, premove=True, premove_slack_cp=200,
                    auto_budget_ms=1)
    sess.log = lambda *a: logs.append(" ".join(str(x) for x in a))
    try:
        sess.board = b.copy()
        sess.tracker.board = b.copy()
        sess.quad = QUAD
        sess.origin = (0, 0)
        sess._start_engine_worker = lambda board, status="": None
        sess.gen = 1
        sess.q.put(("engine", 1, (b.copy(), _info(8, ["e7e5", "g1f3"], mpv=1))))
        sess._drain()
        key = "pre:" + b.fen()
        for _ in range(3):                            # three polls in a row
            sess._premove_now()
        assert sess.premove is None, "dry-run must not claim a premove is on the board"
        assert not sess._play_tries.get(key), f"attempts were spent: {sess._play_tries.get(key)}"
        assert sess.stats["premoves"] == 0
        assert any("would drag" in ln for ln in logs), logs
        assert sum("would drag" in ln for ln in logs) == 1, logs   # one line, not three
        print("   one 'would drag' line, no mouse event, no attempt counted")
    finally:
        sess.close()


# --------------------------------------------------------------------------- 8. the real drag
def test_drag_is_press_hold_move_release():
    print("\n[v3.11.1] the drag is press -> hold -> grab move -> path -> hold -> release")
    m = NullMouse()
    ok = drag_move(m, (200, 200), (200, 600), steps=8, step_ms=0, hold_ms=0, pre_ms=0)
    ev = m.events
    assert ok
    assert ev[0] == ("move", 200, 200) and ev[1] == ("down",), ev[:3]
    assert ev[-1] == ("up",), ev[-2:]
    down = [i for i, e in enumerate(ev) if e[0] == "down"]
    up = [i for i, e in enumerate(ev) if e[0] == "up"]
    assert len(down) == 1 and len(up) == 1 and down[0] < up[0]
    held = ev[down[0] + 1:up[0]]                     # the moves WITH the button held
    assert held and all(e[0] == "move" for e in held), held[:3]
    gx, gy = held[0][1], held[0][2]
    assert ((gx - 200) ** 2 + (gy - 200) ** 2) ** 0.5 >= 4.0, held[0]
    assert held[-1] == ("move", 200, 600), held[-1]
    # a short distance: the grab is clamped to the target (never overshoots it)
    m2 = NullMouse()
    drag_move(m2, (10, 10), (12, 10), steps=4, step_ms=0, hold_ms=0, pre_ms=0)
    pts = [e for e in m2.events if e[0] == "move"]
    assert all(e[1] <= 12 for e in pts), pts
    assert pts[-1] == ("move", 12, 10), pts[-1]
    print("   down -> the first held move is a 4+ px grab -> the path ends exactly on the target -> up")


def test_win_mouse_moves_with_input_events():
    print("\n[v3.11.1] WinMouse: real mouse MOVE events (not SetCursorPos), fallback when blocked")
    import ctypes

    class _P(ctypes.Structure):
        _fields_ = [("x", ctypes.c_int32), ("y", ctypes.c_int32)]

    class _U:
        def __init__(self):
            self.calls = []
            self.x = self.y = 0
            self.blocked = False

        def GetSystemMetrics(self, i):
            return {76: 0, 77: 0, 78: 1920, 79: 1080}[i]

        def mouse_event(self, flags, dx, dy, data, extra):
            self.calls.append((flags, dx, dy))
            if flags & ap.WinMouse.MOUSEEVENTF_MOVE and not self.blocked:
                self.x = round(dx * 1919 / 65535)
                self.y = round(dy * 1079 / 65535)

        def GetCursorPos(self, ref):
            ref._obj.x, ref._obj.y = self.x, self.y
            return 1

        def SetCursorPos(self, x, y):
            self.calls.append(("SetCursorPos", x, y))
            self.x, self.y = x, y
            return 1

    wm = ap.WinMouse.__new__(ap.WinMouse)
    wm._ct = ctypes
    wm._POINT = _P
    wm._u = u = _U()

    wm.move_to(960, 540)
    flags, nx, ny = u.calls[-1]
    assert flags == (ap.WinMouse.MOUSEEVENTF_MOVE | ap.WinMouse.MOUSEEVENTF_ABSOLUTE
                     | ap.WinMouse.MOUSEEVENTF_VIRTUALDESK), hex(flags)
    assert abs(nx - 32768) < 40 and abs(ny - 32768) < 40, (nx, ny)
    assert not any(c[0] == "SetCursorPos" for c in u.calls), "SetCursorPos must not be the way"

    # the drag itself: move, DOWN, moves with the button held, UP
    u.calls.clear()
    drag_move(wm, (100, 100), (400, 400), steps=3, step_ms=0, hold_ms=0, pre_ms=0)
    seq = [c[0] for c in u.calls]
    assert seq[0] == (ap.WinMouse.MOUSEEVENTF_MOVE | ap.WinMouse.MOUSEEVENTF_ABSOLUTE
                      | ap.WinMouse.MOUSEEVENTF_VIRTUALDESK), hex(seq[0])
    assert ap.WinMouse.MOUSEEVENTF_LEFTDOWN in seq and seq[-1] == ap.WinMouse.MOUSEEVENTF_LEFTUP
    i_down = seq.index(ap.WinMouse.MOUSEEVENTF_LEFTDOWN)
    assert i_down < seq.index(ap.WinMouse.MOUSEEVENTF_LEFTUP)
    assert sum(1 for f in seq[i_down + 1:-1] if f & ap.WinMouse.MOUSEEVENTF_MOVE) == 3, seq

    # input injection blocked (an elevated browser): the cursor still follows the path
    u.blocked = True
    u.calls.clear()
    wm.move_to(300, 200)
    assert ("SetCursorPos", 300, 200) in u.calls, u.calls
    print("   move = MOVE|ABSOLUTE|VIRTUALDESK; down/up = button events; blocked -> SetCursorPos")


def main() -> int:
    test_detect_premove_any_position()
    test_mate_premove_forced()
    test_mate_premove_guess_after_his_likely_answer()
    test_safe_premove_capture_only_legal_after_his_move()
    test_safe_premove_worst_case_includes_his_answer()
    test_safe_premove_no_premove_on_my_turn()
    test_likely_lines_from_multipv()
    test_autoplay_bind_toggles()
    test_auto_play_moves_as_soon_as_it_sees_a_move()
    test_auto_play_still_needs_the_bind_when_not_playing()
    test_premove_drag_then_recognition()
    test_premove_dropped_when_his_move_makes_it_illegal()
    test_premove_cleared_when_the_board_goes_back()
    test_no_premove_when_disabled()
    test_autoplay_key_ignores_auto_repeat()
    test_no_premove_on_a_finished_game()
    test_premove_restored_when_the_tint_names_his_move()
    test_dry_run_premove_spends_no_attempt()
    test_drag_is_press_hold_move_release()
    test_win_mouse_moves_with_input_events()
    print("\nV3.11 TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
