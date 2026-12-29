#!/usr/bin/env python3
"""Tests for v3.10 -- the side / orientation of a puzzle board that flips between puzzles.

    * a puzzle sequence where the solver is white, then black, then white ...: every board is
      read with the right orientation, the right side to move and the right "my side"
    * the same pieces shown turned around (manual "flip board"): orientation follows, the side
      to move is kept (a flip is not a new game)
    * the same pieces with the last-move tint naming the other side: the side is adopted
      without a re-read
    * a sparse endgame (bare kings, a king in the enemy half) where the position score is
      weak or misleading: the last-move highlight names the bottom side; a first frame without
      the tint is corrected as soon as the tint appears, and never after a real move
    * random positions in both orientations: orientation is always right
    * the worker's reader is a fork: it cannot rewrite the live orientation memory, starts
      with the live frame cache (no second network pass) and two threads may read at once
"""
from __future__ import annotations

import os
import random
import sys
import threading
import time

import chess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from boardvlm import live, synth  # noqa: E402
from boardvlm.cnn_vision import CnnVision  # noqa: E402
from test_pipeline import ENGINE  # noqa: E402


def _tint(img, cells, a=0.4):
    out = img.astype(np.float32).copy()
    for row, col in cells:
        cell = out[row * 100:(row + 1) * 100, col * 100:(col + 1) * 100]
        out[row * 100:(row + 1) * 100, col * 100:(col + 1) * 100] = (
            (1 - a) * cell + a * np.array([0, 199, 155]))
    return out.astype(np.uint8)


def _cell(sq, flipped):
    f, rk = chess.square_file(sq), chess.square_rank(sq)
    row, col = 7 - rk, f
    return (7 - row, 7 - col) if flipped else (row, col)


def _puzzle_frame(b, solver, last_uci, rng, r, tint=True):
    """A site-style puzzle: `b` has the solver to move, solver's side is at the bottom,
    the opponent's last move (uci) is tinted on the board."""
    lab = synth.board_to_labels(b)
    flipped = solver == "b"
    if flipped:
        lab = lab[::-1, ::-1].copy()
    img = r.render(lab, rng, aug=False)
    if tint and last_uci:
        mv = chess.Move.from_uci(last_uci)
        img = _tint(img, [_cell(mv.from_square, flipped), _cell(mv.to_square, flipped)])
    fr = np.full((1000, 1000, 3), 40, np.uint8)
    fr[100:900, 100:900] = img
    return fr


def _puzzles(n=8, seed=77):
    """Random positions after an opponent move (puzzle start) + sparse endgames with a legal
    opponent king move tinted. Deterministic."""
    rnd = random.Random(seed)
    out = []
    while len(out) < n:
        b = chess.Board()
        mv = None
        for _ in range(rnd.choice([4, 8, 16, 30])):
            moves = list(b.legal_moves)
            if not moves or b.is_game_over():
                break
            mv = rnd.choice(moves)
            b.push(mv)
        if mv is None or b.is_game_over():
            continue
        out.append((b.copy(), "w" if b.turn else "b", mv.uci()))
    sparse = [
        ("8/6K1/8/8/8/2k5/8/8 w - - 0 1", "w", "b4c3"),        # score says flipped, truth: white bottom
        ("8/8/4K3/8/8/8/8/4k3 b - - 0 1", "b", "e5e6"),        # score says normal, truth: black bottom
        ("8/2k5/8/3K4/8/8/8/8 b - - 0 1", "b", "d4d5"),
        ("8/8/8/3k4/8/4K3/8/8 b - - 0 1", "b", "f3e3"),
        ("8/1k6/8/8/8/8/8/1K6 w - - 0 1", "w", "a7b7"),
        ("4k3/8/8/8/8/8/8/4K3 w - - 0 1", "w", "d8e8"),
    ]
    for fen, solver, uci in sparse:
        out.append((chess.Board(fen), solver, uci))
    return out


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
    return live.LiveSession(_Grabber(frame), CnnVision(), ENGINE, tiles=1, multipv=1,
                            movetime_ms=50, poll_ms=5, settle_ms=0, overlay=_Rec(),
                            log=lambda *a: None, **kw)


def test_puzzle_side_switching():
    print("\n[v3.10] puzzle sequence: the solver flips white/black, board orientation follows")
    rng = np.random.default_rng(31)
    r = synth.Renderer()
    items = _puzzles(8, seed=77)
    frames = [(_puzzle_frame(b, s, u, rng, r), b, s, u) for b, s, u in items]
    sess = _session(frames[0][0])
    bad = []
    try:
        for i, (fr, b, solver, uci) in enumerate(frames):
            sess.grabber.set(fr)
            for _ in range(6):
                sess.step()
                sess.wait_idle(60)
            ok = (sess.flipped == (solver == "b") and sess.board is not None
                  and sess.board.board_fen() == b.board_fen()
                  and ("w" if sess.board.turn else "b") == solver
                  and sess._my_side() == solver)
            if not ok:
                bad.append((i, solver, uci, b.fen(), sess.flipped,
                            "w" if sess.board and sess.board.turn else "b",
                            sess.board.board_fen() if sess.board else None))
        assert not bad, bad[:4]
        print(f"   {len(frames)} puzzles (mixed sides, sparse endgames): orientation, side, my side ok")
    finally:
        sess.close()


def test_manual_flip_keeps_the_side():
    print("\n[v3.10] manual flip: same position rotated 180 -> orientation follows, side stays")
    rng = np.random.default_rng(41)
    r = synth.Renderer()
    b = chess.Board()
    for san in ("e4", "e5", "Nf3"):
        b.push_san(san)                                    # black to move, not flipped
    lab = synth.board_to_labels(b)
    # the site tints the last move (Nf3: g1 -> f3); the turn comes from it, the flip rotates it
    hl = [_cell(chess.G1, False), _cell(chess.F3, False)]
    normal = _tint(r.render(lab, rng, aug=False), hl)
    rotated = _tint(r.render(lab[::-1, ::-1].copy(), rng, aug=False),
                    [_cell(chess.G1, True), _cell(chess.F3, True)])
    sess = _session(np.pad(normal, ((100, 100), (100, 100), (0, 0)), constant_values=40))
    started = []
    real_start = sess._start_engine_worker
    try:
        sess.step()
        assert sess.wait_idle(60)
        assert sess.board.board_fen() == b.board_fen() and sess.board.turn == chess.BLACK
        assert not sess.flipped
        sess._start_engine_worker = lambda board, status="": started.append(status)
        sess.grabber.set(np.pad(rotated, ((100, 100), (100, 100), (0, 0)), constant_values=40))
        for _ in range(4):
            sess.step()
            sess.wait_idle(30)
        assert sess.flipped, "the rotated board was not recognised"
        assert sess.board.board_fen() == b.board_fen() and sess.board.turn == chess.BLACK, \
            (sess.board.fen(), "a flip must not change the side to move")
        assert started == [], f"a flip must not restart the engine: {started}"
        assert sess._my_side() == "b", "the bottom side is the player's side after a flip"
        print("   flipped=True, board/side unchanged, engine kept running")
    finally:
        sess.close()


def test_same_placement_side_from_highlight():
    print("\n[v3.10] same pieces, tint names the other side -> side adopted without a re-read")
    rng = np.random.default_rng(51)
    r = synth.Renderer()
    # an opening position (a clear home-army score): the tint of White's last move names
    # Black to move. A sparse kings-only board would be ambiguous (a puzzle from Black's side
    # looks the same) - that case is covered by test_weak_endgame_corrected_by_highlight.
    b = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4")
    lab = synth.board_to_labels(b)
    mv = chess.Move.from_uci("f1c4")          # White's bishop just came to c4 -> Black to move
    img = _tint(r.render(lab, rng, aug=False),
                [_cell(mv.from_square, False), _cell(mv.to_square, False)])
    sess = _session(np.zeros((100, 100, 3), np.uint8))
    started = []
    try:
        # tracked: the same pieces, but White to move (the state before the side was corrected)
        sess.tracker.board = b.copy()
        sess.tracker.board.turn = chess.WHITE
        assert sess.tracker.board.board_fen() == b.board_fen()
        sess.flipped = False
        sess._start_engine_worker = lambda board, status="": started.append((board.turn, status))
        handled, moved = sess._cnn_sync(img, allow_reset=False)
        assert handled and moved, (handled, moved)
        assert sess.tracker.board.turn == chess.BLACK, "the tinted last move names black to move"
        assert sess.tracker.board.board_fen() == b.board_fen()
        assert started and started[0][0] == chess.BLACK
        assert sess.stats["side_changes"] == 1, sess.stats
        # and a repeated read of the same frame changes nothing
        handled, moved = sess._cnn_sync(img, allow_reset=False)
        assert handled and not moved and len(started) == 1, (handled, moved, started)
        print(f"   side: white -> black, engine restarted once ({started[0][1]})")
    finally:
        sess.close()


def test_weak_endgame_corrected_by_highlight():
    print("\n[v3.10] sparse endgame: weak first decision, corrected when the tint appears")
    rng = np.random.default_rng(61)
    r = synth.Renderer()
    b = chess.Board("8/6K1/8/8/8/2k5/8/8 w - - 0 1")
    lab = synth.board_to_labels(b)
    plain = r.render(lab, rng, aug=False)
    v = CnnVision()
    pl, _ = v.read_fen(plain)
    assert v._orient_weak, "the bare-kings score must be marked as a weak guess"
    assert v.last_flipped, "the attacking king makes the raw score guess the wrong way"
    assert pl != b.board_fen(), "the wrong orientation must read a rotated position"
    # the site's tint of black's last move b4->c3 appears on the unchanged board
    tinted = _tint(plain, [_cell(chess.B4, False), _cell(chess.C3, False)])
    pl, _ = v.read_fen(tinted)
    assert not v.last_flipped and pl == b.board_fen(), (v.last_flipped, pl)
    # after a real move the fresh state is over: a solver-move tint can never flip the board
    b2 = b.copy()
    b2.push_uci("g7g8")                              # solver played a king move (white)
    lab2 = synth.board_to_labels(b2)
    img2 = _tint(r.render(lab2, rng, aug=False), [_cell(chess.G7, False), _cell(chess.G8, False)])
    pl, _ = v.read_fen(img2)
    assert not v.last_flipped and pl == b2.board_fen(), (v.last_flipped, pl)
    assert not v._fresh, "a move played ends the puzzle-start state"
    print("   wrong weak guess -> corrected by the tint; a solver move does not flip it")


def test_orientation_random_positions():
    print("\n[v3.10] random positions in both orientations: orientation is always right")
    rng = np.random.default_rng(71)
    r = synth.Renderer()
    rnd = random.Random(9)
    v = CnnVision()
    n = 0
    for i in range(40):
        b = chess.Board()
        for _ in range(rnd.choice([6, 14, 26, 40])):
            moves = list(b.legal_moves)
            if not moves or b.is_game_over():
                break
            b.push(rnd.choice(moves))
        lab = synth.board_to_labels(b)
        for flipped in (False, True):
            img = r.render(lab[::-1, ::-1].copy() if flipped else lab, rng, aug=False)
            pl, _ = v.read_fen(img)
            assert pl == b.board_fen() and v.last_flipped == flipped, (i, flipped, v.last_flipped)
            n += 1
    print(f"   {n} boards (both orientations): all read correctly")


def test_worker_fork_is_isolated():
    print("\n[v3.10] worker fork: private memory, shared frame cache, two threads at once")
    rng = np.random.default_rng(81)
    r = synth.Renderer()
    a = chess.Board()
    a.push_san("e4")
    bnd = chess.Board()
    bnd.push_san("d4")
    img_a = r.render(synth.board_to_labels(a), rng, aug=False)
    img_b = r.render(synth.board_to_labels(bnd)[::-1, ::-1].copy(), rng, aug=False)
    v = CnnVision()
    pl_a, _ = v.read_fen(img_a)
    assert pl_a == a.board_fen() and not v.last_flipped
    prev_sum = int(v._prev_raw.sum()) if v._prev_raw is not None else None

    f = v.fork()
    assert f._cache is v._cache, "the fork starts with the live frame cache"
    t0 = time.perf_counter()
    f.read_labels(img_a, recover_kings=True)
    warm = (time.perf_counter() - t0) * 1000.0
    pl_b, _ = f.read_fen(img_b)
    assert pl_b == bnd.board_fen() and f.last_flipped, (pl_b, f.last_flipped)
    # the parent never saw img_b: its orientation memory is untouched
    assert not v.last_flipped and int(v._prev_raw.sum()) == prev_sum
    assert v._orient is f._orient or v._orient is not None

    # two threads reading through separate forks at the same time
    errors = []

    def worker(img, want):
        try:
            vv = v.fork()
            for _ in range(4):
                p, _ = vv.read_fen(img)
                if p != want:
                    errors.append((p, want))
        except Exception as e:  # noqa: BLE001
            errors.append(repr(e))

    threads = [threading.Thread(target=worker, args=(img_a, a.board_fen())),
               threading.Thread(target=worker, args=(img_b, bnd.board_fen()))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors[:3]
    print(f"   fork cache hit {warm:.2f} ms, parent memory untouched, 2 threads ok")


def test_cache_returns_the_same_answer():
    print("\n[v3.10] frame cache: the same picture gives the same answer, much faster")
    rng = np.random.default_rng(91)
    r = synth.Renderer()
    b = chess.Board()
    b.push_san("e4")
    b.push_san("e5")
    img = r.render(synth.board_to_labels(b), rng, aug=False)
    v = CnnVision()
    t0 = time.perf_counter()
    l1, c1 = v.read_labels(img, recover_kings=True)
    cold = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    l2, c2 = v.read_labels(img, recover_kings=True)
    warm = (time.perf_counter() - t0) * 1000.0
    assert np.array_equal(l1, l2) and abs(c1 - c2) < 1e-9
    assert warm < cold, (warm, cold)
    print(f"   cold {cold:.1f} ms -> warm {warm:.2f} ms, identical labels")


def main() -> int:
    test_puzzle_side_switching()
    test_manual_flip_keeps_the_side()
    test_same_placement_side_from_highlight()
    test_weak_endgame_corrected_by_highlight()
    test_orientation_random_positions()
    test_worker_fork_is_isolated()
    test_cache_returns_the_same_answer()
    print("\nV3.10 TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
