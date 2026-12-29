#!/usr/bin/env python3
"""Tests for v3.2/v3.3 -- the fixes that stay after v3.3 removed the launcher and the
drawn-arrow review (tests for those were dropped together with the features).

    * eval bar: only on the LEFT, never disappears while the engine thinks, mate -> winner
    * drawn-arrow detector: any colour, several arrows at once, crossing arrows, flipped board
    * "it repeats a move I already played": a stale engine pv is never drawn / labelled again,
      a new position resets depth + pending pv, arrows are validated against legal moves
    * castling (O-O / O-O-O), check, mate and stalemate are understood
    * tools/train_cnn.py: honest report (per-class accuracy, worst class, real screenshots)

No real screen, no real mouse, no display: frames are synthetic, the engine is the bundled
Stockfish, the vision is the local CNN.
"""
from __future__ import annotations

import os
import sys
import tempfile
import time

import chess
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from boardvlm import arrow_reader, cv_board, live, synth, think  # noqa: E402
from boardvlm.cnn_vision import CnnVision  # noqa: E402
from test_pipeline import ENGINE  # noqa: E402

QUAD = np.array([[100, 50], [900, 50], [900, 850], [100, 850]], np.float32)
QUAD_WARP = np.array([[0, 0], [800, 0], [800, 800], [0, 800]], np.float32)


class Rec:
    def __init__(self):
        self.states = []
        self.closed = False

    def update(self, st):
        self.states.append(dict(st))

    def close(self):
        self.closed = True


class Holder(live.BaseGrabber):
    def __init__(self, img):
        self.img = img

    def grab(self):
        return self.img


def _info(depth, pv, score=20, kind="cp", mpv=1):
    return {"multipv": mpv, "depth": depth, "pv": pv, "score_kind": kind, "score": score}


def _session(grabber=None, **kw):
    kw.setdefault("overlay", Rec())
    kw.setdefault("log", lambda *a: None)
    if grabber is None:
        grabber = live.SequenceGrabber([np.zeros((64, 64, 3), np.uint8)])
    return live.LiveSession(grabber, CnnVision(), ENGINE, **kw)


def _warp(board=None, seed=5):
    rng = np.random.default_rng(seed)
    b = board if board is not None else chess.Board()
    return synth.Renderer().render(synth.board_to_labels(b), rng, aug=False), rng


# --------------------------------------------------------------------------- 6. eval bar
def test_eval_bar_left_sticky_and_mate():
    print("\n[v3.2] eval bar: left only, stays while the engine thinks, mate -> the winner")
    old_lang = think.get_lang()
    think.set_lang("ru")
    sess = _session()
    try:
        sess.frame = np.full((900, 1400, 3), 35, np.uint8)
        sess.quad = np.array([[380, 50], [1180, 50], [1180, 850], [380, 850]], np.float32)
        sess.origin = (0, 0)
        sess.board = chess.Board()
        sess.engine = {1: _info(20, ["e2e4"], score=-250)}
        # "right" (an old command line) still means LEFT; "off" means no bar
        assert live.eval_bar_place(sess.frame, sess.quad, (0, 0), "right")["side"] == "left"
        assert live.eval_bar_place(sess.frame, sess.quad, (0, 0), "auto")["side"] == "left"
        assert live.eval_bar_place(sess.frame, sess.quad, (0, 0), "off") is None
        bar = sess.state()["eval_bar"]
        assert bar and bar["side"] == "left" and bar["text"] == "-2.50", bar
        # the board touches the left edge of the frame: the bar is clamped, NOT dropped
        q2 = np.array([[10, 50], [810, 50], [810, 850], [10, 850]], np.float32)
        f2 = np.full((900, 820, 3), 35, np.uint8)
        pl = live.eval_bar_place(f2, q2, (0, 0), "left")
        assert pl is not None and pl["side"] == "left" and pl["rect"][0] >= 0, pl
        # engine is thinking about the next move: engine == {} -> the bar keeps its value
        sess.engine = {}
        sticky = sess.state()["eval_bar"]
        assert sticky is not None and sticky["share"] == bar["share"] and sticky["text"] == bar["text"], sticky
        # ... but not forever: after EVAL_BAR_STICKY_S it goes away if no new evaluation comes
        sess._bar_last["at"] = time.time() - live.EVAL_BAR_STICKY_S - 1.0
        assert sess.state()["eval_bar"] is None
        # a new evaluation replaces the sticky value at once
        sess.engine = {1: _info(18, ["d2d4"], score=120)}
        assert sess.state()["eval_bar"]["text"] == "+1.20"
        sess.engine = {}
        assert sess.state()["eval_bar"]["text"] == "+1.20"
        # checkmate: the bar shows the winner (white mated black), not the last search
        sess.board = chess.Board("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1")
        assert sess.board.is_checkmate()
        sess.engine = {1: _info(18, ["g6h6"], score=0)}
        mate_bar = sess.state()["eval_bar"]
        assert mate_bar["share"] == 1.0 and "mate" in mate_bar["text"].lower(), mate_bar
        # white is mated: black wins -> share 0.0
        sess.board = chess.Board("7K/6q1/6k1/8/8/8/8/8 w - - 0 1")
        assert sess.board.is_checkmate()
        assert sess.state()["eval_bar"]["share"] == 0.0
        # bar off: nothing
        sess.eval_bar_mode = "off"
        assert sess.state()["eval_bar"] is None
    finally:
        sess.close()
        think.set_lang(old_lang)
    print("   left only, sticky value, expiry, new eval replaces it, mate -> winner")


# --------------------------------------------------------------------------- 7. arrow detector
def test_arrow_detector_v32():
    print("\n[v3.2] arrow detector: any colour, several arrows, crossing, flipped board")
    warp, _ = _warp(chess.Board())
    # single arrow, four colours (green, red, purple, yellow) - the mask is a pixel difference
    for uci, rgb in (("e2e4", (60, 190, 60)), ("g1f3", (40, 40, 200)),
                     ("d2d4", (200, 60, 160)), ("b1c3", (30, 200, 230))):
        img = live.draw_sleek_arrow(warp, QUAD_WARP, uci, rgb, alpha=0.85)
        got = arrow_reader.detect_drawn_arrows(warp, img)
        assert got and got[0]["uci"] == uci, (uci, got)
        assert arrow_reader.detect_drawn_arrow(warp, img)["uci"] == uci
    # three arrows at once, different colours
    img = warp
    for uci, rgb in (("e2e4", (60, 190, 60)), ("g1f3", (40, 40, 200)), ("d2d4", (200, 60, 160))):
        img = live.draw_sleek_arrow(img, QUAD_WARP, uci, rgb, alpha=0.85)
    got = arrow_reader.detect_drawn_arrows(warp, img)
    assert {a["uci"] for a in got} == {"e2e4", "g1f3", "d2d4"}, got
    # two crossing arrows: both are found (c1-f4 goes over e3, the target of e2-e3)
    img = live.draw_sleek_arrow(warp, QUAD_WARP, "c1f4", (60, 190, 60), alpha=0.85)
    img = live.draw_sleek_arrow(img, QUAD_WARP, "e2e3", (40, 40, 200), alpha=0.85)
    got = arrow_reader.detect_drawn_arrows(warp, img)
    assert {a["uci"] for a in got} == {"c1f4", "e2e3"}, got
    # a plain line / a filled square are NOT arrows
    pl = warp.copy()
    cv2.line(pl, (250, 650), (250, 450), (60, 190, 60), 16, cv2.LINE_AA)
    assert arrow_reader.detect_drawn_arrows(warp, pl) == []
    sq = warp.copy()
    cv2.rectangle(sq, (500, 500), (600, 600), (70, 200, 80), -1)
    assert arrow_reader.detect_drawn_arrows(warp, sq) == []
    assert arrow_reader.detect_drawn_arrows(warp, warp) == []
    assert arrow_reader.detect_drawn_arrows(None, warp) == []
    assert arrow_reader.detect_drawn_arrows(warp, warp[:400, :400]) == []
    # the limit is honoured (max_arrows=1 -> the best one only)
    assert len(arrow_reader.detect_drawn_arrows(warp, img, max_arrows=1)) == 1
    # rotated board (playing black): the arrow is drawn flipped, the move is still e7e5
    wf = cv2.rotate(warp, cv2.ROTATE_180)
    imf = live.draw_sleek_arrow(wf, QUAD_WARP, "e7e5", (60, 190, 60), alpha=0.85, flipped=True)
    got = arrow_reader.detect_drawn_arrows(wf, imf, flipped=True)
    assert got and got[0]["uci"] == "e7e5", got
    # speed: several arrows on the board
    t0 = time.time()
    for _ in range(10):
        arrow_reader.detect_drawn_arrows(warp, img)
    ms = (time.time() - t0) / 10 * 1000
    assert ms < 80.0, ms
    print(f"   colours, 3 at once, crossing pair, flipped ok; {ms:.1f} ms per multi-arrow scan")


# --------------------------------------------------------------------------- 9. stale pv bug
def test_stale_hint_is_never_repeated():
    print("\n[v3.2] the \"repeats an already played move\" bug: a stale pv is not drawn and not labelled")
    sess = _session()
    try:
        b = chess.Board()
        b.push_uci("e2e4")
        b.push_uci("e7e5")                              # white to move: Nf3 is legal
        sess.board, sess.tracker.board = b, b
        sess.status = "move e5"
        sess.engine = {1: _info(22, ["g1f3", "b1c3"], score=25)}
        sess.arrows = []
        sess._arrows_pending = None
        sess._rebuild_arrows(b)
        assert sess.arrows == [("g1f3", 0)], sess.arrows
        lab = sess._label()
        assert "Nf3" in lab or "g1f3" in lab, lab
        # the player plays Nf3, but the engine dict still holds the PREVIOUS search: the pv of
        # the old position ("g1f3") is not legal on the new board -> not drawn, not labelled
        b2 = b.copy()
        b2.push_uci("g1f3")                             # black to move now
        sess.board, sess.tracker.board = b2, b2
        sess.engine = {1: _info(22, ["g1f3", "b1c3"], score=25)}   # the stale search
        sess._rebuild_arrows(b2)
        assert sess.arrows == [], sess.arrows
        lab = sess._label()
        assert "Nf3" not in lab and "g1f3" not in lab and "g1" not in lab, lab
        # with a settle time and arrows on screen: the stale arrow is removed after the settle
        sess.arrow_settle_ms = 25
        sess.arrows = [("g1f3", 0)]
        sess._rebuild_arrows(b2)
        assert sess._arrows_pending == []
        time.sleep(0.04)
        sess._apply_pending_arrows()
        assert sess.arrows == [], sess.arrows
        sess.arrow_settle_ms = 0
        # the fresh search of the new position (legal move d7d5) is shown normally
        sess.engine = {1: _info(18, ["d7d5"], score=15)}
        sess._rebuild_arrows(b2)
        assert sess.arrows == [("d7d5", 0)], sess.arrows
        assert "d5" in sess._label(), sess._label()
        # a pv with garbage / a shorter string is dropped, not crashing
        sess.engine = {1: _info(18, ["zz"], score=15), 2: _info(18, ["e9e4"], score=15)}
        sess.arrows = []
        sess._rebuild_arrows(b2)
        assert sess.arrows == [], sess.arrows
        # a new position: the engine dict, depth and pending pv are reset from scratch
        sess.engine = {1: _info(30, ["d7d5"])}
        sess._eng_depth = 30
        sess._eng_pending = {1: {"depth": 30, "pv": ["d7d5"]}}
        sess.arrows = [("d7d5", 0)]
        ok = sess._start_engine_worker(b2)
        assert ok, sess.status
        assert sess.engine == {} and sess._eng_depth == -1 and not sess._eng_pending
        assert sess.arrows == [] and sess._arrows_pending is None
        # ... and the fresh worker's first pv is accepted
        deadline = time.time() + 25
        while time.time() < deadline and not sess.engine.get(1, {}).get("pv"):
            sess._drain()
            time.sleep(0.03)
        assert sess.engine.get(1, {}).get("pv"), sess.status
        assert sess.arrows and sess.arrows[0][0] in {m.uci() for m in b2.legal_moves}, sess.arrows
    finally:
        sess.close()
    print("   stale pv dropped, label not repeating the played move, new position starts clean")


# --------------------------------------------------------------------------- 10. castling
def _rec(b):
    """What the recogniser hands to the tracker: placement + side to move, NO castling rights."""
    r = chess.Board(None)
    r.set_board_fen(b.board_fen())
    r.turn = b.turn
    return r


def test_castling_tracker_and_text():
    print("\n[v3.2] castling: O-O and O-O-O are recognised by the tracker and explained")
    # a tracked board has no castling rights (a screenshot does not show them)
    t = live.BoardTracker()
    b = chess.Board()
    _, st = t.update(_rec(b))
    assert st == "first frame"
    # v3.7: the rights are guessed from the placement (king and rook on their home squares)
    assert t.board.castling_xfen() == "KQkq", t.board.castling_xfen()
    ruy = ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6"]
    for mv in ruy:
        b.push_uci(mv)
        t.update(_rec(b))
    before = t.board.copy()
    b.push_uci("e1g1")                                 # white castles short
    after, st = t.update(_rec(b))
    assert after.board_fen() == b.board_fen() and after.turn == chess.BLACK, (st, after.fen())
    assert "O-O" in st and "castling" in st, st
    assert after.piece_at(chess.G1).piece_type == chess.KING and after.piece_at(chess.F1).piece_type == chess.ROOK
    assert after.piece_at(chess.E1) is None and after.piece_at(chess.H1) is None
    # the move is explained (the console says "O-O (king-side castling)")
    txt = think.explain_move(before, after)
    assert "castling" in txt.lower(), txt
    # black castles short too (a few more moves first)
    for mv in ("f8e7", "f1e1", "b7b5", "a4b3", "d7d6", "c2c3"):
        b.push_uci(mv)
        t.update(_rec(b))
    before = t.board.copy()
    b.push_uci("e8g8")
    after, st = t.update(_rec(b))
    assert after.board_fen() == b.board_fen() and "O-O" in st and "castling" in st, st
    assert think.find_move(before, after)[0] == "O-O"
    # long castling: O-O-O (kingside rights are not granted in the tracked board either)
    t2 = live.BoardTracker()
    b2 = chess.Board()
    t2.update(_rec(b2))
    line = ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5", "d2d3", "d7d6",
            "b1c3", "g8f6", "c1e3", "c8g4", "d1d2", "d8d7"]
    for mv in line:
        b2.push_uci(mv)
        t2.update(_rec(b2))
    before = t2.board.copy()
    b2.push_uci("e1c1")
    after, st = t2.update(_rec(b2))
    assert after.board_fen() == b2.board_fen() and after.turn == chess.BLACK, (st, after.fen())
    assert "O-O-O" in st and "castling" in st, st
    assert after.piece_at(chess.C1).piece_type == chess.KING and after.piece_at(chess.D1).piece_type == chess.ROOK
    txt = think.explain_move(before, after)
    assert "castling" in txt.lower(), txt
    # a king's two-square jump without a rook is NOT castling: the tracker must not invent it
    b3 = chess.Board("4k3/8/8/8/8/8/8/4K3 w - - 0 1")
    after_fen = "4k3/8/8/8/8/8/8/5K2"                  # king e1->f1 only: not castling
    assert live.BoardTracker._castling_move(b3, after_fen) is None
    print("   O-O (white/black), O-O-O, Russian explanation, fake jump rejected")


# --------------------------------------------------------------------------- 11. check / mate / stalemate
def test_check_mate_stalemate():
    print("\n[v3.2] check, mate, stalemate: the engine is not started at the end of the game, the status explains")
    old_lang = think.get_lang()
    think.set_lang("ru")
    try:
        mate = chess.Board("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1")          # black mated by white
        assert mate.is_checkmate() and live.board_problems(mate) == []
        over = think.game_over_text(mate)
        assert "Checkmate" in over and "White" in over, over
        stale = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")        # black has no move, no check
        assert stale.is_stalemate()
        assert "Stalemate" in think.game_over_text(stale), think.game_over_text(stale)
        chk = chess.Board("4k3/8/8/8/8/8/4Q3/4K3 b - - 0 1")         # check, but moves exist
        assert chk.is_check() and not chk.is_checkmate() and live.board_problems(chk) == []
        assert "Check" in think.check_text(chk), think.check_text(chk)
        assert think.check_text(mate) == "" and think.check_text(stale) == ""
        # a checking move is explained with "Check!" in the log text
        pre = chess.Board("4k3/8/8/8/8/8/8/4Q1K1 w - - 0 1")
        post = pre.copy()
        post.push_uci("e1e7")
        assert post.is_check()
        txt = think.explain_move(pre, post)
        assert "Check" in txt, txt
        # the engine is REFUSED on mate / stalemate: no arrows, the status is the result
        sess = _session()
        try:
            for pos in (mate, stale):
                sess.engine = {1: _info(20, ["a1a2"])}
                sess.arrows = [("a1a2", 0)]
                sess._eng_depth = 20
                ok = sess._start_engine_worker(pos)
                assert ok is False, sess.status
                assert sess.worker is None and sess.arrows == [] and sess.engine == {}
                assert sess._eng_depth == -1 and sess.board is pos
                # v3.8: the result is told for the player ("Checkmate - you won") when the
                # side he plays is known, the neutral wording otherwise
                assert sess.status in (think.game_over_text(pos), think.game_result(pos, sess._my_side())), sess.status
                assert sess.status == think.game_result(pos, sess._my_side()), sess.status
            # check (not mate): the engine runs as usual
            sess.engine = {}
            ok = sess._start_engine_worker(chk)
            assert ok is True, sess.status
            sess._cancel_worker()
            # the label after a check: still the move, the "Check!" text goes to the log
            txt = think.explain_position(chk)
            assert "Check" in txt or "check" in txt.lower(), txt
        finally:
            sess.close()
    finally:
        think.set_lang(old_lang)
    print("   check text, mate/stalemate text, engine refused on mate/stalemate")


# --------------------------------------------------------------------------- 12. training report
def test_train_report_tools():
    print("\n[v3.2] tools/train_cnn.py: the quality report (per class, worst class, real screenshots)")
    import train_cnn
    weights = os.path.join(ROOT, "boardvlm", "data", "cnn.npz")
    rep = train_cnn.real_screenshots_report(weights)
    if rep:
        names = [n for n, *_ in rep]
        assert len(rep) >= 4 and all(r >= 60 for _, r, of, _ in rep), rep
        print("   real screenshots with the bundled weights: "
              + "  ".join(f"{n}: {r}/{of}" for n, r, of, _ in rep))
    else:
        print("   (tests/data is missing: the real-screenshot part is skipped)")
    # per-class accuracy on a small synthetic set
    rng = np.random.default_rng(3)
    X, Y, H = train_cnn.make_dataset(rng, synth.Renderer(), 2, 24)
    assert X.shape == (128, 24, 24, 3) and len({int(v) for v in Y}) > 3
    net = train_cnn.Net(rng, size=24)
    rows, worst, cm = train_cnn.per_class_accuracy(net, X, Y)
    assert len(rows) == synth.N_CLASSES and int(cm.sum()) == len(Y)
    assert all(0.0 <= acc <= 1.0 for _, acc, _ in rows) and worst[0] in synth.CLASSES
    # dataset cache roundtrip (the same file format --data uses)
    d = tempfile.mkdtemp()
    path = os.path.join(d, "ds.npz")
    np.savez(path, Xtr=X, Ytr=Y, Htr=H, Xva=X, Yva=Y, Hva=H)
    ds = train_cnn.load_dataset(path)
    assert ds is not None and len(ds) == 6 and len(ds[1]) == 128
    assert train_cnn.load_dataset(os.path.join(d, "missing.npz")) is None
    # a dataset without the highlight head is refused (old cache) -> regenerated by main()
    np.savez(os.path.join(d, "old.npz"), Xtr=X, Ytr=Y)
    assert train_cnn.load_dataset(os.path.join(d, "old.npz")) is None
    print("   report helpers + dataset cache are ok")


if __name__ == "__main__":
    test_eval_bar_left_sticky_and_mate()
    test_arrow_detector_v32()
    test_stale_hint_is_never_repeated()
    test_castling_tracker_and_text()
    test_check_mate_stalemate()
    test_train_report_tools()
    print("\nV3.2 TESTS PASSED")
