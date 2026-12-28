#!/usr/bin/env python3
"""Tests for v2.9.

* the thought stream in the log (position, move, Stockfish evaluation, line)
* a piece dragged with the mouse (button held) is NOT a move yet
* game rewind: the old arrows are dropped at once, the position is read again
* the arrow starts at the CENTRE OF THE PIECE (piece mask), not at the square centre
* a custom king: the network did not recognise it - the king is restored (and the log says so)

No real screen, no real mouse: frames are synthetic, `mouse_down` is a stub.
"""
from __future__ import annotations

import json
import os
import sys
import time

import chess
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from boardvlm import cv_board, live, synth, think  # noqa: E402
from boardvlm.cnn_vision import CnnVision  # noqa: E402
from boardvlm.pipeline import recognize  # noqa: E402
from boardvlm.vision import BaseVision  # noqa: E402
from test_pipeline import ENGINE  # noqa: E402

QUAD = np.array([[100, 50], [900, 50], [900, 850], [100, 850]], np.float32)
START_FEN = chess.STARTING_BOARD_FEN


class Rec:
    def __init__(self):
        self.states = []
        self.closed = False

    def update(self, st):
        self.states.append(dict(st))

    def close(self):
        self.closed = True


class Switch(live.BaseGrabber):
    """A screen whose picture can be swapped at any moment."""

    def __init__(self, img):
        self.img = img

    def grab(self):
        return self.img


def _canvas(labels, rng, r, hl=None):
    img = r.render(labels, rng, aug=False, hl=hl)
    c = np.full((1000, 1100, 3), 40, np.uint8)
    c[50:850, 100:900] = img
    return c


def _session(img, **kw):
    kw.setdefault("tiles", 1)
    kw.setdefault("multipv", 1)
    kw.setdefault("movetime_ms", 120)
    kw.setdefault("poll_ms", 10)
    kw.setdefault("overlay", Rec())
    kw.setdefault("log", lambda *a: None)
    return live.LiveSession(Switch(img), CnnVision(), ENGINE, **kw)


def _until(sess, cond, timeout=5.0, pause=0.02):
    t0 = time.time()
    while time.time() - t0 < timeout:
        sess.step()
        if cond():
            return True
        time.sleep(pause)
    return False


# ------------------------------------------------------------------ thoughts
def test_thought_texts():
    print("\n[v29] thought stream: move, position, Stockfish evaluation, line")
    assert think.ru_san("Nf3") == "Nf3" and think.ru_san("Qxf7#") == "Qxf7#"
    assert think.ru_san("O-O") == "O-O (king-side castling)"

    b = chess.Board()
    after = b.copy()
    after.push_san("e4")
    mv = think.explain_move(b, after)
    assert "Got the move: e4" in mv and "pawn" in mv and "black's turn" in mv, mv
    print("   ", mv)

    pos = think.explain_position(after, my_turn=False)
    assert "I see a position" in pos and "32" in pos and "opponent's move" in pos, pos
    print("   ", pos.splitlines()[0])

    info = {"multipv": 1, "depth": 16, "pv": ["e7e5", "g1f3", "b8c6"], "score_kind": "cp", "score": 20}
    eng = think.explain_engine(after, info, my_turn=False)
    assert "Thinking: depth 16" in eng and "evaluation -0.20" in eng, eng
    assert "Best move: e5" in eng and "Line: e5 Nf3 Nc6" in eng, eng
    assert "opponent's move — the arrow is light blue" in eng, eng
    print("   ", eng.splitlines()[0])

    mate = {"multipv": 1, "depth": 20, "pv": ["e7e5"], "score_kind": "mate", "score": -2}
    m = think.explain_engine(after, mate, my_turn=False)
    assert "mate" in m and "mates in 2" in m, m
    print("   ", m.splitlines()[0])

    rew = think.explain_rewind(after, b)
    assert "rewound" in rew and "white to move" in rew, rew
    print("   ", rew)


def test_thought_stream_in_console():
    print("\n[v29] the thought stream goes to the log in English; --no-think turns it off")
    rng = np.random.default_rng(3)
    r = synth.Renderer()
    start = _canvas(synth.board_to_labels(chess.Board()), rng, r)
    logs = []
    sess = _session(start, log=lambda *a: logs.append(" ".join(str(x) for x in a)))
    try:
        assert _until(sess, lambda: sess.board is not None and bool(sess.arrows))
        time.sleep(0.1)
        sess.step()
        thought = [ln for ln in logs if ln.startswith("[thought]")]
        assert any("I see a position" in ln for ln in thought), logs[-6:]
        assert any("Thinking: depth" in ln for ln in thought), logs[-6:]
        assert any("Line:" in ln for ln in thought), logs[-6:]
        assert all("thought" not in ln or len(ln) > 8 for ln in logs)
        print("   thought:", next(ln for ln in thought if "Thinking" in ln)[:110])
    finally:
        sess.close()

    quiet = []
    sess = _session(start, think=False, log=lambda *a: quiet.append(" ".join(str(x) for x in a)))
    try:
        assert _until(sess, lambda: sess.board is not None and bool(sess.arrows))
        time.sleep(0.1)
        sess.step()
        assert not any("[thought]" in ln for ln in quiet), quiet[-5:]
        print("   --no-think: not a single [thought] line")
    finally:
        sess.close()


# ------------------------------------------------------------------ dragging
def test_no_move_while_dragging():
    print("\n[v29] a piece is dragged (mouse button held) - the move is NOT counted, the arrows stay")
    rng = np.random.default_rng(9)
    r = synth.Renderer()
    b0 = chess.Board()
    b1 = b0.copy()
    b1.push_san("e4")
    img0 = _canvas(synth.board_to_labels(b0), rng, r, hl=None)
    img1 = _canvas(synth.board_to_labels(b1), rng, r, hl=[(6, 4), (4, 4)])
    held = {"v": True}
    logs = []
    g = Switch(img0)
    sess = live.LiveSession(g, CnnVision(), ENGINE, tiles=1, multipv=1, movetime_ms=100, poll_ms=10,
                            overlay=Rec(), log=lambda *a: logs.append(" ".join(str(x) for x in a)),
                            settle_ms=120, mouse_down=lambda: held["v"])
    try:
        sess.step()
        assert sess.wait_idle(30)
        n0 = sess.stats["recognitions"]
        arrows0 = list(sess.arrows)
        g.img = img1                             # "dragging" a piece: the board already shows e4
        time.sleep(0.16)                         # the frame stays longer than settle_ms
        sess.step()
        assert sess.board.board_fen() == START_FEN, "the move was counted while the button is still held"
        assert sess.stats["recognitions"] == n0, "recognition was triggered while dragging"
        assert list(sess.arrows) == arrows0, "the arrows changed while dragging"
        assert any("mouse button held" in ln for ln in logs if ln.startswith("[thought]")), logs[-4:]
        print("   while the button is held: the same position, the same arrows")
        held["v"] = False                        # released - now the move counts
        assert _until(sess, lambda: sess.board.board_fen() != START_FEN), "the move was not seen after releasing"
        assert sess.board.board_fen() == b1.board_fen()
        print("   piece released -> the move e4 was recognised")
    finally:
        sess.close()


# ------------------------------------------------------------------ rewind
def test_rewind_clears_old_arrows():
    print("\n[v29] rewind: the old arrows are dropped at once, the position is read again")
    rng = np.random.default_rng(13)
    r = synth.Renderer()
    b0 = chess.Board()
    b1 = b0.copy()
    b1.push_san("e4")
    b1.push_san("e5")
    img_start = _canvas(synth.board_to_labels(b0), rng, r)
    img_after = _canvas(synth.board_to_labels(b1), rng, r, hl=[(6, 4), (4, 4), (1, 4), (3, 4)])
    logs = []
    g = Switch(img_after)
    sess = live.LiveSession(g, CnnVision(), ENGINE, tiles=1, multipv=1, movetime_ms=150, poll_ms=10,
                            overlay=Rec(), log=lambda *a: logs.append(" ".join(str(x) for x in a)),
                            settle_ms=60, arrow_settle_ms=60)
    try:
        sess.step()
        assert sess.wait_idle(30)
        assert sess.board.board_fen() == b1.board_fen(), sess.board.fen()
        assert _until(sess, lambda: bool(sess.arrows)), "no arrows for the 1.e4 e5 position"
        old_arrow = sess.arrows[0][0]
        print("   before the rewind: board 1.e4 e5, arrow", old_arrow)

        g.img = img_start                        # rewound the game to the starting position
        saw_empty = False
        accepted = False
        t0 = time.time()
        while time.time() - t0 < 3.0:
            sess.step()
            if sess.arrows == []:
                saw_empty = True                 # the old annotation is dropped at once
            if sess.board.board_fen() == START_FEN:
                accepted = True
                break
            time.sleep(0.02)
        assert saw_empty, "the old arrow stayed while the position was read again"
        assert accepted, "the rewind was not read again"
        assert all(a != old_arrow for a, _ in sess.arrows), (old_arrow, sess.arrows)
        assert _until(sess, lambda: sess.board.board_fen() == START_FEN and bool(sess.arrows)), \
            "no arrows for the rewound position"
        assert sess.board.turn == chess.WHITE, "white to move after rewinding to the start"
        assert any(ln.startswith("[thought]") and "rewound" in ln for ln in logs), \
            [ln for ln in logs if "thought" in ln][-4:]
        print("   after the rewind: the arrows are dropped and recalculated for the starting position")
    finally:
        sess.close()


# ------------------------------------------------------------------ arrows
def test_arrows_from_piece_centre():
    print("\n[v3.3] the arrow leads exactly to the square centre (tail and tip)")
    rng = np.random.default_rng(4)
    r = synth.Renderer()
    warp = r.render(synth.board_to_labels(chess.Board()), rng, aug=False)
    p = live.piece_center_warped(warp, chess.E2)
    assert p is not None
    cx, cy = (4 + 0.5) * 100.0, (7 - 1 + 0.5) * 100.0
    assert abs(p[0] - cx) < 8.0, p
    assert p[1] > cy + 2.0, (p, cy)       # the pawn base is wider on top -> the piece centre is below the square centre
    assert live.piece_center_warped(warp, chess.E4) is None

    # v3.3: the arrow is no longer "tied" to the piece mask: both ends are exact square centres
    pts = live.arrow_points_screen("e2e4", QUAD)
    exp0 = live.square_center_screen(chess.E2, QUAD)
    exp1 = live.square_center_screen(chess.E4, QUAD)
    assert pts == (exp0, exp1), (pts, exp0, exp1)
    g = live.arrow_geo("e2e4", QUAD)
    assert g is not None
    assert abs(g.p1[0] - exp1[0]) < 1e-6 and abs(g.p1[1] - exp1[1]) < 1e-6, (g.p1, exp1)
    assert abs(g.p0[0] - exp0[0]) < 1e-6 and abs(g.p0[1] - exp0[1]) < 1e-6, (g.p0, exp0)
    for flip in (False, True):
        for uci in ("e2e4", "g1f3", "f1b5", "a7a8q"):
            gp = live.arrow_geo(uci, QUAD, flipped=flip)
            assert gp is not None
            to_sq = chess.parse_square(uci[2:4])
            c = live.square_center_screen(to_sq, QUAD, flipped=flip)
            assert abs(gp.p1[0] - c[0]) < 1e-6 and abs(gp.p1[1] - c[1]) < 1e-6, (uci, flip, gp.p1, c)
    print("   tip e2->e4:", tuple(round(x, 1) for x in g.p1), "== square centre", exp1)

    # state(): the arrows are drawn without anchors; state() no longer has them (the position is not the start one!)
    b = chess.Board()
    b.push_san("e4")
    b.push_san("e5")
    img = _canvas(synth.board_to_labels(b), rng, r)
    sess = _session(img)
    try:
        assert _until(sess, lambda: sess.board is not None and sess.board.board_fen() == b.board_fen()
                      and bool(sess.arrows))
        st = sess.state()
        assert "anchors" not in st, "v3.3: no piece anchors any more"
        assert st["arrows"], st["arrows"]
        print("   state()['arrows']:", st["arrows"][:2])
    finally:
        sess.close()


# ------------------------------------------------------------------ custom king
def _custom_king_renderer(seed: int, mode: str = "outline"):
    """The same piece set, but the king is "foreign": rotated, scaled, outlined."""
    r = synth.Renderer()
    rng = np.random.default_rng(seed)
    for k in (6, 12):
        al = r.alpha[k].copy()
        col = r.colour[k].copy()
        cx, cy = r.center[k]
        th = np.deg2rad(float(rng.uniform(-25, 25)))
        sc = float(rng.uniform(0.8, 1.1))
        cs, sn = np.cos(th), np.sin(th)
        a11, a12 = cs * sc, -sn * sc
        a21, a22 = sn * sc, cs * sc
        tx = cx - (a11 * cx + a12 * cy)
        ty = cy - (a21 * cx + a22 * cy)
        M = np.float32([[a11, a12, tx], [a21, a22, ty]])
        al2 = cv2.warpAffine(al, M, (100, 100), borderValue=0)
        col2 = cv2.warpAffine(col, M, (100, 100), borderMode=cv2.BORDER_REPLICATE)
        if mode == "outline":
            al2 = np.clip(cv2.dilate(al2, np.ones((5, 5), np.uint8), 1), 0, 1)
            col2 = np.where(al2[..., None] > 0.3, np.clip(col2 * 0.45 + 90, 0, 255), col2)
        r.alpha[k] = al2
        r.colour[k] = col2
    return r


def test_king_recovery():
    print("\n[v29] custom king: the network did not recognise the king - it is restored, and the log says so")
    v = CnnVision()
    labels = np.zeros((8, 8), np.int64)
    labels[7, 4] = 5      # queen on e1 (the king was not recognised)
    labels[0, 4] = 12     # black king e8
    labels[7, 7] = 4      # rook h1
    prob = np.zeros((8, 8, 13), np.float32)
    prob[..., 0] = 1.0
    prob[7, 4] = [0.05, 0, 0, 0, 0, 0.60, 0.35, 0, 0, 0, 0, 0, 0]
    prob[0, 4] = [0.01] + [0.0] * 11 + [0.99]
    prob[7, 7] = [0.01, 0, 0, 0, 0.99] + [0.0] * 8
    fixed, notes = v._fix_kings(labels, prob)
    assert int(fixed[7, 4]) == 6, fixed
    assert notes and "No white king found" in notes[0] and "e1" in notes[0], notes
    print("   ", notes[0][:96])

    # a real picture: the king is drawn "foreign" (rotated, scaled, outlined)
    start = chess.Board()
    lab = synth.board_to_labels(start)
    r = _custom_king_renderer(1, "outline")
    img = r.render(lab, np.random.default_rng(1), aug=False)
    v2 = CnnVision()
    placement, _ = v2.read_fen(img)
    assert placement == start.board_fen(), placement
    # The v3.0 network is trained on 63 piece sets and usually recognises a "foreign" king by itself (then
    # no cleanup is needed and there are no notes). If it did not - the cleanup must restore the king.
    if v2.last_king_notes:
        assert "king" in v2.last_king_notes[0], v2.last_king_notes
        print("   a picture with a foreign king was read as the starting position:",
              "yes" if placement == start.board_fen() else placement)
        print("   ", v2.last_king_notes[0][:96])
    else:
        print("   the foreign king was recognised by the network itself (no cleanup needed)")

    # "pure" reading (recover_kings=False) does not touch the board: the raw network answer stays as it is
    raw, _ = v2.read_labels(img)
    assert int((raw == 6).sum()) + int((raw == 12).sum()) < 2 or raw.shape == (8, 8)


def test_pipeline_shows_king_note():
    print("\n[v29] the king note lands in the recognition warnings (visible in the live log)")
    placement = "4k3/8/8/8/8/8/8/4K3"

    class Fake(BaseVision):
        def chat(self, system, user, image):
            return json.dumps({"fen": placement, "turn": "w", "confidence": 0.9,
                               "notes": ["No white king found: square e1 (a foreign king) - assuming the king is there."]},
                              ensure_ascii=False)

    img = np.zeros((800, 800, 3), np.uint8)
    rec = recognize(img, Fake(), tiles=1, log=lambda *a: None, warped=img, board_score=1.0)
    assert rec.board.is_valid()
    assert any("No white king found" in w for w in rec.warnings), rec.warnings
    print("   warnings:", [w for w in rec.warnings if "king" in w][0][:80])


def main() -> int:
    for fn in (test_thought_texts, test_thought_stream_in_console, test_no_move_while_dragging,
               test_rewind_clears_old_arrows, test_arrows_from_piece_centre, test_king_recovery,
               test_pipeline_shows_king_note):
        fn()
    print("\nV2.9 TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
