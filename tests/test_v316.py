#!/usr/bin/env python3
"""Tests for v3.16 -- the board's own letters and numbers decide the orientation, and the
pieces themselves say who moved.

The puzzle bug: the board is shown from the solver's side, the app turned its own grid the
wrong way for a moment (a fast board flip / a sparse position / the highlight arriving late)
- arrows pointed the wrong way and the mouse dragged to mirrored squares.  The coordinates
printed on the board are a fixed reference that does not depend on the position at all: the
top-left square carries the rank number "8" when white is at the bottom and "1" when the board
is turned around, and "8" has about twice the ink of "1".

    * `cv_board.coord_orientation`: the real chess.com screenshot -> white at the bottom;
      a synthetic board with coordinates, normal and turned around -> False / True; a board
      without coordinates -> None (never a guess);
    * `CnnVision` uses it before the score and the highlight: a turned board is read turned,
      the labels come back in the right orientation, and the position is right;
    * the side to move: `_mover_from_diff` reads the mover from the pieces (which colour left
      squares and arrived on new ones) - it works when the highlight is missing or stale; a
      frame with two colours arriving at once (his move + our premove) names nobody and the
      old tint rule answers.
"""
from __future__ import annotations

import os
import sys

import chess
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from boardvlm import cv_board, synth  # noqa: E402
from boardvlm.cnn_vision import CnnVision  # noqa: E402

MID_FEN = "1r3rk1/pp3ppp/2n1b3/3qp3/8/2NPBN2/PPP2PPP/1R2QRK1 w - - 0 1"
END_FEN = "8/8/4K3/8/8/8/8/4k3 w - - 0 1"


def _draw_coords(img: np.ndarray, flipped: bool = False, scale: float = 0.45,
                 thick: int = 1) -> np.ndarray:
    """Coordinates drawn the way a site draws them (inside the squares, rank in the corner)."""
    out = img.copy()
    h, w = out.shape[:2]
    cell = float(h) / 8.0
    files, ranks = "abcdefgh", "12345678"
    for r in range(8):
        txt = ranks[7 - r] if not flipped else ranks[r]
        col = (60, 60, 60) if (r % 2 == 0) else (245, 245, 245)
        org = (int(0.03 * cell), int(0.19 * cell + r * cell))
        cv2.putText(out, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, thick, cv2.LINE_AA)
    for c in range(8):
        txt = files[c] if not flipped else files[7 - c]
        col = (60, 60, 60) if ((7 + c) % 2 == 0) else (245, 245, 245)
        org = (int(c * cell + 0.78 * cell), int(7.93 * cell))
        cv2.putText(out, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, thick, cv2.LINE_AA)
    return out


def _board_frame(fen: str, flipped: bool = False, coords: bool = True, seed: int = 316):
    rng = np.random.default_rng(seed)
    r = synth.Renderer()
    lab = synth.board_to_labels(chess.Board(fen))
    if flipped:
        lab = lab[::-1, ::-1].copy()
    img = r.render(lab, rng, aug=False)
    if coords:
        img = _draw_coords(img, flipped=flipped)
    return img


# --------------------------------------------------------------------------- 1. coordinates
def test_coord_orientation_on_the_real_screenshot():
    print("\n[v3.16] the real chess.com board: the 8 is on top -> white at the bottom")
    det = cv_board.find_board(cv2.imread(os.path.join(HERE, "data", "chesscom_start.jpg")))
    w = det["warped"]
    assert cv_board.coord_orientation(w) is False
    top = cv_board._cell_glyph(w[0:100, 0:100], "tl")
    bot = cv_board._cell_glyph(w[700:800, 0:100], "tl")
    assert top and bot and top[0] >= 1.35 * bot[0], (top, bot)
    print(f"   rank glyph ink: top {top[0]} px, bottom {bot[0]} px -> white at the bottom")


def test_coord_orientation_normal_and_turned():
    print("\n[v3.16] a labelled board read both ways round")
    for fen, name in ((MID_FEN, "midgame"), (END_FEN, "bare kings")):
        normal = _board_frame(fen, flipped=False, coords=True)
        turned = _board_frame(fen, flipped=True, coords=True)
        assert cv_board.coord_orientation(normal) is False, name
        assert cv_board.coord_orientation(turned) is True, name
        print(f"   {name}: normal -> False, turned -> True")


def test_no_coordinates_is_no_answer():
    print("\n[v3.16] without coordinates the detector says nothing (never a guess)")
    for fen in (MID_FEN, END_FEN):
        img = _board_frame(fen, flipped=False, coords=False)
        assert cv_board.coord_orientation(img) is None
        assert cv_board.coord_orientation(img[::-1, ::-1].copy()) is None
    print("   a board without printed coordinates -> None")


# --------------------------------------------------------------------------- 2. the reader
def test_reader_uses_the_coordinates():
    print("\n[v3.16] the CNN reader takes the orientation from the coordinates")
    cv = CnnVision()
    for flipped in (False, True):
        img = _board_frame(MID_FEN, flipped=flipped, coords=True, seed=77)
        labels, _conf = cv.read_labels(img)
        assert cv.last_coord_flip is flipped, (flipped, cv.last_coord_flip)
        assert cv.last_flipped is flipped, (flipped, cv.last_flipped)
        got = synth.labels_to_placement(labels)
        want = synth.labels_to_placement(synth.board_to_labels(chess.Board(MID_FEN)))
        assert got == want, (flipped, got, want)
    print("   normal and turned boards are both read into the same position")


def test_coordinates_beat_a_weak_score():
    print("\n[v3.16] a sparse endgame: the score is weak, the coordinates decide")
    cv = CnnVision()
    img = _board_frame(END_FEN, flipped=True, coords=True, seed=78)
    labels, _conf = cv.read_labels(img)
    assert cv.last_coord_flip is True and cv.last_flipped is True
    assert synth.labels_to_placement(labels) == synth.labels_to_placement(
        synth.board_to_labels(chess.Board(END_FEN)))
    print("   two kings in a foreign half: the turned board is still read turned")


# --------------------------------------------------------------------------- 3. who moved
def test_mover_from_the_pieces():
    print("\n[v3.16] the side to move from the pieces themselves (no highlight needed)")
    prev = synth.board_to_labels(chess.Board())                       # start position
    b = chess.Board()
    b.push_san("e4")
    cur = synth.board_to_labels(b)                                    # white played e4
    assert CnnVision._mover_from_diff(prev, cur) == "w"
    assert CnnVision._turn_from_highlight(None, cur, hl_mask=None, geom_cells=[],
                                          prev_labels=prev) == "b"    # black to move
    assert CnnVision._turn_from_highlight(None, prev, hl_mask=None, geom_cells=[],
                                          prev_labels=None) is None   # nothing to go on

    # his move + our premove land in the same frame: two colours moved -> no answer
    both = chess.Board()
    for san in ("e4", "c5", "Nf3"):
        both.push_san(san)
    prev2 = synth.board_to_labels(b)                                  # after 1.e4
    cur2 = synth.board_to_labels(both)                                # 1...c5 2.Nf3 at once
    assert CnnVision._mover_from_diff(prev2, cur2) is None
    # ... and with no tint either there is no answer at all (never a wrong one)
    assert CnnVision._turn_from_highlight(None, cur2, hl_mask=None, geom_cells=[],
                                          prev_labels=prev2) is None
    # his move alone, one frame: the pieces answer again
    assert CnnVision._mover_from_diff(prev2, synth.board_to_labels(b)) is None   # same position
    b3 = b.copy(); b3.push_san("c5")
    assert CnnVision._mover_from_diff(prev2, synth.board_to_labels(b3)) == "b"
    assert CnnVision._turn_from_highlight(None, synth.board_to_labels(b3), hl_mask=None,
                                          geom_cells=[], prev_labels=prev2) == "w"
    print("   1.e4 -> white moved; 1...c5 2.Nf3 in one frame -> no answer; 1...c5 -> black moved")


def _main() -> int:
    test_coord_orientation_on_the_real_screenshot()
    test_coord_orientation_normal_and_turned()
    test_no_coordinates_is_no_answer()
    test_reader_uses_the_coordinates()
    test_coordinates_beat_a_weak_score()
    test_mover_from_the_pieces()
    print("\nV3.16 TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
