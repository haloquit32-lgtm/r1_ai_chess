#!/usr/bin/env python3
"""Tests for v3.20.1 -- a puzzle waits for the site's move, and a rounded eval bar.

Two bugs the user saw on a RoChess (Roblox) puzzle page, one root cause:

  * **The bot moved before the site did.**  A puzzle page is loaded by the site with its own
    opening move still to come, and after our move the site plays its reply with a short
    animation.  While that move is on its way the board still reads as "my move is next" (the
    tint of the site's move has not appeared yet), so the session dragged the next solution
    move at once - the drag was eaten by the animation or it landed on a position that was
    about to change.  Now a puzzle page is recognised whatever side is to move
    (`puzzle.is_puzzle_page`), and our move is **held** for `--puzzle-wait-ms` (800 ms) after
    every position change, after our own drag and when puzzle mode turns on: if the site moves
    in that window the board changes and the next move is decided on the new position; if
    nothing happens the hold expires and we play (a puzzle that waits for us is never stalled).

  * **Pawn arrows pointed backwards** (the same wrong-turn move: the session was playing the
    opponent's line from a position the site was still changing).  A pawn push is checked here
    from the real RoChess puzzle screenshot: the arrow of a pawn goes forward on the screen.

  * **The eval bar has soft corners** (v3.20.1): it is drawn as rounded polygons in Tk and as
    rounded shapes in the OpenCV overlay, and it never paints a pixel outside its rect.
"""
from __future__ import annotations

import os
import sys
import time

import chess
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from boardvlm import cv_board, live, puzzle, synth  # noqa: E402
from boardvlm.autoplay import NullMouse  # noqa: E402
from test_v311 import QUAD, _info, _labels, _session  # noqa: E402

PUZZLE_FEN = "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 3 3"
AFTER_E4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
SITE_MOVE_FEN = "r1bqkbnr/pp1ppppp/2n5/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 3 3"


# --------------------------------------------------------------------------- 1. detection
def test_puzzle_page_is_detected_whatever_side_moves():
    print("\n[v3.20.1] a puzzle page: a jump to a new position, even when the site moves first")
    puz = chess.Board(PUZZLE_FEN)
    site_turn = chess.Board(SITE_MOVE_FEN)          # the site's own opening move is awaited
    start = chess.Board()

    assert puzzle.is_puzzle_start(None, puz, "w", "reset (no single-move transition)")
    assert not puzzle.is_puzzle_start(None, site_turn, "w", "reset")     # not recognised before
    assert puzzle.is_puzzle_page(None, site_turn, "w", "reset")          # ... but it IS a page
    assert puzzle.is_puzzle_page(None, puz, "w", "reset")

    assert not puzzle.is_puzzle_page(None, start, "w", "reset")          # a normal game
    assert not puzzle.is_puzzle_page(None, puz, "w", "move Nf3")         # an ordinary move
    assert not puzzle.is_puzzle_page(None, puz, None, "reset")           # my side unknown

    pm = puzzle.PuzzleMode("auto")
    assert pm.observe(None, site_turn, "w", "reset (jump)") is True and pm.on
    print("   site to move on a jumped board -> puzzle mode ON; the initial position -> OFF")


# --------------------------------------------------------------------------- 2. the hold
def _puzzle_session(mouse, puzzle_mode="on", **kw):
    rng = np.random.default_rng(3201)
    r = synth.Renderer()
    b = chess.Board(PUZZLE_FEN)                       # White (me) to move
    sess = _session(r.render(_labels(b), rng, aug=False), play=True, play_mouse=mouse,
                    play_depth=12, play_delay_ms=0, premove=True, auto_budget_ms=1,
                    puzzle_mode=puzzle_mode, **kw)
    sess.board = b.copy()
    sess.tracker.board = b.copy()
    sess.quad = QUAD
    sess.origin = (0, 0)
    sess.flipped = False
    sess._start_engine_worker = lambda board, status="": None
    sess.gen = 1
    sess.q.put(("engine", 1, (b.copy(), _info(8, ["d2d4", "c5d4"], mpv=1))))
    sess._drain()
    sess._eng_fast_at = time.time() - 1.0     # the auto-play budget has already passed
    return sess


def test_puzzle_waits_for_the_site_move_before_playing():
    print("\n[v3.20.1] a puzzle: the move is held until the site has moved (then it is played)")
    mouse = NullMouse()
    sess = _puzzle_session(mouse)
    try:
        assert sess.puzzle.on
        # a new puzzle / the site's reply: the hold is armed for puzzle_wait_ms
        sess._note_board_change()
        assert sess._puzzle_hold_active()
        sess._play_move()
        assert [e for e in mouse.events if e[0] == "down"] == [], mouse.events[:4]
        assert sess.stats.get("puzzle_holds", 0) == 1, sess.stats

        # the site moved in that window -> a new position -> the hold is armed again
        sess._note_board_change()
        sess._play_move()
        assert [e for e in mouse.events if e[0] == "down"] == [], mouse.events[:4]

        # nothing happened: the hold expires and the move is played
        sess._puzzle_hold_until = time.time() - 0.01
        sess._play_move()
        downs = [e for e in mouse.events if e[0] == "down"]
        assert downs, "the move must be played once the hold has expired"
        assert len(downs) == 1, downs
        # our own drag holds the next attempt too (the puzzle is about to answer)
        assert sess._puzzle_hold_active()
    finally:
        sess.close()
    print("   held before the site moves, re-armed on a change, played when the hold expires")


def test_hold_never_delays_a_normal_game():
    print("\n[v3.20.1] a normal game is never delayed by the puzzle hold")
    mouse = NullMouse()
    sess = _puzzle_session(mouse, puzzle_mode="off")
    try:
        assert not sess.puzzle.on
        sess._note_board_change()
        assert not sess._puzzle_hold_active()
        sess._play_move()
        assert [e for e in mouse.events if e[0] == "down"], "a game plays at once"
    finally:
        sess.close()

    # auto: a normal game (no jump) is not a puzzle -> no hold either
    mouse2 = NullMouse()
    sess2 = _puzzle_session(mouse2, puzzle_mode="auto")
    try:
        assert not sess2.puzzle.on
        sess2._note_board_change()
        assert not sess2._puzzle_hold_active()
        sess2._play_move()
        assert [e for e in mouse2.events if e[0] == "down"], "a game plays at once"
    finally:
        sess2.close()
    print("   puzzle off / auto without a jump -> the move is dragged immediately")


def test_wait_setting_is_configurable():
    print("\n[v3.20.1] --puzzle-wait-ms: 0 turns the hold off, the wait is per session")
    mouse = NullMouse()
    sess = _puzzle_session(mouse, puzzle_wait_ms=0)
    try:
        sess._note_board_change()
        assert not sess._puzzle_hold_active(), "0 ms = no hold"
    finally:
        sess.close()
    mouse2 = NullMouse()
    sess2 = _puzzle_session(mouse2, puzzle_wait_ms=1234)
    try:
        t0 = time.time()
        sess2._note_board_change()
        assert sess2._puzzle_hold_until >= t0 + 1.2, sess2._puzzle_hold_until - t0
    finally:
        sess2.close()
    print("   wait 0 -> no hold; wait 1234 ms -> the hold is armed for 1.2 s")


# --------------------------------------------------------------------------- 3. pawn arrows
def test_pawn_arrow_points_forward_on_the_real_rochess_board():
    print("\n[v3.20.1] the real RoChess puzzle board: a pawn arrow goes forward on the screen")
    det = cv_board.find_board(cv2.imread(os.path.join(HERE, "data", "rochess_e4.jpg")))
    quad = det["quad"]
    warped = det["warped"]
    assert cv_board.coord_orientation(warped) is False        # white at the bottom
    # the board is shown normally (flipped=False): e2 -> e4 goes UP the screen
    p_from = live.square_center_screen(chess.E2, quad, flipped=False)
    p_to = live.square_center_screen(chess.E4, quad, flipped=False)
    assert p_to[1] < p_from[1], (p_from, p_to)
    # on a board turned around (black at the bottom) the same push draws downwards, as it does
    # on a real chess board seen from Black's side - the arrow always follows the screen
    f_from = live.square_center_screen(chess.E2, quad, flipped=True)
    f_to = live.square_center_screen(chess.E4, quad, flipped=True)
    assert f_to[1] > f_from[1], (f_from, f_to)
    print(f"   normal: y {p_from[1]:.0f} -> {p_to[1]:.0f} (up); turned: y {f_from[1]:.0f} "
          f"-> {f_to[1]:.0f} (down)")


# --------------------------------------------------------------------------- 4. rounded bar
def test_rounded_eval_bar_cv2_and_tk():
    print("\n[v3.20.1] the eval bar: rounded corners, and no pixel outside its rect")
    img = np.full((900, 1400, 3), 30, np.uint8)
    rect = (360, 50, 378, 850)
    bar = {"side": "left", "rect": rect, "share": 0.7, "text": "+1.50", "free": True}
    live.Cv2Overlay._draw_bar(img, bar, (0, 0), False)

    cols = [x for x in range(1400) if img[:, x].max() > 40]
    rows = [y for y in range(900) if img[y, :].max() > 40]
    assert (min(cols), max(cols)) == (360, 377), (min(cols), max(cols))
    assert (min(rows), max(rows)) == (50, 849), (min(rows), max(rows))

    # rounded: the very corner of the rect stays background, the middle of the end is painted
    mid_x = (360 + 378) // 2
    corner = img[50, 360].max()
    edge = img[840, mid_x].max()                               # white at the bottom (share 0.7)
    assert corner <= 45, corner
    assert edge > 200, edge
    assert int((img[:, mid_x].mean(axis=1) > 200).sum()) > 500  # still ~70 % white

    # Tk: polygons, each with only its outer end rounded (the split stays straight)
    class FakeCanvas:
        def __init__(self):
            self.items = []

        def create_polygon(self, *a, **k):
            self.items.append(("poly", k.get("fill"), [float(v) for v in a]))

        def create_rectangle(self, *a, **k):
            self.items.append(("rect", k.get("fill"), []))

        def create_text(self, *a, **k):
            self.items.append(("text", k.get("fill"), []))

    ov = object.__new__(live.TkOverlay)
    c = FakeCanvas()
    ov._draw_eval_bar(c, bar, False)
    assert not any(kind == "rect" for kind, _f, _a in c.items), c.items
    white = [a for kind, f, a in c.items if kind == "poly" and f == "#f5f5f5"]
    assert len(white) == 1, c.items
    xs, ys = white[0][0::2], white[0][1::2]
    # the bottom end is round: its lowest points are inset; the split line is straight
    bottom = [x for x, y in zip(xs, ys) if abs(y - 850.0) < 1e-6]
    assert bottom and min(bottom) > 360 and max(bottom) < 378, bottom
    split_y = 850.0 - 0.7 * (850.0 - 50.0)                 # share 0.7 from the bottom
    assert any(abs(x - 360.0) < 1e-6 and abs(y - split_y) < 1.0
               for x, y in zip(xs, ys)), list(zip(xs, ys))[:6]
    assert max(ys) >= 849.0
    print(f"   cv2 rect painted exactly {min(cols)}..{max(cols)}; corner {corner} vs edge {edge};"
          f" Tk rounded polygon points: {len(xs)}")


def _main() -> int:
    test_puzzle_page_is_detected_whatever_side_moves()
    test_puzzle_waits_for_the_site_move_before_playing()
    test_hold_never_delays_a_normal_game()
    test_wait_setting_is_configurable()
    test_pawn_arrow_points_forward_on_the_real_rochess_board()
    test_rounded_eval_bar_cv2_and_tk()
    print("\nV3.20.1 TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
