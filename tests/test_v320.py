#!/usr/bin/env python3
"""Tests for v3.20 -- the site's own widgets: the promotion chooser and the puzzle "Next".

Three things were wrong on a RoChess (Roblox) puzzle page:

  * **find_board did not see the board.**  `checkerboard_score` seeded a 1D 2-means with the
    min and max brightness of the 64 cells: the promotion chooser (a pure white column over one
    file) became the "light" centre at 255, every real light square turned "dark" and a perfect
    board scored 0.53.  The two square colours are the MEDIAN brightness of each parity now, so
    the chooser does not move them (the board keeps 0.97); a board that is really COVERED by a
    dialog (a block of foreign squares, a result window) still drops under 0.90.
  * **the board under a dimmed page / a dialog was never found.**  The contour and bright-mask
    passes need contrast; a board under the site's own dialog has little.  `_pattern_quads`
    scans the screen for the 8x8 alternating texture itself and `find_board` uses it when the
    normal passes found nothing - and `_phase_fix` picks the grid phase one whole square away
    when the refinement stopped on a shifted grid (the checkerboard score tells them apart).
  * **the promotion chooser was left to the player.**  The app dragged the pawn to the last
    rank and said "pick the piece".  `site_ui.chooser_cells` finds the white column and the
    glyph in every cell (an outline-of-silhouette match against four 32x32 templates: 1.0 vs
    <= 0.12 for the wrong piece) and `_promo_tick` clicks the cell of the piece the move needs.
    A glyph that does not match with confidence is NOT clicked.
  * **the puzzle "Next" button needed --puzzle-next x,y.**  `site_ui.find_next_button` finds
    it: a solid saturated-blue rounded rectangle, wider than tall, with white text inside,
    not drawn over the board.  `_puzzle_tick` uses it when no point was given.

Also in v3.20: `_frame_quiet` counts the CHANGED samples of the 1/8 grid instead of the mean
|difference| over the whole frame - a move on a 300 px board in a 1080p frame was 0.045 mean
(below the 0.15 floor) and was never seen; the periodic CNN check now also runs on a frame the
gate called "quiet".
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

from boardvlm import cv_board, live, site_ui, synth  # noqa: E402
from boardvlm.autoplay import NullMouse  # noqa: E402
from boardvlm import puzzle  # noqa: E402
from test_pipeline import ENGINE  # noqa: E402
from test_v311 import QUAD, _info, _labels, _session  # noqa: E402

FEN_PROMO = "8/2P3k1/8/8/8/8/1K6/6q1 w - - 0 1"
FEN_PROMO_E7 = "8/4P1k1/8/8/8/8/1K6/6q1 w - - 0 1"
FEN_AFTER_E4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"


# --------------------------------------------------------------------------- helpers
def _silhouettes() -> dict[str, np.ndarray]:
    """The four chooser glyph silhouettes (32x32) recorded from the RoChess screenshot."""
    path = os.path.join(HERE, "data", "rochess_chooser_sil.txt")
    with open(path, encoding="utf-8") as fh:
        rows = [ln.rstrip("\n") for ln in fh if ln.strip()]
    out: dict[str, np.ndarray] = {}
    i = 0
    while i + 32 < len(rows) + 1 and i < len(rows):
        name = rows[i].strip()
        block = rows[i + 1:i + 33]
        out[name] = np.array([[1 if ch == "#" else 0 for ch in row] for row in block], np.uint8)
        i += 33
    assert set(out) == {"q", "n", "r", "b"}, out.keys()
    return out


def _paint_chooser(warp: np.ndarray, col: int = 2, rows=(0, 1, 2, 3), size: int = 70,
                   glitch: bool = False) -> np.ndarray:
    """Draw the site's promotion chooser on a straightened board: white cells + glyphs."""
    out = warp.copy()
    sils = _silhouettes()
    h, w = out.shape[:2]
    ch, cw = h // 8, w // 8
    for r, name in zip(rows, "qnrb"):
        cell = np.full((ch, cw, 3), 255, np.uint8)
        sil = sils[name]
        big = cv2_resize(sil, size)
        m = (big > 0.5).astype(np.uint8)
        y0, x0 = (ch - size) // 2, (cw - size) // 2
        if glitch:                       # a glyph that is nobody's template
            m = m[:, ::-1].copy()
            m = np.roll(m, size // 3, axis=1)
        cell[y0:y0 + size, x0:x0 + size][m > 0] = (40, 40, 40)
        out[r * ch:(r + 1) * ch, col * cw:(col + 1) * cw] = cell
    return out


def cv2_resize(mask: np.ndarray, size: int) -> np.ndarray:
    import cv2
    return cv2.resize(mask.astype(np.float32), (size, size), interpolation=cv2.INTER_NEAREST)


def _screen_with_board(warp: np.ndarray, quad=QUAD, shape=(1080, 1920)) -> np.ndarray:
    """A full screen frame: a dark page with the straightened board at `quad`."""
    import cv2
    frame = np.full((shape[0], shape[1], 3), 24, np.uint8)
    x0, y0 = int(quad[0][0]), int(quad[0][1])
    x1, y1 = int(quad[2][0]), int(quad[2][1])
    frame[y0:y1, x0:x1] = cv2.resize(warp, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    return frame


def _board_warp(fen: str = FEN_PROMO, seed: int = 320) -> np.ndarray:
    import cv2
    rng = np.random.default_rng(seed)
    r = synth.Renderer()
    img = r.render(synth.board_to_labels(chess.Board(fen)), rng, aug=False)
    return cv_board.warp_board(img, np.array([[0, 0], [800, 0], [800, 800], [0, 800]], np.float32))


def _next_button_frame(shape=(1080, 1920), rect=(348, 400, 110, 58), text=True) -> np.ndarray:
    """A dark page with a blue rounded button (and white text strokes) at `rect`."""
    h, w = shape
    frame = np.full((h, w, 3), 30, np.uint8)
    x, y, bw, bh = rect
    frame[y:y + bh, x:x + bw] = (200, 120, 67)            # saturated blue (BGR)
    if text:
        # the white text strokes: a few short bars in the middle of the button
        tx, ty = x + bw // 4, y + bh // 2 - 3
        for k in range(0, bw // 2, 9):
            frame[ty:ty + 6, tx + k:tx + k + 5] = (255, 255, 255)
    return frame


# --------------------------------------------------------------------------- 1. checkerboard
def test_checkerboard_under_the_chooser_still_scores_a_board():
    print("\n[v3.20] the promotion chooser does not break the checkerboard score")
    warp = _board_warp()
    clean = cv_board.checkerboard_score(warp)
    with_chooser = _paint_chooser(warp)
    under = cv_board.checkerboard_score(with_chooser)
    assert clean >= 0.99, clean
    assert under >= 0.90, under
    print(f"   clean {clean:.3f}, with the chooser column {under:.3f}")

    # the page around the board (dimmed / a dialog) is not the board: a flat block of foreign
    # cells over the middle of the board must still read as "covered"
    import cv2
    covered = warp.copy()
    covered[200:600, 200:600] = 245
    sc = cv_board.checkerboard_score(covered)
    assert sc < 0.90, sc
    print(f"   a dialog over the board {sc:.3f} < 0.90 (covered)")

    # ... and the board under the chooser is still FOUND in the screenshot-like frame
    frame = _screen_with_board(with_chooser)
    det = cv_board.find_board(frame)
    assert det["score"] >= 0.90, det["score"]
    quad = det["quad"]
    assert abs(float(quad[:, 0].min()) - 100) < 12 and abs(float(quad[:, 1].min()) - 50) < 12, quad
    assert abs(float(quad[:, 0].max()) - 900) < 12 and abs(float(quad[:, 1].max()) - 850) < 12, quad
    print(f"   find_board on the frame: score {det['score']:.3f}, quad {np.round(quad, 0).tolist()}")


# --------------------------------------------------------------------------- 2. the chooser
def test_site_ui_reads_the_promotion_chooser():
    print("\n[v3.20] the promotion chooser: white column, glyphs recognised by shape")
    warp = _board_warp()
    assert site_ui.chooser_cells(warp) == [], "a plain board has no chooser"

    with_chooser = _paint_chooser(warp)
    cells = site_ui.chooser_cells(with_chooser)
    got = [(c["row"], c["col"], c["piece"]) for c in cells]
    assert got == [(0, 2, "q"), (1, 2, "n"), (2, 2, "r"), (3, 2, "b")], got
    assert all(c["score"] >= 0.75 for c in cells), [c["score"] for c in cells]
    # the centres are the cell centres of the straightened board
    assert cells[1]["center"] == (250.0, 150.0), cells[1]["center"]

    # pick_cell returns the cell of the piece the move needs, never a look-alike
    assert site_ui.pick_cell(cells, "n")["row"] == 1
    assert site_ui.pick_cell(cells, "q")["row"] == 0
    assert site_ui.pick_cell(cells, "b")["row"] == 3
    assert site_ui.pick_cell(cells, "k") is None and site_ui.pick_cell(cells, "") is None

    # the anchor: only a run that covers the promotion square is the chooser
    assert len(site_ui.chooser_cells(with_chooser, anchor=(0, 2))) == 4
    assert len(site_ui.chooser_cells(with_chooser, anchor=(2, 2))) == 4
    assert site_ui.chooser_cells(with_chooser, anchor=(5, 5)) == []

    # a glyph that matches no template is NOT guessed
    glitched = _paint_chooser(warp, glitch=True)
    bad = site_ui.chooser_cells(glitched)
    assert len(bad) == 4, bad
    assert all(c["piece"] is None or c["score"] < 0.75 for c in bad), [(c["piece"], c["score"]) for c in bad]
    assert site_ui.pick_cell(bad, "q") is None or site_ui.pick_cell(bad, "q").get("piece") == "q"
    print("   q n r b read back with score >= 0.75; a glitched glyph is not guessed")


# --------------------------------------------------------------------------- 3. promo tick
def _promo_click_setup(mouse, want="n", **kw):
    warp = _paint_chooser(_board_warp())
    frame = _screen_with_board(warp)
    sess = _session(frame, play=True, play_mouse=mouse, play_depth=12, play_delay_ms=0,
                    premove=False, auto_budget_ms=1, **kw)
    sess.board = chess.Board(FEN_PROMO)
    sess.tracker.board = sess.board.copy()
    sess.quad = QUAD
    sess.origin = (0, 0)
    sess.flipped = False
    sess._start_engine_worker = lambda board, status="": None
    logs: list[str] = []
    sess.log = lambda msg, *a: logs.append(str(msg))
    sess._promo_need = {"want": want, "at": time.time(), "last": 0.0, "tries": 0}
    warp_now = cv_board.warp_board(frame, QUAD)
    return sess, logs, warp_now


def test_promo_tick_clicks_the_piece_the_move_needs():
    print("\n[v3.20] the promotion chooser: the wanted piece is clicked, the others are not")
    mouse = NullMouse()
    sess, logs, warp = _promo_click_setup(mouse, want="n")
    try:
        handled = sess._promo_tick(warp)
        assert handled is True
        assert mouse.events[:1] == [("move", 350, 200)], mouse.events[:3]   # cell (1,2) -> centre
        assert mouse.events[-1] == ("up",), mouse.events
        assert sess.stats["promo_picks"] == 1, sess.stats

        # one attempt per PROMO_PICK_EVERY_S
        n = len(mouse.events)
        assert sess._promo_tick(warp) is True
        assert len(mouse.events) == n, "no second click inside the cooldown"

        # the chooser is gone after the pick: the need is cleared
        clean = cv_board.warp_board(_screen_with_board(_board_warp()), QUAD)
        sess._promo_need["last"] = 0.0
        assert sess._promo_tick(clean) is False
        assert sess._promo_need is None
    finally:
        sess.close()

    # the piece is not recognised: nothing is clicked and the log says so
    mouse2 = NullMouse()
    sess2, logs2, _ = _promo_click_setup(mouse2, want="q")
    try:
        glitched = _paint_chooser(_board_warp(), glitch=True)
        warp2 = cv_board.warp_board(_screen_with_board(glitched), QUAD)
        assert sess2._promo_tick(warp2) is True          # handled: waits, does not fall through
        assert mouse2.events == [], mouse2.events
        assert any("pick the piece yourself" in m for m in logs2), logs2[-2:]
    finally:
        sess2.close()

    # the need expires: the chooser never appeared
    sess3, _logs3, _w = _promo_click_setup(NullMouse(), want="q")
    try:
        sess3._promo_need["at"] = time.time() - 60.0
        assert sess3._promo_tick(_w) is False
        assert sess3._promo_need is None
    finally:
        sess3.close()
    print("   cell (1,2) of the warp -> screen (350,200); no click on an unreadable glyph")


def test_promotion_drag_remembers_the_wanted_piece():
    print("\n[v3.20] the promotion drag records the piece the chooser must pick")
    rng = np.random.default_rng(320)
    r = synth.Renderer()
    b = chess.Board(FEN_PROMO_E7)
    mouse = NullMouse()
    sess = _session(r.render(_labels(b), rng, aug=False), play=True, play_mouse=mouse,
                    play_depth=12, play_delay_ms=0, premove=False, auto_budget_ms=1)
    try:
        sess.board = b.copy()
        sess.tracker.board = b.copy()
        sess.quad = QUAD
        sess.origin = (0, 0)
        sess.flipped = False
        sess._start_engine_worker = lambda board, status="": None
        sess.gen = 1
        sess.q.put(("engine", 1, (b.copy(), _info(14, ["e7e8n", "e1e2"], mpv=1))))
        sess._drain()
        assert sess._promo_need is None
        sess._play_move()
        assert sess._promo_need is not None, "a promotion drag opens the chooser"
        assert sess._promo_need["want"] == "n", sess._promo_need
        assert sess._promo_need["tries"] == 0
        # the drag itself went to e8, not to a square of the chooser
        assert [e for e in mouse.events if e[0] == "down"], mouse.events[:4]
    finally:
        sess.close()
    print("   e7e8n dragged: _promo_need want='n' waits for the chooser")


# --------------------------------------------------------------------------- 4. Next button
def test_find_next_button():
    print("\n[v3.20] the puzzle Next button: a solid blue rounded rectangle with white text")
    frame = _next_button_frame()
    btn = site_ui.find_next_button(frame)
    assert btn is not None
    assert btn["center"] == (403.0, 429.0), btn["center"]
    assert btn["rect"] == (348, 400, 458, 458), btn["rect"]

    # a blue board square is not a button (1:1, no text)
    sq = np.full((1080, 1920, 3), 30, np.uint8)
    sq[200:322, 500:622] = (153, 114, 75)
    assert site_ui.find_next_button(sq) is None

    # a button drawn over the board is not the panel's button
    over = _next_button_frame(rect=(600, 300, 110, 58))
    assert site_ui.find_next_button(over) is not None
    quad = np.array([[500, 100], [1500, 100], [1500, 900], [500, 900]], np.float32)
    assert site_ui.find_next_button(over, board_quad=quad) is None

    # a ring (not filled) / a dark rectangle without white text is not a button
    ring = np.full((1080, 1920, 3), 30, np.uint8)
    ring[400:458, 348:458] = (200, 120, 67)
    ring[406:452, 354:452] = (30, 30, 30)
    assert site_ui.find_next_button(ring) is None
    no_text = _next_button_frame(text=False)
    assert site_ui.find_next_button(no_text) is None
    print("   found at (403, 429); a square, a ring, a no-text box and a button over the board are not")


def test_puzzle_next_is_found_on_the_screen_and_clicked():
    print("\n[v3.20] no --puzzle-next given: the button is found on the screen and clicked")
    mouse = NullMouse()
    frame = _next_button_frame()
    quad_r = np.array([[600, 50], [1400, 50], [1400, 850], [600, 850]], np.float32)
    sess = _session(frame, puzzle_mode="on", puzzle_next=None, play_mouse=mouse)
    try:
        sess.board = chess.Board(FEN_AFTER_E4)          # our move was played: he is to move
        sess.tracker.board = sess.board.copy()
        sess.quad = quad_r                              # the board is to the right of the button
        sess.origin = (0, 0)
        sess._board_changed_at = time.time() - 5.0       # the puzzle has been silent
        sess._puzzle_tick()
        assert mouse.events[:1] == [("move", 403, 429)], mouse.events[:3]
        assert mouse.events[-1] == ("up",), mouse.events
        assert sess.stats["puzzle_next_clicks"] == 1, sess.stats

        # the grab origin is added: the same screen frame in a region at (10, 20)
        mouse2 = NullMouse()
        sess2 = _session(frame, puzzle_mode="on", puzzle_next=None, play_mouse=mouse2)
        sess2.board = chess.Board(FEN_AFTER_E4)
        sess2.tracker.board = sess2.board.copy()
        sess2.quad = quad_r
        sess2.origin = (10, 20)
        sess2._board_changed_at = time.time() - 5.0
        sess2._puzzle_tick()
        assert mouse2.events[:1] == [("move", 413, 449)], mouse2.events[:3]
        sess2.close()
    finally:
        sess.close()

    # no button on the screen: nothing is clicked (chess.com / lichess load the next puzzle)
    mouse3 = NullMouse()
    sess3 = _session(np.full((1080, 1920, 3), 30, np.uint8), puzzle_mode="on",
                     puzzle_next=None, play_mouse=mouse3)
    try:
        sess3.board = chess.Board(FEN_AFTER_E4)
        sess3.tracker.board = sess3.board.copy()
        sess3._board_changed_at = time.time() - 5.0
        sess3._puzzle_tick()
        assert mouse3.events == [], mouse3.events
    finally:
        sess3.close()
    print("   clicked at the button's centre; the region origin is added; no button -> no click")


# --------------------------------------------------------------------------- 5. frame quiet
def test_frame_quiet_sees_a_move_on_a_small_board():
    print("\n[v3.20] a move on a 300 px board in a 1080p frame is a change")
    rng = np.random.default_rng(320)
    r = synth.Renderer()
    b1 = chess.Board()
    b1.push_uci("e2e4")
    b2 = b1.copy()
    b2.push_uci("e7e5")
    f1 = r.render(synth.board_to_labels(b1), rng, aug=False)
    f2 = r.render(synth.board_to_labels(b2), rng, aug=False)
    import cv2
    s1 = np.zeros((1080, 1920, 3), np.uint8)
    s2 = s1.copy()
    s1[400:700, 700:1000] = cv2.resize(f1, (300, 300), interpolation=cv2.INTER_AREA)
    s2[400:700, 700:1000] = cv2.resize(f2, (300, 300), interpolation=cv2.INTER_AREA)
    assert live.LiveSession._frame_quiet(s1, s2) is False, "a piece moved: not quiet"

    # a cursor (a few bright pixels) is still the same picture
    cur = s1.copy()
    cur[500:508, 800:808] = 255
    assert live.LiveSession._frame_quiet(s1, cur) is True, "a cursor is not a change"
    print("   small-board move -> a change; a cursor -> the same picture")


def _main() -> int:
    test_checkerboard_under_the_chooser_still_scores_a_board()
    test_site_ui_reads_the_promotion_chooser()
    test_promo_tick_clicks_the_piece_the_move_needs()
    test_promotion_drag_remembers_the_wanted_piece()
    test_find_next_button()
    test_puzzle_next_is_found_on_the_screen_and_clicked()
    test_frame_quiet_sees_a_move_on_a_small_board()
    print("\nV3.20 TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
