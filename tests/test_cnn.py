#!/usr/bin/env python3
"""Tests for the local CNN board reader (no VLM server, no screen)."""
from __future__ import annotations

import os
import sys
import time

import chess
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from boardvlm import cv_board, synth  # noqa: E402
from boardvlm.cnn_vision import CnnVision  # noqa: E402

sys.path.insert(0, HERE)
from test_pipeline import ENGINE  # noqa: E402

REAL = os.path.join(HERE, "data", "chesscom_start.jpg")
START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"


def test_real_screenshot():
    print("\n[cnn] the user's own screenshot (real theme)")
    if not os.path.isfile(REAL):
        print("   skipped: tests/data/chesscom_start.jpg is missing")
        return
    img = cv_board.imread(REAL)
    det = cv_board.find_board(img)
    v = CnnVision()
    t = time.time()
    placement, conf = v.read_fen(det["warped"])
    ms = (time.time() - t) * 1000
    print(f"   score={det['score']:.2f}  {placement}  conf={conf:.3f}  {ms:.1f} ms")
    assert placement == START, placement
    assert ms < 100, ms
    # the board may be 300-800 px wide on screen: the warp blows it up to 800
    for scale in (0.85, 0.7, 0.6, 0.5):
        small = cv2.resize(img, (int(img.shape[1] * scale), int(img.shape[0] * scale)),
                           interpolation=cv2.INTER_AREA)
        det = cv_board.find_board(small)
        got, _ = v.read_fen(det["warped"])
        print(f"   scale {scale}: {got}")
        assert got == START, (scale, got)


def test_highlights_and_arrows():
    print("\n[cnn] highlights / dots / arrows / cursor on the board do not confuse it")
    img = cv_board.imread(REAL)
    w = cv_board.find_board(img)["warped"]
    v = CnnVision()
    t = w.copy()
    for r, c in ((4, 4), (6, 4)):
        cell = t[r * 100:(r + 1) * 100, c * 100:(c + 1) * 100]
        t[r * 100:(r + 1) * 100, c * 100:(c + 1) * 100] = (0.55 * cell + 0.45 * np.array([0, 199, 155])).astype(np.uint8)
    assert v.read_fen(t)[0] == START
    t = w.copy()
    layer = w.copy()
    cv2.arrowedLine(layer, (450, 650), (450, 450), (60, 200, 60), 9, cv2.LINE_AA, tipLength=0.25)
    cv2.circle(layer, (450, 450), 16, (60, 60, 60), -1, cv2.LINE_AA)
    t = (0.65 * t + 0.35 * layer).astype(np.uint8)        # arrows on chess sites are translucent
    assert v.read_fen(t)[0] == START
    print("   ok")


def test_synthetic_positions():
    print("\n[cnn] 24 unseen synthetic positions (random games, same theme)")
    v = CnnVision(flip_detect=False)
    rng = np.random.default_rng(7)
    r = synth.Renderer()
    bad = 0
    for _ in range(24):
        lab = synth.random_labels(rng)
        img = r.render(lab, rng, aug=False)      # same theme, clean board
        pred, _ = v.read_labels(img)
        bad += int((pred != lab).sum())
    print(f"   wrong squares: {bad} / {24 * 64}")
    assert bad == 0


def test_synthetic_augmented():
    """v3.0: random theme, another piece set, arrows, JPEG / blur - recognition must hold."""
    print("\n[cnn] 24 unseen boards after v3.0 augmentations (theme, piece set, arrows, photo)")
    v = CnnVision(flip_detect=False)
    rng = np.random.default_rng(7)
    r = synth.Renderer()
    right = total = 0
    for _ in range(24):
        lab = synth.random_labels(rng)
        img = r.render(lab, rng)                 # aug=True
        pred, _ = v.read_labels(img)
        right += int((pred == lab).sum())
        total += lab.size
    acc = right / total
    print(f"   right squares: {acc:.4f}  (threshold 0.97)")
    assert acc >= 0.97, acc


def test_speed():
    print("\n[cnn] speed: one full board through the network")
    v = CnnVision()
    img = cv_board.imread(REAL)
    w = cv_board.find_board(img)["warped"]
    v.read_fen(w)
    t = time.time()
    n = 5
    for _ in range(n):
        v.read_fen(w)
    ms = (time.time() - t) / n * 1000
    print(f"   {ms:.1f} ms per board")
    assert ms < 60, ms


def test_live_session():
    print("\n[cnn] live session: screen frames -> CNN -> Stockfish -> arrows")
    import chess
    from boardvlm import live

    class Rec:
        def __init__(self):
            self.states = []
            self.closed = False

        def update(self, st):
            self.states.append(dict(st))

        def close(self):
            self.closed = True

    rng = np.random.default_rng(11)
    r = synth.Renderer()
    b = chess.Board()
    frames = []
    for mv in ("e4", "e5", "Nf3", "Nc6"):
        b.push_san(mv)
        board_img = r.render(synth.board_to_labels(b), rng, aug=False)
        canvas = np.full((900, 1000, 3), 40, np.uint8)       # a dark "browser window"
        canvas[50:850, 100:900] = board_img
        frames.append(canvas)

    grabber = live.SequenceGrabber(frames)
    overlay = Rec()
    sess = live.LiveSession(grabber, CnnVision(), ENGINE, tiles=1, multipv=1, movetime_ms=250,
                            poll_ms=10, overlay=overlay, log=lambda *a: None)
    try:
        for i in range(len(frames) + 1):                     # last frame repeats -> "unchanged"
            sess.step()
            sess.wait_idle(30)
            if sess.board is not None:
                print(f"   frame {i}: {sess.board.board_fen()}  arrows={sess.arrows}")
        assert sess.board is not None and sess.board.board_fen() == b.board_fen(), sess.board.fen()
        assert sess.arrows and overlay.states and overlay.states[-1]["arrows"], "no arrows drawn"
        print(f"   final: {sess.board.fen()}  arrows={[u for u, _ in sess.arrows]}  "
              f"local_moves={sess.stats['local_moves']}")
    finally:
        sess.close()


def _tint(img, squares, a=0.4):
    """Chess-site style last-move highlight: translucent tint on the from/to squares."""
    out = img.astype(np.float32).copy()
    for sq in squares:
        f, rk = chess.square_file(sq), chess.square_rank(sq)
        row, col = 7 - rk, f
        cell = out[row * 100:(row + 1) * 100, col * 100:(col + 1) * 100]
        out[row * 100:(row + 1) * 100, col * 100:(col + 1) * 100] = (
            (1 - a) * cell + a * np.array([0, 199, 155]))
    return out.astype(np.uint8)


def test_flipped_board_live():
    print("\n[cnn] flipped board (black at the bottom): arrows mirrored back, side to move alternates")
    from boardvlm import live

    class Rec:
        def update(self, st):
            pass

        def close(self):
            pass

    rng = np.random.default_rng(11)
    r = synth.Renderer()
    b = chess.Board()
    frames = []

    def snap():
        lab = synth.board_to_labels(b)
        img = r.render(lab[::-1, ::-1].copy(), rng, aug=False)   # the site shows the board rotated 180
        c = np.full((900, 1000, 3), 40, np.uint8)
        c[50:850, 100:900] = img
        return c

    frames.append(snap())
    for mv in ("e4", "e5", "Nf3", "Nc6"):
        b.push_san(mv)
        frames.append(snap())

    sess = live.LiveSession(live.SequenceGrabber(frames), CnnVision(), ENGINE, tiles=1, multipv=1,
                            movetime_ms=200, poll_ms=10, overlay=Rec(), log=lambda *a: None)
    b = chess.Board()
    try:
        for i, f in enumerate(frames):
            sess.step()
            sess.wait_idle(30)
            if i > 0:
                b.push_san(("e4", "e5", "Nf3", "Nc6")[i - 1])
            assert sess.flipped, "flipped board not detected"
            assert sess.board is not None and sess.board.board_fen() == b.board_fen(), \
                (i, sess.board.fen() if sess.board else None)
            assert sess.board.turn == b.turn, (i, "wrong side to move")
        assert sess.stats["local_moves"] == len(frames) - 1, sess.stats["local_moves"]
        print(f"   flipped=True, turns ok, local_moves={sess.stats['local_moves']}")
    finally:
        sess.close()

    # geometry: an arrow for a move on a flipped board lands where the 180-rotated move would be
    quad = np.array([[100, 50], [900, 50], [900, 850], [100, 850]], np.float32)
    for uci, rot in (("e2e4", "d7d5"), ("g1f3", "b8c6")):
        assert live.arrow_points_screen(uci, quad, flipped=True) == \
            live.arrow_points_screen(rot, quad, flipped=False), uci
    print("   flipped arrow geometry == 180-rotated squares")


def test_flip_midgame():
    print("\n[cnn] board flipped mid-game (same position shown rotated 180): orientation follows")
    rng = np.random.default_rng(5)
    r = synth.Renderer()
    v = CnnVision()
    b = chess.Board()
    for mv in ("e4", "e5", "Nf3"):
        b.push_san(mv)
        v.read_fen(r.render(synth.board_to_labels(b), rng, aug=False))
    assert not v.last_flipped
    img = r.render(synth.board_to_labels(b)[::-1, ::-1].copy(), rng, aug=False)   # "flip board" clicked
    pl, _ = v.read_fen(img)
    assert pl == b.board_fen() and v.last_flipped, (pl, v.last_flipped)
    b.push_san("Nc6")                                                             # next move, still flipped
    pl, _ = v.read_fen(r.render(synth.board_to_labels(b)[::-1, ::-1].copy(), rng, aug=False))
    assert pl == b.board_fen() and v.last_flipped
    print("   toggle detected, position still read correctly")


def test_turn_from_highlight():
    print("\n[cnn] side to move from the last-move highlight")
    from boardvlm import cv_board

    rng = np.random.default_rng(3)
    r = synth.Renderer()
    v = CnnVision()
    b = chess.Board()
    m = b.push_san("e4")
    img = _tint(r.render(synth.board_to_labels(b), rng, aug=False), [m.from_square, m.to_square])
    assert sorted(cv_board.highlight_squares(img)) == sorted([(6, 4), (4, 4)]), cv_board.highlight_squares(img)
    pl, _ = v.read_fen(img)
    assert pl == b.board_fen() and v.last_turn == "b", (pl, v.last_turn)
    m = b.push_san("e5")
    img = _tint(r.render(synth.board_to_labels(b), rng, aug=False), [m.from_square, m.to_square])
    pl, _ = v.read_fen(img)
    assert pl == b.board_fen() and v.last_turn == "w", v.last_turn
    # a board without a highlight: no guess
    v.read_fen(r.render(synth.board_to_labels(b), rng, aug=False))
    assert v.last_turn is None
    # flipped screen + highlight: the turn is read in the screen orientation, not the rotated one
    lab = synth.board_to_labels(b)
    rot = lambda sq: chess.square(7 - chess.square_file(sq), 7 - chess.square_rank(sq))
    img = _tint(r.render(lab[::-1, ::-1].copy(), rng, aug=False), [rot(m.from_square), rot(m.to_square)])
    pl, _ = v.read_fen(img)
    assert pl == b.board_fen() and v.last_turn == "w" and v.last_flipped, (v.last_turn, v.last_flipped)
    print("   highlight -> turn ok (normal and flipped)")


def test_turn_self_correction():
    print("\n[cnn] wrong side to move (no highlight at the first frame) is fixed on the next move")
    import chess
    from boardvlm import live
    from boardvlm.live import BoardTracker

    # the first frame was read right after White's e4, the app guesses White to move (wrong)
    b = chess.Board()
    b.push_san("e4")
    guessed = b.copy()
    guessed.turn = chess.WHITE
    t = BoardTracker()
    t.update(guessed)
    after = chess.Board()
    after.push_san("e4")
    after.push_san("e5")
    board, status = t.update(after)
    print(f"   tracker: {status}")
    assert board.board_fen() == after.board_fen() and board.turn == after.turn, status
    assert "corrected" in status or "move e5" in status

    # and the local (no CNN) path does the same
    class Rec:
        def update(self, st):
            pass

        def close(self):
            pass

    rng = np.random.default_rng(11)
    r = synth.Renderer()
    frames = []

    def snap(bb):
        img = r.render(synth.board_to_labels(bb), rng, aug=False)
        c = np.full((900, 1000, 3), 40, np.uint8)
        c[50:850, 100:900] = img
        return c

    b = chess.Board()
    b.push_san("e4")                  # first frame: no highlight -> White to move is a guess
    frames.append(snap(b))
    b.push_san("e5")
    frames.append(snap(b))
    sess = live.LiveSession(live.SequenceGrabber(frames), CnnVision(), ENGINE, tiles=1, multipv=1,
                            movetime_ms=100, poll_ms=10, overlay=Rec(), log=lambda *a: None)
    try:
        sess.step()
        sess.wait_idle(20)
        assert sess.board.turn == chess.WHITE, "first frame guesses White (documented fallback)"
        sess.step()
        sess.wait_idle(20)
        assert sess.board.board_fen() == b.board_fen() and sess.board.turn == chess.WHITE
        assert sess.stats["local_moves"] == 1, sess.stats
        print("   local path: move e5 found with the corrected side to move")
    finally:
        sess.close()




def test_arrow_stability():
    print("\n[cnn] arrows: a new depth is published only as a complete MultiPV set (no mixing)")
    from boardvlm import live

    class Rec:
        def update(self, st):
            pass

        def close(self):
            pass

    sess = live.LiveSession(live.SequenceGrabber([np.zeros((64, 64, 3), np.uint8)]), CnnVision(),
                            ENGINE, tiles=1, multipv=2, movetime_ms=100, poll_ms=10,
                            overlay=Rec(), log=lambda *a: None)
    b = chess.Board()

    def info(mpv, depth, pv):
        return {"multipv": mpv, "depth": depth, "pv": pv, "score_kind": "cp", "score": 20}

    try:
        sess.q.put(("engine", sess.gen, (b, info(1, 10, ["e2e4", "e7e5"]))))
        sess._drain()
        assert sess.arrows == [], "half a set must not be shown"
        sess.q.put(("engine", sess.gen, (b, info(2, 10, ["d2d4", "d7d5"]))))
        sess._drain()
        assert sess.arrows == [("e2e4", 0), ("d2d4", 1)], sess.arrows
        # a new depth started: only pv1 arrived -> the old complete set stays on screen
        sess.q.put(("engine", sess.gen, (b, info(1, 11, ["g1f3"]))))
        sess._drain()
        assert sess.arrows == [("e2e4", 0), ("d2d4", 1)], sess.arrows
        sess.q.put(("engine", sess.gen, (b, info(2, 11, ["e2e4"]))))
        sess._drain()
        assert sess.arrows == [("g1f3", 0), ("e2e4", 1)], sess.arrows
        # a leftover line of an older depth is ignored
        sess.q.put(("engine", sess.gen, (b, info(1, 9, ["a2a3"]))))
        sess._drain()
        assert sess.arrows == [("g1f3", 0), ("e2e4", 1)], sess.arrows
        print("   depth-complete sets, no mixing")
    finally:
        sess.close()


def test_no_reaction_while_dragging():
    print("\n[cnn] a dragged piece (picture keeps changing) is not analysed until it settles")
    from boardvlm import live

    class Rec:
        def update(self, st):
            pass

        def close(self):
            pass

    rng = np.random.default_rng(11)
    r = synth.Renderer()
    b = chess.Board()

    def snap(labels):
        c = np.full((900, 1000, 3), 40, np.uint8)
        c[50:850, 100:900] = r.render(labels, rng, aug=False)
        return c

    lab = synth.board_to_labels(b)
    start = snap(lab)
    drag = lab.copy()
    drag[6, 4] = 0                      # the e2 pawn is in the hand: its square is empty
    frames = [start, snap(drag), snap(drag), snap(drag), snap(drag)]
    sess = live.LiveSession(live.SequenceGrabber(frames), CnnVision(), ENGINE, tiles=1, multipv=1,
                            movetime_ms=100, poll_ms=10, overlay=Rec(), log=lambda *a: None,
                            settle_ms=250)
    try:
        sess.step()
        sess.wait_idle(30)
        assert sess.board.board_fen() == b.board_fen()
        n0 = sess.stats["recognitions"]
        sess.step()                     # the drag frame just appeared - must be ignored
        assert sess.stats["recognitions"] == n0, "reacted to a mid-drag picture"
        assert sess.board.board_fen() == b.board_fen(), "the dragged position was accepted"
        time.sleep(0.30)                # the picture has now been still for > settle_ms
        sess.step()
        assert sess.stats["recognitions"] == n0 + 1, "a settled change must be analysed"
        print("   mid-drag picture ignored, settled picture analysed")
    finally:
        sess.close()


def test_opponent_turn_arrows():
    print("\n[cnn] opponent's move: blue arrows and a 'status' label instead of 'your move'")
    from boardvlm import live

    class Rec:
        def update(self, st):
            pass

        def close(self):
            pass

    sess = live.LiveSession(live.SequenceGrabber([np.zeros((64, 64, 3), np.uint8)]), CnnVision(),
                            ENGINE, tiles=1, multipv=2, movetime_ms=100, poll_ms=10,
                            overlay=Rec(), log=lambda *a: None)
    try:
        sess.board = chess.Board()           # v3.3: the initial position is "not a game yet"
        sess.arrows = [("e2e4", 0), ("d2d4", 1)]
        sess.engine = {1: {"multipv": 1, "depth": 20, "pv": ["e2e4", "e7e5"],
                           "score_kind": "cp", "score": 25}}
        st = sess.state()
        assert st["in_game"] is False and st["arrows"] == [], st.get("label")
        sess.board.push_san("e4")            # a move was made -> a game is on
        sess.board.push_san("e5")            # white to move, not flipped -> my side = white
        sess.arrows = [("g1f3", 0), ("b1c3", 1)]
        sess.engine = {1: {"multipv": 1, "depth": 20, "pv": ["g1f3", "g8f6"],
                           "score_kind": "cp", "score": 25}}
        st = sess.state()
        assert st["in_game"] is True and st["opponent_turn"] is False and st["label"].startswith("your move:"), st["label"]
        assert st["arrows_hex"] == [live.ARROW_HEX[0], live.ARROW_HEX[1]]
        sess.board.push_san("Nf3")           # now it is black's move
        # v3.2: the engine dict still holds the search of the PREVIOUS position (e2e4) - that
        # is a stale pv and must not be shown as the best move; the fresh search of the new
        # position (black to move) is what the label shows
        assert "g1f3" not in sess._label() and "Nf3" not in sess._label(), sess._label()
        sess.engine = {1: {"multipv": 1, "depth": 20, "pv": ["g8f6", "d2d4"],
                           "score_kind": "cp", "score": -20}}
        st = sess.state()
        assert st["opponent_turn"] is True and st["label"].startswith("opponent:"), st["label"]
        assert st["arrows_hex"] == [live.ARROW_HEX_OPP[0], live.ARROW_HEX_OPP[1]]
        sess.my_side = "b"                   # playing black, same position: it is my move now
        st = sess.state()
        assert st["opponent_turn"] is False and st["label"].startswith("your move:"), st["label"]
        print("   labels/colours follow the side to move")
    finally:
        sess.close()




def test_rochess_real_screenshots():
    print("\n[cnn] RoChess screenshots: purple last-move highlight -> FEN + side to move")
    files = [("rochess_e4.jpg", "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR", "b", [(4, 4), (6, 4)], "e2e4"),
             ("rochess_e4_e5.jpg", "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR", "w", [(1, 4), (3, 4)], "e7e5")]
    v = CnnVision()
    assert v.has_hl_head, "the highlight head is missing from the weights"
    for name, fen, turn, hl_expect, move_expect in files:
        path = os.path.join(HERE, "data", name)
        if not os.path.isfile(path):
            print(f"   skipped: {name} is missing")
            continue
        img = cv_board.imread(path)
        det = cv_board.find_board(img)
        assert det["score"] >= 0.9, (name, det["score"])
        got, conf = v.read_fen(det["warped"])
        cells = synth.cells_from_board(det["warped"], v.size)
        _, hl = v._forward(cells)
        hl_cells = sorted(tuple(map(int, x)) for x in np.argwhere(hl.reshape(8, 8) > 0))
        print(f"   {name}: {got}  turn={v.last_turn}  move={v.last_move}  hl={hl_cells}  conf={conf:.3f}")
        assert got == fen, (name, got)
        assert v.last_turn == turn, (name, v.last_turn)
        assert hl_cells == hl_expect, (name, hl_cells)
        assert v.last_move == move_expect, (name, v.last_move)
    print("   the reader knows whose move it is on this theme")


def test_grade_colours_and_boxes():
    print("\n[cnn] square outlines: green best move, colour follows the eval drop")
    from boardvlm import live

    # v3.7: the palette is blue (the arrow style), not green/orange
    assert live.grade_colour(0) == (0x2f, 0x7d, 0xf6), "best move must be the vivid blue"
    g = [live.grade_colour(d) for d in (0, 40, 120, 250, 900)]
    # from the vivid blue to grey: red grows, blue falls; the far end is clamped (250 == 900)
    assert g[-1][0] > g[0][0] and g[-1][2] < g[0][2], g
    assert g[2][0] > g[0][0] and g[-1][2] < g[2][2], g
    assert g[3] == g[4], "the scale must saturate past the last anchor"
    mid = live.grade_colour(20.0)                # interpolated between the anchors
    assert g[0][0] < mid[0] < g[1][0], mid
    assert min(g[0][2], g[1][2]) <= mid[2] <= max(g[0][2], g[1][2]), mid
    assert live.grade_colour(0, opponent=True) == (0x46, 0xa6, 0xdd), "opponent palette: lighter blue"
    assert live.grade_colour(-50) == live.grade_colour(0), "negative delta = best move"

    class Rec:
        def update(self, st):
            pass

        def close(self):
            pass

    sess = live.LiveSession(live.SequenceGrabber([np.zeros((64, 64, 3), np.uint8)]), CnnVision(),
                            ENGINE, tiles=1, multipv=2, movetime_ms=100, poll_ms=10,
                            overlay=Rec(), log=lambda *a: None)
    try:
        sess.board = chess.Board()
        sess.board.push_san("e4")
        sess.board.push_san("e5")           # v3.3: not the initial position -> arrows are shown
        sess.arrows = [("g1f3", 0), ("b1c3", 1)]
        sess.engine = {
            1: {"multipv": 1, "depth": 20, "pv": ["g1f3", "g8f6"], "score_kind": "cp", "score": 30},
            2: {"multipv": 2, "depth": 20, "pv": ["b1c3", "g8f6"], "score_kind": "cp", "score": 5},
        }
        st = sess.state()
        b = st["boxes"]
        assert len(b) == 2 and b[0]["delta_cp"] == 0 and b[1]["delta_cp"] == 25, b
        assert b[0]["hex"] == "#2f7df6", b[0]
        assert b[1]["hex"] != b[0]["hex"], "a worse move must have a different colour"
        # smoothing: the colour drifts, then settles on the target
        sess.engine[2]["score"] = -120                 # second line drops to grey-blue (delta 150)
        target = live.rgb_to_hex(live.grade_colour(150))
        st2 = sess.state()
        assert st2["boxes"][1]["hex"] != target, "the colour should drift, not jump"
        for _ in range(40):
            st3 = sess.state()
        print(f"   best {b[0]['hex']}  second {b[1]['hex']} -> {target}")
        assert st3["boxes"][1]["hex"] == target, (st3["boxes"][1]["hex"], target)
        sess.colour_smooth = 1.0
        st4 = sess.state()
        assert st4["boxes"][1]["hex"] == target, st4["boxes"][1]

        # geometry + drawing
        img = np.zeros((800, 800, 3), np.uint8)
        quad = [[0, 0], [800, 0], [800, 800], [0, 800]]
        out = live.draw_move_boxes(img, quad, [("e2e4", (60, 190, 60), 0)])
        assert out.shape == img.shape and int(out.sum()) > 0
        # e2 is row 6, col 4 -> y 600..700, x 400..500 (outline near its border)
        assert int(out[600:700, 400:500].sum()) > 0, "from-square e2 not outlined"
        assert int(out[400:500, 400:500].sum()) > 0, "to-square e4 not outlined"
        assert int(out[0:100, 700:800].sum()) == 0, "nothing should be drawn on a8"
        # flipped board: e2 lands bottom-right ... wait: 180 deg -> e2 is row 1, col 3
        out2 = live.draw_move_boxes(img, quad, [("e2e4", (60, 190, 60), 0)], flipped=True)
        assert int(out2[100:200, 300:400].sum()) > 0, "flipped from-square e2 not outlined"
    finally:
        sess.close()
    print("   graded colours, smoothing and outline geometry ok")


def test_crash_weird_frames():
    print("\n[cnn] crash tests: garbage frames, bad input, empty board")
    from boardvlm import live
    rng = np.random.default_rng(5)
    weird = [
        np.zeros((200, 200, 3), np.uint8),
        np.full((300, 400, 3), 255, np.uint8),
        rng.integers(0, 256, (300, 300, 3), dtype=np.uint8),
        rng.integers(0, 256, (40, 17, 3), dtype=np.uint8),
        np.tile(np.linspace(0, 255, 256, dtype=np.uint8)[None, :, None], (256, 1, 3)),
        np.zeros((10, 4000, 3), np.uint8),
    ]
    for i, f in enumerate(weird):
        try:
            det = cv_board.find_board(f)
            _ = det.get("score", 0)
        except Exception as e:  # noqa: BLE001
            raise AssertionError(f"find_board crashed on weird frame {i}: {e}")
    v = CnnVision()
    # a random board: the reader must answer something, never raise
    lab, conf = v.read_labels(rng.integers(0, 256, (800, 800, 3), dtype=np.uint8))
    assert lab.shape == (8, 8)
    # a blank board: all empty
    lab, _ = v.read_labels(np.zeros((800, 800, 3), np.uint8))
    assert lab.shape == (8, 8)
    # bad moves / bad colours must not crash the drawing
    img = np.zeros((800, 800, 3), np.uint8)
    quad = [[0, 0], [800, 0], [800, 800], [0, 800]]
    live.draw_move_boxes(img, quad, [("zzzz", (1, 2, 3), 0), ("e2e4", None, 0), ("", (1, 1, 1), 1)])
    assert live.move_squares("e2e4") == (chess.E2, chess.E4) and live.move_squares("junk") is None
    assert live.grade_colour(float("nan")) == live.grade_colour(0)
    # live session fed only with garbage: no exception, no board accepted
    class Rec:
        def update(self, st):
            pass

        def close(self):
            pass

    sess = live.LiveSession(live.SequenceGrabber(weird * 2), CnnVision(), ENGINE, tiles=1, multipv=1,
                            movetime_ms=100, poll_ms=10, overlay=Rec(), log=lambda *a: None)
    try:
        for _ in range(len(weird) * 2):
            sess.step()
        assert sess.board is None, "garbage must not be recognised as a board"
    finally:
        sess.close()
    print("   weird frames handled without exceptions")




def test_fast_reaction_and_missed_move():
    print("\n[cnn] speed: reaction in ~0.2 s, and a frame skipped between two fast moves is restored")
    from boardvlm import live

    A = cv_board.imread(os.path.join(HERE, "data", "rochess_e4.jpg"))
    B = cv_board.imread(os.path.join(HERE, "data", "rochess_e4_e5.jpg"))
    dA, dB = cv_board.find_board(A), cv_board.find_board(B)
    wA, wB = dA["warped"], dB["warped"]
    h, w = wA.shape[:2]
    ch, cw = h / 8.0, w / 8.0

    def cell(img, r, c):
        return img[int(r * ch):int((r + 1) * ch), int(c * cw):int((c + 1) * cw)]

    # the initial position, assembled from the two real screenshots (no highlight on e2/e4)
    w0 = wA.copy()
    w0[6 * int(ch):7 * int(ch), 4 * int(cw):5 * int(cw)] = cell(wB, 4, 4)
    w0[4 * int(ch):5 * int(ch), 4 * int(cw):5 * int(cw)] = cell(wB, 6, 4)
    quad = dA["quad"]
    frame0 = A.copy()
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), quad)
    back = cv2.warpPerspective(w0, M, (A.shape[1], A.shape[0]))
    mask = np.zeros(A.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, quad.astype(np.int32), 255)
    frame0[mask > 0] = back[mask > 0]

    EXP = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR"

    class Rec:
        def update(self, st):
            pass

        def close(self):
            pass

    class Switch(live.BaseGrabber):
        def __init__(self, img):
            self.img = img

        def grab(self):
            return self.img

    def scenario(start, label):
        g = Switch(start)
        logs = []
        sess = live.LiveSession(g, CnnVision(), ENGINE, tiles=1, multipv=2, movetime_ms=None, poll_ms=30,
                                overlay=Rec(), log=lambda *a: logs.append(" ".join(str(x) for x in a)),
                                settle_ms=80, arrow_settle_ms=120, my_side="w")
        try:
            t0 = time.time()
            while time.time() - t0 < 6:
                sess.step()
                time.sleep(0.03)
                if sess.board is not None and sess.arrows:
                    break
            t0 = time.time()
            g.img = B
            ok = False
            while time.time() - t0 < 3:
                sess.step()
                time.sleep(0.03)
                if sess.board is not None and sess.board.board_fen() == EXP and sess.arrows:
                    ok = True
                    break
            ms = (time.time() - t0) * 1000
            print(f"   {label}: {ms:.0f} ms, position ok={ok}, {sess._label()}")
            assert ok, (label, sess.board.fen() if sess.board else None)
            assert ms < 700, f"{label}: too slow ({ms:.0f} ms)"
            return logs
        finally:
            sess.close()

    scenario(A, "one move")
    logs = scenario(frame0, "two moves at once (frame missed)")
    assert any("by highlight" in ln for ln in logs), logs[-5:]
    print("   reaction ~0.2 s; a skipped frame is restored from the highlight")


def main() -> int:
    for fn in (test_real_screenshot, test_highlights_and_arrows, test_synthetic_positions,
               test_synthetic_augmented, test_speed, test_live_session, test_flipped_board_live, test_flip_midgame,
               test_turn_from_highlight, test_turn_self_correction, test_arrow_stability,
               test_no_reaction_while_dragging, test_opponent_turn_arrows,
               test_rochess_real_screenshots, test_grade_colours_and_boxes, test_crash_weird_frames,
               test_fast_reaction_and_missed_move):
        fn()
    print("\nCNN TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
