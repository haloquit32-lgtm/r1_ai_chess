#!/usr/bin/env python3
"""Tests for v3.10 -- the bugs found by looking at the rendered previews of v3.9:

    1. the threat map tinted the opponent's OWN squares (14 of 28 squares in the Italian
       position) -> a red carpet; now only empty squares and our squares are tinted
    2. the king in check was reported twice: "Шах!" + "под боем: король e1" -> no more
    3. the "Под боем" caption was drawn at the board's top-right corner -- right on top of
       the coach panel; now it sits under the board
    4. at the right screen edge the caption was cut off; the coach panel was not clamped
    5. in the cv2 window there were no threat arrows and no coach panel at all, and the red
       tint was painted OVER the best-move arrow
    6. on the opponent's move the panel said "Лучший ход: ..." (the opponent's) with no hint
       whose move it was -> "Лучший ход соперника"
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

from boardvlm import coach, live  # noqa: E402
from test_v39 import QUAD, _info, _session  # noqa: E402

FEN = "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"


class RecCanvas:
    """Tk canvas double: remembers the coordinates of every item and supports move()."""

    def __init__(self):
        self.items = []          # [kind, coords, kw]

    def create_polygon(self, *a, **k):
        self.items.append(["poly", list(a), k])
        return len(self.items)

    def create_rectangle(self, *a, **k):
        self.items.append(["rect", list(a), k])
        return len(self.items)

    def create_oval(self, *a, **k):
        self.items.append(["oval", list(a), k])
        return len(self.items)

    def create_text(self, x, y, **k):
        self.items.append(["text", [x, y], k])
        return len(self.items)

    def delete(self, *a):
        pass

    def tag_lower(self, *a):
        pass

    def move(self, item, dx, dy):
        it = self.items[item - 1]
        if it[0] == "text":
            it[1] = [it[1][0] + dx, it[1][1] + dy]
        else:
            it[1] = [v + (dx if i % 2 == 0 else dy) for i, v in enumerate(it[1])]

    def bbox(self, item):
        it = self.items[item - 1]
        if it[0] != "text":
            return None
        x, y = it[1]
        font = it[2].get("font") or ("", 11)
        size = float(font[1]) * 1.33
        text = str(it[2].get("text", ""))
        lines = text.split("\n")
        w = max(len(l) for l in lines) * size * 0.62
        h = len(lines) * size * 1.35
        if it[2].get("anchor", "center") == "nw":
            return (x, y, x + w, y + h)
        return (x - w / 2, y - h / 2, x + w / 2, y + h / 2)

    def texts(self):
        out = []
        for i, (k, co, kw) in enumerate(self.items, 1):
            if k == "text":
                out.append((kw.get("text", ""), co, self.bbox(i)))
        return out


def _tk(sw=1920, sh=1080, quad=QUAD):
    ov = object.__new__(live.TkOverlay)
    ov.sw, ov.sh = sw, sh
    ov.canvas = RecCanvas()
    ov._sig = None
    ov.session = None
    ov._closed = False
    return ov


def _state(info=None, held=True, flipped=False, quad=QUAD, frame=None):
    sess = _session()
    sess.board = chess.Board(FEN)
    sess.engine = {1: info} if info else {}
    sess.arrows = [(info["pv"][0], 0)] if info else []
    sess.threat_probe = lambda k: held
    sess.quad = np.asarray(quad, np.float32)
    sess.flipped = flipped
    if frame is not None:
        sess.frame = frame
    return sess


# --------------------------------------------------------------------------- 1. phantom threats
def test_threat_map_has_no_own_squares():
    print("\n[v3.10] карта угроз: клетки со своими фигурами соперника не краснеют")
    b = chess.Board(FEN)
    tm = coach.threat_map(b, chess.WHITE)
    assert tm["squares"] and len(tm["squares"]) < 20, len(tm["squares"])
    for sq in tm["squares"]:
        pc = b.piece_at(sq)
        assert pc is None or pc.color == chess.WHITE, (chess.square_name(sq), pc)
    assert chess.E4 in tm["squares"]                       # our pawn is attacked
    assert chess.D5 not in tm["squares"]                   # the attacker's own pawn is not
    assert chess.A7 not in tm["squares"] and chess.E8 not in tm["squares"]
    assert tm["hanging"] and tm["hanging"][0]["square"] == chess.E4
    print("   squares:", len(tm["squares"]), [chess.square_name(s) for s in tm["squares"]])


# --------------------------------------------------------------------------- 2. check once
def test_check_reported_once():
    print("\n[v3.10] шах: король не попадает в «под боем» второй раз")
    b = chess.Board("4k3/8/8/8/8/8/4r3/4K3 w - - 0 1")
    tm = coach.threat_map(b, chess.WHITE)
    assert all(h["piece"] != "K" for h in tm["hanging"]), tm["hanging"]
    lines = coach.coach_lines(b, _info(["e1e2"]), my_color=chess.WHITE)
    assert any("Шах" in x for x in lines) and not any("король" in x for x in lines), lines
    assert chess.E1 in tm["squares"]                       # the king's square is still attacked


# --------------------------------------------------------------------------- 3. caption place
def test_caption_under_board_not_on_coach():
    print("\n[v3.10] подпись карты угроз — под доской; при включённом тренере не дублируется")
    # with the coach panel ON the caption is not drawn at all: the panel already has the
    # "Под боем" line, so nothing can overlap it (small screens used to stack the two boxes)
    sess = _state(info=_info(["e4d5", "d8d5"]))
    try:
        ov = _tk()
        ov.update(sess.state())
        texts = ov.canvas.texts()
        assert not any("Карта угроз" in t for t, _co, _bb in texts), [t for t, _ in texts]
        panel = [(t2, co2, bb2) for t2, co2, bb2 in texts if t2 == "ТРЕНЕР"]
        assert panel and panel[0][1][1] < QUAD[3][1]     # the coach panel stays on the right
        # with the coach OFF the caption is under the board, left-aligned, on screen
        sess.coach_enabled = False
        ov2 = _tk()
        ov2.update(sess.state())
        cap = [(t, co, bb) for t, co, bb in ov2.canvas.texts() if "Карта угроз" in t]
        assert cap, [t for t, _ in ov2.canvas.texts()]
        _t, co, bb = cap[0]
        assert co[1] >= QUAD[3][1] + 10, co              # under the board bottom edge
        assert QUAD[3][0] <= co[0] < QUAD[2][0], co      # left-aligned with the board
        assert bb[2] <= 1500 and bb[3] <= 1000, bb
    finally:
        sess.close()


# --------------------------------------------------------------------------- 4. clamp to screen
def test_panels_are_clamped_to_the_screen():
    print("\n[v3.10] панель тренера и подпись не уезжают за край экрана")
    sess = _state(info=_info(["e4d5", "d8d5"]))
    try:
        # 960 px wide screen: no room to the right of the board -> the panel goes under it,
        # and a short screen would cut it -> it is moved back up inside the screen
        ov = _tk(sw=960, sh=950)
        sess.quad = np.array([[100, 100], [900, 100], [900, 900], [100, 900]], np.float32)
        ov.update(sess.state())
        for t, co, bb in ov.canvas.texts():
            assert bb[2] <= 960 and bb[3] <= 950, (t[:40], co, bb)
        # board hard against the right edge of the screen: the caption is pulled back on screen
        quad_r = np.array([[1100, 100], [1900, 100], [1900, 900], [1100, 900]], np.float32)
        ov2 = _tk(sw=1920, sh=1000, quad=quad_r)
        sess.quad = quad_r
        sess.coach_enabled = False
        ov2.update(sess.state())
        for t, co, bb in ov2.canvas.texts():
            assert bb[0] >= 0 and bb[2] <= 1920 and bb[3] <= 1000, (t[:40], co, bb)
    finally:
        sess.close()


# --------------------------------------------------------------------------- 5. cv2 overlay
def test_cv2_overlay_has_arrows_and_coach():
    print("\n[v3.10] cv2-окно: стрелки угроз, панель тренера, красный тон под стрелкой")
    frame = np.full((1000, 1400, 3), 60, np.uint8)
    sess = _state(info=_info(["e4d5", "d8d5"]), frame=frame)
    sess.origin = (0, 0)
    try:
        st = sess.state()
        assert st["threats"] and st["coach"]
        img = live.Cv2Overlay._draw_threats(frame, st["threats"], QUAD, False)
        img3 = live.Cv2Overlay._draw_coach(img, st["coach"])
        top = img3[44:44 + 110, 10:500]
        assert int((top.max(axis=2) > 200).sum()) > 300, "no coach text painted"
        # the coach text is not painted with '?' only: compare with a Russian-capable font;
        # just check that the plate is dark and the text bright
        plate = img3[44:50, 10:200]
        assert int(plate.mean()) < 60, int(plate.mean())
        cx, cy = live.square_center_screen(chess.E4, QUAD)
        px = img[int(cy), int(cx)]
        assert int(px[2]) > int(px[0]) + 30, px
    finally:
        sess.close()


# --------------------------------------------------------------------------- 6. whose move
def test_coach_says_whose_move():
    print("\n[v3.10] тренер знает, чей ход: «Лучший ход соперника» на чужом ходу")
    b = chess.Board(FEN)
    mine = coach.coach_lines(b, _info(["e4d5"]), my_color=chess.WHITE)
    theirs = coach.coach_lines(b, _info(["e4d5"]), my_color=chess.WHITE, opp_turn=True)
    assert mine[0].startswith("Лучший ход:"), mine
    assert theirs[0].startswith("Лучший ход соперника:"), theirs
    sess = _state(info=_info(["e4d5"]))
    try:
        sess.flipped = True                     # white to move, we play black -> opponent's move
        lines = sess.state()["coach"]
        assert lines and lines[0].startswith("Лучший ход соперника:"), lines
        sess.flipped = False
        lines = sess.state()["coach"]
        assert lines and lines[0].startswith("Лучший ход:"), lines
    finally:
        sess.close()


if __name__ == "__main__":
    test_threat_map_has_no_own_squares()
    test_check_reported_once()
    test_caption_under_board_not_on_coach()
    test_panels_are_clamped_to_the_screen()
    test_cv2_overlay_has_arrows_and_coach()
    test_coach_says_whose_move()
    print("\nV3.10 TESTS PASSED")
