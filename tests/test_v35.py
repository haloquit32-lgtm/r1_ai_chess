#!/usr/bin/env python3
"""Tests for v3.5 -- the glowing gradient arrows (the reference look).

    * knight moves are an L path: long leg first, rounded 90-degree bend (g1 -> g3 -> f3)
    * straight moves stay a straight path
    * the shaft tapers (thin tail -> wide head base), the head is swept back, the tail is
      translucent but visible on a dark square, there is a bloom around the arrow
    * the arrow reader still detects every arrow we draw (straight, knight L, flipped,
      several at once, crossing), and never reports the L leg as a second arrow
    * the Tk fallback draws gradient slices + the head (no alpha in Tk)
    * live --bot human draws two arrows from the policy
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
sys.path.insert(0, os.path.join(ROOT, "tools"))

from boardvlm import arrow_reader, arrow_style, live, synth  # noqa: E402

QUAD = np.array([[100, 50], [900, 50], [900, 850], [100, 850]], np.float32)
QUAD_WARP = np.array([[0, 0], [800, 0], [800, 800], [0, 800]], np.float32)


def _board_warp(seed: int = 5):
    rng = np.random.default_rng(seed)
    r = synth.Renderer()
    return r.render(synth.board_to_labels(chess.Board()), rng, aug=False)


def test_knight_l_geometry():
    print("\n[v3.5] L-shaped knight arrow: the long leg first, a rounded 90 degree corner")
    assert arrow_style.knight_bend_square(chess.G1, chess.F3) == chess.G3      # as on the reference
    assert arrow_style.knight_bend_square(chess.B1, chess.C3) == chess.B3
    assert arrow_style.knight_bend_square(chess.A1, chess.C2) == chess.C1      # the long leg along the rank
    assert arrow_style.knight_bend_square(chess.E2, chess.E4) is None          # not a knight
    assert arrow_style.knight_bend_square(chess.E2, chess.E3) is None
    assert arrow_style.knight_bend_square(chess.A1, chess.H8) is None

    p = arrow_style.arrow_path_screen("g1f3", QUAD_WARP)
    assert len(p) == 3, p
    assert p[0] == (650.0, 750.0) and p[1] == (650.0, 550.0) and p[2] == (550.0, 550.0), p
    assert len(arrow_style.arrow_path_screen("e2e4", QUAD_WARP)) == 2
    # flipped board: the same squares, rotated 180
    pf = arrow_style.arrow_path_screen("g1f3", QUAD_WARP, flipped=True)
    assert pf[0] == (150.0, 50.0) and pf[2] == (250.0, 250.0), pf
    # anchors override the ends (used when the arrow is pinned to the piece centres)
    pa = arrow_style.arrow_path_screen("e2e4", QUAD_WARP, anchors=((450.0, 650.0), None))
    assert pa[0] == (450.0, 650.0) and pa[1] == (450.0, 450.0), pa
    print("   g1f3 ->", p)


def test_reference_solid_shape():
    print("\n[v3.7] shape: constant-width shaft, plain triangular head, sharp L corner (reference)")
    cell = 100.0
    shp = arrow_style.arrow_shape(arrow_style.arrow_path_screen("e2e4", QUAD_WARP), cell, 1.0)
    assert shp is not None
    assert 158 < shp["S"] < 162, shp["S"]                # 2 cells minus the tip / tail insets
    # one shaft rectangle, constant width = 0.21 cell (the reference arrow does not taper)
    assert len(shp["rects"]) == 1, shp["rects"]
    rect = shp["rects"][0]
    sides = [float(np.hypot(*(rect[(i + 1) % 4] - rect[i]))) for i in range(4)]
    shaft_w = min(sides)
    assert abs(shaft_w - 2 * arrow_style.SHAFT_HALF * cell) < 1e-6, shaft_w
    assert abs(shaft_w / cell - 0.21) < 1e-6, shaft_w
    assert abs(max(sides) / cell - (2 - arrow_style.TAIL_INSET - arrow_style.TIP_INSET
                                    - arrow_style.HEAD_LEN)) < 1e-6, max(sides)
    # head: plain triangle, base 0.63 cell wide, 0.47 long, the tip stops short of the centre
    head = shp["head"]
    assert len(head) == 3, head
    assert abs(head[0][0] - 450.0) < 1e-6 and abs(head[0][1] - (450.0 + arrow_style.TIP_INSET * cell)) < 1e-6, head[0]
    assert abs((head[1][0] - head[2][0]) / cell - 0.63) < 1e-6, head
    assert abs(abs(head[0][1] - head[1][1]) / cell - 0.47) < 1e-6, head
    assert shp["hw"] > shp["w"], (shp["hw"], shp["w"])
    # tail cap: round, radius = shaft half-width, centre 0.315 cell after the from-square
    cap, r = shp["tail_cap"]
    assert abs(r - arrow_style.SHAFT_HALF * cell) < 1e-6
    assert abs(cap[1] - (650.0 - arrow_style.TAIL_INSET * cell)) < 1e-6, cap
    # the L: two shaft rectangles and a sharp 90-degree corner exactly on the corner square (g3)
    l_shp = arrow_style.arrow_shape(arrow_style.arrow_path_screen("g1f3", QUAD_WARP), cell, 1.0)
    assert len(l_shp["rects"]) == 2, l_shp["rects"]
    assert 258 < l_shp["S"] < 262, l_shp["S"]
    P = l_shp["path"]
    d = np.hypot(P[:, 0] - 650.0, P[:, 1] - 550.0)
    assert d.min() < 1e-6, d.min()                      # sharp corner: no fillet
    v, h = l_shp["rects"]
    assert abs(v[:, 1].min() - (550.0 - arrow_style.SHAFT_HALF * cell)) < 1e-6   # joint is square
    assert abs(h[:, 0].max() - (650.0 + arrow_style.SHAFT_HALF * cell)) < 1e-6
    print(f"   shaft {shaft_w:.1f} px, head base {(head[1][0] - head[2][0]):.1f} px, "
          f"head len {abs(head[0][1] - head[1][1]):.1f} px, L path {l_shp['S']:.0f} px")


def test_flat_blue_look():
    print("\n[v3.7] look: one flat blue colour, no gradient, no glow (the reference arrow)")
    warp = _board_warp()
    blue = live.hex_to_rgb(live.ARROW_HEX[0])
    img = live.draw_sleek_arrow(warp, QUAD_WARP, "e2e4", blue)
    diff = np.abs(img.astype(np.int32) - warp.astype(np.int32)).sum(2).astype(np.float32)
    pts = [(610, 450), (550, 450), (490, 450)]                  # tail, shaft middle, head
    px = [img[y, x].astype(np.float64) for y, x in pts]
    bg = [warp[y, x].astype(np.float64) for y, x in pts]
    # 80% opacity: the pixel is the blend of the flat colour and the square under it
    c_bgr = np.array([blue[2], blue[1], blue[0]], float)
    rec = [(p - 0.20 * b) / 0.80 for p, b in zip(px, bg)]       # the colour the arrow was drawn in
    for p, b in zip(px, bg):
        exp = 0.80 * c_bgr + 0.20 * b
        assert np.abs(p - exp).max() <= 6, (p, exp)
    assert np.abs(rec[0] - rec[1]).max() <= 3 and np.abs(rec[1] - rec[2]).max() <= 3, rec  # no gradient
    assert px[1][0] > px[1][2] + 60, px[1]                       # blue: B is the dominant channel
    # no glow: 8 px outside the shaft nothing changed (shaft half-width is 10.5 px)
    assert diff[550, 450 + 18] == 0.0 and diff[550, 450 - 18] == 0.0
    assert diff[790, 40] == 0.0
    # knight arrow: both legs and the sharp corner square, no diagonal
    img2 = live.draw_sleek_arrow(warp, QUAD_WARP, "g1f3", blue)
    d2 = np.abs(img2.astype(np.int32) - warp.astype(np.int32)).sum(2).astype(np.float32)
    assert d2[600:700, 640:660].max() > 30                       # vertical leg g1 -> g3
    assert d2[540:560, 600:640].max() > 30                       # horizontal leg g3 -> f3
    assert d2[640:660, 590:610].max() < 20, d2[640:660, 590:610].max()   # no diagonal
    # the tail cap starts 0.315 cell after the centre: the centre pixel itself is untouched
    assert d2[755, 650] == 0.0
    print(f"   flat {live.ARROW_HEX[0]}, 80% opacity, no glow, blue channel dominant")


def test_reader_roundtrip():
    print("\n[v3.5] the arrow detector reads all our arrows (straight, knight L, flipped board)")
    warp = _board_warp()
    for uci in ("e2e4", "d2d4", "f1b5", "a2a3", "h2h4", "g1f3", "b1c3", "g1h3", "b1a3", "a7a8q"):
        img = live.draw_sleek_arrow(warp, QUAD_WARP, uci, (60, 190, 60), alpha=0.85)
        got = arrow_reader.detect_drawn_arrows(warp, img)
        assert got and got[0]["uci"] == uci[:4], (uci, got)   # promotion -> from-to only
        assert len(got) == 1, (uci, got)                     # the L leg is not a second arrow
    # flipped board
    wf = np.ascontiguousarray(np.rot90(warp, 2))
    img = live.draw_sleek_arrow(wf, QUAD_WARP, "e7e5", (60, 190, 60), alpha=0.85, flipped=True)
    got = arrow_reader.detect_drawn_arrows(wf, img, flipped=True)
    assert got and got[0]["uci"] == "e7e5", got
    # several arrows at once, different colours, crossing
    img = warp
    for uci, rgb in (("e2e4", (60, 190, 60)), ("g1f3", (40, 40, 200)), ("d2d4", (200, 60, 160))):
        img = live.draw_sleek_arrow(img, QUAD_WARP, uci, rgb, alpha=0.85)
    got = arrow_reader.detect_drawn_arrows(warp, img)
    assert {a["uci"] for a in got} == {"e2e4", "g1f3", "d2d4"}, got
    img = live.draw_sleek_arrow(warp, QUAD_WARP, "c1f4", (60, 190, 60), alpha=0.85)
    img = live.draw_sleek_arrow(img, QUAD_WARP, "e2e3", (40, 40, 200), alpha=0.85)
    got = arrow_reader.detect_drawn_arrows(warp, img)
    assert {a["uci"] for a in got} == {"c1f4", "e2e3"}, got
    print("   10 moves + flipped + 3 at once + crossing: ok")


def test_tk_arrow():
    print("\n[v3.7] Tk arrow: shaft polygons + tail oval + head triangle, one flat colour")
    class FakeCanvas:
        def __init__(self):
            self.items = []

        def create_polygon(self, *a, **k):
            self.items.append(("poly", list(a), k.get("fill")))

        def create_oval(self, *a, **k):
            self.items.append(("oval", list(a), k.get("fill")))

    c = FakeCanvas()
    live.draw_sleek_arrow_tk(c, QUAD_WARP, (0, 0), "e2e4", (47, 125, 246))
    assert [it[0] for it in c.items] == ["poly", "oval", "poly"], c.items   # shaft, cap, head
    fills = {it[2] for it in c.items}
    assert fills == {"#2f7df6"}, fills                                     # ARROW_HEX[0]
    c2 = FakeCanvas()
    live.draw_sleek_arrow_tk(c2, QUAD_WARP, (0, 0), "g1f3", (47, 125, 246))
    assert [it[0] for it in c2.items] == ["poly", "poly", "oval", "poly"], c2.items
    pts = [v for it in c2.items if it[0] == "poly" for v in it[1]]
    xs, ys = pts[0::2], pts[1::2]
    assert min(ys) < 560 and max(xs) > 600                    # through the corner square g3
    assert max(ys) < 760 and min(xs) > 540                    # from g1 to f3 only
    print(f"   straight: {len(c.items)} items; knight: {len(c2.items)} items; colour {fills}")


def test_live_human_arrows():
    print("\n[v3.5] live --bot human: two arrows from the policy (the guard is off to check the shape)")
    import test_v34 as T34
    from boardvlm.cnn_vision import CnnVision
    from boardvlm.autoplay import NullMouse
    from test_pipeline import ENGINE
    import tempfile
    d = tempfile.mkdtemp()
    w = os.path.join(d, "stub.npz")
    T34._stub_weights(w)
    from boardvlm.human_engine import HumanPolicy
    eng = HumanPolicy(w)
    rng = np.random.default_rng(7)
    r = synth.Renderer()
    b = chess.Board()
    b.push_san("e4"); b.push_san("e5")
    img = r.render(synth.board_to_labels(b), rng, aug=False)
    canvas = np.full((1000, 1100, 3), 40, np.uint8)
    canvas[50:850, 100:900] = img
    sess = live.LiveSession(T34.Holder(canvas), CnnVision(), ENGINE, tiles=1, multipv=2, movetime_ms=100,
                            poll_ms=10, overlay=T34.Rec(), log=lambda *a: None,
                            bot="human", policy=eng, human_guard=False, play_mouse=NullMouse(),
                            play_depth=12, play_delay_ms=0)
    try:
        deadline = time.time() + 25
        while time.time() < deadline:
            sess.step()
            if sess.board is not None and len(sess.arrows) == 2:
                break
            time.sleep(0.02)
        st = sess.state()
        assert len(st["arrows"]) == 2, st["arrows"]
        for a in st["arrows"]:
            assert chess.Move.from_uci(a) in sess.board.legal_moves, a
        assert "human" in st["label"], st["label"]
        # the overlay state still carries the two boxes with hex colours
        assert len(st["boxes"]) == 2
    finally:
        sess.close()
    print("   arrows:", st["arrows"], "|", st["label"])


if __name__ == "__main__":
    test_knight_l_geometry()
    test_reference_solid_shape()
    test_flat_blue_look()
    test_reader_roundtrip()
    test_tk_arrow()
    test_live_human_arrows()
    print("\nV3.5 TESTS PASSED")
