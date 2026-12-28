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


def test_shape_taper_and_head():
    print("\n[v3.5] shape: tapering tail, wide head base, bevelled tip")
    cell = 100.0
    shp = arrow_style.arrow_shape(arrow_style.arrow_path_screen("e2e4", QUAD_WARP), cell, 0.70)
    assert shp is not None
    S = shp["S"]
    assert 195 < S < 205, S                                  # two squares
    # the shaft starts thin and ends wide
    shaft = shp["shaft"]
    n = len(shaft) // 2
    left, right = shaft[:n], shaft[n:][::-1]
    w = np.hypot(*(left - right).T)
    assert w[0] < w[n // 2] < w[-1], (w[0], w[n // 2], w[-1])
    assert w[-1] / w[0] > 2.5, (w[0], w[-1])
    # the head: the tip is exactly the square centre and the head is wider than the shaft base
    tip = shp["tip"]
    assert abs(tip[0] - 450.0) < 1e-6 and abs(tip[1] - 450.0) < 1e-6, tip
    head = shp["head"]
    span = float(np.hypot(*(head.max(axis=0) - head.min(axis=0))))
    assert span > 0.5 * cell, span
    assert shp["hw"] > shp["w1"], (shp["hw"], shp["w1"])
    # the L path is longer than the straight line (2 + 1 cells minus the rounded corner)
    l_shp = arrow_style.arrow_shape(arrow_style.arrow_path_screen("g1f3", QUAD_WARP), cell, 0.70)
    assert 280 < l_shp["S"] < 300, l_shp["S"]
    # the corner is rounded: no point of the path sits exactly on the sharp corner (650, 550)
    P = l_shp["path"]
    d = np.hypot(P[:, 0] - 650.0, P[:, 1] - 550.0)
    assert d.min() > 5.0, d.min()
    print(f"   shaft width {w[0]:.1f} -> {w[-1]:.1f} px, L path {l_shp['S']:.0f} px, corner gap {d.min():.1f} px")


def test_glow_look():
    print("\n[v3.5] look: the semi-transparent tail is visible on a dark square, gradient, glow around")
    warp = _board_warp()
    img = live.draw_sleek_arrow(warp, QUAD_WARP, "e2e4", (60, 190, 60), alpha=0.9)
    diff = np.abs(img.astype(np.int32) - warp.astype(np.int32)).sum(2).astype(np.float32)
    # tail centre (e2 = 450, 650) is on a dark square: the tail must still be visible
    tail = diff[645:656, 440:460]
    assert tail.max() > 30, tail.max()
    # the arrow itself gets brighter towards the head (compare the painted pixels' luminance)
    def lum_where(region):
        px = img[region][diff[region] > 60].astype(np.float32)
        assert len(px), "no arrow pixels in the region"
        return float((0.114 * px[:, 0] + 0.587 * px[:, 1] + 0.299 * px[:, 2]).mean())

    l_tail = lum_where((slice(640, 660), slice(440, 460)))
    l_head = lum_where((slice(452, 500), slice(410, 490)))   # the widest part of the head
    assert l_head > l_tail + 40, (l_tail, l_head)
    head = diff[450:505, 405:495]
    # bloom: pixels change a good distance away from the arrow centre line
    off = diff[500, 480:495]                                  # ~30-45 px to the right of the shaft
    assert off.max() > 3, off.max()
    # the shaft centre is solid, the far corner of the frame is untouched
    assert diff[550, 450] > 60, diff[550, 450]
    assert diff[790, 40] == 0.0
    # a knight arrow paints the corner square too (the L, not a diagonal)
    img2 = live.draw_sleek_arrow(warp, QUAD_WARP, "g1f3", (60, 190, 60), alpha=0.9)
    d2 = np.abs(img2.astype(np.int32) - warp.astype(np.int32)).sum(2).astype(np.float32)
    assert d2[560:640, 640:660].max() > 30                    # the vertical leg g1 -> g3
    assert d2[540:560, 560:640].max() > 30                    # the horizontal leg g3 -> f3
    # the straight diagonal g1-f3 is NOT painted (it would cross (600, 650) mid-way)
    assert d2[640:660, 590:610].max() < 20, d2[640:660, 590:610].max()
    print(f"   tail {tail.max():.0f}, head {head.max():.0f}, glow {off.max():.0f}")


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
    print("\n[v3.5] Tk arrow: gradient slices along the path + the head + the tail oval")
    class FakeCanvas:
        def __init__(self):
            self.items = []

        def create_polygon(self, *a, **k):
            self.items.append(("poly", list(a), k.get("fill")))

        def create_oval(self, *a, **k):
            self.items.append(("oval", list(a), k.get("fill")))

    c = FakeCanvas()
    live.draw_sleek_arrow_tk(c, QUAD_WARP, (0, 0), "e2e4", (60, 190, 60))
    assert len(c.items) > 10 and c.items[0][0] == "poly"
    assert any(it[0] == "oval" for it in c.items)
    fills = [it[2] for it in c.items if it[2]]
    assert len(set(fills)) > 3, "the Tk arrow is not a gradient"
    c2 = FakeCanvas()
    live.draw_sleek_arrow_tk(c2, QUAD_WARP, (0, 0), "g1f3", (60, 190, 60))
    assert len(c2.items) > 10
    # the L arrow is drawn through the corner square g3, not across the diagonal
    pts = [v for it in c2.items if it[0] == "poly" for v in it[1]]
    xs, ys = pts[0::2], pts[1::2]
    assert min(ys) < 600 and max(xs) > 600
    print(f"   {len(c.items)} items straight, {len(c2.items)} items knight, {len(set(fills))} colours")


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
    test_shape_taper_and_head()
    test_glow_look()
    test_reader_roundtrip()
    test_tk_arrow()
    test_live_human_arrows()
    print("\nV3.5 TESTS PASSED")
