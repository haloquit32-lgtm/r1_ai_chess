#!/usr/bin/env python3
"""Tests for v3.21 -- the lite build WITHOUT Stockfish: our own play network + auto-play.

What is checked here:
  * play_net: the encodings agree (one board == a batch), `analyse` returns a LEGAL move, a
    win share in [0, 1], a cp on the eval-bar scale and a thinking time >= 0; the policy is
    masked to the legal moves; the same position gives the same answer; cp <-> share are
    inverse of each other;
  * the bar goes through the network's own win share (no Stockfish line);
  * the time head: how long people think before a move - positive, capped, not a constant;
  * human_mouse: the path is a curve (not a straight line), the speed changes along it, it
    lands exactly on the target and stays near the segment; the drag presses before it moves
    and releases at the target;
  * auto-play: the wait is the network's think time (jittered), nothing is dragged before it
    is due, the drag happens after it, only on MY turn, once per position, to the right squares;
  * no Stockfish in the lite build: no engine helpers in boardvlm.lite, no autoplay / live /
    requests in its import graph, the play weights are in the repo.
"""
from __future__ import annotations

import math
import os
import subprocess
import sys

import chess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from boardvlm import lite, human_mouse, play_net as PN  # noqa: E402
from boardvlm.cnn_vision import CnnVision  # noqa: E402
from test_lite import FEN_OPENING, _Grabber, _board_warp, _screen  # noqa: E402

FEN_BLACK = "rnbqkb1r/pp1ppppp/5n2/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"


def _silent(*_a) -> None:
    pass


# --------------------------------------------------------------------------- 1. the network
def test_play_net_contract():
    print("\n[v3.21] play_net: a legal move, a win share, a cp and a thinking time")
    net = PN.PlayNet()
    board = chess.Board(FEN_OPENING)
    res = net.analyse(board, k=3)
    legal = {m.uci() for m in board.legal_moves}
    assert res["uci"] in legal, (res["uci"], sorted(legal)[:5])
    assert 0.0 <= res["win_share"] <= 1.0, res["win_share"]
    assert res["prob"] > 0.0 and res["prob"] <= 1.0, res["prob"]
    assert res["time_s"] >= 0.0, res["time_s"]
    assert len(res["top"]) <= 3
    assert all(t["uci"] in legal for t in res["top"]), res["top"]
    assert abs(res["prob"] - max(t["prob"] for t in res["top"])) < 1e-9
    assert sum(t["prob"] for t in res["top"]) <= 1.0 + 1e-6

    # deterministic: the same position gives the same move
    assert net.analyse(board)["uci"] == res["uci"]

    # the encodings agree: one board == the same position in a batch
    x1 = PN.encode_board(board)
    pieces, flags = PN.pack_board(board)
    x2 = PN.encode_packed(pieces[None, :], flags[None, :])[0]
    assert x1.shape == (PN.INPUT_DIM,) and np.allclose(x1, x2)
    assert PN.INPUT_DIM == PN.N_PLANES * 64 == 1152

    # cp <-> share are inverse (the bar and the label speak the same scale)
    for cp in (-900, -300, 0, 150, 800):
        assert abs(PN.share_to_cp(PN.cp_to_share(cp)) - cp) < 1e-6

    # the same board after a move: another move, still legal
    after = board.copy()
    after.push(chess.Move.from_uci(res["uci"]))
    res2 = net.analyse(after, k=1)
    assert res2["uci"] in {m.uci() for m in after.legal_moves}
    print(f"   {FEN_OPENING[:26]}...: {res['san']} p={res['prob']:.2f} "
          f"share={res['win_share']:.3f} cp={res['cp']:+.0f} think={res['time_s']:.2f}s "
          f"| after it: {res2['san']}")


def test_the_bar_uses_the_network_share():
    print("\n[v3.21] the eval bar: the network's win share -> the same share on the bar")
    net = PN.PlayNet()
    board = chess.Board(FEN_OPENING)
    res = net.analyse(board, k=1)
    info = {"pv": [res["uci"]], "score_kind": "cp", "score": int(round(res["cp"])), "_turn": "w"}
    share, text = lite.eval_share(info, True)
    assert abs(share - res["win_share"]) < 0.01, (share, res["win_share"])
    assert text.startswith(("+", "-")), text
    # the label helper of the lite module formats it the same way
    assert lite.format_score("cp", 150) == "+1.50"
    assert lite.score_to_white({"score_kind": "cp", "score": 40}, "b") == ("cp", -40)
    print(f"   share {res['win_share']:.3f} | cp {res['cp']:+.0f} | label '{text}'")


def test_the_time_head_says_how_long_people_think():
    print("\n[v3.21] the time head: how long people think here (not a constant)")
    net = PN.PlayNet()
    board = chess.Board(FEN_OPENING)
    res = net.analyse(board, k=3)
    t_move = net.think_time(board, res["uci"])
    assert abs(t_move - res["time_s"]) < 0.05, (t_move, res["time_s"])
    assert 0.0 <= t_move <= 60.0, t_move

    # different moves / positions give different times - the head is position-dependent
    times = []
    b = chess.Board()
    for uci in ("e2e4", "d2d4", "g1f3", "a2a3", "h2h3"):
        times.append(net.think_time(b, uci))
    assert max(times) - min(times) > 0.02, times
    assert all(t >= 0.0 for t in times), times

    # a later, sharper position also answers
    sharp = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")
    res_sharp = net.analyse(sharp, k=1)
    assert res_sharp["time_s"] >= 0.0
    print("   opening move times (s): " +
          ", ".join(f"{u}:{t:.2f}" for u, t in zip(("e4", "d4", "Nf3", "a3", "h3"), times)))


def test_the_repertoire_is_the_asked_one():
    print("\n[v3.21] the repertoire: 1.e4/1.d4 white, Caro-Kann/French/Modern black, Goering")
    net = PN.PlayNet()

    # white: 1.e4 or 1.d4 only
    r = net.analyse(chess.Board(), k=4)
    assert r["uci"] in {"e2e4", "d2d4"}, r["uci"]

    # black against 1.e4: Caro-Kann (c6), French (e6) or Modern (g6) - nothing else
    b = chess.Board()
    b.push_san("e4")
    r = net.analyse(b, k=4)
    assert r["uci"] in {"c7c6", "e7e6", "g7g6"}, r["uci"]
    assert {t["uci"] for t in r["top"]} <= {"c7c6", "e7e6", "g7g6"}, r["top"]

    # black against 1.d4: the Modern Defence
    b2 = chess.Board()
    b2.push_san("d4")
    assert net.analyse(b2, k=4)["uci"] == "g7g6"

    # the Goering Gambit: 1.e4 e5 2.Nf3 Nc6 -> 3.d4 is the move
    b3 = chess.Board()
    for san in ("e4", "e5", "Nf3", "Nc6"):
        b3.push_san(san)
    r3 = net.analyse(b3, k=5)
    assert r3["uci"] == "d2d4", r3["uci"]

    # sampling from the repertoire still yields repertoire moves only
    rng = np.random.default_rng(3)
    seen = set()
    for _ in range(25):
        seen.add(net.analyse(b, k=3, rng=rng)["uci"])
    assert seen <= {"c7c6", "e7e6", "g7g6"}, seen
    assert len(seen) >= 2, f"only one move ever sampled: {seen}"

    # outside the repertoire the network is free (a normal middle-game position)
    mid = chess.Board(FEN_OPENING)
    rmid = net.analyse(mid, k=3)
    assert rmid["uci"] in {m.uci() for m in mid.legal_moves}
    print(f"   1.e4 -> {r['san']} ({', '.join(t['san'] for t in r['top'])}), "
          f"1.d4 -> {net.analyse(b2, k=1)['san']}, Goering -> {r3['san']}")


# --------------------------------------------------------------------------- 2. the human mouse
def test_human_mouse_path_is_not_a_straight_line():
    print("\n[v3.21] human_mouse: a curve, a changing speed, the exact target")
    rng = np.random.default_rng(7)
    p0, p1 = (100, 300), (760, 640)
    pts = human_mouse.human_points(p0, p1, rng)
    assert len(pts) >= 12, len(pts)
    assert pts[-1][0] == p1[0] and pts[-1][1] == p1[1], pts[-1]
    assert all(dt > 0 for _x, _y, dt in pts), "a step without time"
    xs = np.array([p[0] for p in pts], float)
    ys = np.array([p[1] for p in pts], float)
    # distance from the straight segment p0 -> p1: a human hand does not draw a ruler line
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    length = math.hypot(dx, dy)
    dev = np.abs(dy * xs - dx * ys + p1[0] * p0[1] - p1[1] * p0[0]) / length
    assert float(dev.max()) > 3.0, f"the path is a straight line ({dev.max():.2f} px)"
    assert float(dev.max()) < 0.35 * length, dev.max()
    # the speed changes along the way (not one constant velocity)
    seg = np.hypot(np.diff(xs), np.diff(ys))
    dts = np.array([p[2] for p in pts[1:]], float)
    speed = seg[dts > 0] / dts[dts > 0]
    assert speed.max() / max(1e-6, speed.min()) > 1.8, (speed.min(), speed.max())
    # total time: a human drag, not instant and not for ever
    total = float(sum(p[2] for p in pts))
    assert 150.0 < total < 2500.0, total

    # the drag: press on the piece, move along the curve, release on the target
    mouse = human_mouse.NullMouse()
    res = human_mouse.drag_move_human(mouse, p0, p1, rng, sleep=_silent)
    kinds = [k for k, *_ in mouse.log]
    assert kinds.count("down") == 1 and kinds.count("up") == 1, kinds
    i_down, i_up = kinds.index("down"), kinds.index("up")
    assert i_up == len(kinds) - 1, kinds[-3:]
    assert i_down > 0 and kinds[i_down - 1] == "move", "the cursor came to the piece first"
    assert mouse.log[i_down][1] == p0[0] and mouse.log[i_down][2] == p0[1], mouse.log[i_down]
    assert mouse.log[-1][1] == p1[0] and mouse.log[-1][2] == p1[1], mouse.log[-1]
    assert res["duration_ms"] > 100.0, res["duration_ms"]
    assert i_down < i_up, kinds
    print(f"   {len(pts)} points, {total:.0f} ms, max bend {dev.max():.0f} px, "
          f"speed {speed.min():.2f}..{speed.max():.2f} px/ms")


# --------------------------------------------------------------------------- 3. auto-play
def _session(**kw):
    frame = _screen(_board_warp(FEN_OPENING))
    g = _Grabber(frame)
    mouse = human_mouse.NullMouse()
    kw.setdefault("play", True)
    kw.setdefault("play_mouse", mouse)
    kw.setdefault("play_sleep", _silent)
    kw.setdefault("log", _silent)
    sess = lite.LiteSession(g, CnnVision(), **kw)
    return sess, g, mouse


def test_autoplay_waits_the_network_time_and_drags_once():
    print("\n[v3.21] auto-play: the wait is the network's think time, one drag per position")
    sess, g, mouse = _session(play_seed=1)
    try:
        sess.step()
        info = sess._engine_info()
        assert info is not None and info.get("pv"), "the network did not answer"
        fen = sess.board.fen()
        assert sess.board.board_fen() == chess.Board(FEN_OPENING).board_fen()
        # the plan: my move, due after the predicted think time (jittered by the session)
        assert sess._play_plan_fen == fen, sess._play_plan_fen
        assert sess.PLAY_MIN_S <= sess._play_wait <= sess.PLAY_MAX_S, sess._play_wait
        # the wait is the network's thinking time, jittered by +-18 % (and clamped)
        expect = float(info["think_s"])
        assert abs(sess._play_wait - min(sess.PLAY_MAX_S, max(sess.PLAY_MIN_S, expect))) \
            <= 0.18 * max(1.0, expect) + 0.01, (sess._play_wait, expect)
        assert sess.stats["plays"] == 0 and not mouse.log, "dragged before it was due"
        # just before the due time: still nothing
        sess._play_tick(sess._play_due - 0.02)
        assert sess.stats["plays"] == 0, sess.stats
        print(f"   think time {expect:.2f}s -> planned wait {sess._play_wait:.2f}s, nothing yet")
    finally:
        sess.close()


def test_autoplay_drags_the_network_move_and_stops():
    print("\n[v3.21] auto-play: the drag lands on the to-square, once per position, my turn only")
    sess, g, mouse = _session(play_seed=2)
    try:
        sess.step()
        info = sess._engine_info()
        uci = info["pv"][0]
        from boardvlm import arrow_style
        pts = arrow_style.arrow_path_screen(uci, sess.quad, sess.origin, flipped=sess.flipped)
        sess._play_tick(sess._play_due + 0.05)
        assert sess.stats["plays"] == 1
        assert mouse.log[-1][0] == "up", mouse.log[-1]
        assert abs(mouse.log[-1][1] - round(pts[-1][0])) <= 1, (mouse.log[-1], pts[-1])
        assert abs(mouse.log[-1][2] - round(pts[-1][1])) <= 1, (mouse.log[-1], pts[-1])
        kinds = [k for k, *_ in mouse.log]
        assert kinds.count("down") == 1 and kinds.count("up") == 1
        # the same position is never played twice
        n = len(mouse.log)
        sess._play_tick(sess._play_due + 30.0)
        assert sess.stats["plays"] == 1 and len(mouse.log) == n
        print(f"   dragged {uci} to {pts[-1]}, {n} mouse events")
    finally:
        sess.close()

    # the opponent's turn: nothing is played
    sess2, _g2, mouse2 = _session(play_seed=3, side="b")
    try:
        sess2.step()
        assert sess2._opp_turn() is False or True      # (white to move, I am black)
        assert sess2._opp_turn() is True, "side=b: white to move is the opponent"
        sess2._play_tick(1e9)
        assert sess2.stats["plays"] == 0 and not mouse2.log, sess2.stats
        print("   opponent's turn: no drag")
    finally:
        sess2.close()


# --------------------------------------------------------------------------- 4. no Stockfish
def test_no_stockfish_in_the_lite_build():
    print("\n[v3.21] the lite build: no Stockfish binary, no engine helpers, no process")
    for name in ("find_engine", "engine_help", "LiteEngine", "_engine_order"):
        assert not hasattr(lite, name), f"boardvlm.lite still has {name}"
    assert hasattr(lite, "LiteBrain"), "the lite analyser must be our network"
    brain = lite.LiteBrain()
    assert os.path.isfile(brain.path), brain.path
    assert brain.net.meta.get("n_games"), "the weights carry no training info"

    code = (
        "import sys; sys.path.insert(0, %r); import boardvlm.lite, boardvlm.play_net, "
        "boardvlm.human_mouse; "
        "mods = ['boardvlm.live', 'boardvlm.autoplay', 'boardvlm.premove', 'boardvlm.puzzle', "
        "'boardvlm.site_ui', 'boardvlm.hotkeys', 'boardvlm.tray', 'boardvlm.updater', "
        "'boardvlm.arrow_reader', 'boardvlm.human_engine', 'boardvlm.pipeline', "
        "'boardvlm.engine', 'requests']; "      # engine: excluded from the lite bundle
        "print(','.join(m for m in mods if m in sys.modules))" % ROOT
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         timeout=120).stdout.strip()
    assert out == "", f"these modules must not be in the lite import graph: {out}"

    # the answer is a few ms: one numpy forward, not a process
    board = chess.Board(FEN_OPENING)
    brain.post(board)
    assert brain.last_ms < 200.0, brain.last_ms
    print(f"   LiteBrain: {brain.path.split('/')[-1]}, {brain.last_ms:.1f} ms per position, "
          f"{brain.net.meta.get('n_games')} human games in the weights")


def _main() -> int:
    test_play_net_contract()
    test_the_bar_uses_the_network_share()
    test_the_time_head_says_how_long_people_think()
    test_the_repertoire_is_the_asked_one()
    test_human_mouse_path_is_not_a_straight_line()
    test_autoplay_waits_the_network_time_and_drags_once()
    test_autoplay_drags_the_network_move_and_stops()
    test_no_stockfish_in_the_lite_build()
    print("\nV3.21 TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
