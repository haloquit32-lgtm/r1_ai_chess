#!/usr/bin/env python3
"""Tests for v3.4 -- the human-like engine.

    * board encoding / move index round trip
    * HumanPolicy: top-2 legal candidates, probabilities, deterministic, value in [-1, 1]
    * live mode --bot human: 2 arrows from the policy (no Stockfish), label says "чел.",
      the hotkey drags the top-1 candidate once per press
    * dataset builder + trainer smoke test on a tiny slice of real games (if present)
    * Stockfish evaluation helpers (mate score -> cp, cp loss)

No real screen, no real mouse, no display.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time

import chess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from boardvlm import human_engine as HE  # noqa: E402
from boardvlm import live, synth  # noqa: E402
from boardvlm.autoplay import NullMouse  # noqa: E402
from boardvlm.cnn_vision import CnnVision  # noqa: E402
from test_pipeline import ENGINE  # noqa: E402

QUAD = np.array([[100, 50], [900, 50], [900, 850], [100, 850]], np.float32)


class Rec:
    def __init__(self):
        self.states = []

    def update(self, st):
        self.states.append(dict(st))

    def close(self):
        pass


class Holder(live.BaseGrabber):
    def __init__(self, img):
        self.img = img

    def grab(self):
        return self.img


def _stub_weights(path: str, hidden: int = 16, seed: int = 3):
    rng = np.random.default_rng(seed)
    np.savez_compressed(
        path,
        W1=rng.normal(0, 0.05, (HE.INPUT_DIM, hidden)).astype(np.float32),
        b1=np.zeros(hidden, np.float32),
        W2=rng.normal(0, 0.05, (hidden, hidden)).astype(np.float32),
        b2=np.zeros(hidden, np.float32),
        W3=rng.normal(0, 0.05, (hidden, HE.OUTPUT_DIM)).astype(np.float32),
        b3=np.zeros(HE.OUTPUT_DIM, np.float32),
        Wv=rng.normal(0, 0.05, (hidden, 1)).astype(np.float32),
        bv=np.zeros(1, np.float32),
        meta_version='"stub"',
    )


def test_encoding():
    print("\n[v3.4] кодирование позиции: 18 плоскостей, фигуры, очередь хода, рокировка, взятие на проходе")
    b = chess.Board()
    x = HE.encode_board(b)
    assert x.shape == (HE.INPUT_DIM,) == (1152,) and x.dtype == np.float32
    # white pawn on e2 = plane 0, square e2 = 12; white king e1 = plane 5, square 4
    xp = x.reshape(HE.N_PLANES, 64)
    assert xp[0, chess.E2] == 1.0 and xp[5, chess.E1] == 1.0
    assert xp[6, chess.E7] == 1.0 and xp[11, chess.E8] == 1.0
    assert xp[12].all() == 1.0                       # white to move
    assert xp[13].all() == 1.0 and xp[14].all() == 1.0 and xp[15].all() == 1.0 and xp[16].all() == 1.0
    assert xp[17].sum() == 0.0
    b.push_san("e4")
    x2 = HE.encode_board(b).reshape(HE.N_PLANES, 64)
    assert x2[0, chess.E4] == 1.0 and x2[0, chess.E2] == 0.0
    assert x2[12].sum() == 0.0                       # black to move
    b2 = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1")
    x3 = HE.encode_board(b2).reshape(HE.N_PLANES, 64)
    assert x3[17, chess.E3] == 1.0
    # move index
    mv = chess.Move.from_uci("e2e4")
    assert HE.move_index(mv) == chess.E2 * 64 + chess.E4
    frm, to = HE.index_move(HE.move_index(mv))
    assert (frm, to) == (chess.E2, chess.E4)
    print("   encoding ok: e2 pawn plane 0, side-to-move plane 12, ep plane 17, castling 13..16")


def test_policy_analyse():
    print("\n[v3.4] HumanPolicy: top-2 легальных хода, вероятности, детерминизм, value в [-1, 1]")
    d = tempfile.mkdtemp()
    w = os.path.join(d, "stub.npz")
    _stub_weights(w)
    eng = HE.HumanPolicy(w)
    b = chess.Board()
    res = eng.analyse(b, k=2)
    c = res["candidates"]
    assert len(c) == 2 and c[0]["rank"] == 1 and c[1]["rank"] == 2
    for x in c:
        assert chess.Move.from_uci(x["uci"]) in b.legal_moves, x
        assert 0.0 < x["prob"] <= 1.0, x
    assert c[0]["prob"] >= c[1]["prob"]
    assert -1.0 <= res["value"] <= 1.0 and 0.0 <= res["win"] <= 1.0
    # deterministic + same result on a second call
    assert eng.analyse(b, k=2)["candidates"] == c
    # the probabilities are a proper distribution over legal moves: top-2 <= 1
    assert c[0]["prob"] + c[1]["prob"] <= 1.0 + 1e-6
    # manual check: candidate 0 is the legal move with the highest logit
    logits, _ = eng.forward(HE.encode_board(b)[None, :])
    legal = {}
    for mv in b.legal_moves:
        legal[HE.move_index(mv)] = mv.uci()
    best = max(legal, key=lambda i: logits[0, i])
    assert legal[best] == c[0]["uci"], (legal[best], c[0])
    # empty / checkmate position: no candidates, no crash
    mate = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
    r2 = eng.analyse(mate, k=2)
    assert r2["candidates"] == [] and r2["legal_count"] == 0
    print("   top-2:", [(x["san"], round(x["prob"], 3)) for x in c], "win:", round(res["win"], 3))


def test_live_human_bot():
    print("\n[v3.4] live --bot human: две стрелки из политики, подпись «чел.», бинд тянет top-1")
    d = tempfile.mkdtemp()
    w = os.path.join(d, "stub.npz")
    _stub_weights(w)
    eng = HE.HumanPolicy(w)

    rng = np.random.default_rng(7)
    r = synth.Renderer()
    b = chess.Board()
    b.push_san("e4")
    b.push_san("e5")                                 # white to move = my side
    img = r.render(synth.board_to_labels(b), rng, aug=False)
    canvas = np.full((1000, 1100, 3), 40, np.uint8)
    canvas[50:850, 100:900] = img
    mouse = NullMouse()
    sess = live.LiveSession(Holder(canvas), CnnVision(), ENGINE, tiles=1, multipv=2, movetime_ms=100,
                            poll_ms=10, overlay=Rec(), log=lambda *a: None,
                            bot="human", policy=eng, play_mouse=mouse, play_depth=12, play_delay_ms=0,
                            human_guard=False)
    try:
        deadline = time.time() + 25
        while time.time() < deadline:
            sess.step()
            if sess.board is not None and sess.board.board_fen() == b.board_fen() and len(sess.arrows) == 2:
                break
            time.sleep(0.02)
        assert sess.board is not None and sess.board.board_fen() == b.board_fen(), sess.status
        st = sess.state()
        assert len(st["arrows"]) == 2, st["arrows"]
        # compare against the policy on the session's own board (the tracker has no castling rights)
        expect = [c["uci"] for c in eng.analyse(sess.board, k=2)["candidates"]]
        assert st["arrows"] == expect, (st["arrows"], expect)
        assert len(st["boxes"]) == 2
        assert "чел." in st["label"], st["label"]
        assert sess.engine[1].get("human") is True and sess.engine[2].get("human") is True
        # the hotkey: one press -> the mouse drags the top-1 candidate once
        sess.quad = QUAD
        sess.origin = (0, 0)
        sess._eng_first_at = time.time() - 1.0
        sess.request_move()
        sess._play_move()
        downs = [e for e in mouse.events if e[0] == "down"]
        assert len(downs) == 1 and mouse.events[-1][0] == "up", mouse.events[-4:]
        from_sq = chess.Move.from_uci(expect[0]).from_square
        assert mouse.events[0] == ("move",) + live.square_center_screen(from_sq, QUAD), mouse.events[0]
        print("   arrows:", st["arrows"], "| label:", st["label"], "| drag:", expect[0])
    finally:
        sess.close()
    out = subprocess.run([sys.executable, os.path.join(ROOT, "live.py"), "--help"],
                         capture_output=True, text=True, timeout=60).stdout
    assert "--bot {stockfish,human}" in out, out[:2000]


def test_train_smoke():
    print("\n[v3.4] обучение на маленьком куске реальных партий: датасет -> эпоха -> честные метрики")
    games = os.path.join(ROOT, "data", "human", "games_2300.jsonl")
    if not os.path.isfile(games):
        print("   skipped: data/human/games_2300.jsonl is not here")
        return
    import train_human as T
    d = tempfile.mkdtemp()
    slice_path = os.path.join(d, "slice.jsonl")
    with open(games, encoding="utf-8") as f, open(slice_path, "w", encoding="utf-8") as g:
        for i, ln in enumerate(f):
            if i >= 60:
                break
            g.write(ln)
    Xp, yp, vp, gp, meta = T.build_dataset(slice_path, os.path.join(d, "cache"))
    assert meta["n_positions"] > 1000 and meta["n_games"] >= 50, meta
    X = np.load(Xp, mmap_mode="r")
    y = np.load(yp)
    v = np.load(vp)
    gid = np.load(gp)
    assert X.shape == (meta["n_positions"], HE.INPUT_DIM) and X.dtype == np.uint8
    assert y.min() >= 0 and y.max() < HE.OUTPUT_DIM
    assert set(np.unique(v)).issubset({-1, 0, 1})
    params, val_g0, n_games = T.train(X, y, v, gid, os.path.join(d, "w.npz"), epochs=1, batch=256,
                                      hidden=16, lr=1e-3, log=lambda *a: None)
    m = T.evaluate_val(slice_path, params, val_g0, n_sample=100, log=lambda *a: None)
    assert 0.0 <= m["val_top1"] <= 1.0 and 0.0 <= m["val_top2"] <= 1.0
    assert m["val_top2"] >= m["val_top1"] - 1e-9
    out = os.path.join(d, "w.npz")
    T.save_weights(out, params, {"version": "test", "n_games": n_games, "val_games": n_games - val_g0})
    eng = HE.HumanPolicy(out)
    assert eng.meta["version"] == "test"
    print(f"   {meta['n_games']} games -> {meta['n_positions']} positions; "
          f"val top-1 {m['val_top1']:.3f}, top-2 {m['val_top2']:.3f}")


def test_guard():
    print("\n[v3.4] guard: зевок политики отбрасывается, порядок «человеческих» ходов сохраняется")
    from boardvlm.engine import Stockfish
    from boardvlm.human_engine import guard_candidates
    b = chess.Board("6k1/8/8/4p3/8/8/8/3Q2K1 w - - 0 1")     # Qd4?? exd4
    cands = [{"uci": "d1d4", "san": "Qd4", "prob": 0.50, "rank": 1},
             {"uci": "d1d2", "san": "Qd2", "prob": 0.20, "rank": 2},
             {"uci": "d1e2", "san": "Qe2", "prob": 0.15, "rank": 3},
             {"uci": "d1a4", "san": "Qa4", "prob": 0.10, "rank": 4}]
    sf = Stockfish(ENGINE, threads=1, hash_mb=32)
    try:
        kept, cp = guard_candidates(sf, b, cands, depth=10, cp_limit=80)
    finally:
        sf.quit()
    ucis = [c["uci"] for c in kept]
    assert "d1d4" not in ucis, ucis
    assert ucis[:2] == ["d1d2", "d1e2"], ucis                # policy order kept
    assert cp is not None and cp > 300, cp
    assert abs(sum(c["prob"] for c in kept) - 1.0) < 0.01
    # a position where ALL candidates are fine: nothing is dropped
    b2 = chess.Board("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    c2 = [{"uci": "e2e4", "prob": 0.4}, {"uci": "d2d4", "prob": 0.3}, {"uci": "g1f3", "prob": 0.3}]
    sf = Stockfish(ENGINE, threads=1, hash_mb=32)
    try:
        kept2, _ = guard_candidates(sf, b2, c2, depth=10, cp_limit=80)
    finally:
        sf.quit()
    assert [c["uci"] for c in kept2] == ["e2e4", "d2d4", "g1f3"], kept2
    print("   dropped:", [c["uci"] for c in cands if c["uci"] not in ucis], "| kept:", ucis)


def test_eval_helpers():
    print("\n[v3.4] оценка Stockfish: mate -> cp, потеря в сантипешках")
    import eval_human as E
    assert E.score_cp({"score_kind": "cp", "score": 35}) == 35.0
    assert E.score_cp({"score_kind": "mate", "score": 3}) == 9970.0
    assert E.score_cp({"score_kind": "mate", "score": -1}) == -9990.0
    assert E.score_cp(None) is None
    assert E.cp_loss(100.0, 50.0) == 150.0             # we were +1.00; after our move the opponent is +0.50
    assert E.cp_loss(100.0, -150.0) == 0.0             # a move that improves the eval is not a loss
    print("   ok")


if __name__ == "__main__":
    test_encoding()
    test_policy_analyse()
    test_live_human_bot()
    test_guard()
    test_train_smoke()
    test_eval_helpers()
    print("\nV3.4 TESTS PASSED")
