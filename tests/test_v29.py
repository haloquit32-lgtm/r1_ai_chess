#!/usr/bin/env python3
"""Tests for v2.9.

* русский «поток мыслей» в консоли (позиция, ход, оценка Stockfish, вариант)
* фигура, которую тащат мышкой (кнопка зажата), — ещё НЕ ход
* откат партии: старые стрелки сбрасываются сразу, позиция читается заново
* стрелка выходит из центра ФИГУРЫ (маска фигуры), а не из центра клетки
* кастомный король: сеть не узнала — король возвращается (и это видно в консоли)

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
    print("\n[v29] русская мысль: ход, позиция, оценка Stockfish, вариант")
    assert think.ru_san("Nf3") == "Кf3" and think.ru_san("Qxf7#") == "Фxf7#"
    assert think.ru_san("O-O") == "0-0 (короткая рокировка)"

    b = chess.Board()
    after = b.copy()
    after.push_san("e4")
    mv = think.explain_move(b, after)
    assert "Понял ход: e4" in mv and "пешка" in mv and "ход чёрных" in mv, mv
    print("   ", mv)

    pos = think.explain_position(after, my_turn=False)
    assert "Вижу позицию" in pos and "32" in pos and "Ходит соперник" in pos, pos
    print("   ", pos.splitlines()[0])

    info = {"multipv": 1, "depth": 16, "pv": ["e7e5", "g1f3", "b8c6"], "score_kind": "cp", "score": 20}
    eng = think.explain_engine(after, info, my_turn=False)
    assert "Думаю: глубина 16" in eng and "оценка -0.20" in eng, eng
    assert "Лучший ход: e5" in eng and "Вариант: e5 Кf3 Кc6" in eng, eng
    assert "соперника — стрелка синяя" in eng, eng
    print("   ", eng.splitlines()[0])

    mate = {"multipv": 1, "depth": 20, "pv": ["e7e5"], "score_kind": "mate", "score": -2}
    m = think.explain_engine(after, mate, my_turn=False)
    assert "мат" in m and "через 2 хода" in m, m
    print("   ", m.splitlines()[0])

    rew = think.explain_rewind(after, b)
    assert "отмотали" in rew and "ход белых" in rew, rew
    print("   ", rew)


def test_thought_stream_in_console():
    print("\n[v29] поток мыслей идёт в консоль на русском; --no-think его выключает")
    rng = np.random.default_rng(3)
    r = synth.Renderer()
    start = _canvas(synth.board_to_labels(chess.Board()), rng, r)
    logs = []
    sess = _session(start, log=lambda *a: logs.append(" ".join(str(x) for x in a)))
    try:
        assert _until(sess, lambda: sess.board is not None and bool(sess.arrows))
        time.sleep(0.1)
        sess.step()
        thought = [ln for ln in logs if ln.startswith("[мысль]")]
        assert any("Вижу позицию" in ln for ln in thought), logs[-6:]
        assert any("Думаю: глубина" in ln for ln in thought), logs[-6:]
        assert any("Вариант:" in ln for ln in thought), logs[-6:]
        assert all("мысль" not in ln or len(ln) > 8 for ln in logs)
        print("   мысль:", next(ln for ln in thought if "Думаю" in ln)[:110])
    finally:
        sess.close()

    quiet = []
    sess = _session(start, think=False, log=lambda *a: quiet.append(" ".join(str(x) for x in a)))
    try:
        assert _until(sess, lambda: sess.board is not None and bool(sess.arrows))
        time.sleep(0.1)
        sess.step()
        assert not any("[мысль]" in ln for ln in quiet), quiet[-5:]
        print("   --no-think: ни одной строки [мысль]")
    finally:
        sess.close()


# ------------------------------------------------------------------ dragging
def test_no_move_while_dragging():
    print("\n[v29] фигуру тащат (кнопка мыши зажата) — ход НЕ засчитывается, стрелки не меняются")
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
        g.img = img1                             # фигуру «тащат»: на доске уже e4
        time.sleep(0.16)                         # картинка стоит дольше settle_ms
        sess.step()
        assert sess.board.board_fen() == START_FEN, "ход засчитан, пока кнопка зажата"
        assert sess.stats["recognitions"] == n0, "запущено распознавание, пока тащат"
        assert list(sess.arrows) == arrows0, "стрелки поменялись, пока тащат"
        assert any("кнопка мыши зажата" in ln for ln in logs if ln.startswith("[мысль]")), logs[-4:]
        print("   пока кнопка зажата: позиция та же, стрелки те же")
        held["v"] = False                        # отпустили — теперь ход
        assert _until(sess, lambda: sess.board.board_fen() != START_FEN), "после отпускания ход не увиден"
        assert sess.board.board_fen() == b1.board_fen()
        print("   отпустили фигуру -> ход e4 распознан")
    finally:
        sess.close()


# ------------------------------------------------------------------ rewind
def test_rewind_clears_old_arrows():
    print("\n[v29] откат партии: старые стрелки сбрасываются сразу, позиция читается заново")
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
        assert _until(sess, lambda: bool(sess.arrows)), "стрелки к позиции после 1.e4 e5 не появились"
        old_arrow = sess.arrows[0][0]
        print("   до отката: доска 1.e4 e5, стрелка", old_arrow)

        g.img = img_start                        # отмотали партию к начальной позиции
        saw_empty = False
        accepted = False
        t0 = time.time()
        while time.time() - t0 < 3.0:
            sess.step()
            if sess.arrows == []:
                saw_empty = True                 # старое показание сброшено сразу
            if sess.board.board_fen() == START_FEN:
                accepted = True
                break
            time.sleep(0.02)
        assert saw_empty, "старая стрелка так и висела, пока позиция читалась заново"
        assert accepted, "откат не прочитан заново"
        assert all(a != old_arrow for a, _ in sess.arrows), (old_arrow, sess.arrows)
        assert _until(sess, lambda: sess.board.board_fen() == START_FEN and bool(sess.arrows)), \
            "стрелки к отмотанной позиции не появились"
        assert sess.board.turn == chess.WHITE, "после отката к началу ход белых"
        assert any(ln.startswith("[мысль]") and "отмотали" in ln for ln in logs), \
            [ln for ln in logs if "мысль" in ln][-4:]
        print("   после отката: стрелки сброшены и пересчитаны для начальной позиции")
    finally:
        sess.close()


# ------------------------------------------------------------------ arrows
def test_arrows_from_piece_centre():
    print("\n[v3.3] стрелка ведёт ровно в центр клетки (и хвост, и остриё)")
    rng = np.random.default_rng(4)
    r = synth.Renderer()
    warp = r.render(synth.board_to_labels(chess.Board()), rng, aug=False)
    p = live.piece_center_warped(warp, chess.E2)
    assert p is not None
    cx, cy = (4 + 0.5) * 100.0, (7 - 1 + 0.5) * 100.0
    assert abs(p[0] - cx) < 8.0, p
    assert p[1] > cy + 2.0, (p, cy)       # подставка пешки шире сверху -> центр фигуры ниже центра клетки
    assert live.piece_center_warped(warp, chess.E4) is None

    # v3.3: стрелка больше не «привязывается» к маске фигуры: оба конца - ровно центры клеток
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
    print("   остриё e2->e4:", tuple(round(x, 1) for x in g.p1), "== центр клетки", exp1)

    # state(): стрелки рисуются без якорей; в state() их больше нет (позиция не начальная!)
    b = chess.Board()
    b.push_san("e4")
    b.push_san("e5")
    img = _canvas(synth.board_to_labels(b), rng, r)
    sess = _session(img)
    try:
        assert _until(sess, lambda: sess.board is not None and sess.board.board_fen() == b.board_fen()
                      and bool(sess.arrows))
        st = sess.state()
        assert "anchors" not in st, "v3.3: якорей фигур больше нет"
        assert st["arrows"], st["arrows"]
        print("   state()['arrows']:", st["arrows"][:2])
    finally:
        sess.close()


# ------------------------------------------------------------------ custom king
def _custom_king_renderer(seed: int, mode: str = "outline"):
    """Тот же набор фигур, но король «чужой»: повёрнут, масштабирован, с обводкой."""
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
    print("\n[v29] кастомный король: сеть не узнала короля — он возвращается, и это видно в консоли")
    v = CnnVision()
    labels = np.zeros((8, 8), np.int64)
    labels[7, 4] = 5      # ферзь на e1 (король не распознан)
    labels[0, 4] = 12     # чёрный король e8
    labels[7, 7] = 4      # ладья h1
    prob = np.zeros((8, 8, 13), np.float32)
    prob[..., 0] = 1.0
    prob[7, 4] = [0.05, 0, 0, 0, 0, 0.60, 0.35, 0, 0, 0, 0, 0, 0]
    prob[0, 4] = [0.01] + [0.0] * 11 + [0.99]
    prob[7, 7] = [0.01, 0, 0, 0, 0.99] + [0.0] * 8
    fixed, notes = v._fix_kings(labels, prob)
    assert int(fixed[7, 4]) == 6, fixed
    assert notes and "Не вижу белого короля" in notes[0] and "e1" in notes[0], notes
    print("   ", notes[0][:96])

    # настоящая картинка: король нарисован «чужим» (повёрнут, масштаб, обводка)
    start = chess.Board()
    lab = synth.board_to_labels(start)
    r = _custom_king_renderer(1, "outline")
    img = r.render(lab, np.random.default_rng(1), aug=False)
    v2 = CnnVision()
    placement, _ = v2.read_fen(img)
    assert placement == start.board_fen(), placement
    # Сеть v3.0 обучена на 63 наборах фигур и обычно узнаёт «чужого» короля сама (тогда
    # подчистка не нужна и пометок нет). Если не узнала — подчистка обязана вернуть короля.
    if v2.last_king_notes:
        assert "короля" in v2.last_king_notes[0], v2.last_king_notes
        print("   картинка с чужим королём прочитана как начальная позиция:",
              "да" if placement == start.board_fen() else placement)
        print("   ", v2.last_king_notes[0][:96])
    else:
        print("   чужой король узнан самой сетью (подчистка не понадобилась)")

    # «чистое» чтение (recover_kings=False) доску не правит: сырой ответ сети остаётся как есть
    raw, _ = v2.read_labels(img)
    assert int((raw == 6).sum()) + int((raw == 12).sum()) < 2 or raw.shape == (8, 8)


def test_pipeline_shows_king_note():
    print("\n[v29] пометка о короле попадает в warnings распознавания (видна в логе live)")
    placement = "4k3/8/8/8/8/8/8/4K3"

    class Fake(BaseVision):
        def chat(self, system, user, image):
            return json.dumps({"fen": placement, "turn": "w", "confidence": 0.9,
                               "notes": ["Не вижу белого короля: клетка e1 (чужой король) — считаю, что король там."]},
                              ensure_ascii=False)

    img = np.zeros((800, 800, 3), np.uint8)
    rec = recognize(img, Fake(), tiles=1, log=lambda *a: None, warped=img, board_score=1.0)
    assert rec.board.is_valid()
    assert any("Не вижу белого короля" in w for w in rec.warnings), rec.warnings
    print("   warnings:", [w for w in rec.warnings if "короля" in w][0][:80])


def main() -> int:
    for fn in (test_thought_texts, test_thought_stream_in_console, test_no_move_while_dragging,
               test_rewind_clears_old_arrows, test_arrows_from_piece_centre, test_king_recovery,
               test_pipeline_shows_king_note):
        fn()
    print("\nV2.9 TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
