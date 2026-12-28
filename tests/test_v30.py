#!/usr/bin/env python3
"""Tests for v3.0.

* доска любого цвета и любого размера на экране (не только «коричневая на весь экран»):
  бирюзовая, сиреневая, серая, тёмная, жёлтая; 520, 300 и 180 px; на светлом и тёмном фоне
* фигуры разных наборов (lichess 2D-наборы + псевдо-3D): стартовая позиция и случайные позиции
* сквозная проверка: цветная доска 300 px в углу экрана -> find_board -> CNN -> все 64 клетки
* двуязычная «мысль» (ru/en) и описание объектов на экране (доска, тема, подсветка, панели)
"""
from __future__ import annotations

import os
import re
import sys

import chess
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from boardvlm import cv_board, scene, synth, think  # noqa: E402
from boardvlm.cnn_vision import CnnVision  # noqa: E402

DATA = os.path.join(HERE, "data")


def _screen(board_img: np.ndarray, side: int, x: int, y: int, bg: int,
            canvas=(1080, 1920)) -> tuple[np.ndarray, np.ndarray]:
    h, w = canvas
    s = np.full((h, w, 3), bg, np.uint8)
    s[y:y + side, x:x + side] = cv2.resize(board_img, (side, side), interpolation=cv2.INTER_AREA)
    truth = np.array([[x, y], [x + side, y], [x + side, y + side], [x, y + side]], np.float32)
    return s, truth


def test_board_any_colour_any_size():
    print("\n[v30] доска любого цвета и размера: 8 тем x 3 размера")
    themes = [  # (light BGR, dark BGR, page background)
        ((240, 220, 200), (110, 150, 200), 245),   # голубая
        ((220, 205, 240), (150, 110, 180), 245),   # сиреневая
        ((238, 238, 238), (118, 118, 118), 30),    # серая на тёмной странице
        ((200, 200, 200), (80, 80, 80), 200),      # тёмно-серая
        ((230, 240, 225), (110, 160, 110), 60),    # зелёная на тёмной странице
        ((250, 240, 210), (235, 200, 140), 60),    # жёлтая, низкий контраст
        ((212, 232, 246), (96, 82, 58), 245),      # «старая бумага»
        ((255, 255, 255), (0, 0, 0), 128),         # чёрно-белая
    ]
    r = synth.Renderer()
    rng = np.random.default_rng(2026)
    lab = synth.board_to_labels(chess.Board())
    n, bad = 0, []
    for ti, (light, dark, bg) in enumerate(themes):
        r.light = np.array(light, np.float32)
        r.dark = np.array(dark, np.float32)
        board = r.render(lab, rng, aug=False)
        for side in (520, 300, 180):
            x = int(rng.integers(0, 1920 - side))
            y = int(rng.integers(0, 1080 - side))
            screen, truth = _screen(board, side, x, y, bg)
            det = cv_board.find_board(screen)
            err = float(np.abs(truth - cv_board.order_points(det["quad"])).max())
            n += 1
            if det["score"] < 0.9 or err > 3.0:
                bad.append((ti, side, round(det["score"], 2), round(err, 1), det["method"]))
    assert not bad, f"не найдены/смещены: {bad}"
    print(f"   {n} экранов: все доски найдены, ошибка углов <= 3 px, score >= 0.90")


def test_real_screens():
    print("\n[v30] настоящие скриншоты: rochess / chess.com / demo")
    for name in ("rochess_e4.jpg", "chesscom_start.jpg", "demo_e4.png"):
        img = cv_board.imread(os.path.join(DATA, name))
        det = cv_board.find_board(img)
        assert det["score"] >= 0.95, (name, det["score"])
        q = cv_board.order_points(det["quad"])
        side = float(np.linalg.norm(q[1] - q[0]))
        assert 900 < side < 1100, (name, side)
        print(f"   {name}: score {det['score']:.2f}, сторона {side:.0f} px")


def test_pieces_other_styles():
    print("\n[v30] фигуры других наборов: стартовая позиция и случайная позиция")
    r = synth.Renderer()
    v = CnnVision(flip_detect=False)
    rng = np.random.default_rng(31)
    start = synth.board_to_labels(chess.Board())
    styles = ["cburnett", "merida", "staunty", "california", "kosal", "alpha", "chessnut"]
    styles = [s for s in styles if s in r.style_names]
    assert len(styles) >= 5, r.style_names[:5]
    worst = 1.0
    for name in styles:
        i = r.style_names.index(name)
        for lab in (start, synth.random_labels(rng)):
            pred, _ = v.read_labels(r.render(lab, rng, aug=False, style=i))
            acc = float((pred == lab).mean())
            worst = min(worst, acc)
            assert acc >= 0.90, (name, acc)
        print(f"   {name}: ok")
    print(f"   худшая точность по клеткам: {worst:.3f}")


def test_end_to_end_coloured_small_board():
    print("\n[v30] сквозная проверка: цветная доска 300 px в углу экрана -> find_board -> CNN")
    r = synth.Renderer()
    v = CnnVision(flip_detect=False)
    rng = np.random.default_rng(77)
    cases = [("merida", (180, 150, 90), (90, 60, 30), 1300, 520, 245),
             ("cburnett", (70, 140, 70), (40, 90, 40), 150, 300, 30),
             ("staunty", (240, 240, 240), (120, 120, 120), 1500, 600, 245)]
    for name, light, dark, x, y, bg in cases:
        lab = synth.random_labels(rng)
        r.light = np.array(light, np.float32)
        r.dark = np.array(dark, np.float32)
        board = r.render(lab, rng, aug=False, style=r.style_names.index(name))
        screen, truth = _screen(board, 300, x, y, bg)
        det = cv_board.find_board(screen)
        assert det["score"] >= 0.9, (name, det["score"])
        err = float(np.abs(truth - cv_board.order_points(det["quad"])).max())
        assert err <= 3.0, (name, err)
        pred, _ = v.read_labels(det["warped"])
        acc = float((pred == lab).mean())
        assert acc >= 0.90, (name, acc)
        print(f"   {name}: доска найдена (ошибка {err:.1f} px), фигуры {acc:.3f}")


def test_no_board_on_plain_screen():
    print("\n[v30] пустой экран: доска не находится (никаких ложных срабатываний)")
    for bg in (245, 30):
        img = np.full((1080, 1920, 3), bg, np.uint8)
        det = cv_board.find_board(img)
        assert det["score"] < 0.9, (bg, det["score"], det["method"])
    print("   светло-серый и тёмный экран: score < 0.90")


def test_scene_description_ru_en():
    print("\n[v30] описание экрана словами (ru / en): доска, тема, подсветка, объекты вокруг")
    img = cv_board.imread(os.path.join(DATA, "rochess_e4.jpg"))
    try:
        think.set_lang("ru")
        ru = scene.describe(img)
        think.set_lang("en")
        en = scene.describe(img)
    finally:
        think.set_lang("ru")
    assert "Доска: квадрат" in ru and "Тема доски" in ru and "светлые клетки #" in ru, ru
    assert "Board: a" in en and "Board theme" in en and "light squares #" in en, en
    assert re.search(r"#[0-9A-Fa-f]{6}", ru) and re.search(r"#[0-9A-Fa-f]{6}", en)
    assert ("панель" in ru or "полоса" in ru) and ("panel" in en or "strip" in en), (ru, en)
    assert "в (" not in en and "экран" not in en, en
    print("   ru:", ru.splitlines()[3][:70])
    print("   en:", en.splitlines()[3][:70])


def test_think_bilingual():
    print("\n[v30] «мысль» на двух языках")
    b = chess.Board()
    b.push_san("e4"); b.push_san("e5"); b.push_san("Nf3")
    info = {"depth": 12, "score_kind": "cp", "score": 30, "pv": ["d2d4", "e5d4", "f3d4"]}
    try:
        think.set_lang("en")
        assert "I see a position" in think.explain_position(b)
        b1 = chess.Board(); b1.push_san("e4")
        assert "Got the move" in think.explain_move(chess.Board(), b1)
        assert "Thinking: depth" in think.explain_engine(b, info, my_turn=True)
        assert "pawn" in think.piece_ru(chess.Piece.from_symbol("P"))
        think.set_lang("ru")
        assert "Вижу позицию" in think.explain_position(b)
        assert "Понял ход" in think.explain_move(chess.Board(), b1)
        assert "Думаю: глубина" in think.explain_engine(b, info, my_turn=True)
        assert "пешка" in think.piece_ru(chess.Piece.from_symbol("P"))
        assert think.set_lang("en-US") == "en" and think.set_lang("xx") == "en"
    finally:
        think.set_lang("ru")
    print("   ru и en переключаются через --lang")


def main() -> int:
    for fn in (test_board_any_colour_any_size, test_real_screens, test_pieces_other_styles,
               test_end_to_end_coloured_small_board, test_no_board_on_plain_screen,
               test_scene_description_ru_en, test_think_bilingual):
        fn()
    print("\nV3.0 TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
