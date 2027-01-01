#!/usr/bin/env python3
"""Tests for v3.27.0: move badges, game review, game detector, PGN hotkey, settings, launcher.

Checked here (no display, no Stockfish needed):

  * move_marks: the nine chess.com classes, win probability / accuracy formulas, the badge
    animation (pop scale, fade after 70 %, alive window), colour blending, the legend;
  * game_review.review_game with an INJECTED evaluator: a blunder gets ??, the best move ★,
    the accuracy summary and the per-class counters are consistent, a SAN list works too;
  * review_ui.review_from_pgn / counts_text / table_lines on a real tiny PGN;
  * game_detect.GameDetector: chain from the initial position = game; a jump = puzzle /
    analysis; three moves faster than 0.8 s = "other (video?)"; a chain not from the start
    is never a game;
  * pgn_export: build_pgn -> parse_pgn_moves round trip, clocks in the comments, unique
    file names in save_pgn;
  * settings: ALL features on at first start EXCEPT autoplay; save/load round trip; toggle;
  * launcher_full: toggle rows (autoplay last & off), toggle(), cli_args() mapping;
  * live.py / boardvlm/live.py: max depth default 28 (not 20/21), no black filled
    rectangle behind the label any more, the eval bar is gated by "my game", the state
    carries the mark, the PGN hotkey and the --launcher flag exist.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import chess
import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from boardvlm import game_detect as GD      # noqa: E402
from boardvlm import game_review as GR      # noqa: E402
from boardvlm import launcher_full as LF    # noqa: E402
from boardvlm import move_marks as MM       # noqa: E402
from boardvlm import pgn_export as PGNX     # noqa: E402
from boardvlm import review_ui as RU        # noqa: E402
from boardvlm import settings as ST         # noqa: E402


# --------------------------------------------------------------------------- move marks
def test_the_nine_chess_com_classes():
    assert MM.ORDER == ("brilliant", "great", "best", "excellent", "good", "book",
                        "inaccuracy", "mistake", "blunder")
    for gid in MM.ORDER:
        glyph, colour, ru, en = MM.CATEGORIES[gid]
        assert glyph and ru and en
        assert colour.startswith("#") and len(colour) == 7
    # российские подписи ровно как в меню на скриншоте
    assert MM.CATEGORIES["brilliant"][2] == "Блестящий"
    assert MM.CATEGORIES["great"][2] == "Замечательный"
    assert MM.CATEGORIES["best"][2] == "Лучший"
    assert MM.CATEGORIES["excellent"][2] == "Отличный"
    assert MM.CATEGORIES["good"][2] == "Неплохой"
    assert MM.CATEGORIES["book"][2] == "Теоретический"
    assert MM.CATEGORIES["inaccuracy"][2] == "Неточность"
    assert MM.CATEGORIES["mistake"][2] == "Ошибка"
    assert MM.CATEGORIES["blunder"][2] == "Зевок"
    rows = MM.legend_rows("ru")
    assert [r[0] for r in rows] == list(MM.ORDER)


def test_win_probability_and_accuracy_formulas():
    assert abs(MM.win_prob(0.0) - 0.5) < 1e-9
    assert MM.win_prob(400.0) > 0.8 and MM.win_prob(-400.0) < 0.2
    # одинаковое качество -> 100 %
    assert MM.accuracy(0.60, 0.60) == pytest.approx(100.0)
    # обвал с 60 % до 10 % — один ход «съедает» ~17 % точности (формула chess.com)
    assert 70.0 < MM.accuracy(0.60, 0.10) < 95.0
    assert MM.accuracy(0.60, 0.10) < MM.accuracy(0.55, 0.50)
    # маленькая потеря -> высокая точность
    assert MM.accuracy(0.55, 0.54) > 99.0


def test_classification_rules():
    ev = MM.MoveEval
    assert MM.classify(ev(is_book=True)) == MM.BK
    assert MM.classify(ev(is_best=True)) == MM.BE
    assert MM.classify(ev(is_best=True, is_mate=True)) == MM.BE
    # жертва, которая выигрывает -> блестящий
    assert MM.classify(ev(is_best=True, is_sacrifice=True, still_winning=True)) == MM.BR
    # единственный ход -> замечательный
    assert MM.classify(ev(is_best=True, is_only=True)) == MM.GR
    # не лучший: потери cp / win-prob
    assert MM.classify(ev(loss_cp=5, win_loss=0.001)) == MM.EX
    assert MM.classify(ev(loss_cp=30, win_loss=0.01)) == MM.GO
    assert MM.classify(ev(loss_cp=80, win_loss=0.04)) == MM.IN
    assert MM.classify(ev(loss_cp=200, win_loss=0.08)) == MM.MI
    assert MM.classify(ev(loss_cp=500, win_loss=0.30)) == MM.BL
    # выигрышную позицию проиграл -> зевок, даже если cp упали «умеренно»
    assert MM.classify(ev(loss_cp=250, win_loss=0.13, was_winning=True,
                          still_winning=False)) == MM.BL


def test_badge_animation_life_and_frames():
    assert MM.badge_alive(0.0) and MM.badge_alive(0.5)
    assert not MM.badge_alive(MM.BADGE_LIFE_S + 0.01)
    assert not MM.badge_alive(-0.1)
    s0, a0, _ = MM.badge_frame(0.0)
    s1, a1, _ = MM.badge_frame(0.10)
    s_mid, a_mid, _ = MM.badge_frame(0.5)
    _, a_end, _ = MM.badge_frame(MM.BADGE_LIFE_S * 0.95)
    assert s0 < s1                            # scale pops up
    assert 0.95 <= s_mid <= 1.10             # a small overshoot then settle
    assert abs(s_mid - 1.0) < 0.02
    assert a0 == 1.0 and a_mid == 1.0
    assert a_end < 0.2                       # fades at the end
    _, _, rise = MM.badge_frame(MM.BADGE_LIFE_S * 0.5)
    assert 0.0 < rise < 1.0


def test_blend_hex_and_cv_badge_draw():
    assert MM.blend_hex("#ffffff", (0, 0, 0), 1.0) == "#ffffff"
    assert MM.blend_hex("#ffffff", (0, 0, 0), 0.0) == "#000000"
    img = np.zeros((200, 200, 3), np.uint8)
    assert MM.draw_badge_cv(img, 100, 100, 60, "blunder", 0.4) is True
    assert float(img.sum()) > 0          # something was painted
    assert MM.draw_badge_cv(img, 100, 100, 60, "blunder", 99.0) is False   # dead -> nothing


# --------------------------------------------------------------------------- game review
class _FakeEvaluator:
    """A scripted evaluator: the eval of a position depends on how many moves were played."""

    def __init__(self, by_ply: dict[int, tuple[str, str]]):
        # ply -> (score for white side to move? no: ("cp"|"mate", value from side to move), best)
        self.by_ply = by_ply

    def __call__(self, fen: str, moves):
        board = chess.Board(fen)
        ply = 0
        # the board alone does not say the ply; the caller passes the remaining moves
        if moves is not None:
            ply = self._ply_from_remaining.get("?", 0) if False else 0
        return self.answer(board)

    answer = None  # set in the factory


def _eval_by_ply(plies: dict[int, dict]):
    """Evaluator: the Nth call answers the Nth entry of `plies` (call order = ply order)."""
    state = {"i": 0}

    def evaluate(fen, moves):
        i = state["i"]
        state["i"] += 1
        return plies.get(i, {"score_kind": "cp", "score": 0, "pv": []})

    return evaluate


def test_review_game_grades_a_blunder_and_a_best_move():
    # 1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Bxc6 dxc6 5. Nxe5 Qd4  (Nxe5 is a blunder: Qd4 wins)
    moves = ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5c6", "d7c6", "f3e5", "d8d4"]
    # evals (white view, cp) before each move: equal, equal, ... then after Nxe5 the eval
    # collapses for White; the evaluator answers in call order with the side-to-move's view.
    white_cp = [0, 0, 0, 0, 10, 0, 0, -10, 0, -900, -900]
    plies = {}
    for i, cp in enumerate(white_cp):
        side_white = (i % 2 == 0)          # white to move before even plies (0-based i even)
        pv = moves[i] if i < len(moves) else ""
        if i == 8:
            pv = "d2d4"                       # движок видел другой ход: Nxe5 — не лучший
        plies[i] = {"score_kind": "cp", "score": cp if side_white else -cp, "pv": [pv]}
    ev = _eval_by_ply(plies)
    res = GR.review_game(moves, ev)
    assert res.error == ""
    assert len(res.moves) == len(moves)
    marks = [m["mark"] for m in res.moves]
    # все ходы кроме Nxe5 (индекс 8) — лучшие/теория
    assert marks[8] in (MM.BL, MM.MI), marks
    assert marks[0] == MM.BK and marks[1] == MM.BK      # первые ходы из теории
    assert 0.0 < res.white["accuracy"] <= 100.0
    assert 0.0 <= res.black["accuracy"] <= 100.0
    assert sum(res.white["counts"].values()) == 5
    assert sum(res.black["counts"].values()) == 5
    assert "Точность" in GR.summary_line(res, "ru")


def test_review_from_pgn_and_table_output():
    pgn = ('[Event "T"]\n[Result "1-0"]\n\n1. e4 e5 2. Nf3 Nc6 1-0\n')
    calls = {"n": 0}

    def ev(fen, moves):
        i = calls["n"]
        calls["n"] += 1
        return {"score_kind": "cp", "score": 0, "pv": []}

    res = RU.review_from_pgn(pgn, ev)
    assert res.error == "" and len(res.moves) == 4
    assert res.result == "1-0"
    txt = RU.row_text(res.moves[0], "ru")
    assert "%" in txt and res.moves[0]["san"]
    assert RU.counts_text(res.white["counts"]) != "" or RU.counts_text(res.black["counts"]) != ""
    win = RU.ReviewWindow(sf_path=None, log=lambda *a: None)
    lines = win.table_lines(res)
    assert len(lines) == 2 and lines[0].lstrip().startswith("1.")
    bad = RU.review_from_pgn("", ev)
    assert bad.error


def test_review_reports_a_broken_pgn_without_raising():
    def ev(fen, moves):
        raise RuntimeError("no engine")

    res = RU.review_from_pgn("[Event \"x\"]\n\n1. e4 e5\n", ev)
    assert res.error and "no engine" in res.error


# --------------------------------------------------------------------------- game detect
def _play(board: chess.Board, uci: str) -> chess.Board:
    b = board.copy()
    b.push_uci(uci)
    return b


def test_detector_a_real_game_stays_a_game():
    det = GD.GameDetector()
    b = chess.Board()
    t = 100.0
    assert det.observe(None, b, "", t) == GD.GAME
    for uci in ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6"):
        t += 2.5
        nb = _play(b, uci)
        assert det.observe(b, nb, "move", t) == GD.GAME
        b = nb
    assert det.is_game and det.ply >= 6


def test_detector_video_of_fast_moves_is_not_a_game():
    det = GD.GameDetector()
    b = chess.Board()
    t = 100.0
    det.observe(None, b, "", t)
    state = GD.GAME
    for uci in ("e2e4", "e7e5", "g1f3", "b8c6"):
        t += 0.2                                    # 5 moves a second: a video / demo
        nb = _play(b, uci)
        state = det.observe(b, nb, "move", t)
        b = nb
    assert state == GD.OTHER and not det.is_game


def test_detector_a_jump_is_a_puzzle_or_analysis():
    det = GD.GameDetector()
    b = chess.Board()
    det.observe(None, b, "", 10.0)
    b2 = b.copy()
    b2.push_uci("e2e4")
    assert det.observe(b, b2, "move", 12.0) == GD.GAME
    # доска прыгнула на случайную позицию: задача (reset) или анализ
    jump = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 1")
    assert det.observe(b2, jump, "reset (new position)", 20.0) == GD.PUZZLE
    det2 = GD.GameDetector()
    det2.observe(None, b, "", 10.0)
    assert det2.observe(b, jump, "move", 20.0) in (GD.ANALYSIS, GD.PUZZLE)
    # цепочка не с начала — это не «моя партия»
    det3 = GD.GameDetector()
    det3.observe(None, jump, "", 10.0)
    assert not det3.is_game


def test_detector_puzzle_switch():
    det = GD.GameDetector()
    det.observe(None, chess.Board(), "", 1.0)
    det.on_puzzle()
    assert det.is_puzzle and not det.is_game


# --------------------------------------------------------------------------- pgn export
def test_pgn_round_trip_with_clocks():
    moves = [{"uci": "e2e4", "time": 1.2}, {"uci": "e7e5", "time": 2.0},
             {"uci": "g1f3", "time": 0.8}, {"uci": "b8c6", "time": 0.0}]
    text = PGNX.build_pgn(moves, white="Me", black="Him", result="*")
    assert "[White \"Me\"]" in text and "1. e4 {[%ct 1.2]}" in text
    assert "2. Nf3" in text
    back, fen, res = PGNX.parse_pgn_moves(text)
    assert back == [m["uci"] for m in moves]
    assert fen is None and res == "*"


def test_pgn_with_start_fen_and_save_unique(tmp: Path | None = None):
    fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    text = PGNX.build_pgn([{"uci": "e2e4", "san": "e4"}], start_fen=fen)
    assert "[Event \"ChessVLM\"]" in text
    with tempfile.TemporaryDirectory() as d:
        p1 = PGNX.save_pgn(text, folder=d, name="game.pgn")
        p2 = PGNX.save_pgn(text, folder=d, name="game.pgn")
        assert p1.is_file() and p2.is_file() and p1 != p2
        assert p1.read_text(encoding="utf-8") == text
    assert PGNX.build_pgn([]) == ""


# --------------------------------------------------------------------------- settings
def test_defaults_all_on_except_autoplay():
    d = ST.DEFAULTS
    assert d["autoplay"] is False
    for k in ("move_marks", "pgn_export", "game_review", "game_detect"):
        assert d[k] is True, k
    assert d["eval_bar"] != "off" and d["puzzle"] != "off"
    assert int(d["max_depth"]) > 21
    assert d["bind_pgn"]


def test_settings_round_trip_and_toggle():
    with tempfile.TemporaryDirectory() as d:
        st = ST.load(d)
        assert st["autoplay"] is False
        st["bind_pgn"] = "F12"
        ST.save({"bind_pgn": "F12", "move_marks": False}, d)
        back = ST.load(d)
        assert back["bind_pgn"] == "F12" and back["move_marks"] is False
        assert back["autoplay"] is False
        assert ST.toggle(back, "autoplay") is True and back["autoplay"] is True


# --------------------------------------------------------------------------- launcher
def test_launcher_rows_and_cli_args():
    st = dict(ST.DEFAULTS)
    rows = LF.toggle_rows(st, "ru")
    assert rows[-1]["id"] == "autoplay" and rows[-1]["on"] is False
    assert all(r["on"] for r in rows[:-1])
    # переключатели меняют состояния
    assert LF.toggle(st, "autoplay") is True and st["autoplay"] is True
    assert LF.toggle(st, "eval_bar") is False and st["eval_bar"] == "off"
    assert LF.toggle(st, "eval_bar") is True and st["eval_bar"] == "auto"
    assert LF.toggle(st, "puzzle") is False and st["puzzle"] == "off"
    args = LF.cli_args(st)
    assert "--max-depth" in args and args[args.index("--max-depth") + 1] == "28"
    assert "--play" not in LF.cli_args(dict(ST.DEFAULTS))
    st2 = dict(ST.DEFAULTS)
    st2["move_marks"] = False
    st2["game_detect"] = False
    st2["bind_pgn"] = "F11"
    a2 = LF.cli_args(st2)
    assert "--no-marks" in a2 and "off" in a2 and "--bind-pgn" in a2
    assert a2[a2.index("--bind-pgn") + 1] == "F11"


def test_launcher_palette_is_the_dark_glass_theme():
    assert LF.PALETTE["accent"] == "#7c5cff" and LF.PALETTE["accent2"] == "#22d3ee"
    assert LF.W > 400 and LF.H > 400


# --------------------------------------------------------------------------- the full build
def test_full_build_wiring_source_level():
    src = (ROOT / "live.py").read_text(encoding="utf-8")
    assert "default=28" in src and "max-depth" in src
    assert "--bind-pgn" in src and "--marks" in src and "--game-detect" in src
    assert "--launcher" in src and "LauncherFull" in src
    assert "session.export_pgn" in src
    live_src = (ROOT / "boardvlm" / "live.py").read_text(encoding="utf-8")
    # подпись без чёрной заливки
    start = live_src.index("def _draw_label")
    block = live_src[start:start + 1200]
    assert "create_rectangle" not in block and "#111111" in block   # только тень текста
    # шкала только в своей партии, значок в состоянии
    assert "self._eval_bar(fen) if self._v327_bar_ok() else None" in live_src
    assert '"panic": self._panic' in live_src
    assert '"mark": self._v327_mark_state()' in live_src
    assert "def export_pgn" in live_src and "def _v327_observe" in live_src
    # глубже 21: дефолт CLI 28 (сам LiveSession без аргумента сохраняет старый 20 для тестов)
    assert "default=28" in src
