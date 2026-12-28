#!/usr/bin/env python3
"""End-to-end tests that do not need a real VLM.

They cover everything except the neural part: board detection in a screenshot,
tiling/merging, FEN validation + self-correction + repair, Stockfish UCI,
annotation.
"""
from __future__ import annotations

import json
import os
import shutil
import sys

import chess
import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from boardvlm import cv_board, fen_utils
from boardvlm.engine import Stockfish
from boardvlm.pipeline import analyze, recognize, run
from boardvlm.render import annotate, render_board
from boardvlm.vision import MockVision

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
def _find_test_engine() -> str:
    """Stockfish binary that exists on this OS: $STOCKFISH, bin/stockfish/, or PATH."""
    env = os.environ.get("STOCKFISH")
    if env and os.path.isfile(env):
        return env
    bindir = os.path.join(os.path.dirname(HERE), "bin", "stockfish")
    if sys.platform.startswith("win"):
        names = ["stockfish-windows-x86-64-avx2.exe"]
    elif sys.platform == "darwin":
        names = ["stockfish-macos-x86-64-avx2"]
    else:
        names = ["stockfish-ubuntu-x86-64-avx2"]
    for n in names:
        p = os.path.join(bindir, n)
        if os.path.isfile(p):
            return p
    if os.path.isdir(bindir):
        for n in sorted(os.listdir(bindir)):
            if n.startswith("stockfish-") and (n.endswith(".exe") == sys.platform.startswith("win")):
                return os.path.join(bindir, n)
    found = shutil.which("stockfish")     # the src archive ships without the engine
    if found:
        return found
    return os.path.join(bindir, names[0])


ENGINE = _find_test_engine()
os.makedirs(OUT, exist_ok=True)

POSITIONS = {
    "start": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "italian": "r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    "scholars_mate": "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
    "middlegame": "r2q1rk1/ppp2ppp/2npbn2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 1",
    "endgame": "8/5pk1/6p1/8/3K4/8/5PPP/8 w - - 0 1",
}


def make_screenshot(fen: str, path: str, board_px: int = 640, flipped: bool = False) -> str:
    """A board rendered into a fake app window, so detection has to find it."""
    board_img = render_board(chess.Board(fen), size=board_px, flipped=flipped, margin=24)
    canvas = Image.new("RGB", (board_px + 260, board_px + 180), (38, 40, 44))
    d = ImageDraw.Draw(canvas)
    d.rectangle([0, 0, canvas.width, 44], fill=(24, 26, 30))          # title bar
    d.rectangle([0, canvas.height - 56, canvas.width, canvas.height], fill=(24, 26, 30))  # bottom bar
    d.text((16, 14), "chess.example — game review", fill=(200, 200, 200))
    d.text((16, canvas.height - 40), "eval bar / move list placeholder", fill=(160, 160, 160))
    canvas.paste(board_img, ((canvas.width - board_img.width) // 2, 70))
    canvas.save(path)
    return path


def test_geometry():
    print("\n[geometry] board detection inside a screenshot")
    for name, fen in POSITIONS.items():
        p = make_screenshot(fen, os.path.join(OUT, f"shot_{name}.png"))
        img = cv2.imread(p)
        det = cv_board.find_board(img)
        assert det["score"] > 0.93, (name, det["score"], det["method"])
        # geometry must be right: the warped board must match a fresh render of the same position
        warped = det["warped"]
        ref = cv2.cvtColor(np.array(render_board(chess.Board(fen), size=800, margin=0)), cv2.COLOR_RGB2BGR)
        diff = float(np.abs(warped.astype(int) - ref.astype(int)).mean())
        print(f"   {name:<14} score={det['score']:.3f} method={det['method']:<12} mean_abs_diff={diff:.1f}")
        assert diff < 15, f"geometry mismatch for {name}: {diff}"


def test_tiles_and_merge():
    print("\n[tiles] merging per-tile VLM answers")
    for name, fen in POSITIONS.items():
        img = cv2.imread(os.path.join(OUT, f"shot_{name}.png"))
        for tiles in (1, 2, 4):
            rec = recognize(img, MockVision(fen), tiles=tiles, log=lambda *a: None)
            assert rec.board.board_fen() == chess.Board(fen).board_fen(), (name, tiles, rec.fen)
            assert rec.turn == ("w" if chess.Board(fen).turn else "b")
            if tiles > 1:
                assert rec.method == f"vlm-tiled-{tiles}x{tiles}", (name, tiles, rec.method)
        print(f"   {name:<14} ok for tiles=1,2,4 -> {rec.board.board_fen()}")


def test_validation_and_repair():
    print("\n[validation] typical VLM mistakes")
    good = "r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R"

    # 1. rank describes 9 files -> must be rejected by validate()
    b, probs = fen_utils.validate("r1bqk1nr/pppp1ppp/2n5/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R1", "w")
    assert b is None and probs, probs
    print("   bad rank length      -> rejected:", probs[0])

    # 2. missing king -> rejected
    b, probs = fen_utils.validate("rnbq1bnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR", "w")
    assert b is None
    print("   missing black king   -> rejected:", probs[0])

    # 3. side to move flipped (the side that just moved is in check) -> auto-fixed
    check_fen = "4k3/8/8/8/8/8/8/4R1K1 w - - 0 1"  # black king in check, but the FEN says white to move
    b, probs = fen_utils.validate(check_fen.split()[0], "w")
    assert b is not None and b.turn == chess.BLACK, probs
    print("   wrong side to move   -> auto-flipped:", probs[0])

    # 4. pawn on rank 1 -> repair drops it
    broken = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNP"
    b, fixes = fen_utils.repair(broken, "w")
    assert b is not None and fixes
    print("   pawn on rank 1       -> repaired:", fixes)

    # 5. VLM drops a piece -> self-correction loop
    def drop_a_piece(fen):
        rows = fen.split("/")
        rows[4] = rows[4].replace("2B1P3", "2B3")  # remove a white pawn, break rank length
        return "/".join(rows)

    img = cv2.imread(os.path.join(OUT, "shot_italian.png"))
    rec = recognize(img, MockVision(POSITIONS["italian"], corrupt=drop_a_piece), tiles=1, log=lambda *a: None)
    assert rec.board.board_fen() == chess.Board(POSITIONS["italian"]).board_fen()
    assert "selfcorrect" in rec.method
    print(f"   corrupted full-board -> fixed by {rec.method}")

    # 6. unrecoverable garbage -> repair or clear error
    rec = recognize(img, MockVision(POSITIONS["italian"], corrupt=lambda f: "999/8/8/8/8/8/8/8"), tiles=1,
                    log=lambda *a: None)
    assert rec.board.board_fen() == chess.Board(POSITIONS["italian"]).board_fen()
    print("   garbage answer       -> recovered via", rec.method)


def test_engine():
    print("\n[engine] Stockfish")
    with Stockfish(ENGINE, threads=2, hash_mb=64) as sf:
        rec = recognize(cv2.imread(os.path.join(OUT, "shot_scholars_mate.png")),
                        MockVision(POSITIONS["scholars_mate"]), tiles=2, log=lambda *a: None)
        a = analyze(rec, sf, movetime_ms=800, multipv=3)
        print(f"   scholar's mate -> best {a['bestmove_san']} ({a['bestmove_uci']}) eval {a['lines'][0]['eval_white']}")
        assert a["bestmove_uci"] == "h5f7", a["bestmove_uci"]
        assert a["lines"][0]["eval_kind"] == "mate"

        rec = recognize(cv2.imread(os.path.join(OUT, "shot_italian.png")),
                        MockVision(POSITIONS["italian"]), tiles=2, log=lambda *a: None)
        a = analyze(rec, sf, movetime_ms=800, multipv=3)
        print(f"   italian        -> best {a['bestmove_san']} ({a['bestmove_uci']}) eval {a['lines'][0]['eval_white']} "
              f"depth {a['depth']} pv: {' '.join(a['lines'][0]['pv_san'][:5])}")
        assert a["bestmove_uci"] in ("e1g1", "d2d3", "d2d4", "b1c3", "c2c3", "f3g5", "d1e2", "e1f1", "a2a3", "h2h3",
                                     "a2a4", "b2b3", "c2c4", "d2d3", "f3e5", "c4f7", "b2b4", "g2g4")

        rec = recognize(cv2.imread(os.path.join(OUT, "shot_endgame.png")),
                        MockVision(POSITIONS["endgame"]), tiles=2, log=lambda *a: None)
        a = analyze(rec, sf, depth=14, multipv=3)
        print(f"   endgame        -> best {a['bestmove_san']} eval {a['lines'][0]['eval_white']} depth {a['depth']}")
        assert a["bestmove_uci"]


def test_run_and_annotate():
    print("\n[run] full pipeline with mock VLM + annotated output")
    res = run(os.path.join(OUT, "shot_middlegame.png"), MockVision(POSITIONS["middlegame"]), ENGINE,
              out_prefix=os.path.join(OUT, "result"), tiles=2, movetime_ms=800, multipv=3,
              annotate_path=os.path.join(OUT, "annotated.png"), log=lambda *a: None)
    assert res["placement"] == chess.Board(POSITIONS["middlegame"]).board_fen()
    assert res["analysis"]["bestmove_uci"]
    assert os.path.exists(os.path.join(OUT, "annotated.png"))
    assert os.path.exists(os.path.join(OUT, "result.json"))
    print("   json:", json.dumps(res["analysis"]["lines"][0], ensure_ascii=False)[:160], "...")
    print("   annotated.png written")


def test_cli_engine_discovery():
    print("\n[cli] engine auto-discovery")
    import cli
    found = cli.find_engine(None)
    assert found and os.path.isfile(found), found
    if sys.platform != "win32":
        assert not found.lower().endswith(".exe"), "picked a Windows binary on a non-Windows OS"
    else:
        assert found.lower().endswith(".exe"), "picked a non-Windows binary on Windows"
    print("   auto-found:", os.path.basename(found))
    assert cli.find_engine(ENGINE) == ENGINE
    assert cli.find_engine("/definitely/not/here") is None
    print("   explicit path ok, bogus path -> None")


if __name__ == "__main__":
    test_geometry()
    test_tiles_and_merge()
    test_validation_and_repair()
    test_engine()
    test_run_and_annotate()
    test_cli_engine_discovery()
    print("\nALL TESTS PASSED")
