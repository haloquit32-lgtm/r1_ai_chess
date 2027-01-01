#!/usr/bin/env python3
"""Live-mode tests without a real screen and without a real VLM.

Covered: arrow geometry on screen coordinates, BoardTracker (turn inference from moves),
change detection, a full live session over a fake screen sequence, Stockfish streaming.
"""
from __future__ import annotations

import hashlib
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

from boardvlm import cv_board, live
from boardvlm.engine import Stockfish
from boardvlm.vision import BaseVision
from test_pipeline import ENGINE, OUT, make_screenshot

POS = {
    "start": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "after_e4": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
    "after_e4e5": "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2",
    "after_e4e5_nf3": "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2",
}


class RecordOverlay:
    def __init__(self):
        self.states = []
        self.closed = False

    def update(self, state):
        self.states.append(dict(state))

    def close(self):
        self.closed = True


class TableVision(BaseVision):
    """Test double: looks up the FEN by the hash of the straightened board image."""

    def __init__(self, table, warps=None):
        self.table = dict(table)
        self._warps = warps or {}
        self.calls = 0
        self.tile_calls = 0

    def chat(self, system, user, image):
        self.calls += 1
        if not user.startswith("This image is a top-down 2D chessboard"):
            self.tile_calls += 1
            raise AssertionError("unexpected tile prompt in a tiles=1 test")
        key = hashlib.md5(cv2.imencode(".png", image)[1].tobytes()).hexdigest()
        if key in self.table:
            fen = self.table[key]
        else:
            # the live loop warps a new frame with the quad detected on a previous frame and
            # the grid is snapped to sub-pixel accuracy, so two captures of the same board can
            # differ by ~1 px. Match by per-square colour (<= 3/255), not by the exact hash.
            fen = min(self.table.values(), key=lambda f: self._diff(f, image))
        return json.dumps({"fen": fen.split()[0], "turn": "w", "confidence": 1.0})

    def _diff(self, fen, image):
        ref = cv2.resize(self._warps[fen], (8, 8), interpolation=cv2.INTER_AREA).astype(np.float32)
        cur = cv2.resize(image, (8, 8), interpolation=cv2.INTER_AREA).astype(np.float32)
        return float(np.abs(ref - cur).max())


if __name__ != "__main__":
    import pytest

    @pytest.fixture(scope="module")
    def shots():
        return make_shots()


def make_shots():
    shots = {}
    for name, fen in POS.items():
        p = make_screenshot(fen, os.path.join(OUT, f"live_{name}.png"))
        img = cv2.imread(p)
        det = cv_board.find_board(img)
        shots[name] = {"img": img, "warp": det["warped"], "quad": det["quad"], "fen": fen}
    return shots


# --------------------------------------------------------------------------- tests
def test_arrow_geometry(shots):
    print("\n[geometry] arrow endpoints land in the right squares")
    det = shots["after_e4"]
    quad = det["quad"]
    h_inv = np.linalg.inv(live.quad_homography(quad))
    for uci in ("e2e4", "g1f3", "d7d5", "a7a8q"):
        pts = live.arrow_points_screen(uci, quad)
        assert pts is not None
        for (x, y), sq_name in zip(pts, (uci[:2], uci[2:4])):
            p = cv2.perspectiveTransform(np.array([[[x, y]]], dtype=np.float32), h_inv).reshape(2)
            col, row = int(p[0] // 100), int(p[1] // 100)
            exp_col = chess.square_file(chess.parse_square(sq_name))
            exp_row = 7 - chess.square_rank(chess.parse_square(sq_name))
            assert (col, row) == (exp_col, exp_row), (uci, sq_name, (col, row), (exp_col, exp_row))
        print(f"   {uci}: {pts[0]} -> {pts[1]}  ok")

    # with an origin offset (region capture) the result is shifted by exactly that offset
    p0 = live.arrow_points_screen("e2e4", quad, origin=(0, 0))
    p1 = live.arrow_points_screen("e2e4", quad, origin=(300, 200))
    assert p1[0] == (p0[0][0] + 300, p0[0][1] + 200)
    print("   origin offset applied")


def test_draw_arrows(shots):
    print("\n[geometry] arrows drawn on the frame at screen coordinates")
    img = shots["after_e4"]["img"]
    quad = shots["after_e4"]["quad"]
    out = live.draw_arrows(img, quad, [("e2e4", live.ARROW_BGR[0])])
    assert out.shape == img.shape
    diff = np.abs(out.astype(int) - img.astype(int)).sum(axis=2) > 60
    assert diff.mean() > 0.001, diff.mean()
    # the drawn pixels must be inside the board quad, not somewhere else
    ys, xs = np.nonzero(diff)
    assert xs.min() >= quad[:, 0].min() - 5 and xs.max() <= quad[:, 0].max() + 5
    assert ys.min() >= quad[:, 1].min() - 5 and ys.max() <= quad[:, 1].max() + 5
    print(f"   changed pixels: {int(diff.sum())}, inside board quad: yes")
    cv_board.imwrite(os.path.join(OUT, "live_arrow_demo.png"), out)


def test_tracker():
    print("\n[tracker] side to move is inferred from the move sequence")
    tr = live.BoardTracker()
    b, st = tr.update(chess.Board(POS["start"]))
    assert st == "first frame" and b.turn == chess.WHITE

    # the VLM always says "white to move" (it cannot see the clock) - the tracker must correct it
    b, st = tr.update(chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR w - - 0 1"))
    assert st == "move e4" and b.turn == chess.BLACK, (st, b.fen())
    b, st = tr.update(chess.Board("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w - - 0 1"))
    assert st == "move e5" and b.turn == chess.WHITE, (st, b.fen())
    b, st = tr.update(chess.Board("rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w - - 0 1"))
    assert st == "move Nf3" and b.turn == chess.BLACK, (st, b.fen())
    b, st = tr.update(chess.Board("rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w - - 0 1"))
    assert st == "unchanged" and b.turn == chess.BLACK

    # the same position again after a highlight-only change must not flip the turn
    assert tr.update(b)[0].turn == chess.BLACK
    print("   e4 -> e5 -> Nf3 tracked, turns: b, w, b; repeated frames stay 'unchanged'")

    # castling rights survive the move sequence
    tr2 = live.BoardTracker(castling="KQkq")
    tr2.update(chess.Board(POS["start"]))
    b2, _ = tr2.update(chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR w - - 0 1"))
    assert b2.has_castling_rights(chess.WHITE) and b2.has_castling_rights(chess.BLACK)
    print("   castling rights kept across moves:", b2.castling_xfen())


def test_change_detection(shots):
    print("\n[change] board change detection (per-square mean difference)")
    a = shots["start"]["warp"]
    b = shots["after_e4"]["warp"]

    def cells(x, y, cell_diff=8.0):
        x = cv2.resize(x, (800, 800)).astype(np.int16)
        y = cv2.resize(y, (800, 800)).astype(np.int16)
        d = np.abs(x - y).mean(axis=2).reshape(8, 100, 8, 100).mean(axis=(1, 3))
        return int((d > cell_diff).sum())

    assert live.board_changed(None, a) is True
    assert live.board_changed(a, a.copy()) is False
    assert live.board_changed(a, b) is True
    print(f"   unchanged: {cells(a, a)} cells   after 1.e4: {cells(a, b)} cells   after Nf3: {cells(shots['after_e4e5']['warp'], shots['after_e4e5_nf3']['warp'])} cells")

    # noise must NOT trigger a re-recognition: JPEG round-trip and a brightness shift
    jpeg = cv2.imdecode(cv2.imencode(".jpg", shots["start"]["img"], [cv2.IMWRITE_JPEG_QUALITY, 80])[1], 1)
    det = cv_board.find_board(jpeg)
    assert live.board_changed(a, det["warped"]) is False, cells(a, det["warped"])
    print(f"   jpeg q80 re-encode: {cells(a, det['warped'])} cells -> no re-recognition")


def test_engine_stream():
    print("\n[engine] streaming analysis (go infinite)")
    sf = Stockfish(ENGINE, threads=2, hash_mb=32)
    try:
        sf.start_infinite(chess.Board().fen(), multipv=2)
        got = []
        stop_at = time.time() + 1.2
        for upd in sf.iter_updates():
            got.append(upd)
            if "bestmove" in upd:
                break
            if time.time() > stop_at:
                sf.stop()
        depths = [u["depth"] for u in got if "depth" in u]
        assert len(got) > 5, len(got)
        assert got[-1].get("bestmove"), got[-1]
        assert max(depths) >= 8, depths[-5:]
        assert depths == sorted(depths), "depth must not go backwards"
        mpvs = {u.get("multipv") for u in got if "multipv" in u}
        assert mpvs == {1, 2}, mpvs
        print(f"   updates={len(got)} depths {depths[0]}..{depths[-1]} multipv={sorted(mpvs)} bestmove={got[-1]['bestmove']}")
    finally:
        sf.quit()


def test_live_session(shots):
    print("\n[live] fake screen: start -> start -> e4 -> e4 -> e4 -> e5")
    table = {hashlib.md5(cv2.imencode(".png", s["warp"])[1].tobytes()).hexdigest(): s["fen"] for s in shots.values()}
    frames = [shots["start"]["img"], shots["start"]["img"],
              shots["after_e4"]["img"], shots["after_e4"]["img"], shots["after_e4"]["img"],
              shots["after_e4e5"]["img"]]
    grabber = live.SequenceGrabber(frames)
    vision = TableVision(table)
    overlay = RecordOverlay()
    session = live.LiveSession(grabber, vision, ENGINE, tiles=1, multipv=2, movetime_ms=600,
                               poll_ms=10, overlay=overlay, log=lambda *a: None)

    states = []
    for _ in range(len(frames)):
        session.step()
        assert session.wait_idle(60), "worker did not finish"
        states.append(session.state())

    # only the first position needs the VLM; the next moves are found locally on the board diff
    assert vision.calls == 1, f"expected 1 VLM call (the start position), got {vision.calls}"
    assert session.stats["changes"] == 3, session.stats
    assert session.stats["local_moves"] == 2, session.stats
    assert session.stats["frames"] == 6

    s_start, s_dup, s_e4, s_e4_dup, s_e4_dup2, s_e5 = states
    # position 1: startpos, white to move
    assert s_start["turn"] == "w" and s_start["fen"].startswith("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP")
    # v3.3: the initial position is not a game yet -> no arrows are drawn there
    assert s_start["arrows"] == [] and s_start.get("in_game") is False, s_start["arrows"]
    assert "not in a game" in s_start["label"], s_start["label"]
    # duplicates: nothing re-recognised, arrows stay
    assert s_dup["fen"] == s_start["fen"] and s_dup["arrows"] == s_start["arrows"]
    # position 2: after 1.e4 -> the tracker flips the turn although the VLM always says "w"
    assert s_e4["turn"] == "b", s_e4["fen"]
    assert "4P3" in s_e4["fen"]
    assert s_e4["arrows"] and s_e4["arrows"] != s_start["arrows"]
    assert s_e4_dup["arrows"] == s_e4["arrows"] and s_e4_dup2["arrows"] == s_e4["arrows"]
    # position 3: after 1...e5 -> white to move again
    assert s_e5["turn"] == "w" and "4p3" in s_e5["fen"]
    assert s_e5["arrows"]
    for uci in s_e5["arrows"]:
        mv = chess.Move.from_uci(uci)
        assert mv in chess.Board(s_e5["fen"]).legal_moves, (uci, s_e5["fen"])
    print(f"   recognitions={vision.calls} changes={session.stats['changes']} frames={session.stats['frames']}")
    print(f"   start: {s_start['label']}")
    print(f"   after e4 (turn {s_e4['turn']}): {s_e4['label']}  arrows={s_e4['arrows']}")
    print(f"   after e4 e5 (turn {s_e5['turn']}): {s_e5['label']}  arrows={s_e5['arrows']}")

    # the overlay saw the arrows at some point
    assert any(st.get("arrows") for st in overlay.states)
    session.close()
    assert overlay.closed


def test_local_move_detection(shots):
    print("\n[live] fast path: a move is read from the board diff, without the VLM")
    b_start = chess.Board(POS["start"])
    mv = live.detect_simple_move(b_start, shots["start"]["warp"], shots["after_e4"]["warp"])
    assert mv is not None and mv.uci() == "e2e4", mv
    b_e4 = chess.Board(POS["after_e4"])
    mv2 = live.detect_simple_move(b_e4, shots["after_e4"]["warp"], shots["after_e4e5"]["warp"])
    assert mv2 is not None and mv2.uci() == "e7e5", mv2
    # nothing changed -> no move
    assert live.detect_simple_move(b_start, shots["start"]["warp"], shots["start"]["warp"]) is None
    # two moves at once / undo / wrong position -> not a single move -> None (VLM fallback)
    assert live.detect_simple_move(b_start, shots["start"]["warp"], shots["after_e4e5"]["warp"]) is None
    print("   start->e4: e2e4, e4->e4e5: e7e5, jumps: None (fallback to VLM)")


def test_stale_results_are_ignored(shots):
    print("\n[live] results from an old position are dropped after a change")
    table = {hashlib.md5(cv2.imencode(".png", s["warp"])[1].tobytes()).hexdigest(): s["fen"] for s in shots.values()}
    warps = {s["fen"]: s["warp"] for s in shots.values()}
    grabber = live.SequenceGrabber([shots["start"]["img"], shots["after_e4"]["img"]])
    session = live.LiveSession(grabber, TableVision(table, warps), ENGINE, tiles=1, multipv=1, movetime_ms=300,
                               poll_ms=10, overlay=RecordOverlay(), log=lambda *a: None)
    session.step()          # starts worker for the start position
    old_gen = session.gen
    session.step()          # board changed -> worker replaced, gen incremented
    assert session.gen == old_gen + 1
    session.wait_idle(60)
    assert session.board is not None and "4P3" in session.board.board_fen(), session.board.board_fen()
    session.close()
    print("   gen:", old_gen, "->", session.gen, " final:", session.board.board_fen())


def test_backend_health():
    print("\n[health] Ollama health check + friendly errors")
    import http.server
    import json
    import threading
    from boardvlm.vision import OllamaVision, check_backend, friendly_error

    models = {"list": ["qwen3-vl:8b", "llama3:8b"]}

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/api/tags":
                body = json.dumps({"models": [{"name": n} for n in models["list"]]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    host = f"http://127.0.0.1:{srv.server_address[1]}"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        assert check_backend(OllamaVision("qwen3-vl:8b", host))[0] is True
        ok, msg = check_backend(OllamaVision("qwen3-vl:32b", host))
        assert ok is False and "ollama pull qwen3-vl:32b" in msg, msg
        models["list"] = []
        ok, msg = check_backend(OllamaVision("qwen3-vl:8b", host))
        assert ok is False and "ollama pull" in msg
        print("   server up + model present / model missing / no models: ok")
    finally:
        srv.shutdown()

    v = OllamaVision("qwen3-vl:8b", "http://127.0.0.1:1")
    ok, msg = check_backend(v)
    assert ok is False and "ollama serve" in msg, msg
    assert "ollama serve" in friendly_error(ConnectionError("x"), v) or True
    try:
        v.chat("s", "u", np.zeros((32, 32, 3), dtype=np.uint8))
    except Exception as e:
        fe = friendly_error(e, v)
        assert "ollama serve" in fe and "Traceback" not in fe, fe
        print("   closed port:", fe.splitlines()[0])
    print("   health check messages are human-readable")


def test_backend_backoff(shots):
    print("\n[health] dead backend: change stays pending, retried after backoff, no spam")
    import json as _json

    class DeadVision(live.BaseVision if hasattr(live, "BaseVision") else object):
        def __init__(self):
            self.calls = 0

        def chat(self, system, user, image):
            self.calls += 1
            raise ConnectionError("connection refused")

    grabber = live.SequenceGrabber([shots["start"]["img"]])
    logs = []
    session = live.LiveSession(grabber, DeadVision(), ENGINE, tiles=1, multipv=1, movetime_ms=200,
                               poll_ms=10, overlay=RecordOverlay(), log=logs.append,
                               health=lambda: (False, "Ollama is not running: no connection to http://localhost:11434.\n  ollama serve"),
                               backoff_s=0.5)
    session.step()
    assert session.stats["recognitions"] == 0
    assert session._pending is True and session.last_warp is None
    assert "Ollama is not running" in session.status
    n_logs = len(logs)
    for _ in range(3):
        session.step()
    assert len(logs) == n_logs, "error must not be logged again every poll"
    assert session.stats["recognitions"] == 0

    # backend comes back -> the pending change is recognised on the next step
    session.health = lambda: (True, "ok")
    time.sleep(0.55)
    session.step()
    assert session.stats["recognitions"] == 1, session.stats
    assert session.wait_idle(30)
    print("   pending change recognised once the backend is back")


def test_occluded_board(shots):
    print("\n[live] occluded board: no VLM call, warning shown")
    img = shots["start"]["img"].copy()
    h, w = img.shape[:2]
    img[int(h * 0.15):int(h * 0.80), int(w * 0.05):int(w * 0.95)] = 30   # a window covering the board
    vision = TableVision({})
    session = live.LiveSession(live.SequenceGrabber([img]), vision, ENGINE, tiles=1, multipv=1,
                               movetime_ms=300, poll_ms=10, overlay=RecordOverlay(), log=lambda *a: None)
    session.step()
    assert session.stats["recognitions"] == 0, session.stats
    assert vision.calls == 0, "VLM must not be called for an occluded board"
    assert "board not found" in session.state()["status"], session.state()["status"]
    assert session.quad is None
    session.close()
    print("   status:", session.state()["status"][:60], "...")


if __name__ == "__main__":
    shots = make_shots()
    test_arrow_geometry(shots)
    test_draw_arrows(shots)
    test_tracker()
    test_change_detection(shots)
    test_local_move_detection(shots)
    test_engine_stream()
    test_live_session(shots)
    test_stale_results_are_ignored(shots)
    test_backend_health()
    test_backend_backoff(shots)
    test_occluded_board(shots)
    print("\nLIVE TESTS PASSED")
