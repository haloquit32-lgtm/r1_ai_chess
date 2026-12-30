#!/usr/bin/env python3
"""Tests for v3.20.2-lite -- the small build: the evaluation bar + the best-move arrow.

What is checked here:
  * the lite module imports only what it needs - no boardvlm.live (no autoplay, premoves,
    puzzles, site widgets, hotkeys, tray, updater) is pulled in;
  * the loop: the screen is searched for the board ONCE, then the board area is grabbed
    (`grab_rect`), and the CNN runs only when the straight 800x800 picture really changed
    (10 ticks on an unchanged board = 1 detection, 1 read, 1 engine start);
  * a move on the board is tracked (a single legal move) and the engine restarts on it;
  * the state the overlay draws: the best move with the right colour (blue for you, light
    blue for the opponent), the evaluation bar left of the board with the score inside;
  * the bar maths (share from a Stockfish score), the clamping at the frame edge;
  * the Tk overlay: the arrow + the rounded bar polygons + the label, and the redraw
    short-circuit (the same state is not drawn twice);
  * the OpenCV bar stays inside its rect;
  * the tracker: castling, the highlight fallback, a mate = no arrow;
  * the CLI: `--version` says "chess-vlm lite <version>-lite" and `--once` prints the move.
"""
from __future__ import annotations

import io
import os
import subprocess
import sys
import time
from contextlib import redirect_stdout

import chess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from boardvlm import lite, synth  # noqa: E402
from boardvlm.cnn_vision import CnnVision  # noqa: E402
from boardvlm.lite import LITE_VERSION  # noqa: E402
from test_pipeline import ENGINE  # noqa: E402
from test_v311 import QUAD  # noqa: E402

FEN_OPENING = "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"
FEN_MATE = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"  # Fool's mate


# --------------------------------------------------------------------------- helpers
def _board_warp(fen: str, seed: int = 3201, hl=()) -> np.ndarray:
    """A straight 800x800 board image for `fen` (the CNN reader's own renderer).

    `hl` = the squares the site tints for its last move (the purple highlight of the
    screenshot); the tint is the source the turn is read from in v3.20.2.
    """
    rng = np.random.default_rng(seed)
    r = synth.Renderer()
    img = r.render(synth.board_to_labels(chess.Board(fen)), rng, aug=False).copy()
    for sq in hl:
        s_name = chess.parse_square(sq) if isinstance(sq, str) else int(sq)
        f, rk = chess.square_file(s_name), chess.square_rank(s_name)
        row, col = 7 - rk, f
        cell = img[row * 100:row * 100 + 100, col * 100:col * 100 + 100].astype(np.float32)
        tint = np.array([200, 130, 170], np.float32)            # BGR purple
        img[row * 100:row * 100 + 100, col * 100:col * 100 + 100] = np.clip(
            0.45 * cell + 0.55 * tint, 0, 255).astype(np.uint8)
    return img


def _step_until(sess, cond, timeout: float = 3.0, pause: float = 0.02) -> bool:
    """Tick the session until `cond()` is true (settle_ms delays a change on purpose)."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        sess.step()
        if cond():
            return True
        time.sleep(pause)
    return False


def _screen(warp: np.ndarray, quad=QUAD, shape=(1080, 1920)) -> np.ndarray:
    """A full screen frame: a dark page with the board at `quad`."""
    frame = np.full((shape[0], shape[1], 3), 24, np.uint8)
    x0, y0 = int(quad[0][0]), int(quad[0][1])
    x1, y1 = int(quad[2][0]), int(quad[2][1])
    frame[y0:y1, x0:x1] = warp
    return frame


class _Grabber:
    """A test screen: `grab()` gives the full frame, `grab_rect` the asked area."""

    def __init__(self, frame: np.ndarray):
        self.frame = frame
        self.rects: list[tuple[int, int, int, int]] = []
        self.grabs = 0

    def grab(self):
        self.grabs += 1
        return self.frame

    def grab_rect(self, rect):
        x0, y0, x1, y1 = (int(v) for v in rect)
        self.rects.append((x0, y0, x1, y1))
        return self.frame[y0:y1, x0:x1]

    def close(self):
        pass


def _session(frame: np.ndarray, **kw):
    kw.setdefault("log", lambda *a: None)
    g = _Grabber(frame)
    kw.setdefault("max_depth", 12)
    sess = lite.LiteSession(g, CnnVision(), ENGINE, **kw)
    return sess, g


def _wait_info(sess, timeout: float = 8.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        sess.step()
        if sess._engine_info() is not None:
            return sess._engine_info()
        time.sleep(0.05)
    return None


# --------------------------------------------------------------------------- 1. dev plan
def test_the_lite_import_graph_is_small():
    print("\n[v3.20.2-lite] the lite build does not import the live session or its features")
    code = (
        "import sys; sys.path.insert(0, %r); import boardvlm.lite; "
        "mods = ['boardvlm.live', 'boardvlm.autoplay', 'boardvlm.premove', 'boardvlm.puzzle', "
        "'boardvlm.site_ui', 'boardvlm.hotkeys', 'boardvlm.tray', 'boardvlm.updater', "
        "'boardvlm.arrow_reader', 'boardvlm.human_engine', 'boardvlm.pipeline', 'requests']; "
        "print(','.join(m for m in mods if m in sys.modules))" % ROOT
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         timeout=120).stdout.strip()
    assert out == "", f"these modules must not be imported by boardvlm.lite: {out}"
    print("   boardvlm.lite: no live / autoplay / premove / puzzle / site_ui / hotkeys / tray / "
          "updater / requests")


# --------------------------------------------------------------------------- 2. the loop
def test_board_is_found_once_and_read_only_on_a_change():
    print("\n[v3.20.2-lite] one detection, one read while the board is unchanged, a move = a read")
    frame = _screen(_board_warp(FEN_OPENING))
    sess, g = _session(frame)
    try:
        for _ in range(10):
            sess.step()
            time.sleep(0.01)
        assert sess.stats["detections"] == 1, sess.stats
        assert sess.stats["reads"] == 1, sess.stats
        assert sess.stats["changes"] == 1, sess.stats
        assert sess.stats["engine_starts"] == 1, sess.stats
        assert sess.board is not None and sess.board.board_fen() == chess.Board(FEN_OPENING).board_fen()
        print(f"   10 ticks: detections {sess.stats['detections']}, reads {sess.stats['reads']}, "
              f"changes {sess.stats['changes']}")

        # a move on the board: white plays d4.
        # v3.20.2: the change has to settle for settle_ms before it is read (a dragged piece
        # is not a move) - the loop ticks until the change is registered
        after = sess.board.copy()
        after.push(chess.Move.from_uci("d2d4"))
        g.frame = _screen(_board_warp(after.fen()))
        assert _step_until(sess, lambda: sess.stats["changes"] == 2), sess.stats
        assert sess.stats["reads"] == 2, sess.stats
        assert sess.stats["changes"] == 2, sess.stats
        assert sess.stats["engine_starts"] == 2, sess.stats
        assert sess.status == "move d4", sess.status
        assert sess.board.fen().split()[0] == after.fen().split()[0]
        print(f"   after d2d4: status '{sess.status}', reads {sess.stats['reads']}, "
              f"engine starts {sess.stats['engine_starts']}")

        # the board area is grabbed (grab_rect), the whole frame only for the detection
        assert g.grabs == 1, g.grabs
        assert g.rects, "grab_rect was never used after the board was found"
        x0, y0, x1, y1 = g.rects[0]
        assert x0 <= 100 - lite.LiteSession.BOARD_CROP_PAD or x0 <= 100, g.rects[0]
        assert x0 < 100 and y0 < 50 and x1 > 900 and y1 > 850, g.rects[0]
        print(f"   crop rect {g.rects[0]} (board at 100,50..900,850); full-frame grabs: {g.grabs}")
    finally:
        sess.close()


def test_cursor_blip_off_the_board_costs_no_read():
    print("\n[v3.20.2-lite] a change OFF the board (a cursor, a clock) is warped away - no read")
    frame = _screen(_board_warp(FEN_OPENING))
    sess, g = _session(frame)
    try:
        sess.step()
        assert sess.stats["reads"] == 1
        # paint something in the corner of the screen, away from the board
        g.frame = frame.copy()
        g.frame[1040:1070, 1800:1900] = 255
        sess.step()
        assert sess.stats["reads"] == 1, sess.stats   # the board warp did not change
        assert sess.stats["changes"] == 1
        print("   the page around the board changed: reads stay", sess.stats["reads"])
    finally:
        sess.close()


# --------------------------------------------------------------------------- 3. the state
def test_state_arrow_colour_and_eval_bar():
    print("\n[v3.20.2-lite] the state: best move (blue for you / light blue for the opponent), the bar")
    frame = _screen(_board_warp(FEN_OPENING))
    sess, g = _session(frame)
    try:
        info = _wait_info(sess)
        assert info is not None, "the engine did not answer"
        best = info["pv"][0]
        st = sess.state()
        assert len(st["boxes"]) == 1 and st["boxes"][0]["uci"] == best, st["boxes"]
        assert st["boxes"][0]["hex"] == lite.ARROW_HEX, st["boxes"]          # your move: blue
        assert st["label"].startswith("your move: "), st["label"]
        assert "d" in st["label"], st["label"]
        bar = st["eval_bar"]
        assert bar is not None and bar["side"] == "left", bar
        assert bar["rect"][2] <= 100, bar                 # the bar is LEFT of the board (x=100)
        assert bar["text"], bar
        assert 0.0 <= bar["share"] <= 1.0, bar

        # the opponent's turn: the same line is drawn light blue and labelled "opponent:"
        sess.my_side = "b"
        st2 = sess.state()
        assert st2["boxes"][0]["hex"] == lite.ARROW_HEX_OPP, st2["boxes"]
        assert st2["label"].startswith("opponent: "), st2["label"]
        print(f"   best {best} | {st['label']} | bar {bar['rect']} share {bar['share']} "
              f"'{bar['text']}' | opponent: {st2['boxes'][0]['hex']}")
    finally:
        sess.close()


def test_eval_bar_maths_and_clamping():
    print("\n[v3.20.2-lite] the bar maths: score -> share, mate, clamped at the frame edge")
    sh, lab = lite.eval_share({"score_kind": "cp", "score": 0, "_turn": "w"}, True)
    assert abs(sh - 0.5) < 1e-6 and lab == "+0.00", (sh, lab)
    sh, lab = lite.eval_share({"score_kind": "cp", "score": 500, "_turn": "w"}, True)
    assert abs(sh - 0.86) < 0.01 and lab == "+5.00", (sh, lab)
    sh, lab = lite.eval_share({"score_kind": "cp", "score": 500, "_turn": "b"}, False)
    assert abs(sh - 0.14) < 0.01 and lab == "-5.00", (sh, lab)   # black is +5 -> white share 0.14
    sh, lab = lite.eval_share({"score_kind": "mate", "score": 3, "_turn": "w"}, True)
    assert sh == 1.0 and lab == "#3", (sh, lab)
    sh, lab = lite.eval_share({"score_kind": "mate", "score": -2, "_turn": "w"}, True)
    assert sh == 0.0 and lab == "#-2", (sh, lab)

    frame = np.full((900, 1000, 3), 30, np.uint8)
    quad = np.array([[4, 50], [804, 50], [804, 850], [4, 850]], np.float32)   # at the left edge
    pl = lite.eval_bar_place(frame, quad, (0, 0), "auto")
    assert pl is not None, pl
    x0, y0, x1, y1 = pl["rect"]
    assert x0 >= 2 and x1 <= 1000 - 2, pl["rect"]         # clamped inside the frame
    assert lite.eval_bar_place(frame, quad, (0, 0), "off") is None
    print(f"   left-edge board: the bar is clamped to {pl['rect']} (free {pl['free']})")


def test_checkmate_is_the_end_of_the_game():
    print("\n[v3.20.2-lite] a mate: no arrow, the bar says mate")
    sess, g = _session(_screen(_board_warp(FEN_MATE)))
    try:
        sess.step()
        st = sess.state()
        assert not st["boxes"], st["boxes"]
        assert "Checkmate" in st["label"], st["label"]
        bar = st["eval_bar"]
        assert bar is not None and bar["text"] == "mate", bar
        assert sess.stats["engine_starts"] == 0, sess.stats     # no engine run on a finished game
        print(f"   '{st['label']}' | bar '{bar['text']}' share {bar['share']}")
    finally:
        sess.close()


def test_a_dragged_piece_is_not_a_move():
    """v3.20.2: a piece in the air is not a position change (settle + the held mouse button)."""
    fen = FEN_OPENING
    frame = _screen(_board_warp(fen, hl=("e7", "e5")))
    held = {"down": False}
    sess, g = _session(frame, mouse_down=lambda: held["down"])
    try:
        sess.step()
        assert sess.stats["reads"] == 1 and sess.stats["changes"] == 1
        before = sess.board.copy()

        # the user picks the d2 pawn up: ONE square changed, and it stays that way for a while
        lift = chess.Board(fen)
        lift.remove_piece_at(chess.D2)
        g.frame = _screen(_board_warp(lift.fen(), hl=("e7", "e5")))
        assert _step_until(sess, lambda: sess.stats["reads"] == 2, timeout=2.0), sess.stats
        assert sess.stats["changes"] == 1, sess.stats          # not a move
        assert sess.stats["engine_starts"] == 1, sess.stats    # the engine was NOT restarted
        assert sess.board.board_fen() == before.board_fen(), sess.board.fen()
        assert "ignored" in sess.status, sess.status
        print(f"   the lifted pawn: status '{sess.status}', reads {sess.stats['reads']}, "
              f"engine starts {sess.stats['engine_starts']}")

        # the button is held: the released picture is not counted either, however long it stays
        held["down"] = True
        after = before.copy()
        after.push(chess.Move.from_uci("d2d4"))
        g.frame = _screen(_board_warp(after.fen(), hl=("d2", "d4")))
        for _ in range(12):
            sess.step()
            time.sleep(0.02)
        assert sess.stats["changes"] == 1 and sess.stats["engine_starts"] == 1, sess.stats
        held["down"] = False
        assert _step_until(sess, lambda: sess.stats["changes"] == 2), sess.stats
        assert sess.status == "move d4", sess.status
        assert sess.board.board_fen() == after.board_fen(), sess.board.fen()
        print(f"   mouse released: '{sess.status}', engine starts {sess.stats['engine_starts']}")
    finally:
        sess.close()

    # the one-square rule must not lock the tracker for ever: the same picture that stays
    # ONE_SQ_IGNORE_S is a real new position (a puzzle board that differs by one piece)
    tr = lite.LiteTracker()
    tr.update(chess.Board(FEN_OPENING))
    one = chess.Board(FEN_OPENING)
    one.remove_piece_at(chess.D2)
    _board, status = tr.update(one)
    assert status.startswith("ignored"), status
    old_ignore = lite.ONE_SQ_IGNORE_S
    lite.ONE_SQ_IGNORE_S = 0.01
    try:
        time.sleep(0.03)
        board, status = tr.update(one)
    finally:
        lite.ONE_SQ_IGNORE_S = old_ignore
    assert status.startswith("reset"), status
    assert board.board_fen() == one.board_fen(), board.fen()
    print(f"   a one-square picture that stays: '{status}' (accepted after the timeout)")


def test_the_side_to_move_comes_from_the_highlight():
    """v3.20.2: after the user's own move the arrow belongs to the OPPONENT (the turn is read
    from the site's last-move highlight, not forced to white)."""
    # --- the tracker itself
    tr = lite.LiteTracker()
    b = chess.Board(FEN_OPENING)
    board, status = tr.update(b, turn_known=True)
    assert status == "first frame", status

    # the same picture, but the highlight says black moves now -> the tracked turn is corrected
    stale = chess.Board(b.fen().replace(" w ", " w "))          # the tracker still says white
    board, status = tr.update(stale, turn_known=True)
    assert status == "unchanged", status
    board, status = tr.update(chess.Board(b.board_fen() + " b KQkq - 0 1"), turn_known=True)
    assert "side to move corrected" in status, status
    assert board.turn == chess.BLACK, board.fen()
    print(f"   same picture, highlight says black moves: '{status}'")

    # a reset with NO highlight must keep the tracked side to move (was: forced to white)
    tr2 = lite.LiteTracker()
    b2 = chess.Board(FEN_OPENING)
    tr2.update(b2, turn_known=True)
    after = b2.copy()
    after.push(chess.Move.from_uci("d2d4"))                      # white moved -> black to move
    tr2.update(after, turn_known=True)
    assert tr2.board.turn == chess.BLACK
    garbage = after.copy()                                       # two plies at once, no highlight
    garbage.push(chess.Move.from_uci("e5d4"))
    garbage.push(chess.Move.from_uci("f3d4"))                    # ... and black is to move again
    rec = chess.Board(garbage.board_fen() + " w - - 0 1")        # the vision's guess: white
    board, status = tr2.update(rec, turn_known=False)
    assert status.startswith("reset"), status
    assert board.turn == chess.BLACK, "the reset forced the turn back to white"
    print(f"   reset without a highlight keeps the tracked turn: '{status}' -> black to move")

    # --- end to end: the user plays d4, the label and the arrow are the opponent's
    frame = _screen(_board_warp(FEN_OPENING, hl=("e7", "e5")))
    sess, g = _session(frame)
    try:
        sess.step()
        assert sess.board.turn == chess.WHITE
        after = sess.board.copy()
        after.push(chess.Move.from_uci("d2d4"))
        g.frame = _screen(_board_warp(after.fen(), hl=("d2", "d4")))
        assert _step_until(sess, lambda: sess.stats["changes"] == 2), sess.stats
        assert sess.status == "move d4", sess.status
        assert sess.board.turn == chess.BLACK, "after white's move it is black to move"
        info = _wait_info(sess)
        assert info is not None, "the engine did not answer"
        st = sess.state()
        assert st["label"].startswith("opponent: "), st["label"]
        assert st["boxes"] and st["boxes"][0]["hex"] == lite.ARROW_HEX_OPP, st["boxes"]
        assert st["fen"].split()[1] == "b", st["fen"]
        print(f"   after d4: '{st['label']}' | arrow {st['boxes'][0]['hex']} "
              f"({st['boxes'][0]['uci']})")
    finally:
        sess.close()


def test_castling_rights_are_kept_across_moves():
    """v3.20.2: castling (the king's two-square move) and the rights, which are only LOST."""
    tr = lite.LiteTracker()
    b = chess.Board()
    board, _ = tr.update(b, turn_known=True)
    assert board.castling_xfen() == "KQkq", board.castling_xfen()
    for uci in ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5"):
        nxt = tr.board.copy()
        mv = [m for m in nxt.legal_moves if m.uci() == uci][0]
        nxt.push(mv)
        board, status = tr.update(chess.Board(nxt.board_fen() + " w - - 0 1"), turn_known=False)
        assert status.startswith("move "), status
    assert board.castling_xfen() == "KQkq", board.castling_xfen()

    # white castles: the king goes two squares, the rook jumps over it
    after = tr.board.copy()
    after.push(chess.Move.from_uci("e1g1"))
    board, status = tr.update(chess.Board(after.board_fen() + " w - - 0 1"), turn_known=False)
    assert status == "move O-O (castling)", status
    assert board.castling_xfen() == "kq", board.castling_xfen()
    assert board.turn == chess.BLACK, board.fen()
    print(f"   O-O: '{status}', rights {board.castling_xfen()}")

    # a small jump (a missed ply) does not hand the lost rights back
    jumped = board.copy()
    jumped.push(chess.Move.from_uci("e8g8")) if chess.Move.from_uci("e8g8") in jumped.legal_moves else None
    if chess.Move.from_uci("e8g8") in board.legal_moves:
        jumped = board.copy()
        jumped.push(chess.Move.from_uci("e8g8"))
        jumped.push(chess.Move.from_uci("d2d3"))
        board2, status2 = tr.update(chess.Board(jumped.board_fen() + " w - - 0 1"), turn_known=False)
        assert "Q" not in (board2.castling_xfen() or ""), board2.castling_xfen()
        print(f"   a small jump: '{status2}', rights {board2.castling_xfen()}")


def test_stalemate_and_check():
    """v3.20.2: a stalemate ends the game (no arrow, no engine); a check is named in the label."""
    fen_stale = "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"             # black to move, stalemate
    b = chess.Board(fen_stale)
    assert b.is_stalemate() and not b.is_check()
    # the site tints the last move (Qf5-f7 = white moved -> black is to move): the turn
    # comes from that highlight, exactly as in the game
    sess, g = _session(_screen(_board_warp(fen_stale, hl=("f5", "f7"))))
    try:
        sess.step()
        st = sess.state()
        assert not st["boxes"], st["boxes"]
        assert "Stalemate" in st["label"], st["label"]
        assert sess.stats["engine_starts"] == 0, sess.stats
        print(f"   stalemate: '{st['label']}'")
    finally:
        sess.close()

    # a check: black to move and in check after white's Qxf7 (the highlight names the move)
    fen_check = "r1bqkbnr/pppp1Qpp/2n5/4p3/4P3/8/PPPP1PPP/RNB1KBNR b KQkq - 0 4"
    cb = chess.Board(fen_check)
    assert cb.is_check() and cb.is_valid() and not cb.is_checkmate()
    sess2, g2 = _session(_screen(_board_warp(fen_check, hl=("h5", "f7"))))
    try:
        sess2.step()
        assert sess2.board.board_fen() == cb.board_fen(), sess2.board.fen()
        assert sess2.board.is_check(), sess2.board.fen()
        info = _wait_info(sess2)
        assert info is not None, "the engine did not answer a check position"
        label = sess2.state()["label"]
        assert "(check)" in label, label
        assert sess2.state()["boxes"], "no arrow on a check position"
        print(f"   check: '{label}'")
    finally:
        sess2.close()


# --------------------------------------------------------------------------- 4. the overlays
class _FakeCanvas:
    def __init__(self):
        self.items: list[tuple] = []

    def create_polygon(self, *a, **k):
        self.items.append(("poly", k.get("fill"), list(a)))

    def create_rectangle(self, *a, **k):
        self.items.append(("rect", k.get("fill"), list(a)))

    def create_oval(self, *a, **k):
        self.items.append(("oval", k.get("fill"), list(a)))

    def create_text(self, *a, **k):
        self.items.append(("text", k.get("fill"), [k.get("text"), k.get("angle")]))

    def delete(self, *a):
        self.items = []


def sums_hex(items) -> int:
    """How many canvas items carry the arrow colour (the shaft(s), the cap, the head)."""
    return sum(1 for k, f, _a in items if k in ("poly", "oval") and f == "#2f7df6")


def test_tk_overlay_draws_arrow_bar_label_and_short_circuits():
    print("\n[v3.20.2-lite] the Tk overlay: arrow + rounded bar + label, no redraw of the same state")
    ov = object.__new__(lite.LiteTkOverlay)
    ov.canvas = _FakeCanvas()
    ov.min_redraw_s = 0.04
    ov._sig = None
    ov._sig_main = None
    ov._drawn_at = 0.0
    quad = np.array([[100, 50], [900, 50], [900, 850], [100, 850]], np.float32)
    state = {
        "quad": quad, "origin": (0, 0), "flipped": False, "arrow_scale": 1.0,
        "boxes": [{"uci": "d2d4", "hex": lite.ARROW_HEX}],
        "label": "your move: d4   +0.60   d16",
        "eval_bar": {"rect": (76, 50, 94, 850), "share": 0.62, "text": "+0.60", "side": "left"},
    }
    ov.update(state)
    kinds = [k for k, _f, _a in ov.canvas.items]
    assert kinds.count("oval") == 1, kinds                       # the arrow's tail cap
    assert kinds.count("text") == 2, kinds                       # the bar's score + the label
    texts = [it[2] for it in ov.canvas.items if it[0] == "text"]
    assert any("d4" in str(a) for a in texts), texts             # the label
    assert any("+0.60" in str(a) for a in texts), texts          # the score inside the bar
    polys = [(_f, _a) for k, _f, _a in ov.canvas.items if k == "poly"]
    assert any(f == "#2f7df6" for f, _a in polys), [f for f, _a in polys]       # the arrow
    assert any(f == "#f5f5f5" for f, _a in polys), [f for f, _a in polys]       # the bar (white)
    assert any(f == "#1c1c1c" for f, _a in polys), [f for f, _a in polys]       # the bar (black)
    assert not any(k == "rect" for k in kinds), kinds                            # rounded, not rects
    n = len(ov.canvas.items)
    ov.update(dict(state))                                                       # the same picture
    assert len(ov.canvas.items) == n, "the same state was redrawn"
    # a new arrow is drawn at once
    s2 = dict(state, boxes=[{"uci": "g1f3", "hex": lite.ARROW_HEX}],
              label="your move: Nf3   +0.55   d16")
    ov.update(s2)
    kinds2 = [k for k, _f, _a in ov.canvas.items]
    assert kinds2.count("oval") == 1, kinds2          # a knight arrow: an L of two shafts
    assert sums_hex(ov.canvas.items) == 4, kinds2     # knight: 2 shafts + cap + head
    print(f"   drew {n} canvas items; the identical state drew nothing more")


def test_cv2_bar_stays_inside_its_rect():
    print("\n[v3.20.2-lite] the OpenCV bar: round corners, never a pixel outside its rect")
    img = np.full((900, 1400, 3), 30, np.uint8)
    bar = {"side": "left", "rect": (360, 50, 378, 850), "share": 0.7, "text": "+1.50", "free": True}
    lite.LiteCv2Overlay._draw_bar(img, bar, (0, 0), False)
    cols = [x for x in range(1400) if img[:, x].max() > 40]
    rows = [y for y in range(900) if img[y, :].max() > 40]
    assert (min(cols), max(cols)) == (360, 377), (min(cols), max(cols))
    assert (min(rows), max(rows)) == (50, 849), (min(rows), max(rows))
    assert img[50, 360].max() <= 45, img[50, 360].max()      # the very corner stays background
    assert img[840, 368].max() > 200                           # white at the bottom (share 0.7)
    print(f"   painted columns {min(cols)}..{max(cols)}, rows {min(rows)}..{max(rows)}")


# --------------------------------------------------------------------------- 5. the tracker
def test_tracker_castling_highlight_and_reset():
    print("\n[v3.20.2-lite] the tracker: a legal move, castling, the highlight fallback")
    tr = lite.LiteTracker()
    b = chess.Board("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1")
    board, status = tr.update(b)
    assert status == "first frame" and tr.board is not None
    after = b.copy()
    after.push(chess.Move.from_uci("e1g1"))                     # O-O
    board, status = tr.update(after)
    assert status == "move O-O (castling)", status
    assert board.board_fen() == after.board_fen()

    # two plies at once: the highlight names the last move -> the game is restored with it
    tr2 = lite.LiteTracker()
    b2 = chess.Board(FEN_OPENING)
    tr2.update(b2)
    two = b2.copy()
    two.push(chess.Move.from_uci("d2d4"))
    two.push(chess.Move.from_uci("e5d4"))
    board, status = tr2.update(two, last_move="e5d4")
    assert "by highlight" in status, status
    assert board.board_fen() == two.board_fen(), (board.fen(), two.fen())
    print(f"   castling: '{status}' ... highlight: '{status}' ok")


# --------------------------------------------------------------------------- 6. the CLI
def test_cli_version_and_once():
    print("\n[v3.20.2-lite] the CLI: --version, and --once prints the position and the best move")
    out = subprocess.run([sys.executable, os.path.join(ROOT, "lite.py"), "--version"],
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == f"chess-vlm lite {LITE_VERSION}", out.stdout
    assert LITE_VERSION.endswith("-lite")

    import lite as lite_cli                     # the root CLI (not boardvlm.lite)
    frame = _screen(_board_warp(FEN_OPENING))

    class _FakeGrab:
        def __init__(self, region=None):
            self.region = region

        def grab(self):
            return frame

        def close(self):
            pass

    orig = lite_cli.LiteGrabber
    lite_cli.LiteGrabber = _FakeGrab
    try:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = lite_cli.main(["--once", "--engine", ENGINE, "--depth", "10"])
        text = buf.getvalue()
    finally:
        lite_cli.LiteGrabber = orig
    assert rc == 0, text
    assert "board: score" in text and "best move:" in text, text
    assert "position: r1bqkbnr" in text, text
    print("   " + " | ".join(ln for ln in text.strip().splitlines() if ln.startswith("[lite]"))[:200])


def _main() -> int:
    test_the_lite_import_graph_is_small()
    test_board_is_found_once_and_read_only_on_a_change()
    test_cursor_blip_off_the_board_costs_no_read()
    test_state_arrow_colour_and_eval_bar()
    test_eval_bar_maths_and_clamping()
    test_checkmate_is_the_end_of_the_game()
    test_a_dragged_piece_is_not_a_move()
    test_the_side_to_move_comes_from_the_highlight()
    test_castling_rights_are_kept_across_moves()
    test_stalemate_and_check()
    test_tk_overlay_draws_arrow_bar_label_and_short_circuits()
    test_cv2_bar_stays_inside_its_rect()
    test_tracker_castling_highlight_and_reset()
    test_cli_version_and_once()
    print("\nV3.20.2-LITE TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
