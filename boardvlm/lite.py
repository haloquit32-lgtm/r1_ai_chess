"""v3.25.0-lite: the small build - the evaluation bar and the best-move arrow, nothing else.

What is kept (the stable part, the same code/geometry as the main build):
  * board detection  - `cv_board.find_board` (contour + mask passes, pattern fallback);
  * recognition      - the local CNN (`CnnVision.read_labels`: orientation, king recovery,
                       last-move highlight) and `LiteTracker` (one legal move at a time,
                       castling rights guessed from the pieces, side to move);
  * the evaluation bar (same geometry, same round corners, same score curve as v3.20.1);
  * the best-move arrow (`arrow_style`: the same flat blue look; light blue for the
    opponent's move);
  * the move and the evaluation - OUR OWN network (`play_net.PlayNet`, v3.21): the policy is
    how ~1800-Elo people play (behaviour cloning on real human games, no engine moves), the
    value is the bar's score (Stockfish was the teacher during training only), the time head
    is how long people think before that move.  Stockfish is NOT part of the lite build any
    more: no binary, no process, no `go infinite`;
  * auto-play (`--play`, v3.21) - my own move, dragged by the mouse like a person would:
    the wait is the network's think time, the path is a curve with a changing speed
    (`human_mouse`).

What is left out on purpose: premoves, puzzle mode, the site's widgets (promotion chooser /
Next button), hotkeys, the arrows reader and the thought stream.  v3.22 adds two optional
pieces next to the loop: the tray glass menu (`tray_lite`) and the self-update
(`updater_lite`); the games seen on screen go to the shared dataset (`contrib` +
`online_learn`), and this module only calls `collector.observe()/finish()` on them.
The import graph is only cv_board + synth + cnn_vision + arrow_style + think + play_net +
human_mouse - this module never imports `boardvlm.live`.

Optimisations:
  * the screen is grabbed as the board crop once the quad is known (`grab_rect`, ~2 MB instead
    of the 6 MB full frame), and the same array object comes back when nothing changed;
  * the board is searched once: the cached quad is kept while the checkerboard score of the
    warp stays good (`BOARD_MIN_SCORE`), a new search starts only when it drops;
  * the homography is cached for the quad; the warp is compared with the previous one by
    `np.array_equal` - the CNN runs only when the picture really changed;
  * the move is ONE numpy forward (~1 ms): no engine process, no threads, 0 % CPU while the
    board waits (v3.21);
  * the overlay is redrawn only when something visible changed (same as v3.19).
"""
from __future__ import annotations

import math
import sys
import time

import chess
import cv2
import numpy as np

from . import arrow_style, cv_board, fen_utils, human_mouse, synth, think

WARP = cv_board.BOARD
START_PLACEMENT = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"

# The version the lite build reports and the release tag (v<LITE_VERSION>).
# v3.20.2: the lite build has its OWN version line - a lite fix is published without touching
# boardvlm/version.py (the main build's version) or version.txt (the main app's updater).
LITE_SUFFIX = "-lite"
LITE_BASE = "3.26.0"
LITE_VERSION = f"{LITE_BASE}{LITE_SUFFIX}"      # -> "3.26.0-lite", tag v3.26.0-lite

# The arrow colours of the main build (v3.7): your move is vivid blue, the opponent's lighter
ARROW_HEX = "#2f7df6"
ARROW_HEX_OPP = "#46a6dd"
ARROW_SCALE = 1.0

# Evaluation bar geometry - identical to the main build (v3.7 / v3.20.1): 0.18 of a square
# wide, 0.08 of a square left of the board, the score written inside the leading part
EVAL_BAR_WIDTH_FRAC = 0.18
EVAL_BAR_GAP_FRAC = 0.08
EVAL_BAR_MIN_PX = 9.0
EVAL_BAR_MAX_PX = 30.0
# white share = 1 / (1 + exp(-K * cp)) - the Lichess curve, the same K as the main build
EVAL_BAR_K = 0.00368208
EVAL_BAR_SMOOTH = 0.45       # a new score of the SAME position is eased in
EVAL_BAR_STICKY_S = 8.0      # how long the bar keeps its value while the engine recalculates

# Board detection / reading limits
BOARD_MIN_SCORE = 0.90       # a checkerboard score under this = the board is not there / covered
CONF_MIN = 0.60              # a CNN read under this confidence is ignored

# v3.20.2: how long a picture must stay the same before it counts as a move that was played.
# A piece being dragged (or an animation) changes the board on every poll - reacting to it
# recalculated the position mid-drag: the bar jumped and the engine was restarted for a
# position that never existed.  Same idea as the main build's --settle-ms.
SETTLE_MS = 120
# a change that touches exactly ONE square is a piece lifted off the board (a drag) or a
# misread square - it is ignored, but not for ever: the same one-square picture that stays
# for this long is a real new position (e.g. a puzzle board that differs by one piece)
ONE_SQ_IGNORE_S = 0.8

# "the position must not go to Stockfish" reasons, the wording of the main build
_PROBLEM_EN = {
    "missing king": "no king",
    "too much material": "too many pieces",
    "invalid position for standard chess": "invalid position",
    "position is not legal": "illegal position",
    "position check failed": "could not check the position",
    "white has no king": "no white king",
    "black has no king": "no black king",
    "too many kings": "more than two kings",
    "too many white pawns": "too many white pawns",
    "too many black pawns": "too many black pawns",
    "pawn on rank 1 or 8": "pawn on the last rank",
    "too many white pieces": "too many white pieces",
    "too many black pieces": "too many black pieces",
    "bad castling rights": "bad castling rights",
    "invalid en-passant square": "bad en-passant square",
    "the side that just moved is in check": "the side that just moved is in check",
    "empty board": "empty board",
    "too many checking pieces": "too many checking pieces",
    "impossible check": "impossible check",
}


# --------------------------------------------------------------------------- small helpers
def hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def score_to_white(line: dict, turn: str) -> tuple[str, int]:
    """Score relative to White: ('cp', 34) or ('mate', -3). (v3.21: own copy, no engine.py)"""
    sign = 1 if turn == "w" else -1
    return line["score_kind"], int(sign * line["score"])


def format_score(kind: str, val_white: int) -> str:
    """'+0.34' / '#-3' for the label and the bar."""
    if kind == "mate":
        return f"#{val_white}" if val_white > 0 else f"#-{abs(val_white)}"
    return f"{val_white / 100:+.2f}"


def left_button_down() -> bool:
    """Is the left mouse button held right now (Windows: GetAsyncKeyState, elsewhere False).

    While the button is held a piece is still being dragged: a frame with the piece on the new
    square is NOT a finished move yet.  The lite build keeps its own copy of this tiny check -
    it must not import boardvlm.autoplay (see the import-graph test).
    """
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        return bool(ctypes.windll.user32.GetAsyncKeyState(0x01) & 0x8000)
    except Exception:  # noqa: BLE001
        return False


def board_problems(board: chess.Board | None) -> list[str]:
    """Why this position must NOT be sent to Stockfish (empty list = fine).

    Stockfish crashes on a position python-chess calls invalid (no king, bad castling rights),
    so every position is checked before it goes to the engine - the same check as the main build.
    """
    if board is None:
        return ["no position"]
    try:
        if board.is_valid():
            return []
        flags = fen_utils.status_flags(board) or ["position is not legal"]
    except Exception:  # noqa: BLE001
        flags = ["position check failed"]
    return [_PROBLEM_EN.get(f, f) for f in flags]


def board_result(board: chess.Board | None) -> str:
    """'1-0' / '0-1' / '1/2-1/2' for a finished board, '*' when the game is still on.

    Used for the training record: the result is what teaches the value head (the bar).
    """
    if board is None:
        return "*"
    try:
        if board.is_checkmate():
            return "0-1" if board.turn == chess.WHITE else "1-0"
        if board.is_stalemate() or board.is_insufficient_material():
            return "1/2-1/2"
    except Exception:  # noqa: BLE001
        pass
    return "*"


def infer_castling_rights(board: chess.Board) -> str:
    """Castling rights the position allows: king and rook still on their home squares."""
    out = ""
    home = ((chess.E1, chess.H1, chess.A1, "K", "Q"), (chess.E8, chess.H8, chess.A8, "k", "q"))
    for king_sq, k_sq, q_sq, kc, qc in home:
        kp = board.piece_at(king_sq)
        if kp is None or kp.piece_type != chess.KING:
            continue
        for rook_sq, ch in ((k_sq, kc), (q_sq, qc)):
            rp = board.piece_at(rook_sq)
            if rp is not None and rp.piece_type == chess.ROOK and rp.color == kp.color:
                out += ch
    return out or "-"


# --------------------------------------------------------------------------- eval bar
def eval_bar_rect(quad_screen, origin=(0, 0)) -> tuple[int, int, int, int] | None:
    """Screen rect (x0, y0, x1, y1) of the vertical eval bar - always left of the board."""
    if quad_screen is None:
        return None
    q = np.asarray(quad_screen, dtype=np.float64).reshape(4, 2) + np.asarray(origin, dtype=np.float64)
    side_px = float(np.mean([np.hypot(*(q[(i + 1) % 4] - q[i])) for i in range(4)]))
    cell = side_px / 8.0
    w = max(EVAL_BAR_MIN_PX, min(EVAL_BAR_MAX_PX, cell * EVAL_BAR_WIDTH_FRAC))
    gap = max(2.0, cell * EVAL_BAR_GAP_FRAC)
    left_x = float(min(q[0][0], q[3][0]))
    top_y = int(round(float(min(q[0][1], q[1][1]))))
    bot_y = int(round(float(max(q[2][1], q[3][1]))))
    x1 = left_x - gap
    x0 = x1 - w
    return (int(round(x0)), top_y, int(round(x1)), bot_y)


def eval_bar_place(frame, quad_screen, origin=(0, 0), side: str = "auto") -> dict | None:
    """Where to draw the eval bar: left of the board, clamped to the frame edge if there is
    no room left of it (never to the right of the board, never on the board itself)."""
    if str(side).strip().lower() in ("off", "0", "none", "false", "no"):
        return None
    rect = eval_bar_rect(quad_screen, origin)
    if rect is None:
        return None
    fw = int(frame.shape[1]) if frame is not None and getattr(frame, "ndim", 0) >= 2 else None
    if fw is None:
        return {"side": "left", "rect": rect, "free": False}
    ox = int(origin[0])
    if (rect[0] - ox) >= 2 and (rect[2] - ox) <= fw - 2:
        return {"side": "left", "rect": rect, "free": True}
    x0, y0, x1, y1 = rect
    w = x1 - x0
    nx0 = max(2, min(int(x0 - ox), fw - w - 2)) + ox
    return {"side": "left", "rect": (nx0, y0, nx0 + w, y1), "free": False}


def bar_label_anchor(rect, share: float, flipped: bool) -> tuple[float, str]:
    """(y centre, text colour) of the score inside the bar: the side that leads."""
    x0, y0, x1, y1 = rect
    h = float(y1 - y0)
    share = float(min(1.0, max(0.0, share)))
    white = share >= 0.5
    if white:
        cy = (y0 + share * h / 2.0) if flipped else (y1 - share * h / 2.0)
    else:
        cy = (y1 - (1.0 - share) * h / 2.0) if flipped else (y0 + (1.0 - share) * h / 2.0)
    return cy, ("#111111" if white else "#ffffff")


def eval_share(info: dict | None, white_to_move: bool) -> tuple[float, str] | None:
    """(share of white 0..1, label) from a Stockfish line: 0.5 = equal, 1.0 = white mates."""
    if not info or "score" not in info:
        return None
    kind, val = score_to_white(info, "w" if white_to_move else "b")
    if kind == "mate":
        share = 1.0 if val > 0 else 0.0
    else:
        cp = max(-8000.0, min(8000.0, float(val)))
        share = 1.0 / (1.0 + math.exp(-EVAL_BAR_K * cp))
    return float(min(1.0, max(0.0, share))), format_score(kind, val)


def eval_bar_radius(rect) -> float:
    """Corner radius of the eval bar (v3.20.1): a soft corner, ~a third of its width."""
    x0, y0, x1, y1 = (float(v) for v in rect)
    w, h = x1 - x0, y1 - y0
    return max(0.0, min(max(2.0, min(w, h) * 0.35), w / 2.0, h / 2.0))


def round_outline(x0: float, y0: float, x1: float, y1: float, r: float,
                  top: bool = True, bottom: bool = True, steps: int = 6) -> list[float]:
    """Flat coordinate list of a rectangle whose ends are round (or square) (v3.20.1).

    The bar is drawn in two parts (the white and the black half), so only the outer end of
    each part is round and the split stays a straight line.  Same geometry as the main build.
    """
    x0, y0, x1, y1 = (float(v) for v in (x0, y0, x1, y1))
    r = max(0.0, min(float(r), (x1 - x0) / 2.0, (y1 - y0) / 2.0))
    if x1 <= x0 or y1 <= y0:
        return []
    if r <= 0.0 or (not top and not bottom):
        return [x0, y0, x1, y0, x1, y1, x0, y1]
    pts: list[tuple[float, float]] = []

    def arc(cx: float, cy: float, a0: float, a1: float) -> None:
        for i in range(steps + 1):
            a = math.radians(a0 + (a1 - a0) * i / steps)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))

    if top:                                        # top-left and top-right corners
        arc(x0 + r, y0 + r, 180.0, 270.0)
        arc(x1 - r, y0 + r, 270.0, 360.0)
    else:
        pts.extend([(x0, y0), (x1, y0)])
    if bottom:                                     # bottom-right and bottom-left corners
        arc(x1 - r, y1 - r, 0.0, 90.0)
        arc(x0 + r, y1 - r, 90.0, 180.0)
    else:
        pts.extend([(x1, y1), (x0, y1)])
    return [v for p in pts for v in p]


def fill_round_rect(img: np.ndarray, x0: float, y0: float, x1: float, y1: float, colour,
                    r: float, top: bool = True, bottom: bool = True) -> None:
    """Fill a (partly) rounded rectangle straight onto a BGR frame ((x1, y1) exclusive)."""
    pts = round_outline(x0, y0, x1 - 1, y1 - 1, r, top=top, bottom=bottom)
    if not pts:
        return
    poly = np.round(np.asarray(pts, dtype=np.float32).reshape(-1, 2)).astype(np.int32)
    cv2.fillPoly(img, [poly], colour, cv2.LINE_8)


def outline_round_rect(img: np.ndarray, x0: float, y0: float, x1: float, y1: float,
                       colour, r: float, thickness: int = 1) -> None:
    """1 px rounded outline on a BGR frame, kept inside its rect."""
    pts = round_outline(x0, y0, x1 - 1, y1 - 1, r)
    if not pts:
        return
    poly = np.round(np.asarray(pts, dtype=np.float32).reshape(-1, 2)).astype(np.int32)
    cv2.polylines(img, [poly], True, colour, thickness, cv2.LINE_8)


# --------------------------------------------------------------------------- the tracker
class LiteTracker:
    """The tracked game: one legal move at a time, castling rights guessed from the pieces.

    A trimmed `BoardTracker` of the main build: no premoves, no my-side logic - the lite build
    only needs "which move was played" (a legal single move, castling, or the highlighted move
    when a frame was missed) and a legal position for Stockfish.
    """

    def __init__(self):
        self.board: chess.Board | None = None
        self.last_move_san: str | None = None
        self.turn_guessed = False
        # v3.20.2: the one-square change being ignored and when it was first seen
        self._one_sq_fen: str | None = None
        self._one_sq_at = 0.0

    def _apply_rights(self, b: chess.Board, keep: str | None = None) -> chess.Board:
        """Grant the castling rights the pieces allow.

        `keep` (the rights of the tracked board, castling xfen letters) clamps them: rights
        can only be LOST during a game (the king or a rook moved), so a reset that is a small
        jump (one or two missed plies) must not hand back a right that was already gone.
        """
        rights = infer_castling_rights(b)
        if keep is not None:
            rights = "".join(ch for ch in rights if ch in keep)
        if not rights:
            return b
        try:
            cand = chess.Board(f"{b.board_fen()} {'w' if b.turn else 'b'} {rights} - 0 1")
            if cand.is_valid():
                return cand
        except ValueError:
            pass
        return b

    def reset(self) -> None:
        self.board = None
        self.last_move_san = None
        self.turn_guessed = False
        self._one_sq_fen = None
        self._one_sq_at = 0.0

    def update(self, rec_board: chess.Board, turn_known: bool = True,
               flipped: bool = False, last_move: str | None = None) -> tuple[chess.Board, str]:
        """Feed a recognised board (its turn field may be a guess). Returns (board, status)."""
        if self.board is None:
            self.board = self._apply_rights(rec_board.copy())
            self.last_move_san = None
            self.turn_guessed = not turn_known
            return self.board, "first frame"

        if self.board.board_fen() == rec_board.board_fen():
            # v3.20.2: the picture did not change, but the site's highlight says the OTHER colour
            # moves: the tracked side to move is stale (a misread frame, a drag reset it once).
            # The highlight is a direct statement of whose turn it is - trust it when reliable.
            if turn_known and rec_board.turn != self.board.turn:
                fixed = self.board.copy()
                fixed.turn = rec_board.turn
                if fixed.is_valid():
                    self.board = fixed
                    self.turn_guessed = False
                    return self.board, "side to move corrected (by highlight)"
            return self.board, "unchanged"

        hit = self._single_move(self.board, rec_board.board_fen())
        if hit is not None:
            self.board, self.last_move_san = hit
            self.turn_guessed = False
            tag = " (castling)" if self.last_move_san in ("O-O", "O-O-O") else ""
            return self.board, f"move {self.last_move_san}{tag}"

        hit = self._castling_move(self.board, rec_board.board_fen())
        if hit is not None:
            self.board, self.last_move_san = hit
            self.turn_guessed = False
            return self.board, f"move {self.last_move_san} (castling)"

        # the side to move was a guess (a first frame / a reset): try the other colour
        alt = self.board.copy()
        alt.turn = not alt.turn
        try:
            hit = self._single_move(alt, rec_board.board_fen())
        except Exception:  # noqa: BLE001 - an invalid flipped position is just a miss
            hit = None
        if hit is not None:
            self.board, self.last_move_san = hit
            self.turn_guessed = False
            return self.board, f"move {self.last_move_san} (side to move corrected)"
        try:
            hit = self._castling_move(alt, rec_board.board_fen())
        except Exception:  # noqa: BLE001
            hit = None
        if hit is not None:
            self.board, self.last_move_san = hit
            self.turn_guessed = False
            return self.board, f"move {self.last_move_san} (castling, side to move corrected)"

        # the highlight names the move played last: one or two frames may have been missed
        if last_move:
            hit = self._move_by_highlight(self.board, rec_board.board_fen(), last_move)
            if hit is not None:
                self.board, self.last_move_san = hit
                self.turn_guessed = False
                return self.board, f"move {self.last_move_san} (by highlight)"

        # the board jumped (undo, missed moves, wrong recognition) -> trust vision
        b = rec_board.copy()
        # v3.20.2: every chess move changes at least two squares.  Exactly ONE changed square is
        # a piece lifted off the board (a drag) or a misread square - never a new position.
        if sum(1 for sq in chess.SQUARES if self.board.piece_at(sq) != b.piece_at(sq)) <= 1:
            now = time.time()
            if self._one_sq_fen != b.board_fen():
                self._one_sq_fen = b.board_fen()          # first time this picture is seen
                self._one_sq_at = now
                return self.board, "ignored (a piece in the air / a misread square)"
            if (now - self._one_sq_at) < ONE_SQ_IGNORE_S:
                return self.board, "ignored (a piece in the air / a misread square)"
            # the same one-square picture for ONE_SQ_IGNORE_S: not a drag any more - accept it
        self._one_sq_fen = None
        self._one_sq_at = 0.0
        if not turn_known and self.board is not None:
            # v3.20.2: the vision's turn is only a guess here (no highlight to read it from), and
            # the tracked side to move is the better answer: a reset happens between two real
            # moves, not right before the one that was just played.  Before, this forced WHITE -
            # after the user's own move the arrow then claimed it was HIS move again.
            b.turn = self.board.turn
        if b.board_fen() == START_PLACEMENT:
            b.turn = chess.WHITE
        if not b.is_valid():
            alt = b.copy()
            alt.turn = not alt.turn
            if not alt.is_valid():
                return self.board, "invalid (position is not legal)"
            b = alt
        # v3.20.2: a small jump keeps the rights the tracked board still has (a new position - a
        # new game / a puzzle - infers them from the pieces)
        changed = sum(1 for sq in chess.SQUARES if self.board.piece_at(sq) != b.piece_at(sq))
        keep = (self.board.castling_xfen() or "-") if changed <= 4 else None
        self.board = self._apply_rights(b, keep)
        self.last_move_san = None
        self.turn_guessed = not turn_known
        return self.board, "reset (no single-move transition)"

    # -- move matching ---------------------------------------------------------
    @staticmethod
    def _single_move(board: chess.Board, board_fen: str):
        """(board after the move, san) when one legal move gives `board_fen`, else None."""
        try:
            target = chess.Board(board_fen + " w - - 0 1")
        except Exception:  # noqa: BLE001
            target = None
        diff = None
        if target is not None:
            diff = {sq for sq in chess.SQUARES if board.piece_at(sq) != target.piece_at(sq)}
        for mv in board.legal_moves:
            if diff is not None and mv.from_square not in diff:
                continue
            after = board.copy()
            after.push(mv)
            if after.board_fen() == board_fen:
                return after, board.san(mv)
        return None

    @staticmethod
    def _castling_move(board: chess.Board, board_fen: str):
        """(board after castling, san) when `board_fen` is O-O / O-O-O of the side to move."""
        for after, san, _mv in think.castling_candidates(board):
            if after.board_fen() == board_fen:
                return after, san
        return None

    @staticmethod
    def _move_by_highlight(board: chess.Board, board_fen: str, uci: str):
        """(board after, san) when the highlighted move (uci from+to) leads to `board_fen`."""
        key = uci[:4]

        def push_matching(b: chess.Board):
            for mv in b.legal_moves:
                if mv.uci()[:4] != key:
                    continue
                after = b.copy()
                after.push(mv)
                if after.board_fen() == board_fen:
                    return after, b.san(mv)
            return None

        hit = push_matching(board)
        if hit is not None:
            return hit
        diff = None
        try:
            target = chess.Board(board_fen + " w - - 0 1")
            diff = {sq for sq in chess.SQUARES if board.piece_at(sq) != target.piece_at(sq)}
        except Exception:  # noqa: BLE001
            diff = None
        for m1 in board.legal_moves:
            if diff is not None and m1.from_square not in diff:
                continue
            mid = board.copy()
            mid.push(m1)
            hit = push_matching(mid)
            if hit is not None:
                return hit[0], f"{board.san(m1)} {hit[1]}"
        return None


# --------------------------------------------------------------------------- the brain
class LiteBrain:
    """v3.21: the lite build's move engine - our own play network, NO Stockfish.

    `post(board)` answers at once (one numpy forward, a few ms): the policy is the move
    people of ~1800 Elo play here, the value is the bar's evaluation (its teacher was
    Stockfish during training only - the binary is not needed any more) and the time head is
    how long people think before that move.

    `info` keeps the shape the rest of the lite code already speaks:
        {"pv": [uci], "score_kind": "cp", "score": cp_white, "_turn": "w",
         "win_share": 0..1, "think_s": seconds, "top": [...]}
    """

    def __init__(self, weights: str | None = None, log=print, prefer_user: bool = True,
                 tc: str | None = None, tc_base: float = 0.0):
        from .play_net import PlayNet          # the lite build's own engine (v3.21)
        # v3.22: the locally adapted weights (online_learn) win over the bundled ones when
        # they exist - that is the "learning from the games this device saw" part
        if weights is None and prefer_user:
            try:
                from .online_learn import resolve_weights
                weights = resolve_weights(None)
            except Exception:  # noqa: BLE001 - a broken user file never stops the app
                weights = None
        self.net = PlayNet(weights)
        self.path = self.net.path
        self.log = log
        # v3.26: контроль времени, в который играет человек: bullet / blitz / rapid.
        # От него зависит только предсказанное время хода (не сам ход и не оценка).
        self.tc = tc
        self.tc_base = float(tc_base or 0.0)
        self.info: dict | None = None
        self.fen: str | None = None
        self.calls = 0
        self.last_ms = 0.0
        self.errors = 0

    def post(self, board: chess.Board) -> dict | None:
        """Analyse a position: the human policy move + the eval + the predicted think time."""
        t0 = time.perf_counter()
        try:
            res = self.net.analyse(board, k=3, tc=self.tc, tc_base=self.tc_base)
        except Exception as e:  # noqa: BLE001 - a bad read must never kill the loop
            self.errors += 1
            self.log(f"[lite] brain error: {e}")
            return None
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        self.calls += 1
        uci = res.get("uci")
        self.info = {
            "pv": [uci] if uci else [],
            "score_kind": "cp",
            "score": int(round(res.get("cp", 0.0))),
            "_turn": "w",
            "win_share": float(res.get("win_share", 0.5)),
            "think_s": float(res.get("time_s", 0.0)),
            "top": res.get("top") or [],
        }
        self.fen = board.fen()
        return self.info

    def close(self) -> None:
        pass


# --------------------------------------------------------------------------- the session
class LiteSession:
    """The whole lite loop: grab -> detect -> warp -> read -> track -> engine -> overlay.

    Driven by the overlay's tick (`step()` once per tick, `poll_delay_ms()` between ticks),
    the same calling convention as the main live session.
    """

    BOARD_CROP_PAD = 12      # px kept around the board quad when grabbing only the board
    BAR_CROP_PAD = 72        # px kept to the LEFT of the board: the eval bar lives there
    # v3.23: the board capture no longer jumps back and forth.  A board covered for a moment
    # (a dragged piece, a tooltip, the site's chooser) is kept for BOARD_GRACE_MS; a new quad
    # replaces a good old one only when it is clearly better (QUAD_IMPROVE) or the same
    # (QUAD_SNAP_PX); a warp that is not the board is never read.
    BOARD_GRACE_MS = 700
    QUAD_SNAP_PX = 3.0
    QUAD_IMPROVE = 0.02

    def __init__(self, grabber, vision, *, overlay=None,
                 region: tuple[int, int, int, int] | None = None,
                 brain=None, weights: str | None = None,
                 eval_bar: str = "auto", arrow_scale: float = ARROW_SCALE,
                 detect_ms: int = 1200,
                 poll_ms: int = 20, idle_poll_ms: int = 40,
                 side: str | None = None, settle_ms: int = SETTLE_MS,
                 mouse_down=None,
                 play: bool = False, play_mouse=None, play_time: float = 1.0,
                 play_seed: int = 0, play_sleep=None, collector=None, log=print,
                 tc: str | None = None, tc_base: float = 0.0):
        self.grabber = grabber
        self.vision = vision
        self.overlay = overlay if overlay is not None else NullOverlay(log=log)
        self.log = log
        self.origin = (int(region[0]), int(region[1])) if region else (0, 0)
        self.eval_bar_mode = str(eval_bar or "auto")
        self.arrow_scale = float(arrow_scale)
        self.detect_ms = int(detect_ms)
        self.poll_ms = int(poll_ms)
        self.idle_poll_ms = int(idle_poll_ms)
        self.my_side = side if side in ("w", "b") else None
        # v3.20.2: a board change is read only after it has lasted `settle_ms` on screen
        self.settle_ms = int(settle_ms)
        self.mouse_down = mouse_down or left_button_down

        self.tracker = LiteTracker()
        # v3.21: the analyser is our own play network - Stockfish is gone from the lite build
        self.brain = brain if brain is not None else LiteBrain(
            weights, log=log, tc=tc, tc_base=tc_base)
        self.engine = self.brain                # the name the rest of this class uses
        self._engine_own = False

        self.done = False
        # v3.22: the games seen on screen go into the shared dataset (`contrib.Collector`)
        self.collector = collector
        self.stats = {"frames": 0, "detections": 0, "reads": 0, "changes": 0,
                      "analyses": 0, "board_lost": 0, "plays": 0}
        # v3.21: auto-play - my own move, dragged by the mouse the way a person would
        self.play = bool(play)
        self.play_mouse = play_mouse
        self.play_time = float(play_time)
        self.play_rng = np.random.default_rng(int(play_seed))
        self.play_sleep = play_sleep or time.sleep
        self._play_plan_fen: str | None = None
        self._play_played_fen: str | None = None
        self._play_uci: str | None = None
        self._play_due = 0.0
        self._play_wait = 0.0        # the planned wait for the current position (seconds)
        self.frame: np.ndarray | None = None
        self.quad: np.ndarray | None = None          # board corners, region-frame coordinates
        self.flipped = False
        self.board: chess.Board | None = None
        self.status = "looking for the board…"

        self._frame_prev: np.ndarray | None = None   # the frame object grabbed last tick
        self._frame_off = (0, 0)                     # where the grabbed crop starts
        self._full_size: tuple[int, int] | None = None   # (w, h) of the region frame
        self._crop_rect: tuple[int, int, int, int] | None = None
        self._warp: np.ndarray | None = None         # last straightened board (800x800)
        self._m = None                               # cached homography of the local quad
        self._m_key = None
        self._detect_at = 0.0
        self._lost_at = 0.0          # v3.23: when the board was first seen covered
        self._posted_fen: str | None = None
        self._over_text = ""
        self._bar_memo: tuple = (None, None)
        self._bar_ema: dict | None = None
        self._bar_last: dict | None = None
        self._idle_since = time.time()
        # v3.20.2: the picture being settled (see _wait_settle)
        self._settle_warp: np.ndarray | None = None
        self._settle_at = 0.0

    # -- the overlay's clock ---------------------------------------------------
    def poll_delay_ms(self) -> int:
        """20 ms while the position is being read, 40 ms while the board is silent."""
        if time.time() - self._idle_since < 1.5:
            return self.poll_ms
        return self.idle_poll_ms

    def close(self) -> None:
        if self._engine_own and self.engine is not None:
            try:
                self.engine.close()
            except Exception:  # noqa: BLE001
                pass
        try:
            self.grabber.close()
        except Exception:  # noqa: BLE001
            pass
        self.done = True

    # -- grabbing ---------------------------------------------------------------
    def _grab(self) -> tuple[np.ndarray | None, tuple[int, int]]:
        """The next frame: only the board area once its quad is known (~2 MB, not 6 MB).

        The quad stays in region-frame coordinates; the returned offset says where the crop
        begins inside that frame.
        """
        rect = self._crop_rect
        if self.quad is not None and rect is not None:
            try:
                f = self.grabber.grab_rect(rect)
                if f is not None:
                    return f, (rect[0], rect[1])
            except Exception as e:  # noqa: BLE001 - a failed crop is never a reason to stop
                self.log(f"[lite] crop grab failed ({e}) - grabbing the whole frame")
                self._crop_rect = None
        return self.grabber.grab(), (0, 0)

    @staticmethod
    def _local_quad(q, off) -> np.ndarray:
        """The quad in the coordinates of a frame that starts at `off`."""
        if not off or (off[0] == 0 and off[1] == 0):
            return q
        return np.asarray(q, dtype=np.float32) - np.asarray(off, dtype=np.float32)

    def _matrix(self, local_quad) -> np.ndarray:
        """Homography of the (local) quad - cached: it changes only when the board moves."""
        try:
            key = tuple(np.round(np.asarray(local_quad, dtype=np.float64).reshape(-1), 2))
        except Exception:  # noqa: BLE001
            key = None
        if key is not None and self._m_key == key and self._m is not None:
            return self._m
        self._m = cv_board.board_warp_matrix(local_quad)
        self._m_key = key
        return self._m

    # -- detection --------------------------------------------------------------
    def _set_crop(self) -> None:
        """The rectangle grabbed every tick: the board + the eval bar strip on its left."""
        qa = np.asarray(self.quad, dtype=np.float64).reshape(4, 2)
        rect = (max(0, int(np.floor(qa[:, 0].min())) - self.BAR_CROP_PAD),
                max(0, int(np.floor(qa[:, 1].min())) - self.BOARD_CROP_PAD),
                int(np.ceil(qa[:, 0].max())) + self.BOARD_CROP_PAD,
                int(np.ceil(qa[:, 1].max())) + self.BOARD_CROP_PAD)
        if self._full_size is not None:
            fw, fh = self._full_size
            rect = (min(rect[0], fw), min(rect[1], fh), min(rect[2], fw), min(rect[3], fh))
        if rect[2] - rect[0] < 16 or rect[3] - rect[1] < 16:
            self._crop_rect = None
            return
        self._crop_rect = rect

    @staticmethod
    def _quad_score(frame, quad) -> float:
        """Checkerboard score of a quad on this frame (0..1).  Never raises."""
        try:
            return float(cv_board.checkerboard_score(
                cv_board.warp_board(frame, np.asarray(quad, dtype=np.float32))))
        except Exception:  # noqa: BLE001
            return 0.0

    def _keep_quad(self, frame) -> bool:
        """Keep the quad we already have (the frame becomes the current one)."""
        self._lost_at = 0.0
        self.frame = frame
        self._frame_off = (0, 0)
        self._frame_prev = frame
        self.status = "reading the board…"
        return True

    def _detect(self, now: float, force: bool = False) -> bool:
        """Look for the board on a full frame. `detect_ms` between two searches.

        v3.23: the search has hysteresis.  The quad we already have wins unless the new one
        is clearly better (`QUAD_IMPROVE`), and a board covered for a moment is not dropped at
        once (`BOARD_GRACE_MS`).  Without it every highlight, dragged piece or tooltip
        replaced the quad with a slightly different one - the crop, the arrow and the bar
        jumped back and forth between two positions.

        Returns True when a board is known afterwards.
        """
        if not force and self._detect_at and (now - self._detect_at) * 1000.0 < self.detect_ms:
            return self.quad is not None
        if self.quad is not None and not force and self._mouse_held():
            return True            # a piece is in the air: the picture is not the position
        frame = self.grabber.grab()
        if frame is None:
            return self.quad is not None
        self._detect_at = now
        self._full_size = (int(frame.shape[1]), int(frame.shape[0]))
        self.stats["detections"] += 1
        det = cv_board.find_board(frame)
        score = float(det.get("score", 0.0))
        new_quad = np.asarray(det["quad"], dtype=np.float32)

        # v3.23: hysteresis - a good quad is not replaced by an "almost the same" one
        if self.quad is not None:
            old = np.asarray(self.quad, dtype=np.float32)
            old_score = self._quad_score(frame, old)
            if old_score >= BOARD_MIN_SCORE:
                near = float(np.abs(old - new_quad).max()) <= self.QUAD_SNAP_PX
                if near or score <= old_score + self.QUAD_IMPROVE:
                    return self._keep_quad(frame)

        if score < BOARD_MIN_SCORE:
            if self.quad is not None:
                # v3.23: grace - a covered board is not a lost board
                if not self._lost_at:
                    self._lost_at = now
                    self.log(f"[lite] board is covered (score {score:.2f}) - keeping it")
                    return True
                if (now - self._lost_at) * 1000.0 < self.BOARD_GRACE_MS:
                    return True
                self.stats["board_lost"] += 1
                self.log(f"[lite] board lost (score {score:.2f})")
            self._lost_at = 0.0
            self.quad = None
            self._crop_rect = None
            self._warp = None
            self._m_key = None
            self.status = f"board not found (score {score:.2f})"
            return False
        self._lost_at = 0.0
        self.quad = new_quad
        self._m_key = None
        self._warp = None
        self.frame = frame
        self._frame_off = (0, 0)
        self._frame_prev = frame
        self._set_crop()
        self.status = "reading the board…"
        self.log(f"[lite] board found: score {score:.3f} ({det.get('method', '?')})  "
                 f"{np.round(self.quad, 1).tolist()}")
        return True

    @staticmethod
    def _same_picture(prev: np.ndarray | None, cur: np.ndarray) -> bool:
        """Is the straightened board the same picture as last time?

        `np.array_equal` first (one memcmp, ~0.05 ms); a ±1 difference is the rounding noise of
        the homography when the board is warped from a crop instead of the full frame - it is
        not a move (a moved piece changes its squares by far more than 1).
        """
        if prev is None or prev.shape != cur.shape:
            return False
        if np.array_equal(prev, cur):
            return True
        return int(cv2.absdiff(prev, cur).max()) <= 1

    # -- settle (a dragged piece is not a move) ---------------------------------
    def _mouse_held(self) -> bool:
        """Is the left mouse button held (a piece is in the air)?  Never raises."""
        try:
            return bool(self.mouse_down())
        except Exception:  # noqa: BLE001
            return False

    def _wait_settle(self, warp: np.ndarray, now: float) -> bool:
        """True while a board change is not a finished move yet (a piece is being dragged).

        While a piece is dragged the picture changes on every poll: reacting to it recalculated
        the whole position mid-drag (the bar jumped, the engine restarted on a position that
        never existed).  Only a picture that stays the same for `settle_ms` AND is not under a
        held mouse button counts as "the move has been made".
        """
        if self._warp is None:
            return False                 # the very first picture: nothing to settle yet
        if self._mouse_held():
            self._settle_warp = warp.copy()
            self._settle_at = now
            return True
        if self.settle_ms <= 0:
            return False
        if self._settle_warp is None or not self._same_picture(self._settle_warp, warp):
            self._settle_warp = warp.copy()
            self._settle_at = now
            return True
        return (now - self._settle_at) * 1000.0 < self.settle_ms

    # -- the tick ---------------------------------------------------------------
    def step(self) -> None:
        """One tick: read the board, then (v3.21) make my move if auto-play is on."""
        if self.done:
            return
        now = time.perf_counter()
        self._tick_board(now)
        self._play_tick(now)

    def _tick_board(self, now: float) -> None:
        if self.quad is None:
            # no board yet (start, or the board was lost): search the screen (throttled)
            if not self._detect(now):
                self.overlay.update(self.state())
                return

        frame, off = self._grab()
        if frame is None:
            return
        self.frame = frame
        self._frame_off = off
        self.stats["frames"] += 1

        # the grabber returns the SAME array object when the screen did not change at all
        if frame is self._frame_prev:
            self.overlay.update(self.state())
            return
        self._frame_prev = frame

        local = self._local_quad(self.quad, off)
        warp = cv_board.warp_board(frame, local, m=self._matrix(local))

        # the pieces did not move (a cursor, a clock, an animation off the board): no CNN pass
        if self._same_picture(self._warp, warp):
            self.overlay.update(self.state())
            return

        if cv_board.checkerboard_score(warp) < BOARD_MIN_SCORE:
            # the board moved / got covered: search the screen again (throttled by detect_ms)
            if not self._detect(now):
                self.overlay.update(self.state())
                return
            frame, off = self.frame, self._frame_off
            local = self._local_quad(self.quad, off)
            warp = cv_board.warp_board(frame, local, m=self._matrix(local))
            if cv_board.checkerboard_score(warp) < BOARD_MIN_SCORE:
                # v3.23: still not the board (covered, mid-drag): never read a garbage picture
                # - a misread frame is what made the arrow jump to a wrong square and back
                self.overlay.update(self.state())
                return

        # v3.20.2: a change counts only once the picture has settled (a dragged piece, an
        # animation) - otherwise the engine is restarted on a position that is not on the board
        if self._wait_settle(warp, now):
            self.overlay.update(self.state())
            return
        self._warp = warp

        self._read(warp)
        self.overlay.update(self.state())

    # -- reading ----------------------------------------------------------------
    def _read(self, warp: np.ndarray) -> None:
        """CNN read of the straightened board -> tracked game -> a new position -> engine."""
        vision = self.vision
        self.stats["reads"] += 1
        try:
            labels, conf = vision.read_labels(warp, recover_kings=True)
        except TypeError:              # a reader without king recovery
            labels, conf = vision.read_labels(warp)
        if conf < CONF_MIN:
            return
        try:
            placement = synth.labels_to_placement(labels)
            last_turn = getattr(vision, "last_turn", None)
            last_flipped = bool(getattr(vision, "last_flipped", False))
            # v3.20.2: the turn is KNOWN only when the highlight gave two squares AND the side
            # to move was read from them; `last_turn_geom` alone with last_turn None used to
            # pass a fallback "white to move" on as if the highlight had confirmed it
            turn_known = bool(getattr(vision, "last_turn_geom", False)) and last_turn in ("w", "b")
            turn = last_turn if last_turn in ("w", "b") else ("b" if last_flipped else "w")
            rec = chess.Board(f"{placement} {turn}")
        except Exception:  # noqa: BLE001 - an unreadable frame is just skipped
            return
        self.flipped = last_flipped
        board, status = self.tracker.update(rec, turn_known=turn_known, flipped=last_flipped,
                                            last_move=getattr(vision, "last_move", None))
        self.board = board
        self.status = status
        if status == "unchanged" or status.startswith("ignored"):
            return
        self.stats["changes"] += 1
        self._idle_since = time.time()
        if self.collector is not None:
            try:
                self.collector.observe(board, self.tracker.last_move_san,
                                       now=time.perf_counter())
            except Exception as e:  # noqa: BLE001 - collecting must never break the loop
                self.log(f"[contrib] observe: {e}")
        self._post(board)

    def _post(self, board: chess.Board) -> None:
        """Hand a new position to the engine (unless it is illegal or the game is over)."""
        problems = board_problems(board)
        if problems:
            self.status = ("position was not recognised correctly (" + ", ".join(problems)
                           + ") - engine not started")
            self.log(f"[lite] {self.status}")
            return
        if board.is_game_over(claim_draw=False):
            self._over_text = self._game_result(board)
            self.status = self._over_text
            self.log(f"[lite] {self._over_text}")
            if self.collector is not None:
                try:
                    self.collector.finish(board_result(board))
                except Exception as e:  # noqa: BLE001
                    self.log(f"[contrib] finish: {e}")
            return
        self._over_text = ""
        if self.engine is None:
            return
        fen = board.fen()
        if fen == self._posted_fen:
            return
        self._posted_fen = fen
        self.stats["analyses"] += 1
        info = self.engine.post(board)       # v3.21: our network, a few ms, no process
        n = self.stats["analyses"]
        if info and info.get("pv"):
            self.log(f"[lite] {self.status}: {fen}  -> {info['pv'][0]}  "
                     f"think {info.get('think_s', 0.0):.1f}s  (analysis #{n})")
        else:
            self.log(f"[lite] {self.status}: {fen}  (analysis #{n})")

    def _game_result(self, board: chess.Board) -> str:
        """Result text of a finished position (the wording of the main build)."""
        try:
            return think.game_result(board, self.my_side or self._bottom_side())
        except Exception:  # noqa: BLE001
            return "game over"

    def is_busy(self, idle_s: float = 6.0) -> bool:
        """True while a game looks live (the board changed within `idle_s` seconds).

        The updater asks this before restarting: a restart in the middle of a game would
        lose the position and the auto-play plan.
        """
        return bool(self._idle_since) and (time.time() - float(self._idle_since)) < float(idle_s)

    # -- state ------------------------------------------------------------------
    def _bottom_side(self) -> str:
        return "b" if self.flipped else "w"

    def _my_side(self) -> str:
        return self.my_side or self._bottom_side()

    def _opp_turn(self) -> bool:
        """True when it is the opponent's move: the arrow then shows HIS move."""
        if self.board is None:
            return False
        return ("w" if self.board.turn else "b") != self._my_side()

    def _engine_info(self) -> dict | None:
        """The newest engine line, only when it belongs to the position on the board."""
        eng = self.engine
        if eng is None or self.board is None:
            return None
        info = getattr(eng, "info", None)
        if not info:
            return None
        fen = getattr(eng, "fen", None)
        if fen is not None and fen != self.board.fen():
            return None
        return info

    def _label(self, info: dict | None) -> str:
        if self._over_text:
            return self._over_text
        if info is None or self.board is None:
            return self.status
        pv = info.get("pv") or []
        if not pv:
            return self.status
        san = None
        try:
            mv = chess.Move.from_uci(str(pv[0]))
            if mv in self.board.legal_moves:
                san = self.board.san(mv)
        except Exception:  # noqa: BLE001
            san = None
        if san is None:
            return self.status               # a stale line: say what is going on instead
        turn = info.get("_turn")
        if turn not in ("w", "b"):
            turn = "w" if self.board.turn else "b"
        kind, val = score_to_white(info, turn)
        ev = format_score(kind, val)
        prefix = "opponent: " if self._opp_turn() else "your move: "
        check = ""
        try:
            check = "   (check)" if self.board is not None and self.board.is_check() else ""
        except Exception:  # noqa: BLE001
            check = ""
        # v3.21: instead of a Stockfish depth - how long a person thinks before this move
        think = info.get("think_s")
        ts = f"   {float(think):.1f}s" if think is not None else ""
        return f"{prefix}{san}   {ev}{ts}{check}"

    def _bar_placement(self) -> dict | None:
        """Where the bar goes (cached: it moves only when the board window moves)."""
        q = None if self.quad is None else tuple(
            round(float(v), 1) for v in np.asarray(self.quad).reshape(-1))
        fh = None if self.frame is None else tuple(int(v) for v in self.frame.shape[:2])
        off = tuple(self._frame_off or (0, 0))
        key = (q, tuple(self.origin), self.eval_bar_mode, fh, off)
        if self._bar_memo[0] == key:
            return self._bar_memo[1]
        origin = (self.origin[0] + off[0], self.origin[1] + off[1])
        q_local = None if self.quad is None else self._local_quad(self.quad, off)
        placement = eval_bar_place(self.frame, q_local, origin, self.eval_bar_mode)
        self._bar_memo = (key, placement)
        return placement

    def _eval_bar(self, info: dict | None, fen: str | None = None) -> dict | None:
        if self.eval_bar_mode == "off" or self.quad is None or self.frame is None:
            return None
        if self.board is not None and self.board.is_checkmate():
            share = 0.0 if self.board.turn else 1.0      # board.turn = the mated side
            self._bar_last = {"share": share, "text": "mate", "at": time.time()}
            self._bar_ema = None
            placement = self._bar_placement()
            if placement is None:
                return None
            return {"side": placement["side"], "rect": placement["rect"],
                    "free": bool(placement.get("free")), "share": share, "text": "mate"}
        if self._over_text:
            return None
        white_to_move = True
        if info is not None:
            t = info.get("_turn")
            white_to_move = (t == "w") if t in ("w", "b") else bool(
                self.board is not None and self.board.turn)
        sh = eval_share(info, white_to_move) if info else None
        if sh is not None:
            share, label = float(sh[0]), sh[1]
            if fen is None and self.board is not None:
                fen = self.board.fen()
            ema = self._bar_ema
            if ema is not None and ema.get("fen") == fen and 0.0 < share < 1.0:
                prev = float(ema["share"])
                if abs(share - float(ema.get("raw", -1.0))) < 1e-9:
                    share = prev              # the same engine line again: nothing moves
                else:                         # a deeper line of the same position: ease it in
                    share = prev + (share - prev) * EVAL_BAR_SMOOTH
            self._bar_ema = {"fen": fen, "share": share, "raw": float(sh[0])}
            sh = (share, label)
            self._bar_last = {"share": round(share, 4), "text": label, "at": time.time()}
        elif self._bar_last is not None and (time.time() - self._bar_last.get("at", 0.0)) <= EVAL_BAR_STICKY_S:
            sh = (self._bar_last["share"], self._bar_last["text"])
        if sh is None:
            return None
        placement = self._bar_placement()
        if placement is None:
            return None
        return {"side": placement["side"], "rect": placement["rect"],
                "free": bool(placement.get("free")), "share": round(sh[0], 4), "text": sh[1]}

    # -- auto-play: my move, the human way (v3.21) ------------------------------
    PLAY_MIN_S = 0.35        # never instant: a person needs at least this long
    PLAY_MAX_S = 25.0        # and the wait is capped (the site's own clock runs anyway)

    def _play_tick(self, now: float) -> None:
        """Make MY move with the mouse, after the think time the network predicts.

        The wait starts when my position appears; the move itself is a human-like drag
        (`human_mouse.drag_move_human`): a curve instead of a line, a changing speed, a small
        pause before pressing and before releasing.  One move per position, and only when it
        is my turn and the game is still on.
        """
        if not self.play or self.board is None or self.quad is None:
            return
        if self._over_text or self._opp_turn():
            return
        info = self._engine_info()
        if info is None:
            return
        pv = info.get("pv") or []
        if not pv:
            return
        fen = self.board.fen()
        if fen == self._play_played_fen:          # already played here
            return
        if fen != self._play_plan_fen:
            # a new position of mine: the network says how long a person thinks here
            think = float(info.get("think_s") or 0.0) * self.play_time
            think *= float(self.play_rng.uniform(0.82, 1.18))      # people are not clocks
            think = max(self.PLAY_MIN_S, min(self.PLAY_MAX_S, think))
            self._play_plan_fen = fen
            self._play_uci = str(pv[0])
            self._play_wait = think
            self._play_due = now + think
            self.log(f"[play] my move {self._play_uci} in {think:.1f}s (the network's think time)")
            return
        if now < self._play_due or not self._play_uci:
            return
        uci = self._play_uci
        self._play_played_fen = fen
        self._play_uci = None
        if self._drag_move(uci):
            self.stats["plays"] += 1

    def _drag_move(self, uci: str) -> bool:
        """Drag the piece of `uci` on screen (human-like mouse); True when it was done."""
        if self.play_mouse is None or self.quad is None:
            return False
        pts = arrow_style.arrow_path_screen(uci, self.quad, self.origin, flipped=self.flipped)
        if not pts or len(pts) < 2:
            return False
        try:
            res = human_mouse.drag_move_human(self.play_mouse, pts[0], pts[-1],
                                              rng=self.play_rng, sleep=self.play_sleep)
        except Exception as e:  # noqa: BLE001 - a failed drag is only a missed move
            self.log(f"[play] drag failed: {e}")
            return False
        self.log(f"[play] {uci}: dragged in {res['duration_ms']:.0f} ms "
                 f"({len(res['points'])} points)")
        if self.collector is not None:
            self.collector.mark_auto_move()      # the wait was the net's, not a human's
        return True

    def state(self) -> dict:
        """What the overlay draws: the arrow (if any), the bar and the label."""
        info = self._engine_info()
        opp = self._opp_turn()
        boxes: list[dict] = []
        best = None
        if info is not None and self.board is not None and not self._over_text:
            pv = info.get("pv") or []
            if pv:
                try:
                    mv = chess.Move.from_uci(str(pv[0]))
                except ValueError:
                    mv = None
                if mv is not None and mv in self.board.legal_moves:
                    best = mv.uci()
        if best and self.board is not None and self.board.board_fen() != START_PLACEMENT:
            boxes = [{"uci": best, "hex": ARROW_HEX_OPP if opp else ARROW_HEX, "rank": 0}]
        return {
            "frame": self.frame,
            "frame_offset": self._frame_off,
            "quad": self.quad,
            "origin": self.origin,
            "flipped": self.flipped,
            "boxes": boxes,
            "arrows": [b["uci"] for b in boxes],
            "label": self._label(info),
            "status": self.status,
            "arrow_scale": self.arrow_scale,
            "fen": self.board.fen() if self.board is not None else None,
            "eval_bar": self._eval_bar(info),
        }


# --------------------------------------------------------------------------- overlays
def _rr_sig(bar: dict | None):
    if not bar:
        return None
    return (round(float(bar.get("share", 0.5)), 3), bar.get("text"), tuple(bar.get("rect") or ()))


class NullOverlay:
    """Prints the label to the console when it changes (tests, `--overlay none`)."""

    def __init__(self, log=print):
        self.log = log
        self._last = None

    def update(self, state: dict) -> None:
        if state.get("label") != self._last:
            self._last = state.get("label")
            self.log(f"[overlay] {self._last}")

    def close(self) -> None:
        pass


class LiteTkOverlay:
    """Transparent always-on-top Tk window (Windows click-through, excluded from capture).

    The same look and the same short-circuit as the main build: the canvas is touched only
    when something visible changed, and a bar-only change is redrawn at most ~25 fps.
    """

    def __init__(self, key_color: str = "#010203", log=print):
        import tkinter as tk
        self.log = log
        self.key_color = key_color
        self.session = None
        self.root = tk.Tk()
        self.root.title("chess-vlm lite")
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.transparent = False
        if sys.platform == "win32":
            try:
                self.root.attributes("-transparentcolor", key_color)
                self.transparent = True
            except Exception as e:  # pragma: no cover
                self.log(f"transparent overlay unavailable: {e}")
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        self.sw, self.sh = sw, sh
        self.root.geometry(f"{sw}x{sh}+0+0")
        self.canvas = tk.Canvas(self.root, width=sw, height=sh, bg=key_color,
                                highlightthickness=0, bd=0)
        self.canvas.pack(fill="both", expand=True)
        if not self.transparent:
            self.root.attributes("-alpha", 0.35)
        self.root.bind("<Escape>", lambda e: self.close())
        self._closed = False
        self._quit = False
        self._sig = None
        self._sig_main = None
        self._drawn_at = 0.0
        self.min_redraw_s = 0.04          # at most ~25 redraws a second for bar-only changes
        self._exclude_from_capture()
        self._make_click_through()

    # -- Windows niceties -------------------------------------------------------
    def _make_click_through(self, verbose: bool = True) -> None:
        """Make the whole window ignore the mouse (WS_EX_TRANSPARENT)."""
        if sys.platform != "win32":
            return
        try:
            import ctypes
            from ctypes import wintypes
            self.root.update_idletasks()
            hwnd = self.root.winfo_id()
            parent = ctypes.windll.user32.GetParent(hwnd)
            hwnd = parent or hwnd
            u32 = ctypes.windll.user32
            u32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
            u32.GetWindowLongW.restype = ctypes.c_long
            u32.SetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_long]
            u32.SetWindowLongW.restype = ctypes.c_long
            GWL_EXSTYLE = -20
            WS_EX_LAYERED = 0x00080000
            WS_EX_TRANSPARENT = 0x00000020
            WS_EX_NOACTIVATE = 0x08000000
            ex = u32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            u32.SetWindowLongW(hwnd, GWL_EXSTYLE,
                               ex | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE)
            if verbose:
                self.log("[overlay] click-through: on (the board under the arrows is clickable)")
        except Exception as e:  # pragma: no cover
            if verbose:
                self.log(f"[overlay] click-through unavailable: {e}")

    def _exclude_from_capture(self) -> None:
        """Windows 10 2004+: keep the overlay out of screen captures."""
        if sys.platform != "win32":
            return
        try:
            import ctypes
            self.root.update_idletasks()
            hwnd = self.root.winfo_id()
            parent = ctypes.windll.user32.GetParent(hwnd)
            hwnd = parent or hwnd
            ok = ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, 0x11)
            self.log(f"[overlay] excluded from screen capture: {bool(ok)}")
        except Exception as e:  # pragma: no cover
            self.log(f"[overlay] could not exclude from capture: {e}")

    # -- drawing ----------------------------------------------------------------
    def _draw_eval_bar(self, c, bar: dict, flipped: bool) -> None:
        """The vertical bar with round corners: two polygons, each rounded on its outer end."""
        rect = bar.get("rect")
        if not rect:
            return
        x0, y0, x1, y1 = [int(v) for v in rect]
        w, h = x1 - x0, y1 - y0
        if w < 2 or h < 20:
            return
        share = min(1.0, max(0.0, float(bar.get("share", 0.5))))
        rad = eval_bar_radius((x0, y0, x1, y1))
        if flipped:                      # the board is flipped - white at the top
            ys = y0 + share * h
            if ys > y0:
                c.create_polygon(*round_outline(x0, y0, x1, ys, rad, top=True,
                                                bottom=(ys >= y1)),
                                 fill="#f5f5f5", outline="")
            if ys < y1:
                c.create_polygon(*round_outline(x0, ys, x1, y1, rad, top=(ys <= y0),
                                                bottom=True),
                                 fill="#1c1c1c", outline="")
        else:                            # white at the bottom, like chess.com / RoChess
            ys = y1 - share * h
            if ys < y1:
                c.create_polygon(*round_outline(x0, ys, x1, y1, rad, top=(ys <= y0),
                                                bottom=True),
                                 fill="#f5f5f5", outline="")
            if ys > y0:
                c.create_polygon(*round_outline(x0, y0, x1, ys, rad, top=True,
                                                bottom=(ys >= y1)),
                                 fill="#1c1c1c", outline="")
        c.create_polygon(*round_outline(x0, y0, x1, y1, rad), fill="", outline="#3c3c3c")
        text = str(bar.get("text") or "")
        if text and w >= 5 and h >= 40:
            cy, colour = bar_label_anchor((x0, y0, x1, y1), share, flipped)
            size = max(7, int(round(w * 0.62)))
            c.create_text((x0 + x1) / 2.0, cy, text=text, angle=90, fill=colour,
                          font=("Segoe UI", -size, "bold"), tags=("bar_text",))

    def _draw_label(self, c, label: str, quad, origin) -> None:
        if quad is not None:
            tx, ty = int(quad[0][0] + origin[0]) + 8, int(quad[0][1] + origin[1]) - 10
            anchor = "sw"
            if ty < 24:            # no room above the board: inside its top-left corner
                ty = int(quad[0][1] + origin[1]) + 18
                anchor = "nw"
        else:
            tx, ty, anchor = 12, 24, "nw"
        c.create_text(tx, ty, text=label, anchor=anchor, fill="#ffffff",
                      font=("Segoe UI", 10, "bold"), tags=("label",))

    # -- the state -> canvas ------------------------------------------------------
    def update(self, state: dict) -> None:
        c = self.canvas
        now = time.time()
        quad = state.get("quad")
        origin = state.get("origin", (0, 0))
        flipped = bool(state.get("flipped"))
        scale = float(state.get("arrow_scale", ARROW_SCALE))
        bar = state.get("eval_bar")
        boxes = list(state.get("boxes") or [])
        label = state.get("label")
        main = (tuple((b.get("uci"), b.get("hex")) for b in boxes), label, flipped,
                quad is not None, round(scale, 3))
        key = (main, _rr_sig(bar))
        if key == self._sig:
            return
        drawn_at = self._drawn_at
        if main == self._sig_main and drawn_at and (now - drawn_at) < self.min_redraw_s:
            return
        self._drawn_at = now
        self._sig = key
        self._sig_main = main
        c.delete("all")
        if quad is not None:
            for box in reversed(boxes):                       # the best move on top
                uci, colour = box.get("uci"), box.get("hex")
                if not uci or not colour:
                    continue
                arrow_style.draw_solid_arrow_tk(c, quad, origin, uci, hex_to_rgb(colour),
                                                flipped, scale=scale)
        if bar:
            self._draw_eval_bar(c, bar, flipped)
        if label:
            self._draw_label(c, label, quad, origin)

    # -- loop ----------------------------------------------------------------------
    def attach(self, session) -> None:
        self.session = session

    def request_quit(self) -> None:
        self._quit = True

    def _tick(self) -> None:
        if self._closed:
            return
        if self._quit:
            self._quit = False
            self.close()
            return
        if self.session is None:
            return
        t0 = time.perf_counter()
        try:
            self.session.step()
        except Exception as e:  # pragma: no cover
            self.log(f"[overlay] step error: {e}")
        if self.session.done or self._closed:
            self.close()
            return
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        delay = self.session.poll_delay_ms()
        self.root.after(int(max(1, round(delay - elapsed_ms))), self._tick)

    def start(self) -> None:
        self._make_click_through(verbose=False)
        self.root.after(0, self._tick)
        self.root.mainloop()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.root.destroy()
        except Exception:  # noqa: BLE001
            pass


class LiteCv2Overlay:
    """The frame in a normal OpenCV window with the arrow, the bar and the label (any OS)."""

    def __init__(self, title: str = "chess-vlm lite", max_width: int = 1100, log=print):
        self.title = title
        self.max_width = max_width
        self.log = log
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        try:
            cv2.setWindowProperty(title, cv2.WND_PROP_TOPMOST, 1)
        except Exception:  # noqa: BLE001
            pass
        self.closed = False
        self._sig = None

    @staticmethod
    def _draw_bar_text(img: np.ndarray, rect, share: float, text: str, flipped: bool) -> None:
        """The score inside the bar, rotated 90 degrees (it reads bottom-to-top)."""
        if not text:
            return
        x0, y0, x1, y1 = (int(v) for v in rect)
        w, h = x1 - x0, y1 - y0
        if w < 5 or h < 40:
            return
        cy, hexcol = bar_label_anchor((x0, y0, x1, y1), share, flipped)
        scale = max(0.3, (w * 0.62) / 22.0)
        thick = max(1, int(round(scale * 1.5)))
        (tw, th), _base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        pad = 2
        canvas = np.zeros((th + 2 * pad, tw + 2 * pad), np.uint8)
        cv2.putText(canvas, text, (pad, th + pad - 1), cv2.FONT_HERSHEY_SIMPLEX, scale, 255,
                    thick, cv2.LINE_AA)
        rot = cv2.rotate(canvas, cv2.ROTATE_90_COUNTERCLOCKWISE)
        rh, rw = rot.shape[:2]
        if rw > w - 2:                    # too wide for the bar: shrink it to fit
            f = (w - 2) / float(rw)
            rot = cv2.resize(rot, (max(1, int(rw * f)), max(1, int(rh * f))),
                             interpolation=cv2.INTER_AREA)
            rh, rw = rot.shape[:2]
        tx = int(round((x0 + x1) / 2.0 - rw / 2.0))
        ty = int(round(cy - rh / 2.0))
        tx = max(x0, min(tx, x1 - rw))
        ty = max(y0, min(ty, y1 - rh))
        if tx < 0 or ty < 0 or rw < 1 or rh < 1 or tx + rw > img.shape[1] or ty + rh > img.shape[0]:
            return
        a = rot.astype(np.float32)[..., None] / 255.0
        rgb = hex_to_rgb(hexcol)
        col = np.array([float(rgb[2]), float(rgb[1]), float(rgb[0])], dtype=np.float32)
        sub = img[ty:ty + rh, tx:tx + rw].astype(np.float32)
        img[ty:ty + rh, tx:tx + rw] = np.clip(sub * (1.0 - a) + col[None, None, :] * a,
                                              0.0, 255.0).astype(np.uint8)

    @staticmethod
    def _draw_bar(img: np.ndarray, bar: dict, origin, flipped: bool) -> None:
        """The vertical bar (v3.20.1 look: round corners, the score written inside)."""
        rect = bar.get("rect")
        if not rect:
            return
        ox, oy = origin
        x0, y0, x1, y1 = (int(rect[0]) - ox, int(rect[1]) - oy, int(rect[2]) - ox,
                          int(rect[3]) - oy)
        H, W = img.shape[:2]
        if x0 < 1 or x1 > W - 1 or y1 > H or y0 < 0 or x1 <= x0 or y1 <= y0:
            return
        share = min(1.0, max(0.0, float(bar.get("share", 0.5))))
        h = y1 - y0
        rad = eval_bar_radius((x0, y0, x1, y1))
        fill_round_rect(img, x0, y0, x1, y1, (28, 28, 28), rad)
        if flipped:                       # the board is flipped: white at the top
            ys = int(round(y0 + share * h))
            if ys > y0:
                fill_round_rect(img, x0, y0, x1, ys, (245, 245, 245), rad,
                                top=True, bottom=(ys >= y1))
        else:                             # white at the bottom
            ys = int(round(y1 - share * h))
            if ys < y1:
                fill_round_rect(img, x0, ys, x1, y1, (245, 245, 245), rad,
                                top=(ys <= y0), bottom=True)
        outline_round_rect(img, x0, y0, x1, y1, (60, 60, 60), rad, 1)
        LiteCv2Overlay._draw_bar_text(img, (x0, y0, x1, y1), share, str(bar.get("text") or ""),
                                      flipped)

    def update(self, state: dict) -> None:
        frame = state.get("frame")
        if frame is None:
            return
        boxes0 = list(state.get("boxes") or [])
        bar0 = state.get("eval_bar")
        sig = (tuple((b.get("uci"), b.get("hex")) for b in boxes0), state.get("label") or "",
               bool(state.get("flipped")), state.get("quad") is not None, _rr_sig(bar0))
        if sig == self._sig:
            try:
                cv2.waitKey(1)            # the window still has to answer (Esc / the X)
            except Exception:  # noqa: BLE001
                pass
            return
        self._sig = sig
        quad = state.get("quad")
        origin = state.get("origin", (0, 0))
        off = state.get("frame_offset") or (0, 0)
        if off[0] or off[1]:
            if quad is not None:
                quad = np.asarray(quad, dtype=np.float32) - np.asarray(off, dtype=np.float32)
            origin = (origin[0] + off[0], origin[1] + off[1])
        scale = float(state.get("arrow_scale", ARROW_SCALE))
        boxes = state.get("boxes") or []
        bar = state.get("eval_bar")
        label = state.get("label") or ""
        need_copy = bool(boxes or (bar and quad is not None) or label)
        img = frame.copy() if need_copy else frame
        if quad is not None:
            for box in reversed(boxes):
                uci, colour = box.get("uci"), box.get("hex")
                if not uci or not colour:
                    continue
                img = arrow_style.draw_solid_arrow(img, quad, uci, hex_to_rgb(colour),
                                                   flipped=bool(state.get("flipped")),
                                                   scale=scale)
        if bar and quad is not None:
            self._draw_bar(img, bar, origin, bool(state.get("flipped")))
        if label:
            cv2.putText(img, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4,
                        cv2.LINE_AA)
            cv2.putText(img, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1,
                        cv2.LINE_AA)
        h, w = img.shape[:2]
        if w > self.max_width:
            img = cv2.resize(img, (self.max_width, int(h * self.max_width / w)))
        try:
            cv2.imshow(self.title, img)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:                 # Esc
                self.closed = True
        except Exception:  # noqa: BLE001
            self.closed = True

    def close(self) -> None:
        try:
            cv2.destroyWindow(self.title)
        except Exception:  # noqa: BLE001
            pass


def make_lite_overlay(kind: str = "auto", log=print):
    """kind: auto | tk | cv2 | none"""
    if kind == "auto":
        kind = "tk" if sys.platform == "win32" else "cv2"
    if kind == "tk":
        try:
            return LiteTkOverlay(log=log)
        except Exception as e:  # noqa: BLE001
            log(f"[overlay] Tk unavailable ({e}) - falling back to the OpenCV window")
            kind = "cv2"
    if kind == "cv2":
        return LiteCv2Overlay(log=log)
    return NullOverlay(log=log)


# --------------------------------------------------------------------------- screen capture
class LiteGrabber:
    """Screen capture: `mss` when available, PIL.ImageGrab otherwise (Windows / macOS).

    The v3.19 tricks are kept: the raw BGRA bytes are compared first, so an unchanged screen
    returns the SAME array object (the loop's `frame is prev` check is free), and `grab_rect`
    copies only the area asked for.
    """

    def __init__(self, region: tuple[int, int, int, int] | None = None):
        self.region = tuple(int(v) for v in region) if region else None
        self._sct = None
        self._mon: dict | None = None
        self._left = 0
        self._top = 0
        self._last_raw = None
        self._last_bgr = None
        try:
            import mss
            self._sct = mss.mss()
            if self.region:
                x0, y0, x1, y1 = self.region
                self._mon = {"left": x0, "top": y0, "width": x1 - x0, "height": y1 - y0}
            else:
                self._mon = dict(self._sct.monitors[1])       # the primary monitor
            self._left = int(self._mon.get("left", 0) or 0)
            self._top = int(self._mon.get("top", 0) or 0)
        except Exception:  # noqa: BLE001 - no mss -> the PIL fallback
            self._sct = None
            self._mon = None

    def _shot_bgr(self, mon: dict) -> np.ndarray:
        shot = self._sct.grab(mon)
        raw = getattr(shot, "raw", None)
        if raw is not None and self._last_raw is not None and raw == self._last_raw:
            return self._last_bgr
        bgr = cv2.cvtColor(np.asarray(shot), cv2.COLOR_BGRA2BGR)
        if raw is not None:
            self._last_raw, self._last_bgr = raw, bgr
        return bgr

    def grab(self) -> np.ndarray | None:
        if self._sct is not None and self._mon is not None:
            return self._shot_bgr(self._mon)
        try:
            from PIL import ImageGrab
            img = ImageGrab.grab(bbox=self.region) if self.region else ImageGrab.grab()
            return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)
        except Exception:  # noqa: BLE001
            return None

    def grab_rect(self, rect: tuple[int, int, int, int]) -> np.ndarray | None:
        """Copy only `rect` (region-frame coordinates)."""
        x0, y0, x1, y1 = (int(v) for v in rect)
        if self._sct is not None:
            mon = {"left": self._left + x0, "top": self._top + y0,
                   "width": max(1, x1 - x0), "height": max(1, y1 - y0)}
            return self._shot_bgr(mon)
        frame = self.grab()
        if frame is None:
            return None
        h, w = frame.shape[:2]
        x0, x1 = max(0, min(x0, w)), max(0, min(x1, w))
        y0, y1 = max(0, min(y0, h)), max(0, min(y1, h))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return frame
        return frame[y0:y1, x0:x1]

    def close(self) -> None:
        if self._sct is not None:
            try:
                self._sct.close()
            except Exception:  # noqa: BLE001
                pass
            self._sct = None
