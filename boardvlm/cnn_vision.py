"""CNN board reader: 64 square crops -> 13 classes (empty + 6 white + 6 black pieces).

Trained on synthetic boards rendered from the sprites of the user's own theme
(tools/make_sprites.py + boardvlm/synth.py + tools/train_cnn.py).
A full board takes ~30 ms on CPU, no server, no VLM.

It plugs into the existing pipeline as a BaseVision: `chat()` answers the "read the whole
board" prompt with a JSON FEN, so `pipeline.recognize()` (validation, repair), the board
tracker, Stockfish and the overlay all stay untouched.
"""
from __future__ import annotations

import json
import os
import threading

import chess
import cv2
import numpy as np

from . import cv_board, synth
from .vision import BaseVision

WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "cnn.npz")

# v3.9: per-thread scratch buffers for the 3x3 "same" convolution. The network is tiny but the
# im2col buffer is ~4 MB, and allocating + freeing it on every layer of every board was a
# measurable part of the read (~25% of _forward). Buffers are per-thread because read_labels()
# is called both from the UI loop and from the analysis worker.
_WORKSPACE = threading.local()


def _conv_into(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """3x3 'same' convolution: (N,C,H,W) -> (N,F,H,W), bit-exact copy of CnnVision._conv.

    Same arithmetic (one matmul over the im2col columns), but the padded input, the column
    buffer and the output are reused between calls.
    """
    n, c, h, wd = x.shape
    f = w.shape[0]
    key = (n, c, h, wd, f)
    store = getattr(_WORKSPACE, "buffers", None)
    if store is None:
        store = _WORKSPACE.buffers = {}
    buf = store.get(key)
    if buf is None or buf[0].dtype != np.float32:
        buf = store[key] = (np.zeros((n, c, h + 2, wd + 2), np.float32),
                            np.empty((n, 9 * c, h * wd), np.float32),
                            np.empty((n, f, h * wd), np.float32))
    xp, col, out = buf
    xp[:, :, 1:-1, 1:-1] = x
    k = 0
    for c0 in range(c):
        for i in range(3):
            for j in range(3):
                col[:, k] = xp[:, c0, i:i + h, j:j + wd].reshape(n, h * wd)
                k += 1
    np.matmul(w.reshape(f, -1), col, out=out)
    out = out.reshape(n, f, h, wd)
    out += b[None, :, None, None]
    return out

# class indices in synth.CLASSES = ".PNBRQKpnbrqk"
_KING_WHITE, _KING_BLACK = 6, 12
_CLASS_RU = ["empty", "white pawn", "white knight", "white bishop", "white rook", "white queen",
             "white king", "black pawn", "black knight", "black bishop", "black rook",
             "black queen", "black king"]


class CnnVision(BaseVision):
    def __init__(self, weights: str | None = None, flip_detect: bool = True):
        path = weights or WEIGHTS
        if not os.path.isfile(path):
            raise FileNotFoundError(f"CNN weights not found: {path} (run tools/train_cnn.py)")
        d = np.load(path)
        self.size = int(d["size"]) if "size" in d else 24
        keys = ["W1", "b1", "W2", "b2", "W3", "b3", "W4", "b4"]
        # optional second head: "this square is tinted as the site's last-move highlight"
        self.has_hl_head = "W4h" in d.files and "b4h" in d.files
        if self.has_hl_head:
            keys += ["W4h", "b4h"]
        self.p = {k: d[k].astype(np.float32) for k in keys}
        self.flip_detect = flip_detect
        self.calls = 0
        self.last_ms = 0.0
        # set by read_labels(): was the board on screen rotated 180 (black at the bottom)?
        self.last_flipped = False
        # side to move guessed from the site's last-move highlight ("w"/"b") or None
        self.last_turn = None
        # v3.10: the turn above came from the geometric tint (two squares of opposite parity),
        # the reliable source; False = only the network head guessed it
        self.last_turn_geom = False
        # the move the site's highlight shows: "e2e4" (uci, from+to) or None
        self.last_move = None
        # v3.16: orientation read from the board's own coordinates (True = turned around),
        # None = no coordinates on this board
        self.last_coord_flip: bool | None = None
        self._orient: bool | None = None     # remembered orientation (None = not known yet)
        self._prev_raw: np.ndarray | None = None
        # v3.14: set by the live session while a premove is on the board (see _decide_flipped)
        self.lock_orient = False
        self._new_position = False           # v3.10: the last read was a different position
        self._orient_weak = False            # v3.10: the orientation was a guess (no strong evidence)
        self._fresh = True                   # v3.10: still at the position a puzzle/new game started on
        self._cache = None                   # v3.10: last frame -> network output (see read_labels)
        self._lock = threading.RLock()       # UI thread + recognition worker read the same object
        self.last_hl_cells: list[tuple[int, int]] = []   # squares read as the last-move highlight
        # where the kings stood last time: used when the network does not recognise a custom piece
        self._king_memory: dict[bool, tuple[int, int] | None] = {chess.WHITE: None, chess.BLACK: None}
        self.last_king_notes: list[str] = []             # notes like "fixed the king"

    # ------------------------------------------------------------------ net
    def _forward(self, cells: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """cells (N, s, s, 3) uint8 -> (piece logits (N, 13), highlight logits (N,) or None)."""
        x = np.ascontiguousarray(cells.astype(np.float32).transpose(0, 3, 1, 2) / 127.5 - 1.0)
        p = self.p
        # v3.9: cached scratch buffers (same numbers; the returned view is consumed at once)
        h = _conv_into(x, p["W1"], p["b1"])
        h = np.maximum(h, 0)
        h = self._pool(h)
        h = _conv_into(h, p["W2"], p["b2"])
        h = np.maximum(h, 0)
        h = self._pool(h)
        flat = h.reshape(h.shape[0], -1)
        h = np.maximum(flat @ p["W3"] + p["b3"], 0)
        logits = h @ p["W4"] + p["b4"]
        hl = (h @ p["W4h"] + p["b4h"]).reshape(-1) if self.has_hl_head else None
        return logits, hl

    @staticmethod
    def _conv(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
        """3x3 'same' convolution as one matmul: (N,C,H,W) -> (N,F,H,W)."""
        n, c, h, wd = x.shape
        xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
        # im2col in (c, i, j) order = the order of w.reshape(F, -1)
        parts = [xp[:, c0:c0 + 1, i:i + h, j:j + wd] for c0 in range(c) for i in range(3) for j in range(3)]
        col = np.concatenate(parts, axis=1)
        wm = w.reshape(w.shape[0], -1)
        out = (wm @ col.reshape(n, 9 * c, h * wd)).reshape(n, w.shape[0], h, wd)
        return out + b[None, :, None, None]

    @staticmethod
    def _pool(x: np.ndarray) -> np.ndarray:
        """2x2 max pool via four strided views (~0.5 ms instead of ~11 ms)."""
        m = x[:, :, 0::2, 0::2].copy()
        for di in (0, 1):
            for dj in (0, 1):
                if di == 0 and dj == 0:
                    continue
                np.maximum(m, x[:, :, di::2, dj::2], out=m)
        return m

    # --------------------------------------------------------------- reading
    def read_labels(self, warped: np.ndarray, recover_kings: bool = False) -> tuple[np.ndarray, float]:
        """800x800 BGR board -> (labels 8x8, mean probability of the chosen class).

        `recover_kings=True` (normal game recognition: read_fen / live) - if the network did not find
        a king (a custom piece on its square), put it back; see _fix_kings().
        Default False: a "clean" reading of the board as it is (tests, debugging).
        """
        if isinstance(warped, np.ndarray) and warped.ndim == 2:
            warped = cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR)
        # v3.10: the same board picture is read twice on a new position (the live loop's local
        # sync, then the worker that re-reads the same frame) and again by the periodic check.
        # The network pass is deterministic: keep its output for the last frame - one 1.9 MB
        # compare (~0.1 ms) instead of a 9 ms forward.
        cached = self._cache
        if cached is not None and cached[0].shape == warped.shape and np.array_equal(cached[0], warped):
            labels, prob, hl_logit, hl_mask, geom_cells, conf, coord_flip = cached[1:]
        else:
            cells = synth.cells_from_board(warped, self.size)
            logits, hl_logit = self._forward(cells)
            z = logits - logits.max(axis=1, keepdims=True)
            e = np.exp(z)
            prob = e / e.sum(axis=1, keepdims=True)
            labels = prob.argmax(1).reshape(8, 8)
            conf = float(prob.max(axis=1).mean())
            # squares highlighted for the last move: (1) the colour at the cell edges against
            # the colour of the same cell of the opposite parity (works almost always: the
            # tint is visible at once), (2) the network head - a fallback when the geometry
            # gave no two squares
            hl_mask = None
            try:
                geom_cells = cv_board.highlight_squares(warped)
            except Exception:  # noqa: BLE001 - a guess, never break recognition
                geom_cells = []
            if len(geom_cells) == 2:
                hl_mask = np.zeros((8, 8), bool)
                for r, c in geom_cells:
                    hl_mask[r, c] = True
            elif hl_logit is not None:
                # the network - only when it is sure about BOTH squares (otherwise the light
                # pieces "warm up" the head and it takes them for the highlight)
                hl8 = hl_logit.reshape(8, 8)
                flat = hl8.reshape(-1)
                order = np.argsort(flat)[::-1][:2]
                if float(flat[order[1]]) > 0.5:
                    hl_mask = np.zeros(64, bool)
                    hl_mask[order] = True
                    hl_mask = hl_mask.reshape(8, 8)
            # v3.16: the rank numbers / file letters printed on the board say which way round
            # it is - a fixed reference that does not depend on the position (the old score
            # needed an opening position; a sparse endgame puzzle could flip the board)
            try:
                coord_flip = cv_board.coord_orientation(warped)
            except Exception:  # noqa: BLE001 - a hint, never a reason to fail a read
                coord_flip = None
            self._cache = (warped.copy(), labels, prob, hl_logit, hl_mask, geom_cells, conf,
                           coord_flip)
        # v3.10: the orientation decision, the king memory and the last-move fields are shared
        # by the UI thread and the recognition worker -> one lock around the cheap state part
        # (the network pass above stays outside the lock).
        with self._lock:
            # whose move: the site tints the two squares of the last move; the square that
            # still holds a piece tells which colour just moved (works in the screen orientation)
            prev_raw = self._prev_raw          # the previous frame, for the piece-diff turn
            self.last_turn = self._turn_from_highlight(warped, labels, hl_mask,
                                                       geom_cells=geom_cells,
                                                       prev_labels=prev_raw)
            self.last_turn_geom = len(geom_cells) == 2
            self.last_coord_flip = coord_flip
            flipped = self._decide_flipped(labels, last_turn=self.last_turn,
                                           hl_reliable=self.last_turn_geom,
                                           coord_flip=coord_flip)
            self.last_flipped = flipped
            if self._new_position:
                # v3.10: a new puzzle / a new game - where the kings stood in the old position
                # says nothing about this one (the king memory is a hint for the same game only)
                self._king_memory = {chess.WHITE: None, chess.BLACK: None}
            if flipped:
                labels = labels[::-1, ::-1].copy()
                if hl_mask is not None:
                    hl_mask = hl_mask[::-1, ::-1].copy()
            else:
                labels = labels.copy()
            # the network may not recognise a custom piece (an unusual king) -> put the king back
            self.last_king_notes = []
            if recover_kings:
                prob8 = prob.reshape(8, 8, len(synth.CLASSES))
                if flipped:
                    prob8 = prob8[::-1, ::-1]
                labels, self.last_king_notes = self._fix_kings(labels, prob8)
            # the highlight also names the move itself (from -> to) - used when a frame was missed
            self.last_move = self._move_from_highlight(labels, hl_mask) if hl_mask is not None else None
            return labels, conf

    @staticmethod
    def _rc_name(rc: tuple[int, int]) -> str:
        return chess.square_name(chess.square(int(rc[1]), 7 - int(rc[0])))

    def _fix_kings(self, labels: np.ndarray, prob8: np.ndarray) -> tuple[np.ndarray, list[str]]:
        """Put back the kings the network did not see (a custom piece on the king).

        The game lets you change the look of the pieces: an unusual king may be read by the network as
        an empty square or another piece -> "no king" in the position -> it is invalid.
        Then: (1) if the king stood on this square last time and it is still our piece there -
        assume the king is there; (2) otherwise take the piece whose "king" class probability
        is the highest. Every such guess goes to last_king_notes.
        """
        labels = labels.copy()
        notes: list[str] = []
        for color, k in ((chess.WHITE, _KING_WHITE), (chess.BLACK, _KING_BLACK)):
            side = "white" if color == chess.WHITE else "black"
            who = "white" if color == chess.WHITE else "black"
            own = (labels > 0) & (labels <= 6) if color == chess.WHITE else (labels >= 7)
            spots = [(int(r), int(c)) for r, c in np.argwhere(labels == k)]
            if len(spots) == 1:
                self._king_memory[color] = spots[0]
                continue
            if len(spots) > 1:
                best = max(spots, key=lambda rc: float(prob8[rc[0], rc[1], k]))
                for rc in spots:
                    if rc == best:
                        continue
                    alt = prob8[rc[0], rc[1]].copy()
                    alt[k] = -1.0
                    labels[rc] = int(alt.argmax())
                    notes.append(f"Two kings for {who}: square {self._rc_name(rc)} looks more like "
                                 f"\"{_CLASS_RU[int(labels[rc])]}\" - keeping the king on {self._rc_name(best)}.")
                self._king_memory[color] = best
                continue
            # no king - where is it most likely?
            # candidates: our own pieces and empty squares (a custom king often looks like
            # an empty square); take the square where the network sees "king" the strongest
            cand = [(float(prob8[r, c, k]), int(r), int(c))
                    for r, c in np.argwhere((labels == 0) | own)]
            if cand:
                p_best, r_best, c_best = max(cand)
            else:
                r_best, c_best = np.unravel_index(int(np.argmax(prob8[..., k])), prob8.shape[:2])
                p_best = float(prob8[r_best, c_best, k])
            rec = (int(r_best), int(c_best))
            how = f"looks like a king {p_best:.2f}"
            mem = self._king_memory.get(color)
            if mem is not None:
                lab = int(labels[mem[0], mem[1]])
                same = (0 < lab <= 6) if color == chess.WHITE else lab >= 7
                # memory is a hint: if the king stood here last time and the square does not
                # contradict the network (the similarity is close to the best) - take it
                if same and lab != k and float(prob8[mem[0], mem[1], k]) >= 0.75 * p_best:
                    rec = mem
                    how = "the king stood here last time"
            was = int(labels[rec[0], rec[1]])
            labels[rec[0], rec[1]] = k
            text = f"No {side} king found: square {self._rc_name(rec)}"
            text += f" ({_CLASS_RU[was]})" if was else " (the network sees it as empty)"
            text += f" - assuming the king is there ({how})."
            notes.append(text)
            self._king_memory[color] = rec
        return labels, notes

    @staticmethod
    def _move_from_highlight(labels: np.ndarray, hl_mask: np.ndarray) -> str | None:
        """UCI of the last move read from the two tinted squares (labels in board orientation).

        One tinted square is empty (from), the other holds the piece that just moved (to).
        Castling: the king's tinted square is the destination (g1/c1 or g8/c8), the king came
        from e1/e8. Promotions are returned as a 4-char uci (the caller picks the piece).
        """
        cells = [(int(r), int(c)) for r, c in np.argwhere(hl_mask)]
        if len(cells) != 2:
            return None

        def sq_name(rc):
            r, c = rc
            return chess.square_name(chess.square(c, 7 - r))

        occ = [rc for rc in cells if int(labels[rc[0], rc[1]]) != 0]
        empty = [rc for rc in cells if int(labels[rc[0], rc[1]]) == 0]
        if len(occ) == 1 and len(empty) == 1:
            return sq_name(empty[0]) + sq_name(occ[0])
        if len(occ) == 2:
            k0 = int(labels[occ[0][0], occ[0][1]])
            k1 = int(labels[occ[1][0], occ[1][1]])
            if (k0 <= 6) != (k1 <= 6):
                return None
            king = occ[0] if k0 in (6, 12) else (occ[1] if k1 in (6, 12) else None)
            if king is None:
                return None
            to = chess.parse_square(sq_name(king))
            if chess.square_file(to) in (2, 6):
                return chess.square_name(chess.square(4, chess.square_rank(to))) + sq_name(king)
        return None

    ORIENT_MARGIN = 4    # |score| below this is too weak to change the remembered orientation
    ORIENT_STRONG = 8    # |score| this clear is trusted over the last-move highlight

    @staticmethod
    def _flip_score(labels: np.ndarray) -> int:
        """How strongly the position says "white at the bottom": > 0 normal, < 0 rotated 180.

        Counts both armies standing at home: white on the bottom two ranks, black on the top two.
        """
        white = (labels > 0) & (labels <= 6)
        black = labels >= 7
        wt = int(white[:2].sum())
        wb = int(white[6:].sum())
        bt = int(black[:2].sum())
        bb = int(black[6:].sum())
        return (wb + bt) - (wt + bb)

    @classmethod
    def _orient_score(cls, labels: np.ndarray) -> float:
        """Combined "white at the bottom" score (> 0 normal, < 0 rotated 180) (v3.10).

        Three independent signals, all antisymmetric under a 180-degree turn (a flipped
        picture gives exactly -score):
        * armies at home (`_flip_score`) - the opening / middlegame signal;
        * the kings: a king almost always stands in its own half, which still tells the
          orientation in a sparse endgame where the home-rank score is zero;
        * pawns: white pawns advance up the screen, so on average they stand below the black
          ones (small weight, clipped - it is the weakest of the three).
        """
        s = float(cls._flip_score(labels))
        wk = np.argwhere(labels == _KING_WHITE)
        bk = np.argwhere(labels == _KING_BLACK)
        if len(wk) == 1 and len(bk) == 1:
            s += float(wk[0][0]) - float(bk[0][0])
        wp = np.argwhere(labels == 1)                 # synth.CLASSES: 1 = white pawn
        bp = np.argwhere(labels == 7)                 #                   7 = black pawn
        if len(wp) and len(bp):
            s += 0.5 * float(np.clip(wp[:, 0].mean() - bp[:, 0].mean(), -3.5, 3.5))
        return s

    def _decide_flipped(self, raw: np.ndarray, last_turn: str | None = None,
                        hl_reliable: bool = False, coord_flip: bool | None = None) -> bool:
        """Is the board on screen rotated 180 (black at the bottom)?

        v3.10 - three sources, strongest first:
        1. a manual / site "flip board": the label grid is the 180 rotation of the previous
           one -> the orientation is toggled;
        2. the position itself (`_orient_score`): a clear score (|s| >= ORIENT_STRONG) is
           trusted always;
        3. the last-move highlight on a FRESH position (a new puzzle / new game): puzzle boards
           are shown from the solver's side and the solver is to move, so the colour that just
           moved (seen on the tinted squares) names the bottom side exactly: a white move is
           highlighted -> black to move -> black is at the bottom. This is what still works in
           a sparse endgame where a king in the enemy half can outvote the real bottom side.

        A NEW position (a new puzzle / a new game: not one move away) drops the remembered
        orientation; puzzle boards alternate sides, and keeping the old answer read the new
        puzzle upside down - a legal-looking but rotated position. When the evidence on a fresh
        position is weak, the decision is marked weak and re-checked once the site's tint shows
        up (`same` picture, highlight now visible). A move played afterwards ends the fresh
        state, so the highlight can never flip a game in progress.
        """
        if not self.flip_detect:
            self._new_position = False
            return False
        if getattr(self, "lock_orient", False):
            # v3.14: a premove is on the board.  The picture can then change by TWO plies at
            # once (his move + our premove executed by the site), which looks like "a new
            # position" and used to re-decide the orientation from the highlight - the board
            # turned 180 inside the app while the screen did not: arrows pointed the other
            # way and the mouse dragged to mirrored squares (the king on g1 instead of the
            # knight on b8).  While a premove is pending the orientation is not re-decided.
            self._prev_raw = raw.copy()
            self._new_position = False
            return bool(self._orient)
        s = self._orient_score(raw)
        strong = abs(s) >= self.ORIENT_STRONG
        prev = self._prev_raw
        new_pos = False
        turned = False
        same = False
        if prev is not None and raw.shape == prev.shape:
            if np.array_equal(raw, prev):
                same = True
            elif np.array_equal(raw, prev[::-1, ::-1]):
                self._orient = not bool(self._orient)   # the board was turned around
                self._orient_weak = False
                self._fresh = True
                turned = True
            elif self._one_move_like(prev, raw):
                self._fresh = False        # a move was played: not the puzzle start any more
            else:
                new_pos = True             # a new puzzle / a new game
                self._fresh = True
        elif prev is None:
            self._fresh = True
        # highlight rule (only meaningful while `fresh`): side to move == bottom side
        hl_flip = (last_turn == "b") if (hl_reliable and last_turn in ("w", "b")) else None

        if same and not turned:
            # the very same picture: the network output cannot have changed, and a second read
            # must never re-decide (the worker reads the same frame the live loop just read).
            # The only thing that can appear on an unchanged board is the site's last-move tint:
            # a weak guess from the first frame is corrected by it (puzzle start, see above).
            if self._fresh and self._orient_weak and hl_flip is not None:
                self._orient, self._orient_weak = hl_flip, False
        elif new_pos or self._orient is None:
            if strong:
                self._orient, self._orient_weak = s < 0, False
            elif hl_flip is not None:
                self._orient, self._orient_weak = hl_flip, False
            elif abs(s) >= 1.0:
                self._orient, self._orient_weak = s < 0, True      # a guess, re-check later
            else:
                self._orient_weak = True
                if self._orient is None:
                    self._orient = False
        elif not turned:
            # a move was played in the same game: the orientation is already decided and must
            # not wobble on a weak endgame score (a king walking into the enemy half changes
            # the score sign, and flipping the whole board mid-game was the old "sides mix"
            # bug). Only a clear home-army picture may correct it.
            if strong:
                self._orient, self._orient_weak = s < 0, False
            elif self._fresh and self._orient_weak and hl_flip is not None:
                # the first frame of the puzzle had no highlight and a weak position score:
                # the tint that appeared now names the bottom side reliably
                self._orient, self._orient_weak = hl_flip, False
        if coord_flip is not None:
            # v3.16: the board's own letters and numbers are the strongest source there is:
            # the rank number in the top-left square is the 8 (white at the bottom) or the 1
            # (turned around).  It does not care about the position, the highlight, "fresh"
            # or a puzzle that swaps sides, so it overrides the score and the tint.
            self._orient, self._orient_weak = bool(coord_flip), False
        self._prev_raw = raw.copy()
        self._new_position = bool(new_pos)
        return bool(self._orient)

    @staticmethod
    def _one_move_like(prev: np.ndarray, cur: np.ndarray) -> bool:
        """Could `cur` be the same game as `prev` (identical or one move later)? (v3.10)

        A move relocates pieces of ONE colour: a quiet move (one piece), a capture (plus one
        enemy piece gone), a castle (king + rook of one colour), a promotion (the moved pawn
        becomes another piece). When pieces of both colours stand on new squares at once it is
        not a move - it is a new position (a new puzzle / a new game) and the orientation
        memory must be thrown away. This is what tells a sparse endgame puzzle (two kings
        relocated) from an ordinary move: a cell count cannot.
        """
        diff = prev != cur
        if not diff.any():
            return True
        if int(diff.sum()) > 6:
            return False                              # a move changes at most 4 squares
        landed = (cur != 0) & diff                    # squares that got a piece from `cur`
        if not landed.any():
            return False                              # pieces only vanished - not a move
        mover = cur[landed]
        white = bool((mover <= 6).all())              # 1..6: white pawn .. white king
        black = bool((mover >= 7).all())
        if not (white or black):
            return False                              # both colours arrived -> two sides moved
        # a capture replaces the enemy piece on the landing square, so the squares that became
        # EMPTY can only be the mover's own (the from-square, a castling rook). An enemy piece
        # that simply disappeared is not a single move: that is a new position.
        gone = (prev != 0) & (cur == 0)
        vals = prev[gone]
        if len(vals):
            if white and bool((vals >= 7).any()):
                return False
            if black and bool(((vals > 0) & (vals <= 6)).any()):
                return False
        return True

    @staticmethod
    def _mover_from_diff(prev: np.ndarray | None, cur: np.ndarray | None) -> str | None:
        """Which colour moved, read from the pieces themselves (v3.16).

        A move takes pieces of ONE colour off some squares and puts a piece of that colour on
        another one (a capture also removes an enemy piece, a castle moves two of its own).
        Both halves are required, so one misread square can never name a mover.  Two colours
        arriving at once (his move + our premove in one frame) -> None.
        """
        if prev is None or cur is None:
            return None
        if getattr(prev, "shape", None) != getattr(cur, "shape", None):
            return None
        d = prev != cur
        if not bool(d.any()):
            return None
        gained = d & (cur != 0) & (prev == 0)
        lost = d & (cur == 0) & (prev != 0)
        if not bool(gained.any()) or not bool(lost.any()):
            return None
        cols = {("w" if int(cur[r, c]) <= 6 else "b") for r, c in np.argwhere(gained)}
        if len(cols) != 1:
            return None
        mover = cols.pop()
        gone = {("w" if int(prev[r, c]) <= 6 else "b") for r, c in np.argwhere(lost)}
        return mover if mover in gone else None

    @staticmethod
    def _turn_from_highlight(warped: np.ndarray, labels: np.ndarray,
                             hl_mask: np.ndarray | None = None,
                             geom_cells: list[tuple[int, int]] | None = None,
                             prev_labels: np.ndarray | None = None) -> str | None:
        """Side to move from the last-move highlight.

        The site tints exactly two squares: `from` (now empty) and `to` (the piece that just
        moved sits there). The colour of that piece says who moved -> the other colour moves now.
        Castling: both squares hold pieces of the same colour (king + rook). Two sources are
        combined: the CNN highlight head (learned tint detector) and the colour heuristic.

        v3.16: the pieces themselves are the first source.  `prev_labels` (the previous frame)
        tells which colour left a square and arrived on another one - that works even when the
        tint is missing, stale or a third square (a check) is lit; a frame where a misread
        square changed colour has no consistent pair and names nobody.
        """
        cells: list[tuple[int, int]] | None = None
        cnn_cells = [tuple(map(int, x)) for x in np.argwhere(hl_mask)] if hl_mask is not None else []
        if geom_cells is None:              # v3.9: read_labels() passes its own result in
            try:
                geom_cells = cv_board.highlight_squares(warped)
            except Exception:  # noqa: BLE001 - a guess, never break recognition
                geom_cells = []
        if len(geom_cells) == 2:
            cells = geom_cells
        elif len(cnn_cells) == 2:
            cells = cnn_cells
        else:
            both = sorted(set(cnn_cells) | set(geom_cells))
            if len(both) == 2:
                cells = both
        tint_mover: str | None = None
        if cells is not None:
            occupied = [int(labels[r, c]) for r, c in cells if int(labels[r, c]) != 0]
            if len(occupied) == 1:
                tint_mover = "w" if occupied[0] <= 6 else "b"
            elif len(occupied) == 2 and (occupied[0] <= 6) == (occupied[1] <= 6):
                tint_mover = "w" if occupied[0] <= 6 else "b"   # castling: king and rook
        mover = CnnVision._mover_from_diff(prev_labels, labels) or tint_mover
        if mover is None:
            return None
        return "b" if mover == "w" else "w"

    def fork(self) -> "CnnVision":
        """A private reader for a worker thread: shares the weights, owns its own memory (v3.10).

        The live loop reads the board on the UI thread (`_cnn_sync`) and the recognition worker
        reads a frame on its own thread. One shared orientation memory raced: a worker finishing
        an old frame rewrote the "previous picture", and the next read saw a puzzle as a new
        position (or missed the change at all). A fork copies the memory once, so the worker
        continues from the same picture without touching the live state.
        """
        clone = CnnVision.__new__(CnnVision)
        clone.size = self.size
        clone.p = self.p                  # weights are read-only: shared
        clone.has_hl_head = self.has_hl_head
        clone.flip_detect = self.flip_detect
        clone.calls = 0
        clone.last_ms = 0.0
        clone._lock = threading.RLock()
        with self._lock:
            # the frame cache is immutable once built (a new frame replaces the tuple), so the
            # worker starts with the frame the live loop just read -> a cache hit, no second
            # network pass for the same picture
            clone._cache = self._cache
            clone.last_flipped = self.last_flipped
            clone.last_turn = None
            clone.last_turn_geom = False
            clone.last_move = None
            clone.last_coord_flip = None
            clone._orient = self._orient
            clone._prev_raw = None if self._prev_raw is None else self._prev_raw.copy()
            clone._new_position = False
            clone._orient_weak = self._orient_weak
            clone._fresh = self._fresh
            clone.last_hl_cells = []
            clone._king_memory = dict(self._king_memory)
            clone.last_king_notes = []
        return clone

    def read_fen(self, warped: np.ndarray) -> tuple[str, float]:
        import time
        t = time.time()
        labels, conf = self.read_labels(warped, recover_kings=True)
        self.last_ms = (time.time() - t) * 1000.0
        return synth.labels_to_placement(labels), conf

    # ----------------------------------------------------------- BaseVision
    def chat(self, system: str, user: str, image) -> str:
        self.calls += 1
        if isinstance(image, np.ndarray):
            warped = image
        else:  # PIL image -> BGR ndarray
            warped = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        placement, conf = self.read_fen(warped)
        out = {"fen": placement, "turn": self.last_turn, "confidence": round(conf, 4)}
        if self.last_king_notes:
            out["notes"] = list(self.last_king_notes)
        return json.dumps(out, ensure_ascii=False)

    def warmup(self) -> None:
        """Nothing to load: the weights are already in memory."""
        self._forward(np.zeros((1, self.size, self.size, 3), np.uint8))

    def check(self) -> tuple[bool, str]:
        return True, f"CNN ready ({os.path.basename(WEIGHTS)}, {self.size}x{self.size} input)"
