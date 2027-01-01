"""v3.21: the lite build's own move engine - a small network that plays like a human.

No Stockfish at runtime.  One trunk, three heads (pure numpy, CPU, no torch):

    1152 features (18 planes x 64 squares)
        -> 256 (ReLU) -> 256 (ReLU)
             |-> policy  4096 = from*64 + to      what ~1800-Elo people play in this position
             |-> value   1 (tanh)                  WHITE win probability
             \\-> time    4096 (log1p seconds)      how long people think before this move

Where the three heads come from (v3.21):
  * policy - behaviour cloning on REAL human games of ~1800 Elo players (chess.com), filtered to
    the wanted openings (white: 1.e4/1.d4 + the Goering Gambit; black: Caro-Kann, French,
    Modern Defence).  No engine moves anywhere in the policy: an engine policy is a bot.
  * value  - distilled from Stockfish's score (the "оценка от стокфиша"): Stockfish is the
    TEACHER of the bar, never the author of a move.
  * time   - the clock of those human games (%clk): the network learns which moves people
    think long about and which they play almost instantly.

Board encoding (18 x 64 = 1152, float32 0/1):
    0..5   white P N B R Q K      6..11  black P N B R Q K
    12     white to move (all ones)
    13..16 castling: white O-O, white O-O-O, black O-O, black O-O-O
    17     en-passant square (1 on that square)

Inference: `analyse(board)` returns the move (uci/san), its human probability, the white win
share for the eval bar (Stockfish's win-probability scale), the score in centipawns for the
label and the predicted thinking time in seconds.
"""
from __future__ import annotations

import json
import math
import os

import chess
import numpy as np

N_PLANES = 18
INPUT_DIM = N_PLANES * 64
OUTPUT_DIM = 4096                 # from_square * 64 + to_square
HIDDEN = 256
TIME_BOTTLENECK = 32
WEIGHTS_NAME = "play_net.npz"
# v3.26: the thinking time depends on the time control (bullet / blitz / rapid).
# The control enters the time head through two ADDITIONAL arrays, so the shape of the
# original 12 arrays never changes and an older app simply ignores them:
#   Wg (TC_DIM, TIME_BOTTLENECK)  bias of the time bottleneck -> position-dependent shift
#   Wc (TC_DIM, OUTPUT_DIM)       direct shift of log1p(seconds) -> class-wide shift
# With no such arrays in the npz (or an unknown control) the time head behaves exactly
# as it did before v3.26.
TC_DIM = 4
TIME_CLASSES = ("bullet", "blitz", "rapid")
TC_EXTRA_KEYS = ("Wg", "Wc")       # optional arrays, v3.26+
TC_BASE_REF = 900.0                # seconds: log1p(base) is scaled to 0..1 by this

# the Lichess win-probability curve the eval bar uses (the same K as lite.EVAL_BAR_K)
WIN_K = 0.00368208

_PIECE_OFFSET = {chess.PAWN: 0, chess.KNIGHT: 1, chess.BISHOP: 2,
                 chess.ROOK: 3, chess.QUEEN: 4, chess.KING: 5}

# --------------------------------------------------------------------------- the repertoire
# v3.21: the openings the network is asked to play (a human has an opening repertoire too).
# Only the FIRST moves are narrowed: among them the network still chooses by its own human
# probabilities, so the position after the opening is the network's own game.
REPERTOIRE_WHITE_FIRST = frozenset({"e2e4", "d2d4"})            # 1.e4 / 1.d4
REPERTOIRE_BLACK_FIRST = frozenset({"c7c6", "e7e6", "g7g6"})    # Caro-Kann / French / Modern
REPERTOIRE_BLACK_VS_D4 = frozenset({"g7g6"})                    # the Modern Defence
REPERTOIRE_GORING = frozenset({"d2d4"})                         # 1.e4 e5 2.Nf3 Nc6 3.d4 (gambit)
REPERTOIRE_GORING_2 = frozenset({"c2c3"})                       # ... exd4 4.c3


def repertoire_moves(board: chess.Board) -> frozenset[str] | None:
    """The moves the repertoire allows in `board`, or None when it is not a repertoire spot.

    White: 1.e4 / 1.d4, the Goering Gambit (3.d4 after 1.e4 e5 2.Nf3 Nc6, 4.c3 after ...exd4).
    Black: Caro-Kann / French / Modern against 1.e4, the Modern Defence against 1.d4.
    """
    ply = board.ply()
    if ply == 0:
        return REPERTOIRE_WHITE_FIRST
    if ply == 1 and board.turn == chess.BLACK:
        e4 = board.piece_at(chess.E4)
        d4 = board.piece_at(chess.D4)
        if e4 is not None and e4.piece_type == chess.PAWN and e4.color == chess.WHITE:
            return REPERTOIRE_BLACK_FIRST
        if d4 is not None and d4.piece_type == chess.PAWN and d4.color == chess.WHITE:
            return REPERTOIRE_BLACK_VS_D4
        return None
    # the Goering Gambit: white's 3.d4 and then 4.c3 (v4.0.1: ply is the number of
    # half-moves already made — 4 after 1.e4 e5 2.Nf3 Nc6, 6 after 3.d4 exd4)
    if ply == 4 and board.turn == chess.WHITE and _goering_ready(board):
        return REPERTOIRE_GORING
    if ply == 6 and board.turn == chess.WHITE and _goering_after_exd4(board):
        return REPERTOIRE_GORING_2
    return None


def _goering_ready(board: chess.Board) -> bool:
    """1.e4 e5 2.Nf3 Nc6, white to move 3 (the d-pawn still on d2, the c-pawn on c2)."""
    def at(sq, pt, color):
        p = board.piece_at(sq)
        return p is not None and p.piece_type == pt and p.color == color
    return (at(chess.E4, chess.PAWN, chess.WHITE) and at(chess.F3, chess.KNIGHT, chess.WHITE)
            and at(chess.D2, chess.PAWN, chess.WHITE) and at(chess.E5, chess.PAWN, chess.BLACK)
            and at(chess.C6, chess.KNIGHT, chess.BLACK) and at(chess.C2, chess.PAWN, chess.WHITE))


def _goering_after_exd4(board: chess.Board) -> bool:
    """1.e4 e5 2.Nf3 Nc6 3.d4 exd4, white to move 4 (4.c3 is the gambit)."""
    def at(sq, pt, color):
        p = board.piece_at(sq)
        return p is not None and p.piece_type == pt and p.color == color
    return (at(chess.E4, chess.PAWN, chess.WHITE) and at(chess.F3, chess.KNIGHT, chess.WHITE)
            and at(chess.C2, chess.PAWN, chess.WHITE) and at(chess.D4, chess.PAWN, chess.BLACK)
            and at(chess.C6, chess.KNIGHT, chess.BLACK))


# --------------------------------------------------------------------------- encoding
def pack_board(board: chess.Board) -> tuple[np.ndarray, np.ndarray]:
    """Compact form of a position: (pieces int8[64], flags uint8[4]).

    pieces: 0 empty, 1..6 white P N B R Q K, 7..12 black P N B R Q K (square order a1=0..h8=63)
    flags:  [white_to_move, castling 4 bits (KQkq), ep_square + 1 (0 = none), 0]
    The trainer stores this (68 bytes a position) and encodes the planes on the fly.
    """
    pieces = np.zeros(64, np.int8)
    for sq, piece in board.piece_map().items():
        pieces[sq] = (_PIECE_OFFSET[piece.piece_type] + 1) + (0 if piece.color == chess.WHITE else 6)
    cr = board.castling_rights
    bits = 0
    if cr & chess.BB_H1:
        bits |= 1
    if cr & chess.BB_A1:
        bits |= 2
    if cr & chess.BB_H8:
        bits |= 4
    if cr & chess.BB_A8:
        bits |= 8
    flags = np.array([1 if board.turn == chess.WHITE else 0, bits,
                      (board.ep_square + 1) if board.ep_square is not None else 0, 0], np.uint8)
    return pieces, flags


_PLACE = "PNBRQKpnbrqk"          # 1..6 белые P N B R Q K, 7..12 чёрные p n b r q k


def unpack_board(pieces: np.ndarray, flags: np.ndarray) -> chess.Board:
    """v3.26.1: обратно из (pieces, flags) в шахматную доску.

    Нужна, чтобы во время обучения получить список ЛЕГАЛЬНЫХ ходов для маски политики:
    без неё треть вероятностной массы сети уходила на невозможные ходы.
    """
    rows: list[str] = []
    for r in range(7, -1, -1):
        row = ""
        empty = 0
        for f in range(8):
            v = int(pieces[r * 8 + f])
            if v == 0:
                empty += 1
                continue
            if empty:
                row += str(empty)
                empty = 0
            row += _PLACE[v - 1]
        if empty:
            row += str(empty)
        rows.append(row)
    placement = "/".join(rows)
    turn = "w" if int(flags[0]) == 1 else "b"
    bits = int(flags[1])
    cast = ""
    if bits & 1:
        cast += "K"
    if bits & 2:
        cast += "Q"
    if bits & 4:
        cast += "k"
    if bits & 8:
        cast += "q"
    ep = int(flags[2]) - 1
    ep_sq = chess.square_name(ep) if 0 <= ep < 64 else "-"
    return chess.Board(f"{placement} {turn} {cast or '-'} {ep_sq} 0 1")


def legal_indices(board: chess.Board) -> list[int]:
    """v3.26.1: индексы легальных ходов позиции (уникальные, по возрастанию)."""
    return sorted({move_index(mv) for mv in board.legal_moves})


def encode_tc(time_class: str | None = None, base_s: float = 0.0) -> np.ndarray:
    """v3.26: time-control features for the time head -> float32[TC_DIM].

    [is_bullet, is_blitz, is_rapid, log1p(base_seconds) / log1p(TC_BASE_REF)].
    Unknown control -> all zeros (the head then predicts as the old model did).
    """
    v = np.zeros(TC_DIM, np.float32)
    tc = (time_class or "").strip().lower()
    if tc in TIME_CLASSES:
        v[TIME_CLASSES.index(tc)] = 1.0
        v[3] = float(math.log1p(max(0.0, float(base_s or 0.0))) / math.log1p(TC_BASE_REF))
    return v


def encode_board(board: chess.Board) -> np.ndarray:
    """float32 vector (INPUT_DIM,) for one position."""
    pieces, flags = pack_board(board)
    return encode_packed(pieces[None, :], flags[None, :])[0]


def encode_packed(pieces: np.ndarray, flags: np.ndarray) -> np.ndarray:
    """(N, 64) int8 pieces + (N, 4) uint8 flags -> (N, INPUT_DIM) float32 planes."""
    n = int(pieces.shape[0])
    x = np.zeros((n, N_PLANES, 64), np.float32)
    mask = pieces > 0
    idx_n, idx_s = np.nonzero(mask)                  # (position, square) of every piece
    x[idx_n, pieces[idx_n, idx_s].astype(np.int32) - 1, idx_s] = 1.0
    white_to_move = flags[:, 0].astype(bool)
    x[white_to_move, 12, :] = 1.0
    bits = flags[:, 1].astype(np.int32)
    for i in range(4):
        x[(bits & (1 << i)).astype(bool), 13 + i, :] = 1.0
    ep = flags[:, 2].astype(np.int32) - 1
    has_ep = ep >= 0
    if has_ep.any():
        x[np.nonzero(has_ep)[0], 17, ep[has_ep]] = 1.0
    return x.reshape(n, INPUT_DIM)


def move_index(move: chess.Move) -> int:
    """from_square * 64 + to_square (promotion type is not part of the index - a promotion is
    taken as the queen move, underpromotions are < 0.1 % of human moves)."""
    return move.from_square * 64 + move.to_square


def index_to_move(idx: int) -> chess.Move:
    return chess.Move(idx // 64, idx % 64)


# --------------------------------------------------------------------------- win prob <-> cp
def cp_to_share(cp_white: float) -> float:
    """White win probability of a centipawn score (the eval bar curve)."""
    cp = max(-8000.0, min(8000.0, float(cp_white)))
    return 1.0 / (1.0 + math.exp(-WIN_K * cp))


def share_to_cp(share: float) -> float:
    """Inverse of cp_to_share: the cp that shows this share on the bar."""
    s = max(1e-6, min(1.0 - 1e-6, float(share)))
    return max(-8000.0, min(8000.0, math.log(s / (1.0 - s)) / WIN_K))


# --------------------------------------------------------------------------- the net
class PlayNet:
    """Our own human-like move engine: policy (people), value (Stockfish teacher), time."""

    def __init__(self, path: str | None = None):
        self.path = path or self.default_path()
        if not os.path.isfile(self.path):
            raise FileNotFoundError(
                f"play network weights not found: {self.path}\n"
                "Train them: python tools/train_play.py --games data/human/games_1800.jsonl")
        d = np.load(self.path, allow_pickle=False)
        self.W1 = d["W1"].astype(np.float32)
        self.b1 = d["b1"].astype(np.float32)
        self.W2 = d["W2"].astype(np.float32)
        self.b2 = d["b2"].astype(np.float32)
        self.W3 = d["W3"].astype(np.float32)
        self.b3 = d["b3"].astype(np.float32)
        self.Wv = d["Wv"].astype(np.float32)
        self.bv = d["bv"].astype(np.float32)
        self.Wt0 = d["Wt0"].astype(np.float32)
        self.bt0 = d["bt0"].astype(np.float32)
        self.Wt1 = d["Wt1"].astype(np.float32)
        self.bt1 = d["bt1"].astype(np.float32)
        # v3.26: контроль времени.  Нет массивов в файле -> нули (старое поведение).
        self.Wg = (d["Wg"].astype(np.float32) if "Wg" in d.files
                   else np.zeros((TC_DIM, TIME_BOTTLENECK), np.float32))
        self.Wc = (d["Wc"].astype(np.float32) if "Wc" in d.files
                   else np.zeros((TC_DIM, OUTPUT_DIM), np.float32))
        # знает ли модель контроль вообще (v3.25-веса: Wg/Wc = 0 -> не знает)
        self.knows_tc = bool(np.abs(self.Wg).max() > 0.0 or np.abs(self.Wc).max() > 0.0)
        self.meta: dict = {}
        for k in d.files:
            if k.startswith("meta_"):
                try:
                    self.meta[k[5:]] = json.loads(str(d[k]))
                except Exception:  # noqa: BLE001
                    self.meta[k[5:]] = str(d[k])
        if int(self.W1.shape[0]) != INPUT_DIM:
            raise ValueError(f"weights expect {self.W1.shape[0]} features, the code has {INPUT_DIM}")
        # v3.26: необязательный калибровочный множитель времени по классу (meta.time_scale)
        self.time_scale: dict[str, float] = {}
        ts = self.meta.get("time_scale")
        if isinstance(ts, dict):
            for k, v in ts.items():
                try:
                    self.time_scale[str(k)] = float(v)
                except (TypeError, ValueError):
                    pass

    @staticmethod
    def default_path() -> str:
        here = os.path.dirname(os.path.abspath(__file__))
        for cand in (os.path.join(here, "data", WEIGHTS_NAME),
                     os.path.join(here, "..", "data", "human", WEIGHTS_NAME),
                     os.path.join(here, "..", "models", WEIGHTS_NAME)):
            if os.path.isfile(cand):
                return cand
        return os.path.join(here, "data", WEIGHTS_NAME)

    # ------------------------------------------------------------------ forward
    def forward(self, x: np.ndarray, tc: np.ndarray | None = None
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """x: (N, INPUT_DIM) -> (policy logits (N, 4096), white value (N,) in [-1, 1],
        time logits (N, 4096) = log1p(seconds)).

        tc: (N, TC_DIM) time-control features (v3.26); None = неизвестно (нули).
        Контроль времени влияет ТОЛЬКО на голову времени, ход и оценка от него не зависят.
        """
        h1 = np.maximum(x @ self.W1 + self.b1, 0.0)
        h2 = np.maximum(h1 @ self.W2 + self.b2, 0.0)
        logits = h2 @ self.W3 + self.b3
        value = np.tanh((h2 @ self.Wv + self.bv).reshape(-1))
        if tc is None:
            tc = np.zeros((x.shape[0], TC_DIM), np.float32)
        elif tc.ndim == 1:
            tc = tc[None, :]
        tc = tc.astype(np.float32, copy=False)
        th = np.maximum(h2 @ self.Wt0 + self.bt0 + tc @ self.Wg, 0.0)
        tlog = th @ self.Wt1 + self.bt1 + tc @ self.Wc
        return logits, value, tlog

    def tc_scale(self, tc: str | None) -> float:
        """v3.26: калибровочный множитель времени для класса контроля (1.0 по умолчанию)."""
        if not isinstance(tc, str) or not self.knows_tc:
            return 1.0
        return float(self.time_scale.get(tc, 1.0))

    # ------------------------------------------------------------------ inference
    def analyse(self, board: chess.Board, k: int = 3, temperature: float = 1.0,
                rng: np.random.Generator | None = None, repertoire: bool = True,
                tc: np.ndarray | str | None = None, tc_base: float = 0.0) -> dict:
        """Pick the human-like move for `board`.

        Returns {"uci", "san", "prob", "win_share", "cp", "time_s", "top": [...], "legal_count"}
        where win_share is WHITE's win probability for the eval bar, cp is the same in
        centipawns (Stockfish's scale), time_s is the predicted thinking time of the move.

        Only LEGAL moves are considered (the policy is masked to them).  temperature=1 is the
        model's own distribution; with `rng` a move is sampled from the top-k (human choice
        varies), without it the most likely move is returned (deterministic, tests).
        """
        legal = list(board.legal_moves)
        if not legal:
            return {"uci": None, "san": None, "prob": 0.0, "win_share": 0.5, "cp": 0.0,
                    "time_s": 0.0, "top": [], "legal_count": 0}
        if repertoire:
            allowed = repertoire_moves(board)
            if allowed:
                picked = [m for m in legal if m.uci() in allowed]
                if picked:                       # an empty pick would mean a bad repertoire entry
                    legal = picked
        x = encode_board(board)[None, :]
        if isinstance(tc, str) or tc is None:
            tc_vec = encode_tc(tc, tc_base)[None, :]
        else:
            tc_vec = np.asarray(tc, np.float32).reshape(1, -1)
        logits, value, tlog = self.forward(x, tc_vec)
        logits = logits[0]
        value = float(value[0])

        # one index per legal move (a promotion shares the from-to index: best of the four)
        best_of: dict[int, chess.Move] = {}
        for mv in legal:
            idx = move_index(mv)
            prev = best_of.get(idx)
            if prev is None or mv.promotion == chess.QUEEN:
                best_of[idx] = mv
        idxs = np.fromiter(best_of.keys(), dtype=np.int32, count=len(best_of))
        masked = logits[idxs].astype(np.float64)
        t = max(1e-3, float(temperature))
        z = masked / t
        z -= z.max()
        p = np.exp(z)
        p /= p.sum()

        order = np.argsort(-p)
        n_top = max(1, min(k, len(order)))
        top: list[dict] = []
        for j in order[:n_top]:
            mv = best_of[int(idxs[j])]
            tv = float(tlog[0, idxs[j]])
            top.append({"uci": mv.uci(), "san": board.san(mv), "prob": float(p[j]),
                        "time_s": float(max(0.0, math.expm1(tv) if tv > 0 else 0.0)),
                        "_pos": int(j)})

        # which of the top-k is actually played: the best one, or a sample (a person varies)
        pick_pos = int(order[0])
        pick_top = 0
        if rng is not None and n_top > 1:
            cand = order[:n_top]
            w = p[cand].copy()
            w = w / w.sum() if float(w.sum()) > 0 else np.full(len(cand), 1.0 / len(cand))
            pick_top = int(rng.choice(len(cand), p=w))
            pick_pos = int(cand[pick_top])

        chosen = next((c for c in top if c["_pos"] == pick_pos), top[0])
        for c in top:
            c.pop("_pos", None)

        share = float(min(1.0, max(0.0, (value + 1.0) / 2.0)))    # white win probability
        tv = float(tlog[0, int(idxs[pick_pos])])
        # v3.26: среднее время по классу контроля (time_scale из meta; для старых весов 1.0)
        time_s = float(math.expm1(tv) if tv > 0 else 0.0) * self.tc_scale(
            tc if isinstance(tc, str) else None)
        return {
            "uci": chosen["uci"], "san": chosen["san"], "prob": float(chosen["prob"]),
            "win_share": share, "cp": float(share_to_cp(share)),
            "time_s": max(0.0, min(60.0, time_s)),
            "top": top, "legal_count": len(legal),
        }

    def think_time(self, board: chess.Board, uci: str | None = None,
                   tc: np.ndarray | str | None = None, tc_base: float = 0.0) -> float:
        """Predicted seconds a person spends before `uci` (default: the network's own move)."""
        if uci is None:
            res = self.analyse(board, k=1, tc=tc, tc_base=tc_base)
            return float(res["time_s"])
        try:
            mv = chess.Move.from_uci(uci)
        except ValueError:
            return 0.0
        x = encode_board(board)[None, :]
        tc_vec = encode_tc(tc if isinstance(tc, str) or tc is None else None, tc_base)
        _, _, tlog = self.forward(x, tc_vec[None, :])
        v = float(tlog[0, move_index(mv)])
        scale = self.tc_scale(tc if isinstance(tc, str) else None)
        return float(max(0.0, min(60.0, (math.expm1(v) * scale) if v > 0 else 0.0)))
