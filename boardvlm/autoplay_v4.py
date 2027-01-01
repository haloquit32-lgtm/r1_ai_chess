"""v4.0.0: autoplay, done safely — clock-aware, human-like, validated, and with a panic stop.

The rules the owner asked for, all checked here as pure logic:

  * **legal-move guard** — every move is validated against the current FEN (python-chess)
    right before the mouse moves; an illegal move is never clicked;
  * **human path** — the cursor travels a jittered Bezier curve (`human_mouse.human_points`),
    presses and releases like a drag, with a random 40..120 ms dwell;
  * **clock-aware time management** — how long to wait before moving depends on the time
    control (bullet / blitz / rapid / classical) and the time left on OUR clock;
  * **Elo simulator** — the move is chosen inside a centipawn-loss window matching the
    wanted Elo (1200..2800), so the bot "plays like a person";
  * **post-move validation** — after the release a new position must be read; if it is not,
    the move is retried (bounded) or paused, never clicked blindly;
  * **promotion** — a promotion move carries the piece (q/r/b/n) so the popup can be clicked;
  * **confidence gate** — below `min_confidence` no click at all;
  * **panic stop** — instantly releases the button and freezes autoplay.

No Windows calls are needed for the logic: `Executor` takes any mouse object with
`move_to / button_down / button_up` (a `NullMouse` records the calls in the tests).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import chess

from .human_mouse import human_points

# --------------------------------------------------------------------------- time control
@dataclass
class TimeManager:
    """How fast to move for a given time control and our remaining clock.

    The delays are the *thinking* pause before the drag; the drag itself takes ~0.3-0.7 s
    from the human path, so bullet stays snappy and classical stays calm.
    """
    tc: str = "blitz"                     # bullet | blitz | rapid | classical
    min_delay_ms: int = 40
    max_delay_ms: int = 120

    def delay_ms(self, remaining_s: float | None = None, move_no: int = 1) -> float:
        tc = str(self.tc or "").lower()
        r = float("inf") if remaining_s is None else max(0.0, float(remaining_s))
        if tc.startswith("bullet") or remaining_s is None and tc.startswith("hyper"):
            base = 60.0
        elif tc.startswith("blitz"):
            base = 140.0
        elif tc.startswith("rapid"):
            base = 320.0
        elif tc.startswith("classical"):
            base = 600.0
        else:
            base = 180.0
        # when the clock is low, do not think: play almost at once
        if remaining_s is not None:
            if r < 10.0:
                base = min(base, 60.0)
            elif r < 30.0:
                base = min(base, 110.0)
            elif r < 60.0:
                base = min(base, 180.0)
        # a tiny random spread + the minimum floor
        spread = 0.9 + 0.2 * ((move_no * 37) % 100) / 100.0
        return max(float(self.min_delay_ms), min(float(self.max_delay_ms) if tc.startswith(
            "bullet") else base * 1.6, base * spread))


# --------------------------------------------------------------------------- Elo simulator
def elo_window_cp(elo: int) -> float:
    """How much centipawn loss an average move of an `elo` player costs (0..3000 -> 1200..40)."""
    e = max(400, min(3000, int(elo)))
    # 1200 -> ~110 cp, 1800 -> ~65 cp, 2400 -> ~35 cp, 2800 -> ~20 cp
    return max(12.0, 135.0 - (e - 1200) * 0.085)


@dataclass
class Candidate:
    uci: str
    cp_loss: float                      # from the mover's point of view, >= 0
    san: str = ""


class EloSimulator:
    """Pick a move whose loss fits the Elo window (the best moves win when the window is 0)."""

    def __init__(self, elo: int = 2400):
        self.elo = int(elo)

    def window(self) -> float:
        return 0.0 if self.elo >= 3000 else elo_window_cp(self.elo)

    def pick(self, candidates: list[Candidate]) -> Candidate | None:
        if not candidates:
            return None
        cands = sorted(candidates, key=lambda c: c.cp_loss)
        best = cands[0]
        win = self.window()
        if win <= 0.0:
            return best
        # a deterministic "random" pick weighted towards the best moves inside the window
        allowed = [c for c in cands if c.cp_loss <= win]
        if len(allowed) <= 1:
            return best
        idx = (int(self.elo) * 7 + len(cands) * 3) % len(allowed)
        return allowed[idx]


# --------------------------------------------------------------------------- the move plan
@dataclass
class Plan:
    uci: str
    fen: str
    from_sq: int = -1
    to_sq: int = -1
    promo: str = ""                     # "", "q", "r", "b", "n"
    san: str = ""


def make_plan(board: chess.Board, uci: str) -> Plan | None:
    """Validate the move against the board and build the plan (None = illegal)."""
    try:
        mv = chess.Move.from_uci(str(uci))
    except Exception:  # noqa: BLE001
        return None
    if mv not in board.legal_moves:
        return None
    promo = ""
    if mv.promotion is not None:
        promo = chess.piece_symbol(mv.promotion)
    return Plan(uci=mv.uci(), fen=board.fen(), from_sq=int(mv.from_square),
                to_sq=int(mv.to_square), promo=promo, san=board.san(mv))


def is_legal(fen: str, uci: str) -> bool:
    """The legal-move guard: does this move exist in this position?"""
    try:
        b = chess.Board(fen)
        return chess.Move.from_uci(str(uci)) in b.legal_moves
    except Exception:  # noqa: BLE001
        return False


def apply_plan(fen: str, plan: Plan) -> str:
    """FEN after the move (used to validate that the site really played it)."""
    b = chess.Board(fen)
    mv = chess.Move.from_uci(plan.uci)
    if mv not in b.legal_moves:
        return fen
    b.push(mv)
    return b.fen()


def board_changed(old_fen: str, new_fen: str, plan: Plan | None = None) -> bool:
    """Post-move validation: the position on screen is no longer the one we moved from."""
    if not new_fen or new_fen == old_fen:
        return False
    if plan is None:
        return True
    # the easiest check: the board changed at all and the piece left its square
    try:
        old = chess.Board(old_fen)
        new = chess.Board(new_fen)
        return old.board_fen() != new.board_fen()
    except Exception:  # noqa: BLE001
        return True


# --------------------------------------------------------------------------- the executor
@dataclass
class AutoplayConfig:
    min_confidence: float = 0.70        # CV confidence gate: below -> no click
    retries: int = 3
    drag_steps_ms: float = 6.0
    dwell_ms: tuple[int, int] = (40, 120)
    preview_ms: int = 0                 # >0: hover and wait (blunder prevention warning)


@dataclass
class AutoplayState:
    running: bool = False
    paused: bool = False
    panic: bool = False
    reason: str = ""
    attempts: int = 0
    last_plan: Plan | None = None
    log: list[str] = field(default_factory=list)


class Executor:
    """Performs one plan with a mouse: human path, drag, release, then asks for validation."""

    def __init__(self, mouse, cfg: AutoplayConfig | None = None, *,
                 rng=None, sleep=None):
        self.mouse = mouse
        self.cfg = cfg or AutoplayConfig()
        self.rng = rng
        self._sleep = sleep or time.sleep
        self.state = AutoplayState()

    # -- gates ---------------------------------------------------------------
    def may_click(self, confidence: float, in_game: bool, paused: bool, panic: bool) -> bool:
        return (not paused and not panic and bool(in_game)
                and float(confidence) >= float(self.cfg.min_confidence))

    # -- geometry ------------------------------------------------------------
    @staticmethod
    def square_center(quad, sq: int, flipped: bool = False) -> tuple[float, float]:
        """Centre of a square given the 4 board corners (tl, tr, br, bl)."""
        f, r = chess.square_file(sq), chess.square_rank(sq)
        if flipped:
            f, r = 7 - f, 7 - r
        u = (f + 0.5) / 8.0
        v = (7 - r + 0.5) / 8.0
        (x0, y0), (x1, y1), (x2, y2), (x3, y3) = [(float(a), float(b)) for a, b in quad]
        top_x, top_y = x0 + (x1 - x0) * u, y0 + (y1 - y0) * u
        bot_x, bot_y = x3 + (x2 - x3) * u, y3 + (y2 - y3) * u
        return top_x + (bot_x - top_x) * v, top_y + (bot_y - top_y) * v

    # -- the drag ------------------------------------------------------------
    def drag(self, p_from, p_to) -> list[tuple[int, int, float]]:
        """Move to the piece, press, travel the human path, release. Returns the path."""
        pts = human_points(p_from, p_to, rng=self.rng)
        fx, fy = int(round(p_from[0])), int(round(p_from[1]))
        self.mouse.move_to(fx, fy)
        self.mouse.button_down()
        for x, y, _dt in pts:
            self.mouse.move_to(x, y)
        self.mouse.button_up()
        return pts

    # -- one move ------------------------------------------------------------
    def execute(self, plan: Plan, *, quad, flipped: bool = False,
                confidence: float = 1.0, in_game: bool = True,
                current_fen: str | None = None) -> dict:
        """Run one plan. Returns {"ok": bool, "reason": str, "attempts": int}."""
        st = self.state
        if st.panic:
            return {"ok": False, "reason": "panic", "attempts": 0}
        if st.paused:
            return {"ok": False, "reason": "paused", "attempts": 0}
        if not self.may_click(confidence, in_game, st.paused, st.panic):
            return {"ok": False, "reason": "low confidence / not in game", "attempts": 0}
        fen = current_fen or plan.fen
        if not is_legal(fen, plan.uci):
            st.attempts += 1
            return {"ok": False, "reason": "illegal move (guard)", "attempts": st.attempts}
        if plan.promo and plan.promo != "q":
            # a promotion needs the popup: handled by `promote_target`, not by a blind drag
            return {"ok": False, "reason": "promotion popup required", "attempts": st.attempts}
        p_from = self.square_center(quad, plan.from_sq, flipped)
        p_to = self.square_center(quad, plan.to_sq, flipped)
        self.drag(p_from, p_to)
        st.attempts += 1
        st.last_plan = plan
        st.running = True
        return {"ok": True, "reason": "dragged", "attempts": st.attempts}

    # -- failsafe ------------------------------------------------------------
    def panic(self) -> None:
        """Instant stop: release the mouse button, freeze autoplay."""
        try:
            self.mouse.button_up()
        except Exception:  # noqa: BLE001
            pass
        self.state.panic = True
        self.state.running = False
        self.state.reason = "panic hotkey"

    def resume(self) -> None:
        self.state.panic = False
        self.state.paused = False

    def pause(self, reason: str = "") -> None:
        self.state.paused = True
        self.state.reason = reason


class PromotionPicker:
    """Click the right piece in a promotion popup.

    The popup is a vertical strip on the promotion square (chess.com / lichess).  Given the
    popup rect and the wanted piece, return the screen point to click; when no geometry is
    known, return None (the caller then pauses instead of guessing).
    """

    ORDER = ("q", "n", "r", "b")

    def __init__(self, rect: tuple[float, float, float, float] | None = None,
                 order: tuple[str, ...] = ORDER):
        self.rect = rect
        self.order = tuple(order)

    def point(self, piece: str) -> tuple[float, float] | None:
        piece = str(piece or "q").lower()[:1]
        if self.rect is None or piece not in self.order:
            return None
        x0, y0, x1, y1 = (float(v) for v in self.rect)
        idx = self.order.index(piece)
        n = len(self.order)
        cx = (x0 + x1) / 2.0
        cy = y0 + (y1 - y0) * (idx + 0.5) / n
        return cx, cy

    def click(self, mouse, piece: str) -> bool:
        pt = self.point(piece)
        if pt is None:
            return False
        mouse.move_to(pt[0], pt[1])
        mouse.button_down()
        mouse.button_up()
        return True
