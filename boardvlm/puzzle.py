"""Puzzle mode (v3.18) -- a puzzle is not a game, and the session now knows the difference.

Two things are different on a puzzle page and both were wrong before:

  * **The opponent's reply.**  On a puzzle the site plays it by itself, the moment the solver's
    move is right.  The session treated the pause before that reply as "he is thinking" and
    put the NEXT solution move on the board as a PREMOVE.  The site then played it the instant
    its own reply appeared - and when that reply was not the one the engine had predicted (a
    puzzle has its own scripted line, not the engine's best defence), the premove was still
    played if it was legal: a wrong move, the puzzle failed.  In a puzzle the session waits
    for the puzzle's reply now (`--puzzle` / detection below).

  * **The next puzzle.**  chess.com and lichess load it by themselves: the board jumps to a
    new position (a reset), and the session simply reads it.  rochess (Roblox) waits for a
    click on its "Next" button: `--puzzle-next x,y` is that point on the screen, and the
    session clicks it once the puzzle has stopped answering - nothing changed for
    `--puzzle-idle-ms` after our move (`--puzzle` must be on: auto-detected or forced).

Detection (`--puzzle auto`, the default): a puzzle start is a board that JUMPED to a new
position (no single move of the last picture explains it), that is not the initial position,
with the solver to move.  A normal game starts at the initial position and continues move by
move, so it never sets the flag; the flag is dropped as soon as the initial position is read
(a new game began).
"""
from __future__ import annotations

START_PLACEMENT = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"
"""The initial position: a board showing it is a normal game, never a puzzle."""

AUTO, ON, OFF = "auto", "on", "off"

# A position that jumped to something new (the tracker said "reset"): the picture is not one
# move of the last one - a new puzzle, a new game, an analysis board.
_JUMP = ("reset",)


def parse_mode(mode) -> str:
    """'auto' / 'on' / 'off' (anything else: 'auto')."""
    m = str(mode or AUTO).strip().lower()
    if m in ("1", "true", "yes", "on", "always"):
        return ON
    if m in ("0", "false", "no", "off", "never"):
        return OFF
    return AUTO


def parse_point(text) -> tuple[float, float] | None:
    """'x,y' (screen pixels) -> (x, y), or None when there is no point.

    Accepts "640,700", "640, 700", "640 700", "640x700", "640;700" and a (x, y) pair.
    """
    if text is None:
        return None
    if isinstance(text, (tuple, list)) and len(text) == 2:
        try:
            return float(text[0]), float(text[1])
        except (TypeError, ValueError):
            return None
    s = str(text).strip()
    if not s or s.lower() in ("-", "off", "none"):
        return None
    s = s.replace(";", ",").replace("x", ",").replace("X", ",").replace(" ", ",")
    parts = [p for p in s.split(",") if p.strip()]
    if len(parts) != 2:
        return None
    try:
        return float(parts[0]), float(parts[1])
    except ValueError:
        return None


def is_puzzle_start(prev_board, board, my_side: str, status: str = "") -> bool:
    """Does this new position look like the start of a puzzle?

    * the board jumped (`status` starts with "reset"): no single move of the previous picture
      explains it - a new puzzle / a new game / an analysis board;
    * it is not the initial position (that is a normal game starting);
    * it is MY move: the solver is the side at the bottom, and it is the one to move.
    """
    if board is None:
        return False
    try:
        if board.board_fen() == START_PLACEMENT:
            return False
    except Exception:  # noqa: BLE001 - a broken board is never a puzzle
        return False
    if not str(status or "").startswith(_JUMP):
        return False
    if my_side not in ("w", "b"):
        return False
    try:
        return ("w" if board.turn else "b") == my_side
    except Exception:  # noqa: BLE001
        return False


def is_puzzle_page(prev_board, board, my_side: str, status: str = "") -> bool:
    """A puzzle PAGE: the board jumped to a new position that is not the initial one (v3.20.1).

    `is_puzzle_start` needs the SOLVER to move.  RoChess loads a puzzle with the site's own
    first move still to come (the solver is at the bottom, the puzzle plays the first move
    itself): such a page was not recognised at all, puzzle mode stayed off, premoves stayed
    on - and the app put its move on the board BEFORE the puzzle made its move.  A jump to a
    new, non-initial position is a puzzle page whatever the side to move is; the initial
    position is still a normal game.
    """
    if board is None or my_side not in ("w", "b"):
        return False
    try:
        if board.board_fen() == START_PLACEMENT:
            return False
    except Exception:  # noqa: BLE001 - a broken board is never a puzzle
        return False
    return str(status or "").startswith(_JUMP)


class PuzzleMode:
    """Is the board a puzzle right now?  (`--puzzle auto|on|off`)

    * off  - never: the session behaves exactly as before v3.18 (premoves everywhere);
    * on   - always: premoves are off and the "Next" point is clicked (a puzzle page);
    * auto - set by a puzzle start (`is_puzzle_start`) or by a puzzle page (`is_puzzle_page`,
      v3.20.1: the site's first move is still to come), dropped when the initial position is
      read again (a normal game started).
    """

    def __init__(self, mode=AUTO):
        self.mode = parse_mode(mode)
        self.active = False          # set by the detection (auto only)

    @property
    def on(self) -> bool:
        """True when the session must behave like a puzzle page."""
        if self.mode == ON:
            return True
        if self.mode == OFF:
            return False
        return bool(self.active)

    def observe(self, prev_board, board, my_side: str, status: str = "") -> bool:
        """A new position was read from the screen: update the flag; returns `self.on`."""
        if self.mode == OFF:
            self.active = False
            return False
        if board is None:
            return self.on
        try:
            if board.board_fen() == START_PLACEMENT:
                # the initial position: a normal game - no puzzle mode (also clears auto)
                self.active = False
                return self.on
        except Exception:  # noqa: BLE001
            return self.on
        if self.mode == AUTO and (is_puzzle_start(prev_board, board, my_side, status)
                                  or is_puzzle_page(prev_board, board, my_side, status)):
            self.active = True
        return self.on

    def __repr__(self) -> str:  # pragma: no cover - debugging
        return f"PuzzleMode(mode={self.mode!r}, active={self.active!r}, on={self.on!r})"


def next_due(now: float, changed_at: float, last_click_at: float, tries: int,
             idle_ms: int, click_ms: int, max_tries: int = 5,
             reset_s: float = 20.0) -> bool:
    """Should the session click the "Next" point right now?

    The puzzle has stopped answering: it is the opponent's turn (our move was just played) and
    the board has not changed for `idle_ms`.  One click per `click_ms`, at most `max_tries`
    per position (`reset_s` later the budget is restored, like auto-play's own retry budget).
    """
    if (now - float(changed_at)) * 1000.0 < float(idle_ms):
        return False                          # the puzzle still owes a reply: wait for it
    if int(tries) >= int(max_tries):
        if (now - float(last_click_at)) < float(reset_s):
            return False
        tries = 0
    if last_click_at and (now - float(last_click_at)) * 1000.0 < float(click_ms):
        return False
    return True
