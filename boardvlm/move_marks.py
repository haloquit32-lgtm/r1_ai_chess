"""v3.27: chess.com-style move marks — classification + animated badge on the board.

A move of the PLAYER is graded exactly the way chess.com grades it (the same nine classes,
the same order, the same colours), and a badge pops up next to the piece that just moved:

    !!  brilliant   teal     a sound sacrifice / a winning idea
    !   great       blue     the only move that keeps the win (or a huge swing)
    ★   best        green    the engine's first choice
    👍  excellent   green    within 10 cp of the best move
    ✓   good        green    within 50 cp
    📖  book        brown    a known opening move (theory)
    ?!  inaccuracy  yellow   the eval drops 50..100 cp
    ?   mistake     orange   drops 100..300 cp
    ??  blunder     red      drops more than 300 cp (or throws a win away)

The eval is in centipawns from the mover's point of view; the loss is the drop of the WIN
PROBABILITY (the same Lichess/chess.com curve, K = 0.00368208), not raw centipawns — so
"+9 to +7" is not a mistake while "+0.5 to -0.5" is a blunder.

Everything about the *look* is a pure function here (`badge_frame`, `badge_colours`,
`CATEGORIES`), so the tests can check the animation without a display:

    scale(t) = 0.55 + 0.45 * ease_out_back(t)      # a small pop, then settle
    alpha(t) = 1 for the first 70 % of the life, then fades to 0
    life     = 1.5 s (the badge appears at the piece, floats 6 px up and fades out)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

# --------------------------------------------------------------------------- the classes
BR = "brilliant"
GR = "great"
BE = "best"
EX = "excellent"
GO = "good"
BK = "book"
IN = "inaccuracy"
MI = "mistake"
BL = "blunder"
MS = "miss"                      # v4.0.0: Miss Win — упущенный форсированный выигрыш/мат

#: order matters: the review counts them in this order, the legend is drawn in this order
ORDER = (BR, GR, BE, EX, GO, BK, IN, MI, BL)
#: v4.0.0: chess.com classes + Miss Win (the 10th icon the reference shows)
ALL_ORDER = ORDER + (MS,)

#: id -> (glyph, colour, russian, english)   colours = chess.com's own
CATEGORIES: dict[str, tuple[str, str, str, str]] = {
    BR: ("!!", "#1baca6", "Блестящий", "Brilliant"),
    GR: ("!",  "#4a97d6", "Замечательный", "Great"),
    BE: ("★",  "#81b64c", "Лучший", "Best"),
    EX: ("👍", "#96bc4b", "Отличный", "Excellent"),
    GO: ("✓",  "#95a877", "Неплохой", "Good"),
    BK: ("📖", "#a88865", "Теоретический", "Book"),
    IN: ("?!", "#f7c045", "Неточность", "Inaccuracy"),
    MI: ("?",  "#e58f2a", "Ошибка", "Mistake"),
    BL: ("??", "#ca3431", "Зевок", "Blunder"),
    # v4.0.0: Miss Win — a forced mate / forced win was available and was not played
    MS: ("✖", "#a06cff", "Упущенный выигрыш", "Miss Win"),
}

#: v4.0.0: pulse/glow animation only for these classes (per the spec: !! and !)
PULSE_CLASSES = frozenset((BR, GR))

#: how big / how long the badge lives (seconds) — the same for every class
BADGE_LIFE_S = 1.5
BADGE_RADIUS_FRAC = 0.24          # of one square
BADGE_RISE_PX_FRAC = 0.10         # of one square: the badge floats up while fading
STICKY_POP_S = 0.22               # v4.0.1: pop-in of a sticky badge (stays until next move)
PULSE_PERIOD_S = 0.55             # v4.0.1: glow/pulse loop of !! and !

WIN_K = 0.00368208                # the eval-bar win-probability curve (same everywhere)


# --------------------------------------------------------------------------- maths
def win_prob(cp: float) -> float:
    """Win probability (0..1) from a centipawn score — the curve the eval bar uses."""
    try:
        return 1.0 / (1.0 + math.exp(-WIN_K * float(cp)))
    except (OverflowError, ValueError):
        return 1.0 if float(cp) > 0 else 0.0


def cp_after_mate(mate: int | None) -> float:
    """A mate score as a big centipawn number (sign kept): +mate -> +10000."""
    if mate is None:
        return 0.0
    return 10000.0 if mate > 0 else -10000.0


def accuracy(win_before: float, win_after: float) -> float:
    """Per-move accuracy in % (chess.com's formula): 100 * exp(-0.00368208 * loss%).

    `win_before` / `win_after` are win probabilities of the MOVER (0..1) before and after the
    move.  A move that keeps the evaluation gives 100 %, a blunder that swings the win
    probability by 50 points gives ~83 %, a total collapse ~0 %.
    """
    loss = max(0.0, float(win_before) - float(win_after)) * 100.0
    return float(100.0 * math.exp(-0.00368208 * loss))


# --------------------------------------------------------------------------- classification
@dataclass(frozen=True)
class MoveEval:
    """What the reviewer knows about one move (all in centipawns, mover's point of view)."""

    loss_cp: float = 0.0          # drop of the eval (>= 0)
    win_loss: float = 0.0         # drop of the win probability (0..1), the real measure
    is_best: bool = False         # the move is the engine's first choice
    is_book: bool = False         # opening theory
    is_only: bool = False         # the only move that does not lose (great)
    is_sacrifice: bool = False    # material given away on purpose
    was_winning: bool = False     # before the move the mover was clearly winning
    still_winning: bool = False   # after the move the mover is still clearly winning
    is_mate: bool = False         # the move delivers mate
    missed_win: bool = False      # v4.0.0: a forced win/mate was available and was missed


def classify(ev: MoveEval) -> str:
    """chess.com's classification of one move from its eval numbers."""
    if ev.is_book:
        return BK
    if ev.missed_win:
        return MS
    if ev.is_best:
        if ev.is_sacrifice and (ev.still_winning or ev.is_mate):
            return BR
        if ev.is_only and not ev.is_mate:
            return GR
        return BE
    # not the engine's move: how much did it cost?
    if ev.win_loss <= 0.005 and ev.loss_cp <= 10:
        return EX
    if ev.win_loss <= 0.02 and ev.loss_cp <= 50:
        return GO
    if ev.loss_cp <= 100 and ev.win_loss <= 0.05:
        return IN
    if ev.loss_cp <= 300 and ev.win_loss <= 0.12:
        return MI
    # a move that throws a winning position is a blunder even if the raw cp drop is modest
    if ev.was_winning and not ev.still_winning:
        return BL
    return BL if (ev.loss_cp > 300 or ev.win_loss > 0.12) else MI


def category(gid: str) -> tuple[str, str, str, str]:
    """(glyph, colour, russian, english) of a class id (safe for an unknown id)."""
    return CATEGORIES.get(gid, CATEGORIES[GO])


# --------------------------------------------------------------------------- the animation
def _ease_out_back(t: float, s: float = 1.70158) -> float:
    t = max(0.0, min(1.0, t)) - 1.0
    return 1.0 + (s + 1.0) * t * t * t + s * t * t


def badge_frame(age_s: float, life_s: float = BADGE_LIFE_S,
                sticky: bool = False) -> tuple[float, float, float]:
    """(scale, alpha, rise_frac) of the badge at `age_s` seconds after the move.

    pop:     scale 0.55 -> 1.0 with a tiny overshoot (~1.06) in the first 220 ms;
    fade:    alpha is 1 for the first 70 % of the life, then linearly to 0;
    float:   the badge rises by ~10 % of a square over the whole life.

    v4.0.1 `sticky=True`: the badge does NOT fade and does NOT float away — it pops in and
    stays next to the piece until the next move replaces it (chess.com behaviour).
    """
    age = max(0.0, float(age_s))
    pop_t = min(1.0, age / STICKY_POP_S)
    scale = 0.55 + 0.45 * _ease_out_back(pop_t)
    if sticky:
        return float(scale), 1.0, 0.0
    life = max(0.05, float(life_s))
    t = max(0.0, min(1.0, age / life))
    if t <= 0.70:
        alpha = 1.0
    else:
        alpha = max(0.0, 1.0 - (t - 0.70) / 0.30)
    return float(scale), float(alpha), float(t)


def badge_alive(age_s: float, life_s: float = BADGE_LIFE_S, sticky: bool = False) -> bool:
    """Is the badge still on screen?  `sticky=True`: alive until the next move."""
    if sticky:
        return float(age_s) >= 0.0
    return 0.0 <= float(age_s) < max(0.05, float(life_s))


def sticky_age(age_s: float, gid: str = "") -> tuple[float, float]:
    """v4.0.1: the (age, phase) pair the overlays use for a sticky badge.

    Non-pulsing classes freeze right after the pop (so the overlay stops redrawing); the
    pulsing ones (!! and !) loop the glow phase instead.
    """
    age = max(0.0, float(age_s))
    if pulsed(gid):
        return STICKY_POP_S + (age % PULSE_PERIOD_S), age % PULSE_PERIOD_S
    return min(age, STICKY_POP_S + 0.03), 0.0


def blend_hex(colour: str, bg: tuple[int, int, int], alpha: float) -> str:
    """Blend a #rrggbb colour towards the board colour `bg` (for the Tk canvas, no alpha)."""
    c = colour.lstrip("#")
    r, g, b = int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)
    a = max(0.0, min(1.0, float(alpha)))
    r = int(round(bg[0] + (r - bg[0]) * a))
    g = int(round(bg[1] + (g - bg[1]) * a))
    b = int(round(bg[2] + (b - bg[2]) * a))
    return f"#{r:02x}{g:02x}{b:02x}"


# --------------------------------------------------------------------------- drawing
def badge_radius(cell: float) -> float:
    """Badge radius for a board cell of `cell` pixels."""
    return max(7.0, float(cell) * BADGE_RADIUS_FRAC)


def badge_center(cx: float, cy: float, cell: float, scale: float, rise_frac: float
                 ) -> tuple[float, float]:
    """Centre of the badge: the top-right corner of the piece's square, a bit above it."""
    r = badge_radius(cell) * scale
    x = cx + cell * 0.5 - r * 0.55
    y = cy - cell * 0.5 + r * 0.55 - cell * BADGE_RISE_PX_FRAC * rise_frac
    return x, y


def draw_badge_tk(canvas, cx: float, cy: float, cell: float, gid: str, age_s: float,
                  *, life_s: float = BADGE_LIFE_S, bg: tuple[int, int, int] = (48, 46, 43),
                  tag: str = "move_mark", sticky: bool = False,
                  phase_s: float | None = None) -> list[int]:
    """Draw the animated badge on a Tk canvas.  Returns the canvas item ids (may be empty)."""
    if not badge_alive(age_s, life_s, sticky):
        return []
    glyph, colour, _ru, _en = category(gid)
    scale, alpha, rise = badge_frame(age_s, life_s, sticky)
    if pulsed(gid):
        scale *= pulse_scale(age_s if phase_s is None else phase_s)
    r = badge_radius(cell) * scale
    x, y = badge_center(cx, cy, cell, scale, rise)
    fill = blend_hex(colour, bg, alpha)
    ring = blend_hex("#ffffff", bg, alpha * 0.92)
    ids = [
        canvas.create_oval(x - r, y - r, x + r, y + r, fill=fill, outline=ring,
                           width=max(1, int(r * 0.14)), tags=(tag,)),
    ]
    size = max(7, int(r * (1.05 if len(glyph) == 1 else 0.86)))
    ids.append(canvas.create_text(x, y, text=glyph, fill=blend_hex("#ffffff", bg, alpha),
                                  font=("Segoe UI", -size, "bold"), tags=(tag,)))
    return ids


def draw_badge_cv(img, cx: float, cy: float, cell: float, gid: str, age_s: float,
                  *, life_s: float = BADGE_LIFE_S, sticky: bool = False,
                  phase_s: float | None = None) -> bool:
    """Draw the animated badge straight onto a BGR frame (OpenCV overlay).  True if drawn."""
    import numpy as np
    try:
        import cv2
    except Exception:  # noqa: BLE001 - cv2 overlay is optional
        return False
    if not badge_alive(age_s, life_s, sticky):
        return False
    glyph, colour, _ru, _en = category(gid)
    scale, alpha, rise = badge_frame(age_s, life_s, sticky)
    if pulsed(gid):
        scale *= pulse_scale(age_s if phase_s is None else phase_s)
    r = max(3, int(round(badge_radius(cell) * scale)))
    x, y = (int(round(v)) for v in badge_center(cx, cy, cell, scale, rise))
    h, w = img.shape[:2]
    if x - r < 0 or y - r < 0 or x + r >= w or y + r >= h:
        return False
    c = colour.lstrip("#")
    bgr = np.array([int(c[4:6], 16), int(c[2:4], 16), int(c[0:2], 16)], np.float32)
    region = img[y - r - 2:y + r + 3, x - r - 2:x + r + 3].astype(np.float32)
    mask = np.zeros((2 * r + 5, 2 * r + 5), np.float32)
    cv2.circle(mask, (r + 2, r + 2), r, 1.0, -1, cv2.LINE_AA)
    m3 = mask[:, :, None] * max(0.0, min(1.0, alpha))
    region[:] = region * (1.0 - m3) + bgr * m3
    img[y - r - 2:y + r + 3, x - r - 2:x + r + 3] = region.astype(img.dtype)
    # white ring + the glyph
    cw = (255, 255, 255)
    cv2.circle(img, (x, y), r, tuple(int(v) for v in cw), 2, cv2.LINE_AA)
    if glyph.isascii():
        sc = max(0.35, r / 26.0)
        tw, th = cv2.getTextSize(glyph, cv2.FONT_HERSHEY_DUPLEX, sc, 2)[0]
        cv2.putText(img, glyph, (x - tw // 2, y + th // 2), cv2.FONT_HERSHEY_DUPLEX, sc,
                    (255, 255, 255), 2, cv2.LINE_AA)
    return True


def pulsed(gid: str) -> bool:
    """v4.0.0: pulse/glow animation is only for Brilliant and Great (chess.com behaviour)."""
    return str(gid) in PULSE_CLASSES


def pulse_scale(age_s: float, period_s: float = 0.55) -> float:
    """Glow pulse multiplier for !! and !: 1.0 .. 1.12 .. 1.0."""
    import math as _m
    return 1.0 + 0.12 * (0.5 - 0.5 * _m.cos(2.0 * _m.pi * max(0.0, float(age_s)) / period_s))


def legend_rows(lang: str = "ru", include_miss: bool = False) -> list[tuple[str, str, str]]:
    """The legend of the review window: (id, glyph, label) in the chess.com order."""
    out = []
    order = ALL_ORDER if include_miss else ORDER
    for gid in order:
        glyph, _colour, ru, en = CATEGORIES[gid]
        out.append((gid, glyph, ru if str(lang).lower().startswith("ru") else en))
    return out
