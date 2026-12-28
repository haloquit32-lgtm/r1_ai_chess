"""Find the move(s) the player drew on the board with arrows (right-click drag on chess sites).

The site draws the arrow ON TOP of the board: a semi-transparent coloured line from the
square of the piece to the destination square, with a wide arrowhead at the end. Nothing
else changes in the position (the pieces stay where they were), so the difference between
the straightened board before the arrow and the current one is exactly the arrow(s).

v3.2: the detector no longer relies on "one blob = one arrow". On a real board a player
often draws several arrows of different colours at once and they cross each other - two
crossing arrows used to merge into one blob, the PCA axis of the blob pointed along a
diagonal and the move came out as "f6-f7" (an empty square). Now every pair of squares
(tail, tip) is scored against the difference mask:

    * the centre line of the shaft must be covered by the mask;
    * a cross-section near the "tip" must be ~2x wider than the shaft (an arrowhead);
    * the shaft cross-sections must be thin (a tinted square or a piece is not an arrow).

The best scoring pair is accepted, its pixels are erased from the mask and the search is
repeated - so crossing arrows are found one after another. The mask is a plain pixel
difference (max over the B/G/R channels), so the colour of the arrow does not matter:
yellow, green, red, blue, purple - anything that changes the pixels.

Unit: 800x800 straightened board, cell = 100 px.
"""
from __future__ import annotations

import chess
import cv2
import numpy as np

from .arrow_style import knight_bend_square

# thresholds are in pixels of the 800x800 straightened board (cell = 100 px)
MIN_AREA_FRAC = 0.010        # total changed area >= 1% of a cell (a dot is ~0.8% and round)
MIN_LEN_FRAC = 0.98          # an arrow spans at least one cell (e2e3 is exactly one)
DILATE_PX = 2                # tolerance: the arrow line may be a couple of pixels off-centre
MAX_ARROWS = 8               # the screenshot that started v3.2 had 7 arrows at once
SHAFT_MIN_COV = 0.85         # the shaft centre line must be covered this well
HEAD_MIN_COV = 0.80          # the axis of the head must be covered this well
HEAD_AXIS_FROM = 0.16        # head axis samples: from this far (cells) behind the target centre
HEAD_AXIS_STEP = 0.10        # ... to HEAD_AXIS_FROM + 3 * HEAD_AXIS_STEP = 0.46 cell
TIP_BACK = 0.105             # the drawn tip stops 0.105 cell before the square centre (v3.7)
TAIL_FROM = 0.30             # sample along the shaft: the round tail cap centre is 0.315 cell
                             # after the from-square centre, so the tail end is 0.21 cell away (v3.7)
SHAFT_MAX_W = 0.42           # a shaft wider than this (with its outline) is a tinted square
HEAD_MIN_W = 0.22            # the head cross-section must be at least this wide (cells)
HEAD_RATIO = 1.45            # ... and at least this much wider than the shaft
LAT_MAX = 0.33               # lateral probing range for cross-sections, cells
LAT_STEP = 0.03              # lateral step, cells
SHAFT_STEP = 0.10            # step along the shaft for the centre-line coverage, cells
SHAFT_END = 0.52             # the head starts this far (cells) from the tip centre
FOUND_COVER_MIN = 0.60       # the found arrows must explain this much of the changed pixels


# --------------------------------------------------------------------------- geometry
def _square_centres(cell: float, flipped: bool) -> tuple[np.ndarray, np.ndarray]:
    """(cx, cy) of the centre of every square (index = python-chess square), warped coords."""
    sq = np.arange(64)
    files, ranks = sq % 8, sq // 8
    cols = (7 - files) if flipped else files
    rows = ranks if flipped else (7 - ranks)
    return (cols + 0.5) * cell, (rows + 0.5) * cell


def _pairs(cell: float, flipped: bool):
    """All ordered square pairs (tail, tip) that are at least one cell apart, with geometry."""
    cx, cy = _square_centres(cell, flipped)
    i, j = np.meshgrid(np.arange(64), np.arange(64), indexing="ij")
    i, j = i.ravel(), j.ravel()
    keep = i != j
    i, j = i[keep], j[keep]
    dx = cx[j] - cx[i]
    dy = cy[j] - cy[i]
    L = np.hypot(dx, dy)
    keep = L >= MIN_LEN_FRAC * cell
    i, j, dx, dy, L = i[keep], j[keep], dx[keep], dy[keep], L[keep]
    ux, uy = dx / L, dy / L
    return {"i": i, "j": j, "cx": cx, "cy": cy, "dx": dx, "dy": dy, "ux": ux, "uy": uy,
            "nx": -uy, "ny": ux, "L": L}


def _lookup(mask: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Mask values at float coordinates (clamped to the picture; a miss outside is 0)."""
    h, w = mask.shape
    xi = np.rint(xs).astype(np.int32)
    yi = np.rint(ys).astype(np.int32)
    inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    xi = np.clip(xi, 0, w - 1)
    yi = np.clip(yi, 0, h - 1)
    return mask[yi, xi] * inside


# --------------------------------------------------------------------------- knight L path
def _canonical_l(cell: float, n_arc: int = 10):
    """Local L path of a knight move: x along the long leg (2 cells), y along the short leg (1 cell).

    v3.7: the reference arrow turns with a sharp 90-degree corner (a square joint), so the
    template is a plain polyline; a rounded corner from another overlay still fits within the
    tolerance of the coverage test.
    """
    L1, L2 = 2.0 * cell, 1.0 * cell
    P = np.array([(0.0, 0.0), (L1, 0.0), (L1, L2)], dtype=np.float64)
    d = np.hypot(*np.diff(P, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(d)])
    return P, s


def _knight_geometry(geo: dict, idx: np.ndarray):
    """Knight-move candidates among `idx`: tail A, tip T and the two unit legs u1 (long), u2 (short)."""
    i, j = geo["i"][idx], geo["j"][idx]
    fi, ri = i % 8, i // 8
    fj, rj = j % 8, j // 8
    df, dr = np.abs(fj - fi), np.abs(rj - ri)
    kn = (np.minimum(df, dr) == 1) & (np.maximum(df, dr) == 2)
    if not np.any(kn):
        return None
    sel = np.flatnonzero(kn)
    i, j = i[sel], j[sel]
    fi, ri, fj, rj = fi[sel], ri[sel], fj[sel], rj[sel]
    cx, cy = geo["cx"], geo["cy"]
    vert = np.abs(rj - ri) > np.abs(fj - fi)
    bend_sq = np.where(vert, rj * 8 + fi, ri * 8 + fj)
    A = np.stack([cx[i], cy[i]], axis=1)
    B = np.stack([cx[bend_sq], cy[bend_sq]], axis=1)
    T = np.stack([cx[j], cy[j]], axis=1)
    L1 = np.hypot(*(B - A).T)
    L2 = np.hypot(*(T - B).T)
    u1 = (B - A) / L1[:, None]
    u2 = (T - B) / L2[:, None]
    return {"pos": sel, "A": A, "T": T, "u1": u1, "u2": u2, "L1": L1, "L2": L2}


def _rank_knight_l(mask: np.ndarray, wide: np.ndarray, geo: dict, cell: float,
                   idx: np.ndarray) -> np.ndarray:
    """Score knight-move candidates as L-shaped arrows (the same profile tests, along the L)."""
    out = np.full(len(idx), -1.0, np.float32)
    g = _knight_geometry(geo, idx)
    if g is None:
        return out
    P, s = _canonical_l(cell)
    S = float(s[-1])
    A, T, u1, u2 = g["A"], g["T"], g["u1"], g["u2"]
    n = len(A)

    def at(q):
        q = np.clip(q, 0.0, S)
        return np.stack([np.interp(q, s, P[:, 0]), np.interp(q, s, P[:, 1])], axis=-1)

    def to_world(local_pts):                       # (K,2) -> (n,K,2)
        x = local_pts[:, 0][None, :, None]
        y = local_pts[:, 1][None, :, None]
        return A[:, None, :] + x * u1[:, None, :] + y * u2[:, None, :]

    # 1. shaft centre line along the L
    q_s = np.arange(TAIL_FROM * cell, max(S - SHAFT_END * cell, (TAIL_FROM + 0.01) * cell),
                    SHAFT_STEP * cell)
    wp = to_world(at(q_s))
    hit = _lookup(mask, wp[..., 0], wp[..., 1]).astype(np.float32)
    shaft_cov = hit.mean(axis=1)

    # 2. head axis: 0.16 .. 0.46 cell behind the tip along the short leg
    hd = (HEAD_AXIS_FROM + HEAD_AXIS_STEP * np.arange(4)) * cell
    hx = T[:, 0:1] - u2[:, 0:1] * hd[None, :]
    hy = T[:, 1:2] - u2[:, 1:2] * hd[None, :]
    head_cov = _lookup(mask, hx, hy).astype(np.float32).mean(axis=1)

    # 3. width profile: cross-sections perpendicular to the local tangent
    lat = np.arange(-LAT_MAX, LAT_MAX + 1e-6, LAT_STEP)

    def width_at(q):
        q = np.clip(q, 0.0, S)
        p0 = at(q)
        p1 = at(q + 2.0)
        dvec = p1 - p0
        ln = np.maximum(np.hypot(dvec[..., 0], dvec[..., 1]), 1e-9)
        tang = dvec / ln[..., None]
        nrm = np.stack([-tang[..., 1], tang[..., 0]], axis=-1)
        local = p0[None, :] + lat[:, None] * cell * nrm[None, :]
        wpx = to_world(local)
        w = _lookup(wide, wpx[..., 0], wpx[..., 1]).mean(axis=1) * (LAT_MAX * 2.0)
        cpt = to_world(p0[None, :])[:, 0, :]
        centre = _lookup(wide, cpt[:, 0], cpt[:, 1])
        return w * centre

    s_end = max(S - SHAFT_END * cell, TAIL_FROM * cell + 1.0)
    span = max(s_end - TAIL_FROM * cell, 1.0)
    sw = np.stack([width_at(TAIL_FROM * cell + span * f) for f in (0.15, 0.5, 0.85)], axis=1)
    shaft_w = np.median(sw, axis=1)
    head_w = np.zeros(n, np.float32)
    for f in (0.25, 0.38, 0.50, 0.62):
        head_w = np.maximum(head_w, width_at(S - f * cell))
    centre_hit = (_lookup(wide, T[:, 0] - u2[:, 0] * (TIP_BACK + 0.04) * cell,
                          T[:, 1] - u2[:, 1] * (TIP_BACK + 0.04) * cell)
                  + _lookup(wide, T[:, 0] - u2[:, 0] * 0.3 * cell, T[:, 1] - u2[:, 1] * 0.3 * cell))

    ok = ((shaft_cov >= SHAFT_MIN_COV) & (head_cov >= HEAD_MIN_COV) & (centre_hit > 0)
          & (shaft_w <= SHAFT_MAX_W) & (shaft_w > 0.02)
          & (head_w >= HEAD_MIN_W) & (head_w >= HEAD_RATIO * shaft_w))
    out[g["pos"]] = np.where(ok, shaft_cov + 0.6 * head_cov + head_w + 0.12 * (S / cell), -1.0)
    return out


def _rank_candidates(mask: np.ndarray, geo: dict, cell: float,
                     raw: np.ndarray | None = None) -> np.ndarray:
    """Score every square pair as 'there is an arrow from i to j'. Returns the score array.

    `mask` is the (slightly dilated) difference mask used for coverage; `raw` (the un-dilated
    mask) is used for the width profile, so the dilation does not fatten the shaft.
    Only pairs whose tail centre lies on the changed pixels are scored: an arrow always
    starts at the centre of its square, so the rest (97% of all pairs) cannot be an arrow.
    """
    wide = mask if raw is None else raw
    cx, cy = geo["cx"], geo["cy"]
    all_i, all_j = geo["i"], geo["j"]
    score = np.full(len(all_i), -1.0, np.float32)
    # v3.7: an arrow is drawn from the centre of its square (chess.com / RoChess) or a little
    # after it (our overlay: the round tail cap is inset by TAIL_FROM cells). A knight move
    # leaves along its long leg, so a pair is a candidate when ANY of those three points is
    # on the changed pixels (an arrow that is not there at all is still rejected).
    dcol = np.abs(geo["dx"]) / cell
    drow = np.abs(geo["dy"]) / cell
    kn = (((np.rint(dcol) == 1) & (np.rint(drow) == 2))
          | ((np.rint(dcol) == 2) & (np.rint(drow) == 1)))
    u1x = np.where(kn, np.where(dcol > drow, np.sign(geo["ux"]), 0.0), geo["ux"])
    u1y = np.where(kn, np.where(drow > dcol, np.sign(geo["uy"]), 0.0), geo["uy"])
    hit = ((_lookup(mask, cx[all_i], cy[all_i]) > 0)
           | (_lookup(mask, cx[all_i] + geo["ux"] * TAIL_FROM * cell,
                      cy[all_i] + geo["uy"] * TAIL_FROM * cell) > 0)
           | (_lookup(mask, cx[all_i] + u1x * TAIL_FROM * cell,
                      cy[all_i] + u1y * TAIL_FROM * cell) > 0))
    idx = np.flatnonzero(hit)
    if len(idx) == 0:
        return score
    i, j = all_i[idx], all_j[idx]
    L = geo["L"][idx]
    ux, uy = geo["ux"][idx], geo["uy"][idx]
    nx, ny = geo["nx"][idx], geo["ny"][idx]
    ax, ay = cx[i], cy[i]
    bx, by = cx[j], cy[j]
    n = len(idx)

    # --- 1. shaft centre line: samples from 0.12 cell after the tail up to the head base
    n_s = int(np.ceil((float(L.max()) / cell) / SHAFT_STEP)) + 1
    s = (TAIL_FROM + SHAFT_STEP * np.arange(n_s)) * cell                  # (n_s,)
    s_end = L - SHAFT_END * cell                                          # (n,)
    sx = ax[:, None] + ux[:, None] * s[None, :]
    sy = ay[:, None] + uy[:, None] * s[None, :]
    valid = s[None, :] <= s_end[:, None]
    hit = _lookup(mask, sx, sy).astype(np.float32)
    cnt = valid.sum(axis=1)
    shaft_cov = np.where(cnt > 0, (hit * valid).sum(axis=1) / np.maximum(cnt, 1), 0.0)

    # --- 2. head axis: four points inside the head body (0.16 .. 0.46 cell behind the square
    # centre). v3.2: the first sample used to be 0.10 cell behind the centre - that is inside
    # the very tip (a 1-2 px antialiased point), where the mask is often empty for a
    # low-contrast arrow colour (blue on a dark square, white on a light one)
    hd = (HEAD_AXIS_FROM + HEAD_AXIS_STEP * np.arange(4)) * cell          # 0.16 .. 0.46 cell
    hx = bx[:, None] - ux[:, None] * hd[None, :]
    hy = by[:, None] - uy[:, None] * hd[None, :]
    hvalid = hd[None, :] <= (L * 0.80)[:, None]
    hhit = _lookup(mask, hx, hy).astype(np.float32)
    hcnt = np.maximum(hvalid.sum(axis=1), 1)
    head_cov = (hhit * hvalid).sum(axis=1) / hcnt

    # --- 3. width profile: cross-sections along the shaft and in the head
    lat = np.arange(-LAT_MAX, LAT_MAX + 1e-6, LAT_STEP)      # (m,) cells

    def width_at(t):                                         # t: (n,) distance from the tail, px
        px = ax[:, None] + ux[:, None] * t[:, None] + nx[:, None] * (lat[None, :] * cell)
        py = ay[:, None] + uy[:, None] * t[:, None] + ny[:, None] * (lat[None, :] * cell)
        w = _lookup(wide, px, py).mean(axis=1) * (LAT_MAX * 2.0)
        centre = _lookup(wide, ax + ux * t, ay + uy * t)
        return w * centre

    # shaft cross-sections: 3 of them between the tail and the head base
    span = np.maximum(s_end - TAIL_FROM * cell, 1.0)
    swidths = np.stack([width_at(TAIL_FROM * cell + span * f) for f in (0.15, 0.5, 0.85)], axis=1)
    shaft_w = np.median(swidths, axis=1)

    # head cross-section: the widest of several section lines near the tip. The exact head
    # length differs between sites (chess.com / lichess / our overlay), so take the maximum.
    wl = np.minimum(1.0, L / cell)
    head_w = np.zeros(n, np.float32)
    for f in (0.25, 0.38, 0.50, 0.62):
        head_w = np.maximum(head_w, width_at(L - f * cell * wl))
    # the arrow must really reach the target square: its axis is covered just behind the tip
    # (the tip itself stops ~TIP_BACK cell before the square centre - the target piece stays
    # visible, so the exact centre pixel is background and used to veto valid arrows)
    centre_hit = (_lookup(wide, bx - ux * (TIP_BACK + 0.04) * cell, by - uy * (TIP_BACK + 0.04) * cell)
                  + _lookup(wide, bx - ux * 0.3 * cell, by - uy * 0.3 * cell))

    # --- 4. verdict per candidate
    ok = ((shaft_cov >= SHAFT_MIN_COV) & (head_cov >= HEAD_MIN_COV) & (centre_hit > 0)
          & (shaft_w <= SHAFT_MAX_W) & (shaft_w > 0.02)
          & (head_w >= HEAD_MIN_W) & (head_w >= HEAD_RATIO * shaft_w))
    # the length term breaks ties: a drawn 2-cell arrow also covers its own 1-cell tail
    # piece (e6->e5 inside e7->e5) and both score the same head - the longer one is the arrow
    score[idx] = np.where(ok, shaft_cov + 0.6 * head_cov + head_w + 0.12 * (L / cell), -1.0)
    # 5. knight moves drawn as an L (long leg first): the same tests along the L path
    score[idx] = np.maximum(score[idx], _rank_knight_l(mask, wide, geo, cell, idx))
    return score


# --------------------------------------------------------------------------- public
def _diff_mask(prev_warp: np.ndarray, cur_warp: np.ndarray, threshold: int) -> np.ndarray:
    """Pixels changed by the player's drawing.

    v3.2: hysteresis. An arrow of ANY colour must be found: the antialiased edge of a light
    arrow on a light square (or a blue arrow on a dark square) differs from the board by only
    20-29 levels, below `threshold` - a hard cut-off swallowed the head of such arrows. Now
    pixels above `threshold` are the seeds and a weaker band (threshold * 0.45) connected to
    a seed is kept too; noise far from the arrow (not connected to a seed) is still dropped.
    """
    d = cv2.absdiff(prev_warp, cur_warp)
    if d.ndim == 3:
        # per-pixel max of B/G/R: 0.6 ms pairwise vs 18 ms for d.max(axis=2) on 800x800x3
        d = np.maximum(np.maximum(d[..., 0], d[..., 1]), d[..., 2])
    strong = (d > threshold).astype(np.uint8)
    if not strong.any():
        return strong
    weak_thr = max(6.0, float(threshold) * 0.45)
    weak = (d > weak_thr).astype(np.uint8)
    n, lab = cv2.connectedComponents(weak, connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[np.unique(lab[strong > 0])] = True
    keep[0] = False                      # the background label
    mask = keep[lab].astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # close tiny holes (JPEG noise on the edge of an arrow leaves 1-2 px gaps)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return mask


def _duplicate_mask(geo: dict, found: list[dict], cell: float) -> np.ndarray:
    """Candidates that are just a part of an arrow already found (its own 1-cell tail piece,
    a sub-segment, an extension): BOTH ends lie on the already accepted arrow's path.

    v3.5: a knight arrow is an L path (tail -> corner -> tip); both legs are checked, so the
    straight long leg of the L is not reported as a second arrow.
    """
    cx, cy = geo["cx"], geo["cy"]
    i, j = geo["i"], geo["j"]
    ax, ay = cx[i], cy[i]
    bx, by = cx[j], cy[j]
    dup = np.zeros(len(i), dtype=bool)
    for f in found:
        segs = [tuple(f["_seg"])]
        try:
            bend = knight_bend_square(chess.parse_square(f["from"]), chess.parse_square(f["to"]))
        except Exception:  # noqa: BLE001
            bend = None
        if bend is not None:
            fx0, fy0, fx1, fy1 = f["_seg"]
            mx, my = float(cx[bend]), float(cy[bend])
            segs += [(fx0, fy0, mx, my), (mx, my, fx1, fy1)]
        for (fx0, fy0, fx1, fy1) in segs:
            dx, dy = fx1 - fx0, fy1 - fy0
            L2 = dx * dx + dy * dy
            if L2 <= 0:
                continue

            def near(px, py):
                t = np.clip(((px - fx0) * dx + (py - fy0) * dy) / L2, 0.0, 1.0)
                return np.hypot(px - (fx0 + t * dx), py - (fy0 + t * dy)) <= 0.30 * cell

            dup |= near(ax, ay) & near(bx, by)
    return dup


def detect_drawn_arrows(prev_warp: np.ndarray | None, cur_warp: np.ndarray | None,
                        flipped: bool = False, threshold: int = 30,
                        max_arrows: int = MAX_ARROWS, check_coverage: bool = True) -> list[dict]:
    """All arrows the player has drawn, best first.

    Every item: {"uci": "e2e4", "from": "e2", "to": "e4", "area": px, "length": cells,
                 "score": float}.  Works for any arrow colour (the mask is a pixel difference)
    and for several arrows at once, including arrows that cross each other.
    """
    if prev_warp is None or cur_warp is None:
        return []
    if prev_warp.shape[:2] != cur_warp.shape[:2] or cur_warp.ndim != 3:
        return []
    if getattr(cur_warp, "dtype", None) != np.uint8:
        return []
    size = int(cur_warp.shape[0])
    cell = size / 8.0
    mask = _diff_mask(prev_warp, cur_warp, threshold)
    if int(mask.sum()) < MIN_AREA_FRAC * cell * cell:
        return []
    dilated = cv2.dilate(mask, np.ones((2 * DILATE_PX + 1, 2 * DILATE_PX + 1), np.uint8))
    geo = _pairs(cell, flipped)
    found: list[dict] = []
    seen: set[str] = set()
    base = _rank_candidates(dilated, geo, cell, raw=mask)   # the mask never changes: one pass
    for _ in range(max(1, int(max_arrows))):
        score = base
        if found:
            # a crossing arrow must survive: its pixels are NOT erased (the crossing arrow
            # would lose its head there, like e2-e3 under c1-f4); only the found arrow's own
            # pieces (sub-segments that lie on it) are skipped
            score = np.where(_duplicate_mask(geo, found, cell), -1.0, base)
        k = int(np.argmax(score))
        if score[k] < 0:
            break
        i, j = int(geo["i"][k]), int(geo["j"][k])
        uci = chess.square_name(i) + chess.square_name(j)
        if uci in seen:
            break
        seen.add(uci)
        ax, ay = float(geo["cx"][i]), float(geo["cy"][i])
        bx, by = float(geo["cx"][j]), float(geo["cy"][j])
        area = int(mask[int(ay - cell / 2):int(ay + cell / 2),
                        int(ax - cell / 2):int(ax + cell / 2)].sum())
        found.append({"from": chess.square_name(i), "to": chess.square_name(j), "uci": uci,
                      "area": area, "length": round(float(geo["L"][k]) / cell, 2),
                      "score": round(float(score[k]), 3), "_seg": (ax, ay, bx, by)})
    if check_coverage and found:
        # v3.2: the whole change must be explained by the arrows. A new position (reset, new
        # game, a move the fast path missed) is a rearrangement of pieces: a couple of changed
        # lines may pass the arrow profile by chance, but most changed pixels sit on squares
        # that are NOT part of any found arrow. Without this check a board change was read as
        # "arrows h1-h3, h2-h4" and the session kept the old position (it thought the player
        # was just drawing arrows). Measured: real arrows explain 100% of the change, a
        # board change ~18%.
        near = np.zeros(mask.shape, np.uint8)
        thick = max(3, int(round(cell * 0.75)))          # shaft + head + outline + tolerance
        for a in found:
            ax, ay, bx, by = a["_seg"]
            cv2.line(near, (int(round(ax)), int(round(ay))), (int(round(bx)), int(round(by))),
                     1, thickness=thick)
            # v3.5: a knight move is drawn as an L (long leg first) - cover the corner as well
            try:
                bend = knight_bend_square(chess.parse_square(a["from"]), chess.parse_square(a["to"]))
            except Exception:  # noqa: BLE001
                bend = None
            if bend is not None:
                mx, my = float(geo["cx"][bend]), float(geo["cy"][bend])
                cv2.line(near, (int(round(ax)), int(round(ay))), (int(round(mx)), int(round(my))),
                         1, thickness=thick)
                cv2.line(near, (int(round(mx)), int(round(my))), (int(round(bx)), int(round(by))),
                         1, thickness=thick)
        total = int(mask.sum())
        covered = int((mask.astype(bool) & near.astype(bool)).sum())
        if total <= 0 or covered / total < FOUND_COVER_MIN:
            return []
    out = [{k: v for k, v in a.items() if not k.startswith("_")} for a in found]
    return out


def detect_drawn_arrow(prev_warp: np.ndarray | None, cur_warp: np.ndarray | None,
                       flipped: bool = False, threshold: int = 30) -> dict | None:
    """The best arrow the player has just drawn, as {"uci": "e2e4", "from": ..., "to": ...}."""
    # max_arrows=1: a multi-arrow picture cannot be "explained" by its single best arrow,
    # so the coverage check is off for this one-arrow API (it is on in detect_drawn_arrows)
    arrows = detect_drawn_arrows(prev_warp, cur_warp, flipped=flipped, threshold=threshold,
                                 max_arrows=1, check_coverage=False)
    return arrows[0] if arrows else None


def drawn_arrow_bbox(prev_warp: np.ndarray | None, cur_warp: np.ndarray | None,
                     threshold: int = 30) -> tuple[int, int, int, int] | None:
    """Bounding box (x0, y0, x1, y1) of everything that changed -- for diagnostics/tests."""
    if prev_warp is None or cur_warp is None:
        return None
    d = cv2.absdiff(prev_warp, cur_warp)
    if d.ndim == 3:
        d = np.maximum(np.maximum(d[..., 0], d[..., 1]), d[..., 2])
    ys, xs = np.nonzero(d > threshold)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
