"""Что видно на экране — словами (русский / English).

`describe(img, det=None, rec=None)` -> текст: где доска, какого она размера и цвета, какие
клетки подсвечены (последний ход), какие фигуры стоят (если есть распознавание `rec`),
и какие ещё крупные объекты (панели, окна, кнопки) есть на экране вокруг доски.

Запуск вручную:
    python -m boardvlm.scene screenshot.png
    python -m boardvlm.scene screenshot.png --lang en
"""
from __future__ import annotations

import sys

import chess
import cv2
import numpy as np

from . import cv_board, think

# цветовые семейства: (русское имя, english name), ключ — оттенок OpenCV (0..179) или серый
_HUE_WORDS = [
    (0, 10, ("красный", "red")), (10, 22, ("оранжевый", "orange")), (22, 35, ("жёлтый", "yellow")),
    (35, 85, ("зелёный", "green")), (85, 100, ("бирюзовый", "teal")), (100, 130, ("синий", "blue")),
    (130, 150, ("фиолетовый", "purple")), (150, 170, ("розовый", "pink")), (170, 181, ("красный", "red")),
]


def bgr_hex(bgr) -> str:
    b, g, r = (int(round(float(v))) for v in bgr[:3])
    return f"#{max(0, min(255, r)):02X}{max(0, min(255, g)):02X}{max(0, min(255, b)):02X}"


def colour_word(bgr) -> tuple[str, str]:
    """(русское, english) название цвета по BGR."""
    px = np.uint8([[list(bgr[:3])]])
    h, s, v = cv2.cvtColor(px, cv2.COLOR_BGR2HSV)[0, 0]
    h, s, v = int(h), int(s), int(v)
    if s < 38:
        if v > 205:
            return ("белый", "white")
        if v < 70:
            return ("чёрный", "black")
        return ("серый", "grey")
    if 10 <= h < 25 and v < 150:          # dim orange = wood/brown
        return ("коричневый", "brown")
    if 15 <= h < 35 and s < 110 and v > 170:
        return ("бежевый", "beige")
    for lo, hi, (ru, en) in _HUE_WORDS:
        if lo <= h < hi:
            return (ru, en)
    return ("серый", "grey")


def board_theme(warped: np.ndarray) -> dict:
    """Light/dark square colours of a warped board (BGR median over the plain square rings)."""
    cells = cv_board._cell_colours(warped).reshape(8, 8, 3).astype(np.float32)
    par = ((np.arange(8)[:, None] + np.arange(8)[None, :]) % 2)
    even, odd = cells[par == 0], cells[par == 1]
    me, mo = float(even.mean()), float(odd.mean())
    light, dark = (even, odd) if me >= mo else (odd, even)
    return {"light": np.median(light, axis=0), "dark": np.median(dark, axis=0)}


def _iou(a, b) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    ua = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / ua if ua > 0 else 0.0


def find_objects(img: np.ndarray, exclude_quad=None, limit: int = 6) -> list[dict]:
    """Big rectangular objects around the board (panels, windows, buttons).

    Returns [{"bbox": (x0,y0,x1,y1) in the original image, "area": fraction of the screen,
    "kind": "panel" | "strip" | "box"}] sorted by area, biggest first.
    """
    h, w = img.shape[:2]
    f = min(1.0, 1000.0 / max(h, w))
    small = cv2.resize(img, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA) if f < 1 else img
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 40, 120)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), 1)
    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    sh, sw = small.shape[:2]
    min_area = 0.004 * sh * sw
    board_poly = None
    if exclude_quad is not None:
        board_poly = (np.asarray(exclude_quad, np.float32).reshape(-1, 2) * f)
    out: list[dict] = []
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:120]:
        area = cv2.contourArea(c)
        if area < min_area:
            break
        peri = cv2.arcLength(c, True)
        ap = None
        for eps in (0.02, 0.035, 0.05):
            q = cv2.approxPolyDP(c, eps * peri, True)
            if len(q) == 4 and cv2.isContourConvex(q):
                ap = q.reshape(4, 2).astype(np.float32)
                break
        if ap is None:
            continue
        if board_poly is not None and cv2.pointPolygonTest(board_poly, (float(ap[:, 0].mean()), float(ap[:, 1].mean())), False) >= 0:
            continue
        x0, y0 = ap[:, 0].min(), ap[:, 1].min()
        x1, y1 = ap[:, 0].max(), ap[:, 1].max()
        bw, bh = float(x1 - x0), float(y1 - y0)
        if bw < 12 or bh < 12:
            continue
        box = (float(x0), float(y0), float(x1), float(y1))
        if any(_iou(box, o["bbox"]) > 0.55 for o in out):
            continue
        if bh >= 1.4 * bw:
            kind = "panel"
        elif bw >= 3.0 * bh:
            kind = "strip"
        else:
            kind = "box"
        out.append({"bbox": box, "area": area / (sh * sw), "kind": kind})
        if len(out) >= limit:
            break
    scale = 1.0 / f if f < 1 else 1.0
    for o in out:  # back to the original screen coordinates
        x0, y0, x1, y1 = o["bbox"]
        o["bbox"] = (x0 * scale, y0 * scale, x1 * scale, y1 * scale)
    return out


def _sq_name(r: int, c: int, flipped: bool) -> str:
    f = "hgfedcba"[c] if flipped else "abcdefgh"[c]
    k = str(r + 1) if flipped else str(8 - r)
    return f + k


def _size_word(side: int, screen_min: int) -> tuple[str, str]:
    frac = side / max(1, screen_min)
    if frac >= 0.55:
        return ("крупная", "large")
    if frac >= 0.30:
        return ("средняя", "medium")
    if frac >= 0.15:
        return ("маленькая", "small")
    return ("крошечная", "tiny")


def describe(img: np.ndarray, det: dict | None = None, rec=None, objects: bool = True) -> str:
    """Text description of what is on the screen (in think.get_lang() language)."""
    h, w = img.shape[:2]
    if det is None:
        det = cv_board.find_board(img)
    T = think._t
    lines = [T(f"Экран: {w}×{h} px.", f"Screen: {w}×{h} px.")]
    score = float(det.get("score", 0.0))
    quad = det.get("quad")
    warped = det.get("warped")
    board_ok = quad is not None and score >= 0.9 and det.get("method") not in (None, "centered-square-fallback")
    if not board_ok:
        lines.append(T(f"Доска: не найдена (уверенность {score:.2f}, способ {det.get('method')}).",
                       f"Board: not found (confidence {score:.2f}, method {det.get('method')})."))
    else:
        q = np.asarray(quad, np.float32).reshape(4, 2)
        x0, y0 = float(q[:, 0].min()), float(q[:, 1].min())
        side = int(round(0.5 * ((q[:, 0].max() - x0) + (q[:, 1].max() - y0))))
        sw_ru, sw_en = _size_word(side, min(h, w))
        lines.append(T(
            f"Доска: квадрат {side}×{side} px, левый верхний угол ({int(x0)}, {int(y0)}), "
            f"занимает {100.0 * side / w:.0f}% ширины экрана; уверенность {score:.2f}.",
            f"Board: a {side}×{side} px square, top-left corner ({int(x0)}, {int(y0)}), "
            f"{100.0 * side / w:.0f}% of the screen width; confidence {score:.2f}."))
        lines.append(T(
            f"Размер доски на экране: {sw_ru}, клетка {side / 8:.0f} px.",
            f"Board size on screen: {sw_en}, square {side / 8:.0f} px."))
        if warped is not None:
            th = board_theme(warped)
            lw = colour_word(th["light"])
            dw = colour_word(th["dark"])
            lines.append(T(
                f"Тема доски: светлые клетки {bgr_hex(th['light'])} ({lw[0]}), "
                f"тёмные {bgr_hex(th['dark'])} ({dw[0]}).",
                f"Board theme: light squares {bgr_hex(th['light'])} ({lw[1]}), "
                f"dark squares {bgr_hex(th['dark'])} ({dw[1]})."))
            try:
                hl = cv_board.highlight_squares(warped)
            except Exception:  # noqa: BLE001
                hl = []
            flipped = bool(getattr(rec, "flipped", False))
            names = [_sq_name(int(r), int(c), flipped) for r, c in hl]
            if len(names) == 2:
                lm = getattr(rec, "last_move", None)
                if isinstance(lm, str) and len(lm) >= 4:
                    lines.append(T(f"Подсвечены клетки {names[0]} и {names[1]} — последний ход {lm[:2]}-{lm[2:4]}.",
                                   f"Highlighted squares {names[0]} and {names[1]} — the last move {lm[:2]}-{lm[2:4]}."))
                else:
                    lines.append(T(f"Подсвечены клетки {names[0]} и {names[1]} — так сайт помечает последний ход.",
                                   f"Highlighted squares {names[0]} and {names[1]} — the site marks the last move this way."))
            elif names:
                lines.append(T(f"Подсвечены клетки: {', '.join(names)}.",
                               f"Highlighted squares: {', '.join(names)}."))
            else:
                lines.append(T("Подсветки последнего хода не видно.",
                               "No last-move highlight is visible."))

    board = getattr(rec, "board", None) if rec is not None else None
    if isinstance(board, chess.Board):
        pieces = board.piece_map()
        wp = [p for p in pieces.values() if p.color == chess.WHITE]
        bp = [p for p in pieces.values() if p.color == chess.BLACK]

        def _breakdown(side: list[chess.Piece]) -> str:
            ru = {"P": "пешек", "N": "коней", "B": "слонов", "R": "ладей", "Q": "ферзей", "K": "королей"}
            en = {"P": "pawns", "N": "knights", "B": "bishops", "R": "rooks", "Q": "queens", "K": "kings"}
            out = []
            for t in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING):
                n = sum(1 for p in side if p.piece_type == t)
                if n:
                    sym = chess.piece_symbol(t).upper()
                    out.append(f"{n} " + (en[sym] if think._en() else ru[sym]))
            return ", ".join(out)

        lines.append(T(
            f"Фигуры: {len(pieces)} (белых {len(wp)}, чёрных {len(bp)}), материал {think.material(board):+d}. "
            f"Белые: {_breakdown(wp) or '—'}. Чёрные: {_breakdown(bp) or '—'}.",
            f"Pieces: {len(pieces)} (white {len(wp)}, black {len(bp)}), material {think.material(board):+d}. "
            f"White: {_breakdown(wp) or '—'}. Black: {_breakdown(bp) or '—'}."))

    if objects:
        ex = quad if board_ok else None
        objs = find_objects(img, exclude_quad=ex)
        kinds = {"panel": ("панель", "panel"), "strip": ("полоса", "strip"), "box": ("прямоугольник", "box")}
        if objs:
            parts = []
            for o in objs:
                x0, y0, x1, y1 = (int(round(v)) for v in o["bbox"])
                k = kinds[o["kind"]]
                if think._en():
                    parts.append(f"{k[1]} {x1 - x0}×{y1 - y0} px at ({x0}, {y0}), {100 * o['area']:.1f}% of the screen")
                else:
                    parts.append(f"{k[0]} {x1 - x0}×{y1 - y0} px в ({x0}, {y0}), {100 * o['area']:.1f}% экрана")
            lines.append(T("Кроме доски на экране: " + "; ".join(parts) + ".",
                           "Besides the board the screen has: " + "; ".join(parts) + "."))
        else:
            lines.append(T("Кроме доски крупных объектов на экране не видно.",
                           "No other big objects are visible on the screen besides the board."))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="What is on the screen, in words (ru/en)")
    p.add_argument("image")
    p.add_argument("--lang", default="ru")
    a = p.parse_args(argv)
    think.set_lang(a.lang)
    img = cv_board.imread(a.image)
    if img is None:
        print(f"cannot read {a.image}")
        return 1
    print(describe(img))
    return 0


if __name__ == "__main__":
    sys.exit(main())
