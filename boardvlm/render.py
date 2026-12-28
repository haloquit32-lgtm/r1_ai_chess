"""Render a FEN to a PNG board and draw the engine's suggestion on top of it."""
from __future__ import annotations

import os

import chess
from PIL import Image, ImageDraw, ImageFont

# A font that contains the chess glyphs U+2654..U+265F. Looked up per platform,
# because DejaVu lives at a Linux-only path and would crash on Windows.
FONT_CANDIDATES = [
    os.environ.get("CHESSVLM_FONT") or "",
    r"C:\Windows\Fonts\seguisym.ttf",          # Segoe UI Symbol (Windows 7+)
    r"C:\Windows\Fonts\DejaVuSans.ttf",        # if the user installed DejaVu
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/System/Library/Fonts/Apple Symbols.ttf",  # macOS
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
]


def _glyph_signature(font: ImageFont.FreeTypeFont, ch: str) -> bytes:
    img = Image.new("L", (64, 64), 0)
    ImageDraw.Draw(img).text((6, 6), ch, font=font, fill=255)
    return img.tobytes()


def _has_chess_glyphs(path: str) -> bool:
    try:
        f = ImageFont.truetype(path, 40)
    except Exception:
        return False
    try:
        return _glyph_signature(f, "\u265e") != _glyph_signature(f, "\ue000")  # vs a private-use "missing" glyph
    except Exception:
        return False


def resolve_font_path() -> str | None:
    existing = [p for p in FONT_CANDIDATES if p and os.path.isfile(p)]
    for p in existing:
        if _has_chess_glyphs(p):
            return p
    return existing[0] if existing else None


FONT_PATH = resolve_font_path()

LIGHT = (240, 217, 181)
DARK = (181, 136, 99)

WHITE_GLYPH = {chess.KING: "\u2654", chess.QUEEN: "\u2655", chess.ROOK: "\u2656",
               chess.BISHOP: "\u2657", chess.KNIGHT: "\u2658", chess.PAWN: "\u2659"}
BLACK_GLYPH = {chess.KING: "\u265a", chess.QUEEN: "\u265b", chess.ROOK: "\u265c",
               chess.BISHOP: "\u265d", chess.KNIGHT: "\u265e", chess.PAWN: "\u265f"}


def _font(size: int):
    if FONT_PATH:
        return ImageFont.truetype(FONT_PATH, size)
    return ImageFont.load_default()


def _cell_xy(square: chess.Square, cell: int, flipped: bool, margin: int) -> tuple[int, int]:
    f, r = chess.square_file(square), chess.square_rank(square)
    if flipped:
        f, r = 7 - f, 7 - r
    col = f
    row = 7 - r
    return margin + col * cell + cell // 2, margin + row * cell + cell // 2


def render_board(board: chess.Board, size: int = 720, flipped: bool = False, margin: int = 28) -> Image.Image:
    cell = (size - 2 * margin) // 8
    side = cell * 8 + 2 * margin
    img = Image.new("RGB", (side, side), (250, 250, 250))
    d = ImageDraw.Draw(img)
    font = _font(int(cell * 0.78))
    small = _font(max(10, int(cell * 0.18)))

    for row in range(8):
        for col in range(8):
            x0, y0 = margin + col * cell, margin + row * cell
            d.rectangle([x0, y0, x0 + cell - 1, y0 + cell - 1],
                        fill=LIGHT if (row + col) % 2 == 0 else DARK)

    for sq in chess.SQUARES:
        piece = board.piece_at(sq)
        if not piece:
            continue
        cx, cy = _cell_xy(sq, cell, flipped, margin)
        glyph = (WHITE_GLYPH if piece.color == chess.WHITE else BLACK_GLYPH)[piece.piece_type]
        if piece.color == chess.WHITE:
            d.text((cx, cy), glyph, font=font, fill=(255, 255, 255), anchor="mm",
                   stroke_width=max(1, cell // 40), stroke_fill=(25, 25, 25))
        else:
            d.text((cx, cy), glyph, font=font, fill=(20, 20, 20), anchor="mm",
                   stroke_width=max(1, cell // 40), stroke_fill=(255, 255, 255))

    files = "hgfedcba" if flipped else "abcdefgh"
    for i in range(8):
        d.text((margin + i * cell + cell // 2, side - margin // 2), files[i], font=small,
               fill=(60, 60, 60), anchor="mm")
        rank = str((i + 1) if flipped else (8 - i))
        d.text((margin // 2, margin + i * cell + cell // 2), rank, font=small,
               fill=(60, 60, 60), anchor="mm")
    return img


def annotate(img: Image.Image, board: chess.Board, arrows: list[tuple[str, str, tuple[int, int, int]]],
             size: int = 720, flipped: bool = False, margin: int = 28, label: str | None = None) -> Image.Image:
    """Draw arrows (uci move strings) on a rendered board image."""
    cell = (size - 2 * margin) // 8
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    for uci, _san, color in arrows:
        try:
            a = chess.parse_square(uci[:2])
            b = chess.parse_square(uci[2:4])
        except ValueError:
            continue
        ax, ay = _cell_xy(a, cell, flipped, margin)
        bx, by = _cell_xy(b, cell, flipped, margin)
        _arrow(d, (ax, ay), (bx, by), cell, color + (200,))
    out = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    if label:
        dd = ImageDraw.Draw(out)
        f = _font(max(14, int(cell * 0.24)))
        dd.rectangle([margin, margin - 24, margin + 12 * len(label) * (cell // 70), margin - 2], fill=(255, 255, 255))
        dd.text((margin + 6, margin - 22), label, font=f, fill=(20, 20, 20))
    return out


def _arrow(d: ImageDraw.ImageDraw, a: tuple[int, int], b: tuple[int, int], cell: int, color) -> None:
    import math
    (x0, y0), (x1, y1) = a, b
    dx, dy = x1 - x0, y1 - y0
    length = math.hypot(dx, dy) or 1
    ux, uy = dx / length, dy / length
    px, py = -uy, ux
    w = max(2, int(cell * 0.09))
    head = cell * 0.42
    # shaft ends where the head begins
    sx, sy = x1 - ux * head * 0.9, y1 - uy * head * 0.9
    d.line([(x0, y0), (sx, sy)], fill=color, width=w * 2)
    d.polygon([(x1, y1),
               (x1 - ux * head + px * head * 0.55, y1 - uy * head + py * head * 0.55),
               (x1 - ux * head - px * head * 0.55, y1 - uy * head - py * head * 0.55)], fill=color)
