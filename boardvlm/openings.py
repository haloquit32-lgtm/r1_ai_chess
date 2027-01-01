"""v4.0.0: opening detection (ECO + name) without a database file.

A compact book of the most common lines.  The lookup replays the SAN/UCI move list and
returns the longest matching line:

    identify(["e4", "e5", "Nf3", "Nc6", "Bb5"]) -> {"eco": "C60", "name": "Ruy Lopez",
                                                     "plies": 5, "in_book": True}

Unknown lines return {"eco": "", "name": "", "plies": 0, "in_book": False} — no exception.
"""
from __future__ import annotations

#: (line in SAN, ECO, name)
BOOK: list[tuple[str, str, str]] = [
    ("e4", "B00", "King's Pawn"),
    ("e4 e5", "C20", "Open Game"),
    ("e4 e5 Nf3", "C40", "King's Knight Opening"),
    ("e4 e5 Nf3 Nc6", "C44", "King's Pawn Game"),
    ("e4 e5 Nf3 Nc6 Bb5", "C60", "Ruy Lopez"),
    ("e4 e5 Nf3 Nc6 Bb5 a6", "C68", "Ruy Lopez, Morphy Defence"),
    ("e4 e5 Nf3 Nc6 Bc4", "C50", "Italian Game"),
    ("e4 e5 Nf3 Nc6 Bc4 Bc5", "C50", "Giuoco Piano"),
    ("e4 e5 Nf3 Nc6 d4", "C44", "Scotch Game"),
    ("e4 e5 Nf3 Nf6", "C42", "Petrov Defence"),
    ("e4 e5 Nf3 d6", "C41", "Philidor Defence"),
    ("e4 e5 Nc3", "C25", "Vienna Game"),
    ("e4 e5 f4", "C30", "King's Gambit"),
    ("e4 c5", "B20", "Sicilian Defence"),
    ("e4 c5 Nf3", "B27", "Sicilian Defence"),
    ("e4 c5 Nf3 d6", "B50", "Sicilian, Najdorf/Classical"),
    ("e4 c5 Nf3 Nc6", "B30", "Sicilian, Old Sicilian"),
    ("e4 c5 Nc3", "B23", "Sicilian, Closed"),
    ("e4 c6", "B10", "Caro-Kann Defence"),
    ("e4 c6 d4 d5", "B12", "Caro-Kann, Advance/Classical"),
    ("e4 e6", "C00", "French Defence"),
    ("e4 e6 d4 d5", "C01", "French Defence"),
    ("e4 d5", "B01", "Scandinavian Defence"),
    ("e4 Nf6", "B02", "Alekhine Defence"),
    ("e4 d6", "B07", "Pirc Defence"),
    ("e4 g6", "B06", "Modern Defence"),
    ("d4", "A40", "Queen's Pawn"),
    ("d4 d5", "D00", "Closed Game"),
    ("d4 d5 c4", "D06", "Queen's Gambit"),
    ("d4 d5 c4 e6", "D30", "Queen's Gambit Declined"),
    ("d4 d5 c4 c6", "D10", "Slav Defence"),
    ("d4 d5 c4 dxc4", "D20", "Queen's Gambit Accepted"),
    ("d4 Nf6", "A45", "Indian Game"),
    ("d4 Nf6 c4 e6", "E00", "Indian, East Indian Defence"),
    ("d4 Nf6 c4 e6 Nc3 Bb4", "E20", "Nimzo-Indian Defence"),
    ("d4 Nf6 c4 g6", "E60", "King's Indian Defence"),
    ("d4 Nf6 c4 g6 Nc3 d5", "D80", "Grünfeld Defence"),
    ("d4 Nf6 c4 c5", "A56", "Benoni Defence"),
    ("d4 d5 Nf3", "D02", "Queen's Pawn Game"),
    ("d4 f5", "A80", "Dutch Defence"),
    ("d4 e6", "A40", "Queen's Pawn, Horwitz Defence"),
    ("c4", "A10", "English Opening"),
    ("c4 e5", "A20", "English, King's English"),
    ("c4 Nf6", "A15", "English, Anglo-Indian"),
    ("Nf3", "A04", "Zukertort Opening"),
    ("Nf3 d5", "A06", "Réti Opening"),
    ("Nf3 Nf6", "A05", "Réti Opening"),
    ("b3", "A01", "Nimzo-Larsen Attack"),
    ("f4", "A02", "Bird's Opening"),
    ("g3", "A00", "Hungarian Opening"),
    ("b4", "A00", "Sokolsky Opening"),
]

_BY_LEN = sorted(BOOK, key=lambda row: -len(row[0].split()))


def _norm_moves(moves) -> list[str]:
    """SAN / UCI / Move / dict records -> a list of SAN strings (best effort)."""
    out: list[str] = []
    for m in moves or []:
        if isinstance(m, dict):
            m = m.get("san") or m.get("uci") or ""
        out.append(str(m).strip())
    return out


def identify(moves) -> dict:
    """Longest book line matching the game moves (list of SAN or dicts with 'san')."""
    seq = _norm_moves(moves)
    if not seq:
        return {"eco": "", "name": "", "plies": 0, "in_book": False}
    joined = " ".join(seq)
    for line, eco, name in _BY_LEN:
        if joined == line or joined.startswith(line + " "):
            return {"eco": eco, "name": name, "plies": len(line.split()), "in_book": True}
    # the first move may still be a known first move only (e.g. "e4 d4" is not a book line)
    first = seq[0]
    if first in ("e4", "d4", "c4", "Nf3"):
        base = next(r for r in BOOK if r[0] == first)
        return {"eco": base[1], "name": base[2], "plies": 1, "in_book": True}
    return {"eco": "", "name": "", "plies": 0, "in_book": False}


def label(info: dict) -> str:
    """'C60 Ruy Lopez' or '' — for the overlay."""
    if not info or not info.get("in_book"):
        return ""
    return f"{info.get('eco', '')} {info.get('name', '')}".strip()
