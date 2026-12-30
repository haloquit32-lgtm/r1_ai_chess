#!/usr/bin/env python3
"""Build the contribution index: a Bloom filter of the games the dataset already has.

    python tools/build_contrib_index.py
    python tools/build_contrib_index.py --dataset data/human/games_1800.jsonl \
                                        --out boardvlm/data/contrib_bloom.bin --extra contributions.jsonl

Why: the lite build must never upload a game that is already in the shared dataset.  The
signature of a game is blake2b(start_fen | moves | result) - the same game from any device
gives the same 16 hex chars.  All signatures of the shipped dataset are packed into one small
Bloom filter (~256 KB) that ships inside the exe.

Input
    --dataset  a jsonl of {"pgn": ...} lines (chess.com games, the 3.21 dataset)
    --extra    optional jsonl of contribution records (GameRecord.to_json lines)
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import chess
import chess.pgn

HERE = Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from boardvlm import contrib as C  # noqa: E402

DEFAULT_DATASET = HERE / "data" / "human" / "games_1800.jsonl"
DEFAULT_OUT = HERE / "boardvlm" / "data" / "contrib_bloom.bin"


def pgn_signature(pgn_text: str) -> str | None:
    """The signature of a game from a PGN string (the same function the app uses)."""
    try:
        game = chess.pgn.read_game(io.StringIO(pgn_text))
    except Exception:  # noqa: BLE001
        return None
    if game is None:
        return None
    result = (game.headers.get("Result") or "*").strip()
    try:
        moves = [m.uci() for m in game.mainline_moves()]
    except Exception:  # noqa: BLE001
        return None
    if not moves:
        return None
    return C.game_signature(chess.STARTING_FEN, moves, result)


def build(dataset: Path | None, extra: list[Path], out: Path, n_bits: int, k: int,
          log=print) -> C.BloomFilter:
    bf = C.BloomFilter(n_bits=n_bits, k=k)
    n_pgn = 0
    if dataset is not None and dataset.is_file():
        for line in dataset.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            sig = pgn_signature(str(row.get("pgn") or ""))
            if sig:
                bf.add(sig)
                n_pgn += 1
    n_extra = 0
    for path in extra:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = C.GameRecord.from_json(line)
            except Exception:  # noqa: BLE001
                continue
            bf.add(rec.signature())
            n_extra += 1
    out.parent.mkdir(parents=True, exist_ok=True)
    bf.save(out)
    log(f"[index] {n_pgn} PGN games + {n_extra} contribution records -> "
        f"{out} ({out.stat().st_size / 1024:.0f} KB, {bf.n_bits} bits, k={bf.k})")
    return bf


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET))
    ap.add_argument("--extra", action="append", default=[])
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--bits", type=int, default=C.DEFAULT_BLOOM_BITS)
    ap.add_argument("--k", type=int, default=C.DEFAULT_BLOOM_K)
    a = ap.parse_args()
    ds = Path(a.dataset) if a.dataset and a.dataset.lower() != "none" else None
    build(ds, [Path(p) for p in a.extra], Path(a.out), a.bits, a.k)
    return 0


if __name__ == "__main__":
    sys.exit(main())
