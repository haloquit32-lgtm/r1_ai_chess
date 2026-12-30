#!/usr/bin/env python3
"""Merge contributed games into the shared dataset (the maintainer's step).

    python tools/merge_contributions.py --incoming contrib_store/incoming.jsonl
    python tools/train_play.py --games data/human/contrib_games.jsonl --out boardvlm/data/play_net.npz

What it does
  * reads the contribution records (GameRecord JSON lines, from the collector or a folder of
    shards: `--shards DIR`);
  * drops every game whose signature is already in the Bloom index (the "never twice" rule),
    and games whose positions are (almost) all known already;
  * turns the rest into PGN rows for `tools/train_play.py` - the thinking time is written
    back as `{[%clk h:mm:ss.s]}` comments so the TIME head learns from contributions too;
  * appends the rows to `--out` and adds the signatures to the index
    (`--index`, the file that ships in the app as `boardvlm/data/contrib_bloom.bin`).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import chess
import chess.pgn
import chess.polyglot

HERE = Path(__file__).resolve().parent.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from boardvlm import contrib as C  # noqa: E402

DEFAULT_INDEX = HERE / "boardvlm" / "data" / "contrib_bloom.bin"
DEFAULT_OUT = HERE / "data" / "human" / "contrib_games.jsonl"
CLOCK_BASE = 600.0            # the artificial clock we write, only for the trainer's parser
DUP_POSITION_LIMIT = 0.8      # a game with more known positions than this is not new


def fmt_clock(seconds: float) -> str:
    s = max(0.0, float(seconds))
    h = int(s // 3600)
    m = int((s % 3600) // 60)
    return f"{h}:{m:02d}:{s % 60:04.1f}"


def record_to_pgn(rec: C.GameRecord) -> str | None:
    """A contributed record as PGN text: moves + result + the clock comments for the trainer."""
    if not rec.valid():
        return None
    try:
        board = chess.Board(rec.start_fen)
    except ValueError:
        return None
    game = chess.pgn.Game()
    game.headers["Event"] = "ChessVLM contribution"
    game.headers["Result"] = rec.result
    game.headers["TimeControl"] = str(int(CLOCK_BASE))
    node = game
    left = [CLOCK_BASE, CLOCK_BASE]
    for i, uci in enumerate(rec.moves):
        try:
            mv = chess.Move.from_uci(uci)
        except ValueError:
            break
        if mv not in board.legal_moves:
            break
        node = node.add_main_variation(mv)
        color = 0 if board.turn == chess.WHITE else 1
        spent = rec.times[i] if i < len(rec.times) else -1.0
        if spent is not None and spent >= 0:
            left[color] = max(0.0, left[color] - float(spent))
            node.comment = f"[%clk {fmt_clock(left[color])}]"
        board.push(mv)
    if not game.mainline_moves():
        return None
    return str(game)


def position_keys(rec: C.GameRecord) -> list[tuple[int, int]]:
    """(zobrist of the position, move index) for every move of the record."""
    out: list[tuple[int, int]] = []
    try:
        board = chess.Board(rec.start_fen)
    except ValueError:
        return out
    for uci in rec.moves:
        try:
            mv = chess.Move.from_uci(uci)
        except ValueError:
            break
        if mv not in board.legal_moves:
            break
        out.append((int(chess.polyglot.zobrist_hash(board)),
                    mv.from_square * 64 + mv.to_square))
        board.push(mv)
    return out


def load_records(incoming: Path | None, shards: Path | None) -> list[C.GameRecord]:
    out: list[C.GameRecord] = []
    if incoming is not None and incoming.is_file():
        for line in incoming.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                out.append(C.GameRecord.from_json(line))
            except Exception:  # noqa: BLE001
                continue
    if shards is not None and shards.is_dir():
        for p in sorted(shards.glob("*.shard.gz")):
            try:
                _man, recs = C.unpack_shard(p.read_bytes())
            except Exception:  # noqa: BLE001
                continue
            out.extend(recs)
    return out


def merge(records: list[C.GameRecord], index_path: Path, out_path: Path, *,
          log=print) -> dict:
    try:
        bloom = C.BloomFilter.load(index_path)
    except Exception:  # noqa: BLE001 - no index yet: start a fresh one
        bloom = C.BloomFilter(n_bits=C.DEFAULT_BLOOM_BITS, k=C.DEFAULT_BLOOM_K)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen_pos: set[tuple[int, int]] = set()
    stats = {"records": len(records), "kept": 0, "dup_game": 0, "dup_positions": 0,
             "invalid": 0}
    with open(out_path, "a", encoding="utf-8") as f:
        for rec in records:
            sig = rec.signature()
            if sig in bloom:
                stats["dup_game"] += 1
                continue
            if not rec.valid():
                stats["invalid"] += 1
                continue
            keys = position_keys(rec)
            if keys:
                known = sum(1 for k in keys if k in seen_pos)
                if known / len(keys) >= DUP_POSITION_LIMIT:
                    stats["dup_positions"] += 1
                    continue
                seen_pos.update(keys)
            pgn = record_to_pgn(rec)
            if pgn is None:
                stats["invalid"] += 1
                continue
            f.write(json.dumps({"pgn": pgn, "opening": "", "src": "contrib",
                                "result": rec.result}, ensure_ascii=False) + "\n")
            bloom.add(sig)
            stats["kept"] += 1
    try:
        bloom.save(index_path)
    except OSError as e:
        log(f"[merge] index save failed: {e}")
    log(f"[merge] {stats['records']} records -> kept {stats['kept']}, "
        f"duplicate games {stats['dup_game']}, duplicate positions {stats['dup_positions']}, "
        f"invalid {stats['invalid']}; index items: {bloom.n_items}")
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--incoming", default=None, help="incoming.jsonl of the collector")
    ap.add_argument("--shards", default=None, help="a folder of raw *.shard.gz files")
    ap.add_argument("--index", default=str(DEFAULT_INDEX))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args()
    inc = Path(a.incoming) if a.incoming else None
    shd = Path(a.shards) if a.shards else None
    if inc is None and shd is None:
        print("give --incoming <file> and/or --shards <folder>")
        return 2
    records = load_records(inc, shd)
    merge(records, Path(a.index), Path(a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
