"""End-to-end pipeline: image -> board geometry -> Qwen-VL -> validated FEN -> Stockfish -> annotation."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

import chess
import cv2
import numpy as np

from . import cv_board, fen_utils
from .engine import Stockfish, format_score, score_to_white
from .vision import CORRECT_PROMPT, FULL_PROMPT, SYSTEM, TILE_PROMPT, BaseVision


# ---------------------------------------------------------------- helpers
def expand_row(row: str) -> list[str]:
    cells: list[str] = []
    for ch in row:
        if ch.isdigit():
            cells.extend(["."] * int(ch))
        elif ch in "rnbqkpRNBQKP":
            cells.append(ch)
    return cells


def compress_row(cells: list[str]) -> str:
    out, run = [], 0
    for c in cells:
        if c == ".":
            run += 1
        else:
            if run:
                out.append(str(run)); run = 0
            out.append(c)
    if run:
        out.append(str(run))
    return "".join(out)


def normalize_row(row: str, n: int) -> str:
    cells = expand_row(row)[:n]
    cells += ["."] * (n - len(cells))
    return compress_row(cells)


def tiles_to_placement(tiles: list[dict], replies: list[dict], fallback: str | None = None) -> tuple[str, int]:
    """Merge per-tile answers into a full 8-rank placement. Returns (placement, tiles_used)."""
    grid = [["."] * 8 for _ in range(8)]
    filled = [[False] * 8 for _ in range(8)]
    used = 0
    for tile, rep in zip(tiles, replies):
        raw = (rep or {}).get("fen") or (rep or {}).get("_raw") or ""
        raw = fen_utils.normalize_text(str(raw))
        parts = None
        for cand in re.findall(r"[rnbqkpRNBQKP1-8]+(?:/[rnbqkpRNBQKP1-8]+)*", raw):
            p = cand.split("/")
            if len(p) == tile["rows"]:
                parts = p
                break
        if parts is None:
            continue
        left = ord(tile["left_file"]) - 97
        ok = True
        for i, p in enumerate(parts):
            cells = expand_row(p)
            if len(cells) != tile["cols"]:
                ok = False
                break
            rank = tile["top_rank"] - i
            row = 8 - rank
            for j, c in enumerate(cells):
                grid[row][left + j] = c
                filled[row][left + j] = True
        if ok:
            used += 1

    # cells no tile covered fall back to the full-board answer (if it parsed)
    fb_grid = None
    if fallback and len(fallback.split("/")) == 8:
        fb_grid = [expand_row(r) for r in fallback.split("/")]
    out = []
    for r in range(8):
        cells = []
        for c in range(8):
            if filled[r][c]:
                cells.append(grid[r][c])
            elif fb_grid is not None and len(fb_grid[r]) > c:
                cells.append(fb_grid[r][c])
            else:
                cells.append(".")
        out.append(compress_row(cells))
    return "/".join(out), used


# ---------------------------------------------------------------- recognition
@dataclass
class Recognition:
    fen: str
    board: chess.Board
    turn: str
    confidence: float
    method: str
    warnings: list[str] = field(default_factory=list)
    raw: dict = field(default_factory=dict)
    board_score: float = 0.0
    bbox: list[int] | None = None
    flipped: bool = False   # the board on screen is rotated 180 (black at the bottom)
    turn_known: bool = False  # the side to move was read from the image (highlight), not guessed
    last_move: str | None = None  # the move the site's highlight shows (uci from+to), if read


def recognize(img_bgr: np.ndarray, vision: BaseVision, tiles: int = 2,
              bbox: tuple[int, int, int, int] | None = None, turn: str | None = None,
              castling: str = "-", ep: str = "-", max_retries: int = 2,
              log=print, warped: np.ndarray | None = None, board_score: float | None = None,
              bbox_coords: list[int] | None = None) -> Recognition:
    """Read the position from an image.

    `warped` lets a caller (live mode) pass an already straightened 800x800 board and skip
    detection; `board_score`/`bbox_coords` then describe it.
    """
    warnings: list[str] = []
    if warped is None:
        det = cv_board.find_board(img_bgr, bbox)
        warped = det["warped"]
        board_score = det["score"]
        bbox_coords = [int(x) for x in det["quad"].reshape(-1).tolist()]
    warnings_detect = []
    if board_score is not None and board_score < 0.90:
        warnings_detect.append(
            f"board geometry confidence is low ({board_score:.2f}); pass --bbox manually if the result looks wrong")

    # 1) full-board pass: gives turn + a complete fallback placement
    full = vision.ask_json(SYSTEM, FULL_PROMPT, warped)
    full_cands = fen_utils.extract_fen_candidates(json.dumps(full, ensure_ascii=False))
    full_placement = full_cands[0] if full_cands else None
    vlm_turn = full.get("turn") if isinstance(full, dict) else None
    confidence = float(full.get("confidence", 0.0) or 0.0) if isinstance(full, dict) else 0.0
    if isinstance(full, dict) and isinstance(full.get("notes"), list):
        warnings.extend(str(n) for n in full["notes"] if n)   # e.g. "no white king found: square e1 - assuming the king is there"
    turn_known = bool(turn in ("w", "b") or vlm_turn in ("w", "b"))
    turn = turn or (vlm_turn if vlm_turn in ("w", "b") else "w")
    if turn == "w" and vlm_turn is None:
        warnings.append("side to move not visible in the image; assumed white (override with --turn)")

    method = "vlm-full"
    placement = full_placement or ""

    # 2) tiled passes: much more accurate than one shot on 64 squares
    if tiles > 1:
        tlist = cv_board.make_tiles(warped, tiles)
        replies = []
        for t in tlist:
            prompt = TILE_PROMPT.format(rows=t["rows"], cols=t["cols"], top=t["top_rank"],
                                        bottom=t["bottom_rank"], left=t["left_file"], right=t["right_file"])
            replies.append(vision.ask_json(SYSTEM, prompt, t["image"]))
        merged, used = tiles_to_placement(tlist, replies, fallback=full_placement)
        if used == len(tlist):
            placement, method = merged, f"vlm-tiled-{tiles}x{tiles}"
        elif used > 0:
            placement = merged
            method = f"vlm-tiled-{tiles}x{tiles}-partial"
            warnings.append(f"only {used}/{len(tlist)} tiles parsed; missing ranks taken from the full-board pass")
        else:
            warnings.append("tile answers unusable; using full-board pass only")

    # 3) validate
    board, problems = fen_utils.validate(placement, turn, castling, ep)

    # 4) self-correction loop: show the model its mistake
    attempt = 0
    while board is None and attempt < max_retries:
        attempt += 1
        log(f"  [validate] attempt {attempt}: {'; '.join(problems)[:200]}")
        msg = CORRECT_PROMPT.format(error="; ".join(problems), fen=placement)
        rep = vision.ask_json(SYSTEM, msg, warped)
        cands = fen_utils.extract_fen_candidates(json.dumps(rep, ensure_ascii=False))
        if not cands:
            continue
        placement = cands[0]
        t = rep.get("turn") if isinstance(rep, dict) else None
        if turn is None and t in ("w", "b"):
            turn = t
        board, problems = fen_utils.validate(placement, turn, castling, ep)
        if board is not None:
            method += "+selfcorrect"

    # 5) deterministic repair as a last resort
    if board is None:
        board, fixes = fen_utils.repair(placement, turn)
        if board is not None:
            method += "+repair"
            warnings.extend(f"repaired: {f}" for f in fixes)
            placement = board.board_fen()
            turn = "w" if board.turn else "b"
        else:
            raise ValueError(f"could not obtain a valid position from the image: {'; '.join(problems)}")

    return Recognition(fen=board.fen(), board=board, turn=turn, confidence=confidence,
                       method=method, warnings=warnings_detect + warnings,
                       raw={"full": full, "placement": placement},
                       board_score=float(board_score or 0.0),
                       bbox=bbox_coords,
                       flipped=bool(getattr(vision, "last_flipped", False)),
                       turn_known=turn_known,
                       last_move=(lambda lm: lm if isinstance(lm, str) and len(lm) >= 4 else None)(
                           getattr(vision, "last_move", None)))


# ---------------------------------------------------------------- analysis
def pv_to_san(board: chess.Board, pv_uci: list[str], limit: int = 12) -> list[str]:
    b = board.copy()
    out = []
    for uci in pv_uci[:limit]:
        try:
            mv = chess.Move.from_uci(uci)
        except ValueError:
            break
        if mv not in b.legal_moves:
            break
        out.append(b.san(mv))
        b.push(mv)
    return out


def analyze(rec: Recognition, sf: Stockfish, movetime_ms: int = 2000, depth: int | None = None,
            multipv: int = 3) -> dict:
    raw = sf.analyze(rec.fen, depth=depth, movetime_ms=None if depth else movetime_ms, multipv=multipv)
    lines = []
    for i, l in enumerate(raw["lines"], 1):
        kind, val = score_to_white(l, rec.turn)
        uci = l["pv"][0] if l["pv"] else None
        san = None
        if uci:
            try:
                san = rec.board.san(chess.Move.from_uci(uci))
            except Exception:
                san = None
        lines.append({
            "multipv": l.get("multipv", i),
            "move_uci": uci,
            "move_san": san,
            "eval_white": format_score(kind, val),
            "eval_kind": kind,
            "eval_value": val,
            "depth": l.get("depth"),
            "nodes": l.get("nodes"),
            "pv_uci": l["pv"],
            "pv_san": pv_to_san(rec.board, l["pv"]),
        })
    best = lines[0] if lines else None
    return {
        "bestmove_uci": raw["bestmove"],
        "bestmove_san": best["move_san"] if best else None,
        "lines": lines,
        "depth": raw["depth"],
        "nodes": raw["nodes"],
        "elapsed_s": raw["elapsed_s"],
        "engine_side_to_move": rec.turn,
    }


# ---------------------------------------------------------------- orchestration
def run(image_path: str, vision: BaseVision, sf_path: str, out_prefix: str | None = None,
        tiles: int = 2, bbox=None, turn: str | None = None, castling: str = "-", ep: str = "-",
        movetime_ms: int = 2000, depth: int | None = None, multipv: int = 3,
        threads: int = 2, hash_mb: int = 64, annotate_path: str | None = None,
        log=print) -> dict:
    t0 = time.time()
    img = cv_board.imread(image_path)
    if img is None:
        raise FileNotFoundError(image_path)

    log(f"[1/4] recognising position with {type(vision).__name__} (tiles={tiles}) ...")
    rec = recognize(img, vision, tiles=tiles, bbox=bbox, turn=turn, castling=castling, ep=ep, log=log)
    log(f"      FEN: {rec.fen}")
    log(f"      method={rec.method}  confidence={rec.confidence:.2f}  board_score={rec.board_score:.2f}")
    for w in rec.warnings:
        log(f"      ! {w}")

    log(f"[2/4] starting Stockfish ({sf_path}) ...")
    with Stockfish(sf_path, threads=threads, hash_mb=hash_mb) as sf:
        log(f"[3/4] analysing (movetime={movetime_ms}ms, multipv={multipv}) ...")
        analysis = analyze(rec, sf, movetime_ms=movetime_ms, depth=depth, multipv=multipv)

    log(f"      best: {analysis['bestmove_san']} ({analysis['bestmove_uci']})  "
        f"eval(white)={analysis['lines'][0]['eval_white'] if analysis['lines'] else '?'}  "
        f"depth={analysis['depth']}  nodes={analysis['nodes']}")

    result = {
        "image": image_path,
        "fen": rec.fen,
        "placement": rec.board.board_fen(),
        "turn": rec.turn,
        "recognition": {
            "method": rec.method,
            "confidence": rec.confidence,
            "board_geometry_score": round(rec.board_score, 3),
            "bbox": rec.bbox,
            "warnings": rec.warnings,
        },
        "analysis": analysis,
        "timings_s": {"recognize": None, "total": None},
    }

    log("[4/4] writing outputs ...")
    if out_prefix:
        with open(f"{out_prefix}.json", "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        # render what the model "saw" so a human can verify it in one glance
        from .render import render_board
        render_board(rec.board).save(f"{out_prefix}_recognized.png")

    if annotate_path:
        from .render import annotate, render_board
        img_board = render_board(rec.board)
        arrows = []
        colors = [(46, 160, 67), (30, 110, 220), (150, 150, 150)]
        for i, l in enumerate(analysis["lines"]):
            if l["move_uci"]:
                arrows.append((l["move_uci"], l["move_san"] or "", colors[min(i, 2)]))
        label = f"best: {analysis['bestmove_san']}  eval {analysis['lines'][0]['eval_white'] if analysis['lines'] else ''}"
        annotate(img_board, rec.board, arrows, label=label).save(annotate_path)

    result["timings_s"] = {"recognize": None, "total": round(time.time() - t0, 2)}
    return result
