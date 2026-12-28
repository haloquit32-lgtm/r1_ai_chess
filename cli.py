#!/usr/bin/env python3
"""Chess position reader + Stockfish analyser.

Examples:
  # default: local CNN reader (no server, ~0.05 s for the whole screenshot)
  python cli.py screenshot.png --png out.png

  # local Qwen3-VL via Ollama (Windows PowerShell or bash, same command)
  python cli.py screenshot.png --backend ollama --model qwen3-vl:8b --movetime 2000

  # any OpenAI-compatible endpoint (llama.cpp server, vLLM, DashScope...)
  python cli.py screenshot.png --backend openai --base-url http://localhost:8080/v1 --model qwen3-vl-8b-instruct

  # offline smoke test, no VLM needed
  python cli.py screenshot.png --backend mock --mock-fen "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"

Stockfish is located automatically: bin/stockfish/stockfish-*.exe (Windows),
bin/stockfish/stockfish-ubuntu-* (Linux), bin/stockfish/stockfish-macos-* (macOS),
or `stockfish` on PATH. Override with --engine.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys

from boardvlm.pipeline import run
from boardvlm.cnn_vision import CnnVision
from boardvlm.vision import MockVision, OllamaVision, OpenAIVision

HERE = os.path.dirname(os.path.abspath(__file__))

# Per platform, best build first. The current platform's list comes first in the search order,
# so a Windows .exe lying next to a Linux binary is never picked on Linux (and vice versa).
WIN_ENGINES = [
    "stockfish-windows-x86-64-avx2.exe",
    "stockfish-windows-x86-64-avx512.exe",
    "stockfish-windows-x86-64-bmi2.exe",
    "stockfish-windows-x86-64-sse41-popcnt.exe",
    "stockfish-windows-x86-64.exe",
]
LINUX_ENGINES = [
    "stockfish-ubuntu-x86-64-avx2",
    "stockfish-ubuntu-x86-64-avx512",
    "stockfish-ubuntu-x86-64-bmi2",
    "stockfish-ubuntu-x86-64-sse41-popcnt",
    "stockfish-ubuntu-x86-64",
]
MAC_ENGINES = [
    "stockfish-macos-m1-apple-silicon",
    "stockfish-macos-x86-64-avx2",
    "stockfish-macos-x86-64-bmi2",
    "stockfish-macos-x86-64-sse41-popcnt",
    "stockfish-macos-x86-64",
]


def platform_engine_order() -> list[str]:
    if sys.platform == "win32":
        return WIN_ENGINES + LINUX_ENGINES + MAC_ENGINES
    if sys.platform == "darwin":
        return MAC_ENGINES + LINUX_ENGINES + WIN_ENGINES
    return LINUX_ENGINES + WIN_ENGINES + MAC_ENGINES


ENGINE_CANDIDATES = platform_engine_order()

_NOT_AN_ENGINE = (".zip", ".tar", ".gz", ".7z", ".txt", ".md", ".cff", ".json", ".yml", ".yaml")


def _runnable_here(name: str) -> bool:
    low = name.lower()
    if low.endswith(_NOT_AN_ENGINE) or not low.startswith("stockfish"):
        return False
    if sys.platform == "win32":
        return low.endswith(".exe")
    return not low.endswith(".exe")


def find_engine(explicit: str | None = None) -> str | None:
    """Return a usable Stockfish path for this OS, or None if nothing was found."""
    if explicit:
        return explicit if os.path.isfile(explicit) else None

    env = os.environ.get("STOCKFISH")          # e.g. set STOCKFISH=C:\tools\stockfish.exe
    if env and os.path.isfile(env):
        return env

    bindir = os.path.join(HERE, "bin", "stockfish")
    for name in platform_engine_order():
        p = os.path.join(bindir, name)
        if os.path.isfile(p):
            return p

    # anything that looks like an engine binary for THIS OS in bin/stockfish (e.g. a custom build)
    if os.path.isdir(bindir):
        for name in sorted(os.listdir(bindir)):
            if _runnable_here(name):
                p = os.path.join(bindir, name)
                if os.path.isfile(p):
                    return p

    for cand in ("stockfish", "stockfish.exe"):
        w = shutil.which(cand)
        if w:
            return w
    return None


def engine_help() -> str:
    return (
        "[error] Stockfish binary not found.\n"
        "  Windows PowerShell (one shot):\n"
        "      powershell -ExecutionPolicy Bypass -File .\\setup_windows.ps1\n"
        "  or manually:\n"
        "      mkdir bin | Out-Null\n"
        "      Invoke-WebRequest -Uri https://github.com/official-stockfish/Stockfish/releases/download/sf_17.1/stockfish-windows-x86-64-avx2.zip -OutFile bin\\sf.zip\n"
        "      Expand-Archive bin\\sf.zip -DestinationPath bin -Force\n"
        "      # -> bin\\stockfish\\stockfish-windows-x86-64-avx2.exe\n"
        "  Linux/macOS:\n"
        "      mkdir -p bin && cd bin && curl -LO https://github.com/official-stockfish/Stockfish/releases/download/sf_17.1/stockfish-ubuntu-x86-64-avx2.tar && tar xf stockfish-ubuntu-x86-64-avx2.tar && cd ..\n"
        "  Or point at an existing engine:  --engine C:\\path\\to\\stockfish.exe"
    )


def parse_bbox(s: str | None):
    if not s:
        return None
    parts = [int(float(x)) for x in s.replace(" ", ",").split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("--bbox expects x0,y0,x1,y1")
    return tuple(parts)


def main() -> int:
    p = argparse.ArgumentParser(description="Read a chess position from a screenshot and analyse it with Stockfish")
    p.add_argument("image")
    p.add_argument("--engine", default=None,
                   help="path to a Stockfish binary (default: auto-find in bin/stockfish/ or on PATH)")
    p.add_argument("--backend", choices=["cnn", "ollama", "openai", "mock"], default="cnn",
                   help="cnn = local network trained on your theme (default, no server); "
                        "ollama/openai = VLM server; mock = tests")
    p.add_argument("--model", default="qwen3-vl:8b", help="ollama tag or model id on the OpenAI-compatible server")
    p.add_argument("--base-url", default=None, help="OpenAI-compatible base URL, e.g. http://localhost:8080/v1")
    p.add_argument("--api-key", default=None)
    p.add_argument("--tiles", type=int, default=None, choices=[1, 2, 4],
                   help="1=whole board, 2=four 4x4 quadrants, 4=sixteen 2x2 tiles "
                        "(VLM only; default 2 for VLM, 1 for the CNN)")
    p.add_argument("--bbox", default=None, help="manual board box x0,y0,x1,y1 (skips auto-detection)")
    p.add_argument("--turn", choices=["w", "b"], default=None, help="side to move (overrides the VLM's guess)")
    p.add_argument("--castling", default="-", help="castling rights, e.g. KQkq (not visible on a screenshot)")
    p.add_argument("--en-passant", default="-", help="en-passant square, e.g. e3")
    p.add_argument("--movetime", type=int, default=2000, help="ms per search")
    p.add_argument("--depth", type=int, default=None, help="fixed depth (overrides --movetime)")
    p.add_argument("--multipv", type=int, default=3)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--hash", type=int, default=64)
    p.add_argument("--out", default=None, help="prefix for out.json / out_recognized.png")
    p.add_argument("--png", default=None, help="save the annotated board image here")
    p.add_argument("--mock-fen", default=None, help="ground truth for --backend mock")
    p.add_argument("--debug-tiles", default=None, help="directory to dump the cropped board and tiles into")
    a = p.parse_args()
    if a.tiles is None:
        a.tiles = 1 if a.backend == "cnn" else 2

    if not os.path.isfile(a.image):
        print(f"[error] image not found: {a.image}\n"
              f"        put a screenshot next to cli.py and pass its name, or quote a full path:\n"
              f'        python cli.py "C:\\Users\\you\\Desktop\\shot.png" --backend ollama --model qwen3-vl:8b',
              file=sys.stderr)
        return 2

    engine = find_engine(a.engine)
    if engine is None:
        print(engine_help(), file=sys.stderr)
        return 2

    if a.backend == "cnn":
        try:
            vision = CnnVision()
        except Exception as e:  # noqa: BLE001
            print(f"[error] CNN backend unavailable: {e}", file=sys.stderr)
            return 2
    elif a.backend == "ollama":
        vision = OllamaVision(model=a.model, host=a.base_url)
    elif a.backend == "openai":
        if not a.base_url:
            p.error("--base-url is required for --backend openai")
        vision = OpenAIVision(model=a.model, base_url=a.base_url, api_key=a.api_key)
    else:
        if not a.mock_fen:
            p.error("--mock-fen is required for --backend mock")
        vision = MockVision(a.mock_fen)

    if a.debug_tiles:
        import cv2
        from boardvlm import cv_board
        os.makedirs(a.debug_tiles, exist_ok=True)
        img = cv_board.imread(a.image)
        det = cv_board.find_board(img, parse_bbox(a.bbox))
        cv_board.imwrite(os.path.join(a.debug_tiles, "board_warped.png"), det["warped"])
        cv_board.save_tiles(cv_board.make_tiles(det["warped"], max(1, a.tiles)), os.path.join(a.debug_tiles, "tiles"))
        print(f"dumped board + tiles to {a.debug_tiles}")

    try:
        res = run(
            a.image, vision, engine, out_prefix=a.out, tiles=a.tiles, bbox=parse_bbox(a.bbox),
            turn=a.turn, castling=a.castling, ep=a.en_passant, movetime_ms=a.movetime, depth=a.depth,
            multipv=a.multipv, threads=a.threads, hash_mb=a.hash, annotate_path=a.png,
        )
    except Exception as e:  # noqa: BLE001
        name = type(e).__name__
        if "Connection" in name or "Timeout" in name or "ConnectionError" in name:
            where = a.base_url or ("http://localhost:11434" if a.backend == "ollama" else "?")
            print(f"\n[error] cannot reach the vision backend at {where} ({name}).\n"
                  f"        Ollama:  ollama serve   (in another window)   then   ollama pull {a.model}\n"
                  f"        OpenAI-compatible: check --base-url, e.g. http://localhost:8080/v1", file=sys.stderr)
            return 2
        raise

    print("\n=== position ===")
    print(res["fen"])
    print("\n=== top lines (Stockfish, eval from White's side) ===")
    for l in res["analysis"]["lines"]:
        print(f"  {l['multipv']}. {l['move_san']:<6} {l['eval_white']:>7}  depth {l['depth']}   pv: {' '.join(l['pv_san'][:8])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
