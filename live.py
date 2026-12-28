#!/usr/bin/env python3
"""Live mode: watch the screen, let Stockfish think, draw the moves with arrows over the board.

  # default: local CNN reader (no server), transparent click-through overlay, Stockfish arrows
  python live.py

  # the old VLM reader still works if you want it
  python live.py --backend ollama --model qwen3-vl:8b

  # only a part of the screen (x0,y0,x1,y1) and faster recognition (single VLM call per move)
  python live.py --backend ollama --model qwen3-vl:8b --region 0,0,1280,800 --tiles 1

  # show the overlay as a normal OpenCV window instead (any OS)
  python live.py --backend ollama --model qwen3-vl:8b --overlay cv2

  # one frame, no loop: prints the analysis and saves an annotated PNG
  python live.py --backend ollama --model qwen3-vl:8b --once --png out.png

  # offline smoke test (no VLM): pretend the board is the given position
  python live.py --backend mock --mock-fen "<FEN>" --once --png out.png

Keys: Esc closes the overlay window; Ctrl+C in the console stops the loop.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

from boardvlm import cv_board, live, think, updater
from boardvlm.hotkeys import GlobalHotkey
from boardvlm.cnn_vision import CnnVision
from boardvlm.vision import MockVision, OllamaVision, OpenAIVision
from boardvlm.version import __version__ as VERSION

try:  # newer vision.py ships a backend health check; stay compatible with older copies
    from boardvlm.vision import check_backend
except ImportError:  # pragma: no cover
    def check_backend(vision, timeout: float = 3.0):
        return True, "backend check unavailable in this version"

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cli import engine_help, find_engine  # noqa: E402  (reuse engine discovery)


def dpi_aware() -> None:
    """On Windows make sure pixel coordinates match between mss and Tk (per-monitor DPI)."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


def parse_box(s: str | None):
    if not s:
        return None
    parts = [int(float(x)) for x in s.replace(" ", ",").split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("expected x0,y0,x1,y1")
    return tuple(parts)


class _Tee:
    """Write to several text streams at once (the console, if any, plus the log file)."""

    def __init__(self, *streams):
        self._streams = [s for s in streams if s is not None]

    def write(self, text):
        for st in self._streams:
            try:
                st.write(text)
                st.flush()
            except Exception:  # noqa: BLE001 - a broken stream must never crash the app
                pass
        return len(text)

    def flush(self):
        for st in self._streams:
            try:
                st.flush()
            except Exception:  # noqa: BLE001
                pass

    def isatty(self) -> bool:
        return False

    @property
    def encoding(self) -> str:
        return "utf-8"


def setup_streams() -> None:
    """The windowed exe has no console: mirror stdout/stderr into a log file.

    %LOCALAPPDATA%/ChessVLM/chessvlm.log (the folder of boardvlm.updater.state_dir) is
    rewritten on every start.  A normal `python live.py` run keeps the console output and
    writes no log file.
    """
    if not getattr(sys, "frozen", False):
        return
    log = None
    try:
        path = updater.state_dir() / "chessvlm.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        log = open(path, "w", encoding="utf-8", buffering=1)
    except Exception:  # noqa: BLE001
        log = None
    sys.stdout = _Tee(sys.stdout, log)
    sys.stderr = _Tee(sys.stderr, log)


def main() -> int:
    setup_streams()
    p = argparse.ArgumentParser(description="Live chess assistant: screen -> CNN -> Stockfish -> arrows")
    p.add_argument("--engine", default=None, help="Stockfish binary (default: auto-find in bin/stockfish/ or PATH)")
    p.add_argument("--backend", choices=["cnn", "ollama", "openai", "mock"], default="cnn",
                   help="cnn = local network trained on your theme (default, ~8 ms per board); "
                        "ollama/openai = VLM server; mock = tests")
    p.add_argument("--model", default="qwen3-vl:8b")
    p.add_argument("--base-url", default=None)
    p.add_argument("--api-key", default=None)
    p.add_argument("--mock-fen", default=None, help="ground truth for --backend mock")
    p.add_argument("--image", default=None,
                   help="watch an image FILE instead of the screen (re-read on every poll; handy for debugging)")
    p.add_argument("--region", default=None, help="screen area to watch: x0,y0,x1,y1 (default: primary monitor)")
    p.add_argument("--bbox", default=None, help="board box in SCREEN coordinates: x0,y0,x1,y1 (default: auto-detect)")
    p.add_argument("--overlay", choices=["auto", "tk", "cv2", "none"], default="auto",
                   help="tk = transparent always-on-top window (Windows); cv2 = normal window; none = console only")
    p.add_argument("--tiles", type=int, default=1, choices=[1, 2, 4],
                   help="VLM calls per move: 1 = whole board (fastest), 2 = 4 quadrants, 4 = 16 tiles (most accurate)")
    p.add_argument("--movetime", type=int, default=0,
                   help="ms to think per position; 0 = keep thinking until the board changes (live eval updates)")
    p.add_argument("--poll", type=int, default=20,
                   help="screen polling interval, ms (default 20: the move is noticed sooner)")
    p.add_argument("--change-threshold", type=float, default=0.01,
                   help="fraction of changed pixels that counts as a move (default 0.01)")
    p.add_argument("--human-guard", choices=["on", "off"], default="on",
                   help="human bot only: check the policy's candidates with a shallow Stockfish and "
                        "drop blunders, so the two arrows are two decent moves (default: on)")
    p.add_argument("--human-guard-depth", type=int, default=10,
                   help="human bot only: Stockfish depth of the blunder guard (default 10)")
    p.add_argument("--bot", choices=["stockfish", "human"], default="stockfish",
                   help="whose moves to show: stockfish (the engine) or human (our policy network trained "
                        "on 2300+ chess.com games; shows 2 human-like candidate moves to choose from)")
    p.add_argument("--multipv", type=int, default=1,
                   help="how many candidate moves to draw (1-3; default 1: only the best move)")
    p.add_argument("--min-depth", type=int, default=12,
                   help="show a move only after Stockfish reaches this depth (default 12: "
                        "the first arrow is already the right move)")
    p.add_argument("--side", choices=["w", "b"], default=None,
                   help="your colour: arrows for the opponent's move are drawn light blue and labelled "
                        "'opponent:' (default: auto - black when the board is flipped)")
    p.add_argument("--settle-ms", type=int, default=50,
                   help="a board change must stay on screen this long before it is analysed "
                        "(default 50 ms: no reaction while a piece is still being dragged)")
    p.add_argument("--arrow-settle-ms", type=int, default=0,
                   help="new arrows must stay this long before they replace the shown ones "
                        "(default 0: the best move is shown at once; 100-200 stops flicker)")
    p.add_argument("--play", action="store_true",
                   help="auto-play: when it is your turn, the mouse drags the best move "
                        "(presses the piece, drags it to the square, releases)")
    p.add_argument("--play-depth", type=int, default=12,
                   help="auto-play only after Stockfish reaches this depth (default 12)")
    p.add_argument("--play-delay", type=int, default=150,
                   help="ms to wait after the best move appears before dragging (default 150)")
    p.add_argument("--play-dry-run", action="store_true",
                   help="with --play: only print the move and its screen coordinates, "
                        "do not move the mouse")
    p.add_argument("--lang", choices=["en", "ru"], default="en",
                   help="deprecated: the app is English-only, the flag is ignored")
    p.add_argument("--no-think", action="store_true",
                   help="do not print the thought stream to the log (it is printed by default)")
    p.add_argument("--no-opponent-arrows", dest="opponent_arrows", action="store_false", default=True,
                   help="show nothing while it is the opponent's move (instead of his light-blue arrow)")
    p.add_argument("--arrow-scale", type=float, default=1.0,
                   help="arrow size relative to the reference look: 1.0 = reference size "
                        "(default), 0.7 = 70%% of it")
    p.add_argument("--eval-bar", choices=["auto", "left", "right", "off"], default="auto",
                   help="vertical evaluation bar left of the board with the score inside it: "
                        "auto/left/right all mean left, off = no bar (default: auto)")
    p.add_argument("--bind-play", default="F8",
                   help="global hotkey: drag the best move once per press (default F8; "
                        "'off' = no hotkey; e.g. ctrl+shift+p). Works on Windows.")
    p.add_argument("--hide-arrows", action="store_true",
                   help="start with the hint arrows hidden")
    p.add_argument("--turn", choices=["w", "b"], default=None, help="side to move on the FIRST frame")
    p.add_argument("--castling", default="-",
                   help="castling rights for the first frame, e.g. KQkq; '-' (default) = guess "
                        "them from the position (king and rook on their home squares)")
    p.add_argument("--en-passant", default="-")
    p.add_argument("--num-ctx", type=int, default=4096,
                   help="Ollama context window (default 4096; lower it on 8 GB GPUs if the model spills to CPU)")
    p.add_argument("--keep-alive", default="30m",
                   help="how long Ollama keeps the model loaded (default 30m; the reload is what makes the next answer slow)")
    p.add_argument("--img-size", type=int, default=0,
                   help="resize the board image to this many px before sending to Ollama (0 = off; 512 = fewer vision tokens, faster)")
    p.add_argument("--no-local", dest="local_moves", action="store_false", default=True,
                   help="disable the fast local move detection (always ask the VLM)")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--hash", type=int, default=64)
    p.add_argument("--wait", dest="wait", action="store_true", default=True,
                   help="if Ollama / the model is not ready, wait for it instead of exiting (default)")
    p.add_argument("--no-wait", dest="wait", action="store_false", help="exit immediately if the backend is not ready")
    p.add_argument("--diagnose", action="store_true",
                   help="grab ONE frame, report what the detector sees and save diag_screen.png / diag_board.png, then exit")
    p.add_argument("--once", action="store_true", help="analyse a single frame and exit")
    p.add_argument("--png", default=None, help="with --once: save the annotated frame here")
    p.add_argument("--timeout", type=int, default=180, help="with --once: give up after this many seconds")
    # --- v3.6: auto-update from GitHub Releases -------------------------------
    p.add_argument("--version", action="version", version=f"chess-vlm {VERSION}",
                   help="print the version and exit")
    p.add_argument("--repo", default=None,
                   help="GitHub repository for auto-update: owner/name (default: boardvlm/updater.py "
                        "DEFAULT_REPO or env CHESSVLM_UPDATE_REPO)")
    p.add_argument("--update-check", choices=["on", "off"], default="on",
                   help="on (default) = in live mode check GitHub in the background, download the new "
                        "version and swap it in when the app is closed; off = no update checks")
    p.add_argument("--update-restart", action="store_true",
                   help="after the swap on exit, start the new version again (default: no restart)")
    p.add_argument("--update-now", action="store_true",
                   help="check, download and stage an update right now, then exit (no live loop)")
    a = p.parse_args()
    think.set_lang(getattr(a, "lang", "en"))

    # --- v3.6: --update-now is a standalone command, no engine/screen needed ---
    if a.update_now:
        res = updater.auto_update(VERSION, repo=a.repo, force=True, restart=a.update_restart, log=print)
        st = res.get("status")
        print(f"[update] {st}" + (f" -> {res.get('version')}" if res.get("version") else ""))
        return 0 if st in ("up_to_date", "scheduled", "staged") else 1
    update_thread = None
    if a.update_check == "on" and not a.once and not a.diagnose and a.backend != "mock":
        update_thread = updater.start_update_thread(VERSION, repo=a.repo, restart=a.update_restart, log=print)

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
        vision = OllamaVision(model=a.model, host=a.base_url, num_ctx=a.num_ctx,
                              keep_alive=a.keep_alive, img_size=a.img_size)
    elif a.backend == "openai":
        if not a.base_url:
            p.error("--base-url is required for --backend openai")
        vision = OpenAIVision(model=a.model, base_url=a.base_url, api_key=a.api_key)
    else:
        if not a.mock_fen:
            p.error("--mock-fen is required for --backend mock")
        vision = MockVision(a.mock_fen)

    dpi_aware()
    region = parse_box(a.region)
    origin = (region[0], region[1]) if region else (0, 0)
    bbox = parse_box(a.bbox)
    bbox_region = None
    if bbox is not None:
        bbox_region = (bbox[0] - origin[0], bbox[1] - origin[1], bbox[2] - origin[0], bbox[3] - origin[1])

    if a.image:
        if not os.path.isfile(a.image):
            print(f"[error] image not found: {a.image}", file=sys.stderr)
            return 2
        grabber = live.FileGrabber(a.image)
        origin = (0, 0)
    else:
        try:
            grabber = live.make_grabber(region)
        except Exception as e:  # noqa: BLE001
            print(f"[error] screen capture unavailable: {e}\n"
                  f"        install mss (`pip install mss`), or watch an image file: --image shot.png",
                  file=sys.stderr)
            return 2

    if a.diagnose:
        frame = grabber.grab()
        if frame is None:
            print("[error] no frame captured", file=sys.stderr)
            return 2
        det = cv_board.find_board(frame, bbox_region)
        print(f"screen: {frame.shape[1]}x{frame.shape[0]} px   method={det['method']}   score={det['score']:.3f}")
        print("board quad (x0,y0,x1,y1,x2,y2,x3,y3):", [int(v) for v in det["quad"].reshape(-1)])
        cv_board.imwrite("diag_screen.png", frame)
        cv_board.imwrite("diag_board.png", det["warped"])
        print("saved diag_screen.png (what the program sees) and diag_board.png (the straightened board)")
        if det["score"] < 0.90:
            print("\n[!] board not found (score < 0.90): a window is covering the board? Move or minimise it,")
            print("    or pass --bbox x0,y0,x1,y1 (screen coordinates) and run --diagnose again.")
            return 1
        print("\n[ok] board found - live mode should work")
        return 0

    if a.once:
        overlay = live.NullOverlay(log=lambda *_: None)
    else:
        overlay = live.make_overlay(a.overlay)

    play_mode = bool(a.play or a.play_dry_run)
    play_mouse = live.make_mouse(dry_run=a.play_dry_run) if play_mode else None
    if play_mode and play_mouse is None:
        print("[error] auto-play needs Windows (or pyautogui); --play-dry-run only prints the moves",
              file=sys.stderr)
        return 2

    # --- is the vision backend actually alive? ---------------------------------
    ok, msg = check_backend(vision)
    if not ok:
        print("\n[!] " + msg + "\n", file=sys.stderr)
        if a.once or not a.wait or a.backend == "mock":
            print("    (hint: live mode can wait for Ollama itself - run it without --no-wait, "
                  "and start Ollama in another window)", file=sys.stderr)
            return 2
        print("waiting for Ollama to come up (Ctrl+C exits)...", flush=True)
        try:
            while True:
                time.sleep(3)
                ok, msg = check_backend(vision)
                if ok:
                    print(f"[ok] {msg}", flush=True)
                    break
        except KeyboardInterrupt:
            return 130
    else:
        print(f"[ok] {msg}", flush=True)

    if a.backend == "cnn" and not a.once and not a.diagnose:
        vision.warmup()
        print("[ok] CNN loaded (no server needed)", flush=True)

    if a.backend == "ollama" and not a.once and not a.diagnose:
        print("warming up the model (the first answer is the slowest)...", flush=True)
        t0 = time.time()
        vision.warmup()
        print(f"[ok] model is in memory ({time.time() - t0:.1f} s)", flush=True)

    # v3.4: human bot mode -- our policy network instead of Stockfish for the move choice
    policy = None
    multipv = a.multipv
    if a.bot == "human":
        from boardvlm.human_engine import HumanPolicy
        try:
            policy = HumanPolicy()
        except Exception as e:  # noqa: BLE001
            print(f"[error] human model unavailable: {e}", file=sys.stderr)
            return 2
        if multipv < 2:
            multipv = 2            # the human bot offers two moves to choose from
        print(f"[bot] human: {policy.path}  ({policy.meta.get('val_top1', '?')} top-1, "
              f"{policy.meta.get('val_top2', '?')} top-2 on held-out games); "
              f"blunder guard: {'on, depth ' + str(a.human_guard_depth) if a.human_guard != 'off' else 'off'}")

    session = live.LiveSession(
        grabber, vision, engine, bbox=bbox_region, tiles=a.tiles, multipv=multipv,
        movetime_ms=(a.movetime or None), poll_ms=a.poll, change_threshold=a.change_threshold,
        turn=a.turn, castling=a.castling, ep=a.en_passant, threads=a.threads, hash_mb=a.hash,
        overlay=overlay, origin=origin, local_moves=a.local_moves,
        settle_ms=a.settle_ms, arrow_settle_ms=a.arrow_settle_ms, my_side=a.side,
        opponent_arrows=a.opponent_arrows, min_depth=a.min_depth,
        play=play_mode, play_depth=a.play_depth, play_delay_ms=a.play_delay,
        play_mouse=play_mouse, play_dry_run=a.play_dry_run,
        think=not a.no_think,
        arrow_scale=a.arrow_scale, eval_bar=a.eval_bar,
        hide_arrows=a.hide_arrows,
        bot=a.bot, policy=policy,
        human_guard=(a.human_guard != "off"), human_guard_depth=a.human_guard_depth,
    )

    # v3.3: the hotkey is registered by this process itself (no launcher); one drag per press
    hotkey = None
    if not a.once and not a.diagnose:
        try:
            hotkey = GlobalHotkey(a.bind_play, session.request_move, log=print)
            if hotkey.start():
                session.hotkey = hotkey
        except Exception as e:  # noqa: BLE001
            print(f"[bind] {e}", flush=True)

    if a.once:
        st = session.run_once(timeout_s=a.timeout)
        print("\n=== position ===")
        print(st.get("fen"))
        print("turn:", st.get("turn"), "  best:", st.get("label"))
        print("arrows:", st.get("arrows"))
        if a.png and st.get("frame") is not None and st.get("quad") is not None:
            img = live.draw_move_boxes(st["frame"], st["quad"], st.get("boxes") or st["arrows_bgr"],
                                       flipped=bool(st.get("flipped")))
            cv_board.imwrite(a.png, img)
            print("saved", a.png)
        return 0 if st.get("fen") else 1

    print(f"chess-vlm live v{VERSION}  ({os.path.dirname(os.path.abspath(live.__file__))})")
    print("chess-vlm live: watching the screen. Esc closes the overlay, Ctrl+C stops.")
    print("  IMPORTANT: the terminal window must not cover the board - the program reads the screen.")
    try:
        _f = grabber.grab()
        _det = cv_board.find_board(_f, bbox_region)
        print(f"  [check] board on screen: score={_det['score']:.2f} ({_det['method']})")
        if _det["score"] < 0.90:
            print("  [check] BOARD NOT FOUND: a window covers it or the board is not in focus. "
                  "Move the window, or pass --bbox x0,y0,x1,y1 (screen coordinates).")
    except Exception as _e:  # noqa: BLE001
        print(f"  [check] could not check the screen: {_e}")
    print("  one big arrow = the best move (blue = your move, light blue = the opponent's move);")
    print("  the arrow is shown from depth %d and updates at once as the search deepens." % a.min_depth)
    print("  arrow size: %.2f of the old look; thin eval bar: %s; drawn-arrow review: removed (v3.3)" % (
        a.arrow_scale, a.eval_bar))
    if hotkey is not None and getattr(hotkey, "active", False):
        print("  hotkey %s: press -> the mouse drags the best move once; press again -> the next move" % a.bind_play)
    if play_mode:
        print("  AUTO-PLAY: " + ("dry-run (the mouse is not moved)" if a.play_dry_run else
                                 "the mouse will drag the best move on your turn") +
              f"  (depth {a.play_depth}, delay {a.play_delay} ms)")
    print(f"  backend={a.backend} model={a.model if a.backend != 'cnn' else 'cnn'} tiles={a.tiles} movetime={a.movetime or 'infinite'} "
          f"num_ctx={a.num_ctx} keep_alive={a.keep_alive} img_size={a.img_size} "
          f"local_moves={a.local_moves} overlay={type(overlay).__name__}")

    try:
        if isinstance(overlay, live.TkOverlay):
            overlay.attach(session)
            overlay.start()
        else:
            session.run()
    finally:
        if update_thread is not None:
            update_thread.finish()
    return 0


if __name__ == "__main__":
    sys.exit(main())
