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
import threading
import time

from boardvlm import cv_board, live, think, tray as tray_mod, updater
from boardvlm.hotkeys import GlobalHotkey, make_watcher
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


def finish_process(code: int = 0) -> None:
    """Flush the log and leave NOW.

    Daemon threads (screen capture, Stockfish, the Tk loop, the tray) must not keep the
    process alive: the self-update swap only happens after chessvlm-live.exe is gone, and a
    window that never dies was the reason the update stayed on disk (v3.7.1).
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:  # noqa: BLE001
            pass
    os._exit(code)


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
    p.add_argument("--max-depth", type=int, default=28,
                   help="stop the search at this depth (default 28, 0 = search forever). "
                        "v3.19: go infinite kept the CPU at 200-400%% for the whole game; "
                        "depth 20 is reached in about a second and then the engine idles "
                        "at 0%% until the next position")
    p.add_argument("--idle-poll", dest="idle_poll", action="store_true", default=True,
                   help="slow the polling down while the board is unchanged (default on: "
                        "20 -> 35 -> 60 ms; the first change snaps it back to 20 ms)")
    p.add_argument("--no-idle-poll", dest="idle_poll", action="store_false",
                   help="poll at --poll ms all the time (the old behaviour)")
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
    p.add_argument("--bind-autoplay", default="a",
                   help="global key: press -> the mouse starts making every move by itself "
                        "(press again -> off). Default 'a'; 'off' = no key. A bare letter is "
                        "polled, not registered, so it keeps typing in other windows.")
    p.add_argument("--premove", dest="premove", action="store_true", default=True,
                   help="with auto-play: put a premove on the board while the opponent thinks "
                        "(a mate at once, else the safest move). On by default.")
    p.add_argument("--no-premove", dest="premove", action="store_false",
                   help="never premove: only play on your own turn")
    p.add_argument("--premove-slack", type=int, default=60,
                   help="how many centipawns a safe premove may cost in the worst line over "
                        "EVERY answer of his (default 60)")
    p.add_argument("--premove-verify", dest="premove_verify", action="store_true", default=True,
                   help="confirm every premove with Stockfish before dragging it (default: on; "
                        "the static scan cannot see a fork, a pin or a mate net)")
    p.add_argument("--no-premove-verify", dest="premove_verify", action="store_false",
                   help="premove on the static scan alone (the v3.12 behaviour)")
    p.add_argument("--premove-verify-depth", type=int, default=10,
                   help="depth of the premove confirmation search (default 10, ~15 ms a call)")
    p.add_argument("--puzzle", choices=["auto", "on", "off"], default="auto",
                   help="puzzle mode: auto = detect a puzzle (the board jumped to a new "
                        "position with you to move), on = always, off = never. In puzzle mode "
                        "there are no premoves - the reply of the puzzle is awaited")
    p.add_argument("--puzzle-next", default="",
                   help="screen point x,y of the site's Next button (rochess / Roblox). "
                        "v3.20: leave it empty - the blue button is found on the screen by "
                        "itself; a given point still wins. chess.com and lichess load the next "
                        "puzzle by themselves (nothing is clicked there)")
    p.add_argument("--puzzle-idle-ms", type=int, default=2500,
                   help="how long a puzzle may stay silent after your move before the Next "
                        "point is clicked (default 2500 ms)")
    p.add_argument("--puzzle-click-ms", type=int, default=1500,
                   help="pause between two clicks on the Next point (default 1500 ms)")
    p.add_argument("--puzzle-wait-ms", type=int, default=800,
                   help="in a puzzle: wait this long for the site's own move (its opening "
                        "move / its reply after ours) before our move is played (default 800 ms)")
    p.add_argument("--no-promo-drag", dest="promo_drag", action="store_false", default=True,
                   help="do not drag a pawn to the last rank to promote: the move is only "
                        "shown by the arrow (v3.17 behaviour)")
    p.add_argument("--auto-budget-ms", type=int, default=120,
                   help="auto-play thinks at most this long before it drags the best move it "
                        "has (default 120 ms; no waiting for --play-depth)")
    p.add_argument("--play-retry-ms", type=int, default=800,
                   help="pause before a repeated drag of the same move (grows with the attempt, "
                        "default 800 ms; the retry budget is 5 attempts, restored after 6 s)")
    p.add_argument("--hide-arrows", action="store_true",
                   help="start with the hint arrows hidden")
    # ---- v3.27: разметка ходов, PGN по клавише, «своя партия» --------------------
    p.add_argument("--marks", dest="marks", action="store_true", default=True,
                   help="v3.27: знaчки ходов как на chess.com (по умолчанию ВКЛ)")
    p.add_argument("--no-marks", dest="marks", action="store_false",
                   help="v3.27: выключить значки ходов")
    p.add_argument("--bind-pgn", default="F9",
                   help="v3.27: горячая клавиша «сохранить партию в PGN» (default F9, '' = off)")
    p.add_argument("--bind-panic", default="ctrl+alt+x",
                   help="v4.0.0: panic hotkey — hide the overlay, release the mouse, stop autoplay")
    p.add_argument("--launcher", choices=["on", "off"], default="on",
                   help="v3.27: лаунчер при старте (Play / Разбор партии / настройки); "
                        "off = сразу оверлей")
    p.add_argument("--game-detect", choices=["on", "off"], default="on",
                   help="v3.27: не цеплять чужие доски (видео/анализ): оценка и значки только "
                        "в своей партии (default on)")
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
    p.add_argument("--threads", type=int, default=None,
                   help="Stockfish threads (default: 2, or up to 4 on a bigger CPU)")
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
    # --- v3.7.1: a way out of the overlay (it has no window frame, Esc can never reach it) ---
    p.add_argument("--tray", choices=["on", "off"], default="on",
                   help="on (default) = notification-area icon: click it -> Exit closes the program")
    p.add_argument("--exit-hotkey", default="ctrl+alt+q",
                   help="global key that closes the program (Windows, '' = off)")
    a = p.parse_args()
    if not a.threads:
        # v3.9: a search on 4 threads reaches depth 12 sooner than on 2
        a.threads = max(2, min(4, os.cpu_count() or 2))
    think.set_lang(getattr(a, "lang", "en"))

    # ---- v3.27: лаунчер — тёмная тема, галочки, Game Review ---------------------------
    st: dict = {}
    if a.launcher == "on" and not a.once and not a.diagnose and not a.update_now:
        try:
            try:
                from boardvlm import launcher_r1 as LF
                LFOK = True
            except Exception:  # noqa: BLE001
                from boardvlm import launcher_full as LF
                LFOK = False
            hint = None
            try:
                hint = find_engine(a.engine)
            except Exception:  # noqa: BLE001
                hint = None
            lf = (LF.LauncherR1(VERSION, sf_path=hint, log=print) if LFOK
                  else LF.LauncherFull(sf_path=hint, log=print))
            choice = lf.show()
            st = dict(lf.st)
            if choice != "play":
                return 0
        except Exception as e:  # noqa: BLE001 - лаунчер не должен мешать запуску
            print(f"[launcher] {e}", flush=True)
    if not st:
        try:
            from boardvlm import settings as ST
            st = ST.load()
        except Exception:  # noqa: BLE001
            st = {}
    if st and not a.once and not a.diagnose:
        # настройки из лаунчера применяются к сессии (всё включено, кроме autoplay)
        try:
            if int(st.get("max_depth") or 0) > 0:
                a.max_depth = int(st["max_depth"])
            a.marks = bool(st.get("move_marks", a.marks))
            a.eval_bar = str(st.get("eval_bar") or a.eval_bar)
            a.puzzle = str(st.get("puzzle") or a.puzzle)
            if st.get("bind_pgn"):
                a.bind_pgn = str(st["bind_pgn"])
            a.game_detect = "on" if st.get("game_detect", True) else "off"
            if st.get("autoplay"):
                a.play = True
        except Exception as e:  # noqa: BLE001
            print(f"[settings] {e}", flush=True)

    # --- v3.6: --update-now is a standalone command, no engine/screen needed ---
    if a.update_now:
        res = updater.auto_update(VERSION, repo=a.repo, force=True, restart=a.update_restart, log=print)
        st = res.get("status")
        print(f"[update] {st}" + (f" -> {res.get('version')}" if res.get("version") else ""))
        return 0 if st in ("up_to_date", "scheduled", "staged") else 1
    # --- v3.7.1: the previous run unpacked an update but could not swap it in (the app was
    # killed in Task Manager, the .bat died...): do it now - the .bat waits for THIS pid,
    # the app exits at once, the folders are swapped and the new version starts ------------
    if a.update_check == "on" and not a.once and not a.diagnose and a.backend != "mock":
        pend = updater.apply_pending(VERSION, wait_pid=os.getpid(), restart=True)
        if pend:
            print(f"[update] staged version {pend.get('version') or '?'} found - installing it now",
                  flush=True)
            finish_process(0)

    update_thread = None
    if a.update_check == "on" and not a.once and not a.diagnose and a.backend != "mock":
        # apply_now=False: the new version is unpacked in the background, the swap is started
        # by this process on the way out (see the finally block below)
        update_thread = updater.start_update_thread(VERSION, repo=a.repo, restart=a.update_restart,
                                                    log=print, apply_now=False)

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
    # v3.11: the autoplay bind ('a') drags the moves too, so it needs the mouse even when
    # --play was not passed
    _bind = str(a.bind_autoplay or "").strip().lower()
    want_mouse = play_mode or _bind not in ("", "off", "none", "no", "0")
    play_mouse = live.make_mouse(dry_run=a.play_dry_run) if want_mouse else None
    if play_mode and play_mouse is None:
        print("[error] auto-play needs Windows (or pyautogui); --play-dry-run only prints the moves",
              file=sys.stderr)
        return 2
    if not play_mode and want_mouse and play_mouse is None:
        print("[warn] no mouse backend (Windows or pyautogui): the autoplay key will do nothing",
              file=sys.stderr)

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
        opponent_arrows=a.opponent_arrows, min_depth=a.min_depth, max_depth=a.max_depth,
        idle_poll=a.idle_poll,
        play=play_mode, play_depth=a.play_depth, play_delay_ms=a.play_delay,
        play_mouse=play_mouse, play_dry_run=a.play_dry_run,
        premove=a.premove, premove_slack_cp=a.premove_slack,
        verify_premoves=a.premove_verify, premove_verify_depth=a.premove_verify_depth,
        puzzle_mode=a.puzzle, puzzle_next=a.puzzle_next, puzzle_idle_ms=a.puzzle_idle_ms,
        puzzle_click_ms=a.puzzle_click_ms, puzzle_wait_ms=a.puzzle_wait_ms,
        promo_drag=a.promo_drag,
        auto_budget_ms=a.auto_budget_ms, play_retry_ms=a.play_retry_ms,
        think=not a.no_think,
        arrow_scale=a.arrow_scale, eval_bar=a.eval_bar,
        hide_arrows=a.hide_arrows,
        move_marks=a.marks, game_detect=(a.game_detect == "on"),
        overlay_style={k: v for k, v in (st or {}).items() if k in (
            "arrow_colour", "arrow_thickness", "arrow_opacity", "knight_l",
            "overlay_glow", "show_bar", "show_icons")},
        bot=a.bot, policy=policy,
        human_guard=(a.human_guard != "off"), human_guard_depth=a.human_guard_depth,
    )

    # v3.3: the hotkey is registered by this process itself (no launcher); one drag per press
    hotkey = None
    pgn_key = None
    panic_key = None
    autoplay_key = None
    if not a.once and not a.diagnose:
        try:
            hotkey = GlobalHotkey(a.bind_play, session.request_move, log=print)
            if hotkey.start():
                session.hotkey = hotkey
        except Exception as e:  # noqa: BLE001
            print(f"[bind] {e}", flush=True)
        # v3.27: одна клавиша — и партия сохранена в PGN
        try:
            pgn_key = GlobalHotkey(a.bind_pgn, session.export_pgn, log=print) if a.bind_pgn else None
            if pgn_key is not None and not pgn_key.start():
                pgn_key = None
        except Exception as e:  # noqa: BLE001
            print(f"[bind] {e}", flush=True)
            pgn_key = None
        # v4.0.0: panic hotkey — failsafe stop
        panic_key = None
        try:
            panic_key = (GlobalHotkey(a.bind_panic, session.panic_stop, log=print)
                         if a.bind_panic else None)
            if panic_key is not None and not panic_key.start():
                panic_key = None
        except Exception as e:  # noqa: BLE001
            print(f"[bind] {e}", flush=True)
            panic_key = None
        # v3.11: the autoplay bind - one press and the mouse makes every move by itself
        try:
            autoplay_key = make_watcher(a.bind_autoplay, session.toggle_autoplay, log=print)
            if autoplay_key.start():
                session.autoplay_key = autoplay_key
            else:
                autoplay_key = None
        except Exception as e:  # noqa: BLE001
            print(f"[bind] {e}", flush=True)

    # --- v3.7.1: getting OUT of the app ------------------------------------------------
    # The overlay is frameless and click-through, so it never gets keyboard focus and Esc
    # cannot reach it: the only way out used to be Task Manager.  Now: the tray icon (click ->
    # Exit) and a global key (Ctrl+Alt+Q).
    tray = None
    exit_hotkey = None
    if not a.once and not a.diagnose:

        def request_quit(*_a) -> None:
            """Works from any thread: the Tk loop notices the flag on its next tick."""
            if isinstance(overlay, live.TkOverlay):
                overlay.request_quit()
            else:
                session.done = True

        def check_updates_now() -> None:
            """'Check for updates' in the tray menu: ask GitHub right now, in the background."""
            def work() -> None:
                res = updater.auto_update(VERSION, repo=a.repo, force=True,
                                          restart=a.update_restart, log=print, apply_now=False)
                st = res.get("status")
                if st == "up_to_date":
                    msg = f"You are on the latest version ({VERSION})"
                elif st in ("staged", "scheduled"):
                    msg = (f"Version {res.get('version')} is downloaded - it installs when you "
                           f"exit the app (tray icon -> Exit)")
                else:
                    msg = f"Update check failed: {res.get('error') or st}"
                print(f"[update] {msg}", flush=True)
                if tray is not None:
                    tray.notify(msg)
            if update_thread is not None and update_thread.is_alive():
                print("[update] a check is already running", flush=True)
                return
            threading.Thread(target=work, daemon=True, name="chessvlm-update-now").start()

        if a.tray == "on":
            log_path = updater.state_dir() / "chessvlm.log"
            folder = updater.default_install_dir() or os.path.dirname(os.path.abspath(live.__file__))
            tray = tray_mod.TrayIcon(
                VERSION, on_exit=request_quit, on_check_update=check_updates_now,
                on_open_log=lambda: tray_mod.open_path(log_path, log=print),
                on_open_folder=lambda: tray_mod.open_path(folder, log=print),
                log=print)
            tray.start()

        if a.exit_hotkey:
            try:
                exit_hotkey = GlobalHotkey(a.exit_hotkey, request_quit, log=print)
                if not exit_hotkey.start():
                    exit_hotkey = None
            except Exception as e:  # noqa: BLE001
                print(f"[bind] exit hotkey: {e}", flush=True)
                exit_hotkey = None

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
    print("  the search stops at depth %s (0 = never); the board is polled at %d ms, %s" % (
        a.max_depth if a.max_depth else "unlimited", a.poll,
        "slower while it does not change (--no-idle-poll: fixed rate)" if a.idle_poll
        else "at a fixed rate"))
    print("  arrow size: %.2f of the old look; thin eval bar: %s; drawn-arrow review: removed (v3.3)" % (
        a.arrow_scale, a.eval_bar))
    if hotkey is not None and getattr(hotkey, "active", False):
        print("  hotkey %s: press -> the mouse drags the best move once; press again -> the next move" % a.bind_play)
    if pgn_key is not None and getattr(pgn_key, "active", False):
        print("  hotkey %s: press -> save the game to a PGN file (pgn/ folder)" % a.bind_pgn)
    if autoplay_key is not None and getattr(autoplay_key, "active", False):
        print("  autoplay %s: press -> the mouse starts making every move by itself; press again -> off"
              % a.bind_autoplay)
        if play_mouse is not None:
            print("  premoves: %s (a mate at once, else the safest move, checked against "
                  "every answer of his%s)"
                  % ("ON" if a.premove else "off",
                     ", confirmed by Stockfish" if (a.premove and a.premove_verify) else ""))
            print("  puzzles: %s%s; promotion: %s" % (
                a.puzzle, (" (Next button at %s)" % a.puzzle_next) if a.puzzle_next else "",
                "the pawn is dragged to the last rank" if a.promo_drag else "arrow only"))
    if play_mode:
        print("  AUTO-PLAY: " + ("dry-run (the mouse is not moved)" if a.play_dry_run else
                                 "the mouse will drag the best move on your turn") +
              f"  (depth {a.play_depth}, delay {a.play_delay} ms)")
    print("  quit: tray icon (click it -> Exit)" +
          (f" or the global key {a.exit_hotkey}" if exit_hotkey is not None else ""))
    print(f"  backend={a.backend} model={a.model if a.backend != 'cnn' else 'cnn'} tiles={a.tiles} movetime={a.movetime or 'infinite'} "
          f"num_ctx={a.num_ctx} keep_alive={a.keep_alive} img_size={a.img_size} "
          f"local_moves={a.local_moves} overlay={type(overlay).__name__}")

    # the background update thread reports here: as soon as the new version is unpacked the
    # tray tells the user that closing the app will install it
    notified = [False]

    def _poll_update() -> None:
        if notified[0] or update_thread is None:
            return
        r = update_thread.result
        if not r or r.get("status") not in ("staged", "scheduled"):
            return
        notified[0] = True
        msg = (f"Version {r.get('version')} is downloaded - it installs when you exit the app "
               f"(tray icon -> Exit)")
        print(f"[update] {msg}", flush=True)
        if tray is not None:
            tray.notify(msg)

    if isinstance(overlay, live.TkOverlay):
        overlay.tick_hook = _poll_update

    # v3.9: 1 ms timer resolution - the 20 ms poll really is 20 ms (not 31 ms)
    live.begin_high_res_timer()
    try:
        if isinstance(overlay, live.TkOverlay):
            overlay.attach(session)
            overlay.start()
        else:
            session.run()
    finally:
        # --- shutdown: stop the moving parts, install a pending update, leave for good ----
        try:
            session.close()
        except Exception:  # noqa: BLE001
            pass
        live.end_high_res_timer()
        for obj in (hotkey, pgn_key, autoplay_key, exit_hotkey, panic_key):
            if obj is not None:
                try:
                    obj.stop()
                except Exception:  # noqa: BLE001
                    pass
        if tray is not None:
            tray.stop()
        if update_thread is not None:
            update_thread.finish()
        # unpacked during this run but not applied yet: the .bat waits for our PID and we exit
        # at once, so the folders are swapped and the new version starts by itself
        if a.update_check == "on" and not a.once and not a.diagnose:
            pend = updater.apply_pending(VERSION, wait_pid=os.getpid(), restart=True)
            if pend:
                print(f"[update] installing {pend.get('version') or '?'} and restarting", flush=True)
        finish_process(0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
