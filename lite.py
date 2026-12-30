#!/usr/bin/env python3
"""chess-vlm lite: the evaluation bar and the best-move arrow. Nothing else.

  # default: screen -> CNN -> our own play network -> the bar and one arrow over the board
  python lite.py

  # auto-play: make my moves with the mouse, human-like timing and a human-like cursor
  python lite.py --play

  # only a part of the screen (x0,y0,x1,y1)
  python lite.py --region 0,0,1280,800

  # a normal OpenCV window instead of the transparent overlay (any OS)
  python lite.py --overlay cv2

  # one frame, no loop: print the position and the best move, save an annotated PNG
  python lite.py --once --png out.png
  python lite.py --once --region 100,50,1000,950 --png out.png

  # the version this build reports (the release tag is v<version>-lite)
  python lite.py --version

Keys: Esc closes the overlay window; Ctrl+C in the console stops the loop.
v3.21: no Stockfish at all - the move, the evaluation and the thinking time come from our own
`boardvlm.play_net` network.  No premoves, no puzzle mode, no site widgets, no hotkeys.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import chess  # noqa: E402
import cv2  # noqa: E402

from boardvlm.lite import (ARROW_HEX, ARROW_SCALE, BOARD_MIN_SCORE, LITE_VERSION,  # noqa: E402
                           SETTLE_MS, LiteBrain, LiteCv2Overlay, LiteGrabber, LiteSession,
                           LiteTracker, eval_bar_place, eval_share, format_score, hex_to_rgb,
                           make_lite_overlay, score_to_white)
from boardvlm.cnn_vision import CnnVision  # noqa: E402
from boardvlm import arrow_style, cv_board, human_mouse, synth  # noqa: E402
from boardvlm.play_net import PlayNet  # noqa: E402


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

    %LOCALAPPDATA%/ChessVLM/lite.log on Windows (the folder of the main build's log),
    ~/.chessvlm-lite/lite.log elsewhere.  A normal `python lite.py` run keeps the console
    output and writes no log file.
    """
    if not getattr(sys, "frozen", False):
        return
    log = None
    try:
        base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"))
        folder = os.path.join(base, "ChessVLM") if os.environ.get("LOCALAPPDATA") \
            else os.path.join(base, ".chessvlm-lite")
        os.makedirs(folder, exist_ok=True)
        log = open(os.path.join(folder, "lite.log"), "w", encoding="utf-8", buffering=1)
    except Exception:  # noqa: BLE001
        log = None
    sys.stdout = _Tee(sys.stdout, log)
    sys.stderr = _Tee(sys.stderr, log)


def parse_box(s: str | None):
    if not s:
        return None
    try:
        parts = [int(float(x)) for x in s.replace(" ", ",").split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError("expected x0,y0,x1,y1")
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("expected x0,y0,x1,y1")
    return tuple(parts)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="chess-vlm lite",
        description="The evaluation bar + the best-move arrow: screen -> CNN -> our play net.")
    p.add_argument("--region", type=parse_box, default=None,
                   help="only this part of the screen: x0,y0,x1,y1 (default: the whole screen)")
    p.add_argument("--overlay", choices=["auto", "tk", "cv2", "none"], default="auto",
                   help="auto = the transparent overlay on Windows, an OpenCV window elsewhere")
    p.add_argument("--weights", default=None,
                   help="path to the play network weights (default: boardvlm/data/play_net.npz)")
    p.add_argument("--play", action="store_true",
                   help="auto-play: make MY moves with the mouse - after the thinking time the "
                        "network predicts, along a human-like cursor path")
    p.add_argument("--play-time", type=float, default=1.0,
                   help="scale of the predicted thinking time (1.0 = as the network says)")
    p.add_argument("--play-seed", type=int, default=None,
                   help="seed of the human mouse/timing jitter (default: random)")
    p.add_argument("--play-dry-run", action="store_true",
                   help="with --play: log the drags instead of moving the real mouse")
    p.add_argument("--arrow-scale", type=float, default=ARROW_SCALE,
                   help="arrow size relative to the reference look (default 1.0)")
    p.add_argument("--eval-bar", choices=["auto", "left", "off"], default="auto",
                   help="the evaluation bar left of the board; off = no bar (default: auto)")
    p.add_argument("--side", choices=["w", "b"], default=None,
                   help="the side you play: its moves are blue, the opponent's are light blue "
                        "(default: the side at the bottom of the board)")
    p.add_argument("--detect-ms", type=int, default=1200,
                   help="how often to look for the board again when the cached one is gone "
                        "(default 1200 ms; a good quad is kept as long as it scores well)")
    p.add_argument("--poll-ms", type=int, default=20, help="polling interval, ms (default 20)")
    p.add_argument("--settle-ms", type=int, default=SETTLE_MS,
                   help="a board change must stay this long before it is counted as a move "
                        "(a dragged piece is ignored; default %(default)s ms, 0 = read at once)")
    p.add_argument("--idle-poll-ms", type=int, default=40,
                   help="polling interval while the board is silent, ms (default 40)")
    p.add_argument("--once", action="store_true",
                   help="one frame, no loop: print the position and the best move")
    p.add_argument("--png", default=None,
                   help="with --once: save the frame with the arrow and the bar to this file")
    p.add_argument("--version", action="store_true", help="print the version and exit")
    return p


# --------------------------------------------------------------------------- --once
def run_once(a) -> int:
    """One frame: detect the board, read it, ask our play network, print, maybe draw a PNG."""
    grab = LiteGrabber(a.region)
    frame = grab.grab()
    if frame is None:
        print("[lite] the screen could not be captured")
        return 1
    det = cv_board.find_board(frame)
    score = float(det.get("score", 0.0))
    if score < BOARD_MIN_SCORE:
        print(f"[lite] board not found (score {score:.2f})")
        return 1
    warped = det["warped"]
    quad = det["quad"]
    vision = CnnVision()
    labels, conf = vision.read_labels(warped, recover_kings=True)
    placement = synth.labels_to_placement(labels)
    last_turn = getattr(vision, "last_turn", None)
    turn = last_turn if last_turn in ("w", "b") else ("b" if vision.last_flipped else "w")
    tracker = LiteTracker()
    turn_known = bool(getattr(vision, "last_turn_geom", False)) and last_turn in ("w", "b")
    board, status = tracker.update(
        chess.Board(f"{placement} {turn}"),
        turn_known=turn_known,
        flipped=bool(vision.last_flipped),
        last_move=getattr(vision, "last_move", None))
    print(f"[lite] board: score {score:.3f}, confidence {conf:.3f}, status: {status}")
    print(f"[lite] position: {board.fen()}")
    if board.is_game_over(claim_draw=False):
        print("[lite] game over - no move to suggest")
        return 0
    net = PlayNet(a.weights)
    res = net.analyse(board, k=3)
    best = res.get("uci")
    if not best:
        print("[lite] the network returned no move")
        return 0
    info = {"pv": [best], "score_kind": "cp", "score": int(round(res["cp"])), "_turn": "w",
            "win_share": res["win_share"], "think_s": res["time_s"]}
    try:
        mv = chess.Move.from_uci(best)
        san = board.san(mv)
    except Exception:  # noqa: BLE001
        mv, san = None, best
    kind, val = score_to_white(info, "w" if board.turn else "b")
    ev = "  " + format_score(kind, val) + f"  (think {res['time_s']:.1f}s)"
    side = a.side or "w"
    print(f"[lite] best move: {san} ({best}){ev}  [{'your' if (board.turn and side == 'w') or (not board.turn and side == 'b') else 'opponent'} move]")

    if a.png and mv is not None:
        # the same look as the live overlay: one arrow + the bar + the label
        img = frame.copy()
        img = arrow_style.draw_solid_arrow(img, quad, best, hex_to_rgb(ARROW_HEX),
                                           flipped=bool(vision.last_flipped),
                                           scale=a.arrow_scale)
        if a.eval_bar != "off":
            pl = eval_bar_place(frame, quad, (0, 0), a.eval_bar)
            if pl is not None:
                share, label = eval_share(info, bool(board.turn)) or (0.5, "")
                LiteCv2Overlay._draw_bar(img, {"rect": pl["rect"], "share": share, "text": label},
                                         (0, 0), bool(vision.last_flipped))
        text = f"{san}  {ev.strip()}  ({status})"
        cv2.putText(img, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1,
                    cv2.LINE_AA)
        cv_board.imwrite(a.png, img)
        print(f"[lite] saved {a.png}")
    grab.close()
    return 0


# --------------------------------------------------------------------------- the loop
def main(argv: list[str] | None = None) -> int:
    setup_streams()
    a = build_parser().parse_args(argv)
    if a.version:
        print(f"chess-vlm lite {LITE_VERSION}")
        return 0
    if a.once:
        return run_once(a)

    brain = LiteBrain(a.weights)
    print(f"chess-vlm lite {LITE_VERSION}")
    print(f"[lite] brain: {brain.path}  ({brain.net.meta.get('val_top1', '?')} top-1, "
          f"{brain.net.meta.get('val_top3', '?')} top-3 on held-out human games; "
          f"{brain.net.meta.get('n_games', '?')} games)")
    print(f"[lite] overlay: {a.overlay} | eval bar {a.eval_bar} | "
          f"region {a.region or 'whole screen'} | play {'on' if a.play else 'off'}")

    grabber = LiteGrabber(a.region)
    vision = CnnVision()
    overlay = make_lite_overlay(a.overlay)
    seed = a.play_seed if a.play_seed is not None else int(time.time() * 1000) % 1000003
    play_mouse = None
    if a.play:
        play_mouse = human_mouse.make_mouse(dry_run=a.play_dry_run)
    session = LiteSession(
        grabber, vision, overlay=overlay, region=a.region, brain=brain,
        eval_bar=a.eval_bar, arrow_scale=a.arrow_scale,
        detect_ms=a.detect_ms,
        poll_ms=a.poll_ms, idle_poll_ms=a.idle_poll_ms, side=a.side, settle_ms=a.settle_ms,
        play=a.play, play_mouse=play_mouse, play_time=a.play_time, play_seed=seed)
    overlay.attach(session)
    try:
        overlay.start()                   # the Tk / OpenCV loop: calls session.step()
    except KeyboardInterrupt:
        pass
    finally:
        session.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
