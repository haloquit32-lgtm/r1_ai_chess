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
v3.24: the launcher also trains the engine - "Train engine" pulls the games of the ONE shared
pool this device has not had yet (the same pool for everybody, never a repeat per device)
and fine-tunes our play network on them.  v3.24.1: the tray icon opens that same launcher
window instead of the old glass menu, and the training is always available.
v3.26: the predicted thinking time depends on the time control you play (`--tc bullet|blitz|
rapid`, default blitz; `--tc-base 180` for an exact base): the same position is "thought"
about 1.7 s in bullet, 4.7 s in blitz and 9.5 s in rapid, while the move and the evaluation
stay exactly the same.  The network was retrained on 100 000 human games of ~1800 Elo.
v3.25: the "Train engine" button is gone - the model is trained offline and published; the app
downloads the newest published weights itself (`--engine-sync on`) and swaps the brain while
it runs.  The update progress block sits inside the slot and the launcher is dragged by the
screen coordinates (no more crooked drag); a staged update really restarts.
v3.23: the launcher window (Play / Update + the update progress) opens first;
v3.22: the tray glass menu (`--no-tray` turns it off), the self-update from the GitHub
`v*-lite` releases (`--auto-update`, `--auto-restart`, `--update-check`), and the games seen
on screen go to the shared training dataset (`--contrib`, `--contrib-url`).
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

from boardvlm.lite import (ARROW_HEX, ARROW_SCALE, BOARD_MIN_SCORE, LITE_BASE,  # noqa: E402
                           LITE_VERSION, SETTLE_MS, LiteBrain, LiteCv2Overlay, LiteGrabber,
                           LiteSession, LiteTracker, board_result, eval_bar_place, eval_share,
                           format_score, hex_to_rgb, make_lite_overlay, score_to_white)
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


def log_path() -> str:
    """Where the windowed exe writes lite.log (the menu's 'Open log')."""
    base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    folder = os.path.join(base, "ChessVLM") if os.environ.get("LOCALAPPDATA") \
        else os.path.join(base, ".chessvlm-lite")
    return os.path.join(folder, "lite.log")


def _open_path(path: str) -> bool:
    """Open a file/folder in the desktop (explorer / xdg-open).  Never raises."""
    try:
        if os.name == "nt":
            os.startfile(str(path))            # noqa: S606 - the app's own folder
            return True
        import subprocess
        subprocess.Popen(["xdg-open", str(path)])
        return True
    except Exception:  # noqa: BLE001
        return False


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
        path = log_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        log = open(path, "w", encoding="utf-8", buffering=1)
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
    p.add_argument("--tc", choices=["bullet", "blitz", "rapid"], default="blitz",
                   help="v3.26: контроль времени, в который ты играешь - от него зависит "
                        "предсказанное время хода (bullet/blitz/rapid; default blitz)")
    p.add_argument("--tc-base", type=float, default=0.0,
                   help="v3.26: база контроля в секундах, напр. 180 для 3+0 (0 = по классу)")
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
    # ---- v3.22: self-update with a menu, and the shared training dataset ----
    p.add_argument("--auto-update", choices=["on", "off"], default="on",
                   help="check GitHub for a new lite version, download it in the background "
                        "and restart when it is ready (default: on)")
    p.add_argument("--auto-restart", choices=["on", "off"], default="on",
                   help="restart into the new version by itself as soon as no game is being "
                        "played (default: on; auto-update must be on)")
    p.add_argument("--repo", default=None, help="GitHub repo of the updates: owner/name")
    p.add_argument("--no-tray", action="store_true",
                   help="no tray icon / glass menu (the app still updates in the background)")
    p.add_argument("--no-launcher", action="store_true",
                   help="skip the launcher window (Play / Update) and start the overlay at once")
    p.add_argument("--update-check", action="store_true",
                   help="ask GitHub for the newest lite version, print it and exit")
    p.add_argument("--contrib", choices=["on", "off"], default="on",
                   help="collect the games you play into the shared training dataset "
                        "(default: on; the games stay on this PC unless --contrib-url is set)")
    # ---- v3.25: the published engine weights (trained offline, delivered to every PC)
    p.add_argument("--engine-sync", choices=["on", "off"], default="on",
                   help="download the newest published engine weights from GitHub at startup "
                        "and every 30 min (default: on)")
    p.add_argument("--contrib-url", default=None,
                   help="collector URL for the shared dataset (default: $CHESSVLM_CONTRIB_URL; "
                        "a folder path like file:C:/contrib also works; empty = local only)")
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
    res = net.analyse(board, k=3, tc=a.tc, tc_base=a.tc_base)   # v3.26: время от контроля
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
def _quit_all(session, overlay, tray=None, manager=None) -> None:
    """Stop the loop from the tray menu / the updater (any thread).  Never raises."""
    try:
        session.done = True
    except Exception:  # noqa: BLE001
        pass
    try:
        if hasattr(overlay, "request_quit"):
            overlay.request_quit()
        else:
            setattr(overlay, "closed", True)      # the OpenCV window's own flag
    except Exception:  # noqa: BLE001
        pass
    for obj in (tray, manager):
        if obj is not None:
            try:
                obj.stop()
            except Exception:  # noqa: BLE001
                pass

    # a watchdog: if the loop does not return by itself, leave anyway
    import threading

    def _hard_exit() -> None:
        time.sleep(2.0)
        os._exit(0)

    threading.Thread(target=_hard_exit, daemon=True).start()


def main(argv: list[str] | None = None) -> int:
    setup_streams()
    a = build_parser().parse_args(argv)
    if a.version:
        print(f"chess-vlm lite {LITE_VERSION}")
        return 0
    if a.update_check:
        from boardvlm import updater_lite as UL
        try:
            rel = UL.check_for_update(LITE_BASE, repo=a.repo)
        except Exception as e:  # noqa: BLE001
            print(f"[lite] update check failed: {e}")
            return 1
        print(f"[lite] {LITE_VERSION}: " + (
            "up to date" if rel is None else f"v{rel.version} is available ({rel.tag})"))
        return 0
    if a.once:
        return run_once(a)

    # ---- v3.25: the published weights - one small GET, then the brain picks the newest model
    if a.engine_sync == "on":
        try:
            from boardvlm import engine_sync as ES
            res = ES.check_and_fetch(a.repo, timeout=3.0, log=print)
            if res.get("state") == "updated":
                print(f"[lite] engine weights: new model {res.get('version')} downloaded")
            elif res.get("state") == "error":
                print(f"[lite] engine weights: not checked ({res.get('error')})")
        except Exception as e:  # noqa: BLE001 - weights sync is optional, never fatal
            print(f"[lite] engine weights: sync off ({e})")

    brain = LiteBrain(a.weights)
    print(f"chess-vlm lite {LITE_VERSION}")
    print(f"[lite] brain: {brain.path}  ({brain.net.meta.get('val_top1', '?')} top-1, "
          f"{brain.net.meta.get('val_top3', '?')} top-3 on held-out human games; "
          f"{brain.net.meta.get('n_games', '?')} games)")
    local_games = brain.net.meta.get("local_games")
    if local_games:
        print(f"[lite] this PC's games taught the network: {local_games} games "
              f"({brain.net.meta.get('local_positions', 0)} positions)")
    print(f"[lite] overlay: {a.overlay} | eval bar {a.eval_bar} | "
          f"region {a.region or 'whole screen'} | play {'on' if a.play else 'off'}")

    # ---- v3.22: the shared training dataset (games -> queue -> upload / local fine-tune)
    contribution = None
    collector = None
    if a.contrib == "on":
        try:
            from boardvlm.contrib import Collector, Contribution
            url = a.contrib_url or os.environ.get("CHESSVLM_CONTRIB_URL") or ""
            contribution = Contribution(enabled=True, url=url, app=LITE_VERSION, log=print)
            contribution.start()
            collector = Collector(contribution.store, contribution.index, app=LITE_VERSION,
                                  log=print, enabled=True)
            st = contribution.status()
            print(f"[lite] shared training: {st['pending_games']} games queued | "
                  f"transport: {st['transport']}")
        except Exception as e:  # noqa: BLE001 - collecting is optional, never fatal
            print(f"[lite] shared training off ({e})")
            contribution, collector = None, None

    # ---- v3.23: the launcher window (Play, and Update when a new version is out)
    from boardvlm import updater_lite as UL
    from boardvlm import tray_lite as TL

    manager = UL.UpdateManager(
        LITE_BASE, repo=a.repo,
        auto_download=False, auto_restart=False, log=print,
        args=(sys.argv[1:] if getattr(sys, "frozen", False) else []))
    manager.start()                       # look for a new version right away

    # ---- v3.25: the "Train engine" button is gone (the model is trained offline); the window
    # is just Play + Update now
    if not a.no_launcher:
        from boardvlm import launcher as LN
        if LN.LauncherWindow(LITE_VERSION, manager=manager, log=print).show() != "play":
            manager.stop()
            if contribution is not None:
                try:
                    contribution.stop()
                except Exception:  # noqa: BLE001
                    pass
            return 0
    # after Play the command line decides: the usual background auto-update
    manager.set_auto(download=(a.auto_update == "on"),
                     restart=(a.auto_restart == "on") and (a.auto_update == "on"))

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
        play=a.play, play_mouse=play_mouse, play_time=a.play_time, play_seed=seed,
        collector=collector, tc=a.tc, tc_base=a.tc_base)
    overlay.attach(session)

    # ---- v3.25: new published weights while the app runs (swapped in place, no restart)
    engine_sync = None
    if a.engine_sync == "on":
        try:
            from boardvlm import engine_sync as ES
            engine_sync = ES.EngineSync(a.repo, log=print)

            def _apply_weights(_path) -> None:
                new_brain = LiteBrain(a.weights, log=print)
                session.brain = new_brain
                session.engine = new_brain
                print(f"[lite] engine weights updated -> {new_brain.path}")

            engine_sync.set_apply(_apply_weights)
            engine_sync.start()
        except Exception as e:  # noqa: BLE001 - the sync is optional, never fatal
            print(f"[lite] engine sync off ({e})")
            engine_sync = None

    # ---- v3.22: self-update + the tray glass menu (the manager is the launcher's one)
    tray = None
    notified = {"staged": False, "error": False}

    def _quit() -> None:
        _quit_all(session, overlay, tray, manager)

    manager.busy = session.is_busy
    manager.exit_cb = _quit

    def _model() -> list[dict]:
        return TL.menu_items(manager.snapshot(),
                             contribution.status() if contribution is not None else None)

    def _toggle_contrib(value: bool) -> None:
        if contribution is not None:
            contribution.set_enabled(bool(value))

    actions = {
        "check": manager.check_now,
        "download": manager.download_now,
        "restart": manager.install_and_restart,
        "auto_download": lambda v: manager.set_auto(download=bool(v)),
        "auto_restart": lambda v: manager.set_auto(restart=bool(v)),
        "contrib": _toggle_contrib,
        "log": lambda: _open_path(log_path()),
        "folder": lambda: _open_path(manager.install_dir or HERE),
        "exit": _quit,
    }

    def _on_change(snap: dict) -> None:
        if tray is not None:
            tray.set_tooltip(f"ChessVLM Lite {LITE_VERSION} - "
                             f"{TL.update_status_row(snap)['title']}")
        state = str(snap.get("state") or "")
        if state == "staged" and not notified["staged"]:
            notified["staged"] = True
            if tray is not None:
                tray.notify(f"v{snap.get('latest', '')} is ready - restarting", LITE_VERSION)
        if state == "error" and not notified["error"]:
            notified["error"] = True
            if tray is not None:
                tray.notify(f"Update failed: {str(snap.get('error') or '')[:80]}", LITE_VERSION)

    manager.on_change = _on_change
    if a.auto_update == "on" or a.auto_restart == "on":
        manager.start()
    # else: the tray's own "Check for updates" still works through actions["check"]

    # ---- v3.24.1: a click on the tray icon opens the launcher window (Play / Update /
    # Train engine) - the same window the exe shows at startup, as a Toplevel of the
    # overlay's Tk root (built on the main loop thread)
    overlay_root = getattr(overlay, "root", None)

    def _open_launcher() -> None:
        from boardvlm import launcher as LN
        LN.LauncherWindow(LITE_VERSION, manager=manager,
                          master=overlay_root, log=print).show()

    if not a.no_tray and sys.platform == "win32":
        tray = TL.TrayLite(LITE_VERSION, model=_model, actions=actions,
                           tooltip=f"ChessVLM Lite {LITE_VERSION}", log=print,
                           root=getattr(overlay, "root", None),
                           on_open=(_open_launcher if overlay_root is not None else None))
        if not tray.start():
            tray = None

    code = 0
    try:
        overlay.start()                   # the Tk / OpenCV loop: calls session.step()
    except KeyboardInterrupt:
        pass
    finally:
        session.close()
        if collector is not None:
            try:
                collector.finish("*")     # the unfinished game is not trained on
            except Exception:  # noqa: BLE001
                pass
        for obj in (tray, manager, contribution, engine_sync):
            if obj is not None:
                try:
                    obj.stop()
                except Exception:  # noqa: BLE001
                    pass
    return code


if __name__ == "__main__":
    sys.exit(main())
