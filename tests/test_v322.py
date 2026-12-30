#!/usr/bin/env python3
"""Tests for v3.22.0-lite -- self-update with a glass menu + the shared training dataset.

What is checked here:
  * updater_lite: version/tag parsing (`v3.22.1-lite` only, the main build's tags are not an
    update), a download that reports its progress (bytes / percent / speed / ETA), the sha256
    check, the staging folder + the swap script (it waits for our PID, restarts with the same
    command line), and the manager: check -> download -> staged -> restart ONLY when no game
    is being played;
  * tray_lite: the menu model for every updater state (the progress row says %, speed, ETA),
    the toggles mirror the snapshot, the contribution line says what this PC has given;
  * contrib: the same game from two devices has one signature -> uploaded once, never trained
    twice; shard pack/unpack; the HTTP transport against a real local collector server;
  * online_learn: a local fine-tune on collected games actually improves the held-out loss,
    keeps the result only when it does, and the app prefers those weights afterwards;
  * the session: the tracked moves and their timings become a game record, `is_busy()` says
    whether a game is live, auto-played moves carry no human thinking time;
  * no Stockfish, no requests, no pystray in the import graph of the modules the lite build
    loads at start-up.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import chess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from boardvlm import contrib as C  # noqa: E402
from boardvlm import online_learn as OL  # noqa: E402
from boardvlm import tray_lite as TL  # noqa: E402
from boardvlm import updater_lite as UL  # noqa: E402
from boardvlm.lite import LiteBrain, LiteSession  # noqa: E402
from boardvlm.play_net import PlayNet  # noqa: E402

TAG = "3.22.0"


def _silent(*_a, **_kw) -> None:
    pass


def _record(seed: int = 0, plies: int = 12, result: str = "1-0",
            times=None) -> C.GameRecord:
    """A legal random game as a contribution record."""
    board = chess.Board()
    moves: list[str] = []
    for i in range(plies):
        legal = sorted(board.legal_moves, key=lambda m: m.uci())
        mv = legal[(i * 7 + seed * 3) % len(legal)]
        board.push(mv)
        moves.append(mv.uci())
    ts = list(times) if times is not None else [1.0 + 0.25 * i for i in range(plies)]
    return C.GameRecord(moves=moves, start_fen=chess.STARTING_FEN, times=ts, result=result,
                        source="screen", device="dev", app=TAG)


def _free_port_server(handler_cls):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


# --------------------------------------------------------------------------- 1. versions
def test_versions_and_lite_tags():
    print("\n[v3.22] versions: only a `v*-lite` tag is a lite update")
    assert UL.parse_version("3.22.0") == (3, 22, 0)
    assert UL.parse_version("v3.22") == (3, 22)
    assert UL.is_newer("3.22.1", "3.22.0") and not UL.is_newer("3.22.0", "3.22.1")
    assert not UL.is_newer("3.22.0", "3.22.0")
    assert UL.parse_lite_tag("v3.22.1-lite") == "3.22.1"
    assert UL.parse_lite_tag("v3.30") is None                # the main build
    assert UL.parse_lite_tag("v3.30-lite2") is None
    assert UL.parse_lite_tag(None) is None

    rel = {"tag_name": "v3.22.1-lite", "assets": [
        {"name": "ChessVLM-Lite-win64.zip", "browser_download_url": "http://h/z.zip",
         "size": 10, "digest": "sha256:" + "a" * 64}]}
    main = {"tag_name": "v3.30", "assets": [
        {"name": "ChessVLM-win64.zip", "browser_download_url": "http://h/main.zip"}]}
    got = UL.pick_lite_release([main, rel], current=TAG)
    assert got is not None and got.version == "3.22.1" and got.sha256 == "a" * 64
    assert UL.pick_lite_release([main], current=TAG) is None           # main build is not it
    assert UL.pick_lite_release([rel], current="3.22.1") is None        # already have it
    # a lite release without the Windows zip is not an update either
    no_asset = {"tag_name": "v3.22.2-lite", "assets": []}
    assert UL.pick_lite_release([no_asset], current=TAG) is None
    # check_for_update builds the API url from the repo and parses the list
    seen = {}

    def fake_json(url):
        seen["url"] = url
        return [main, rel]

    r = UL.check_for_update(TAG, repo="own/repo", fetch_json=fake_json)
    assert r is not None and r.version == "3.22.1"
    assert "own/repo/releases" in seen["url"], seen["url"]
    try:
        UL.check_for_update(TAG, repo="own/repo", fetch_json=lambda u: {"message": "rate limit"})
        raise AssertionError("a non-list answer must raise")
    except UL.UpdateError:
        pass
    print("   v3.22.1-lite found, the main build's v3.30 ignored, rate-limit answer rejected")


# --------------------------------------------------------------------------- 2. download
def test_download_reports_progress_and_checks_sha():
    print("\n[v3.22] download: bytes, percent, speed and ETA as it goes; sha256 checked")
    data = bytes(range(256)) * 800                     # 200 KB

    class H(BaseHTTPRequestHandler):
        def do_GET(self):                              # noqa: N802
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            for i in range(0, len(data), 32768):
                self.wfile.write(data[i:i + 32768])

        def log_message(self, *a):
            pass

    srv, port = _free_port_server(H)
    tmp = Path(tempfile.mkdtemp())
    try:
        prog: list[dict] = []
        dest = tmp / "out.zip"
        sha = hashlib.sha256(data).hexdigest()
        got = UL.download_file(f"http://127.0.0.1:{port}/z.zip", dest, sha256=sha,
                               on_progress=prog.append, chunk=16384)
        assert got == sha, got
        assert dest.stat().st_size == len(data)
        assert len(prog) >= 3, prog
        assert prog[-1]["percent"] > 99.0, prog[-1]
        assert prog[-1]["downloaded"] == len(data) and prog[-1]["total"] == len(data)
        assert prog[-1]["speed"] > 0 and prog[-1]["eta"] >= 0
        assert all(a["downloaded"] <= b["downloaded"] for a, b in zip(prog, prog[1:]))
        assert all(set(p) >= {"downloaded", "total", "percent", "speed", "eta"} for p in prog)

        # a wrong sha is rejected and the file is removed
        bad = tmp / "bad.zip"
        try:
            UL.download_file(f"http://127.0.0.1:{port}/z.zip", bad, sha256="0" * 64)
            raise AssertionError("a sha mismatch must raise")
        except UL.UpdateError as e:
            assert "sha256" in str(e), e
        assert not bad.exists(), "the rejected download must be deleted"
        print(f"   {len(prog)} progress reports, last: {prog[-1]['percent']:.0f}% "
              f"{prog[-1]['speed'] / 1024:.0f} KB/s; wrong sha rejected")
    finally:
        srv.shutdown()


# --------------------------------------------------------------------------- 3. staging
def test_stage_writes_the_bat_with_the_command_line():
    print("\n[v3.22] staging: unpack, flatten, apply_update.bat with the launch arguments")
    tmp = Path(tempfile.mkdtemp())
    install = tmp / "ChessVLM-Lite"
    install.mkdir()
    (install / "chessvlm-lite.exe").write_bytes(b"old exe")
    z = tmp / "ChessVLM-Lite-win64.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("ChessVLM-Lite/chessvlm-lite.exe", b"MZ new exe")
        zf.writestr("ChessVLM-Lite/_internal/play_net.npz", b"weights")

    stage = UL.stage_update(z, install, version="3.22.1",
                            args=["--play", "--region", "0,0,10,10"])
    assert (stage / "new" / "chessvlm-lite.exe").is_file(), list(stage.rglob("*"))
    assert (stage / "new" / "_internal" / "play_net.npz").is_file()
    bat = (stage / "apply_update.bat").read_text(encoding="utf-8")
    assert "waitpid" in bat and "ARGS" in bat and "chessvlm-lite.exe" in bat
    assert "if \"%RESTART%\"==\"1\" start" in bat.replace('""', '""'), bat
    args_txt = (stage / "args.txt").read_text(encoding="utf-8")
    assert "--play" in args_txt and "0,0,10,10" in args_txt, args_txt
    pend = json.loads((stage / "pending.json").read_text(encoding="utf-8"))
    assert pend["version"] == "3.22.1" and pend["exe"] == "chessvlm-lite.exe"

    # a zip that tries to escape the folder is refused
    evil = tmp / "evil.zip"
    with zipfile.ZipFile(evil, "w") as zf:
        zf.writestr("../escape.txt", b"x")
    try:
        UL.stage_update(evil, install, version="9.9.9")
        raise AssertionError("a traversal entry must raise")
    except UL.UpdateError:
        pass
    print(f"   staged into {stage.name}/new, bat + args.txt written, traversal refused")


# --------------------------------------------------------------------------- 4. manager
class _Fake:
    """The injectables of UpdateManager: a release, a download, a stage, a launcher."""

    def __init__(self, stage: Path):
        self.stage_dir = stage
        self.downloads: list[dict] = []
        self.launched: list[dict] = []
        self.release = UL.LiteRelease(
            version="3.22.1", tag="v3.22.1-lite", asset_url="http://h/z.zip",
            sha256="b" * 64, size=4096, notes="notes", page_url="http://h/release")

    def fetch(self):
        return self.release

    def download(self, url, dest, *, sha256=None, on_progress=None, cancel=None, timeout=30.0,
                 total_hint=None):
        self.downloads.append({"url": url, "sha256": sha256, "total_hint": total_hint})
        total = 4096
        for i in (1024, 2048, 3072, 4096):
            if on_progress:
                on_progress({"downloaded": i, "total": total, "percent": i / total * 100.0,
                             "speed": 2048.0, "eta": (total - i) / 2048.0, "elapsed": 0.5})
        Path(dest).write_bytes(b"z" * total)
        return sha256 or "c" * 64

    def stage(self, zip_path, install_dir, exe_name, *, version=None, args=None, log=None):
        self.stage_dir.mkdir(parents=True, exist_ok=True)
        (self.stage_dir / "apply_update.bat").write_text("rem test", encoding="utf-8")
        return self.stage_dir

    def launch(self, stage, wait_pid=None, restart=True):
        self.launched.append({"stage": str(stage), "pid": wait_pid, "restart": restart})
        return True


def test_manager_checks_downloads_stages_and_restarts_when_idle():
    print("\n[v3.22] the manager: check -> download (% shown) -> staged -> restart when idle")
    tmp = Path(tempfile.mkdtemp())
    install = tmp / "ChessVLM-Lite"
    install.mkdir()
    fake = _Fake(tmp / "stage")
    busy = {"v": True}
    exit_called = threading.Event()
    seen_states: list[str] = []

    mgr = UL.UpdateManager(
        TAG, install_dir=str(install), fetcher=fake.fetch, downloader=fake.download,
        stager=fake.stage, launcher=fake.launch, busy=lambda: busy["v"],
        exit_cb=exit_called.set, on_change=lambda s: seen_states.append(s["state"]),
        log=_silent, idle_s=0.01, poll_s=0.01)

    # 1) check + download + stage: the state goes through every stage and the snapshot has
    #    the last progress report (what the menu draws)
    mgr._cycle()
    assert mgr.state == "staged", mgr.state
    snap = mgr.snapshot()
    assert snap["latest"] == "3.22.1" and snap["staged"] is True
    assert snap["progress"]["percent"] == 100.0, snap["progress"]
    assert fake.downloads and fake.downloads[0]["sha256"] == "b" * 64
    assert "downloading" in seen_states and "staged" in seen_states, seen_states
    # the game is live -> NO restart, even though the update is ready
    assert not fake.launched, fake.launched
    t = threading.Thread(target=mgr._maybe_restart, daemon=True)
    t.start()
    time.sleep(0.12)
    assert not fake.launched, "restarted while the board was busy"
    busy["v"] = False                                  # the game ended
    t.join(timeout=3.0)
    assert fake.launched, "no restart after the game ended"
    assert fake.launched[0]["restart"] is True and fake.launched[0]["pid"] == os.getpid()
    assert mgr.state == "installing", mgr.state
    assert exit_called.wait(2.0), "the app was not asked to exit for the restart"
    print("   downloading -> 100% -> staged (waited for the game) -> installing + exit")


def test_manager_up_to_date_errors_and_disabled():
    print("\n[v3.22] the manager: up to date, a failed check, and auto-update off")
    tmp = Path(tempfile.mkdtemp())
    install = tmp / "ChessVLM-Lite"
    install.mkdir()

    up = UL.UpdateManager(TAG, install_dir=str(install), fetcher=lambda: None, log=_silent)
    up._cycle()
    assert up.state == "up_to_date", up.state
    assert TL.update_status_row(up.snapshot())["title"] == "Up to date"

    def boom():
        raise UL.UpdateError("no network")

    bad = UL.UpdateManager(TAG, install_dir=str(install), fetcher=boom, log=_silent)
    bad._cycle()
    assert bad.state == "error" and "no network" in str(bad.error)
    assert TL.update_status_row(bad.snapshot())["title"] == "Update failed"

    off = UL.UpdateManager(TAG, install_dir=str(install), enabled=False, log=_silent)
    off._cycle()
    assert off.state == "disabled", off.state

    # auto-download off: the update is found, nothing is fetched, the menu offers "Download"
    fake = _Fake(tmp / "stage")
    # v3.25: auto_restart=False - otherwise staging now starts the restart waiter right away
    # (that is the v3.25 fix: a staged update does not wait for the next check any more)
    man = UL.UpdateManager(TAG, install_dir=str(install), fetcher=fake.fetch,
                           downloader=fake.download, stager=fake.stage, launcher=fake.launch,
                           auto_download=False, auto_restart=False, log=_silent)
    man._cycle()
    assert man.state == "available" and not fake.downloads
    ids = [it["id"] for it in TL.menu_items(man.snapshot())]
    assert "download" in ids, ids
    assert man.download_now() is True
    for _ in range(200):                               # the download runs in its own thread
        if man.state == "staged":
            break
        time.sleep(0.02)
    assert man.state == "staged", man.state
    print("   up_to_date / error / disabled / available + manual Download: all handled")


# --------------------------------------------------------------------------- 5. the menu
def test_menu_model_covers_every_state():
    print("\n[v3.22] the menu model: every updater state -> the right rows")
    base = {"current": TAG, "can_install": True, "auto_download": True, "auto_restart": True,
            "progress": None, "error": None, "latest": None, "last_check": time.time() - 120}
    contrib_on = {"enabled": True, "pending_games": 12, "pending_positions": 340,
                  "sent_games": 4, "trained_games": 5}

    def item(items, iid):
        return next((i for i in items if i.get("id") == iid), None)

    # downloading: the status row says percent, speed and time left; the bar has the fraction
    items = TL.menu_items({**base, "state": "downloading", "latest": "3.22.1",
                           "progress": {"percent": 43.0, "speed": 1_258_291.0, "eta": 42.0,
                                        "downloaded": 20_000_000, "total": 46_000_000}},
                          contrib_on)
    st = item(items, "status")
    assert st["title"] == "Downloading v3.22.1", st
    assert "43%" in st["sub"] and "1.2 MB/s" in st["sub"] and "42s" in st["sub"], st["sub"]
    assert "19.1 MB" in st["sub"] and "43.9 MB" in st["sub"], st["sub"]
    bar = item(items, "progress")
    assert bar and abs(bar["frac"] - 0.43) < 1e-6, bar
    assert item(items, "check")["enabled"] is False, "check must be off while downloading"
    assert TL.menu_height(items) > 400

    # up to date
    up = TL.menu_items({**base, "state": "up_to_date"}, contrib_on)
    assert item(up, "status")["title"] == "Up to date"
    assert item(up, "progress") is None and "restart" not in [i["id"] for i in up]
    assert item(up, "check")["enabled"] is True

    # staged: a "Restart & install vX" row, coloured as the accent action
    sg = TL.menu_items({**base, "state": "staged", "latest": "3.22.1"}, contrib_on)
    rs = item(sg, "restart")
    assert rs and rs["title"] == "Restart & install v3.22.1" and rs["accent"] is True, rs
    assert item(sg, "status")["sub"] == "restarting when no game is played"

    # the toggles mirror the snapshot
    toggles = {i["id"]: i["value"] for i in sg if i["kind"] == "toggle"}
    assert toggles == {"auto_download": True, "auto_restart": True, "contrib": True}, toggles
    off = TL.menu_items({**base, "state": "up_to_date", "auto_download": False,
                         "auto_restart": False}, {"enabled": False})
    tv = {i["id"]: i["value"] for i in off if i["kind"] == "toggle"}
    assert tv == {"auto_download": False, "auto_restart": False, "contrib": False}, tv
    ct = item(off, "contrib")
    assert ct["sub"] == "off · your games stay on this PC", ct["sub"]

    # the contribution line names what this device gave
    ct_on = item(items, "contrib")
    assert "12 new games" in ct_on["sub"] and "340 positions" in ct_on["sub"], ct_on["sub"]
    assert "4 shared" in ct_on["sub"] and "5 trained in" in ct_on["sub"], ct_on["sub"]

    # errors / disabled / installing do not crash and keep the essentials
    for state, title in (("error", "Update failed"), ("disabled", "Auto-update is off"),
                         ("checking", "Checking for updates..."),
                         ("verifying", "Checking the archive..."),
                         ("installing", "Restarting into the new version...")):
        got = TL.menu_items({**base, "state": state, "error": "boom"}, contrib_on)
        assert item(got, "status")["title"] == title, (state, item(got, "status"))
        assert item(got, "exit") is not None
    assert item(TL.menu_items({**base, "state": "error", "error": "boom"}, contrib_on),
                "status")["sub"] == "boom"
    print("   downloading / up to date / staged / toggles / contribution / error rows ok")


# --------------------------------------------------------------------------- 6. the dataset
def test_contrib_dedupe_between_devices():
    print("\n[v3.22] the dataset: one game = one signature; a device never sends it again")
    tmp = Path(tempfile.mkdtemp())
    a = C.Store(tmp / "devA" / "contrib", log=_silent)
    b = C.Store(tmp / "devB" / "contrib", log=_silent)
    rec = _record(seed=1, plies=10)
    rec_a = C.GameRecord(**{**rec.__dict__, "device": a.device})
    rec_b = C.GameRecord(**{**rec.__dict__, "device": b.device})
    assert rec_a.signature() == rec_b.signature(), "the signature must not depend on the device"
    assert rec_a.signature() != _record(seed=2, plies=10).signature()

    index = C.BloomFilter(1 << 16, 5)
    assert a.add(rec_a, index=index) is True
    assert a.add(rec_a, index=index) is False, "the same device queued it twice"
    # the collector accepted it -> the index the NEXT build ships has it
    index.add(rec_a.signature())
    assert b.add(rec_b, index=index) is False, "another device would send a known game"
    fresh = _record(seed=2, plies=10)
    assert b.add(fresh, index=index) is True
    # after sending, the store remembers it and refuses it again
    a.mark_sent([rec_a.signature()])
    a.drop([rec_a.signature()])
    assert a.add(C.GameRecord(**{**rec_a.__dict__}), index=None) is False
    # an illegal game is refused
    bad = C.GameRecord(moves=["e2e5"], start_fen=chess.STARTING_FEN, times=[1.0], result="1-0")
    assert bad.valid() is False and b.add(bad) is False
    print("   signature is device-independent; queued once, sent once, refused after the index")


def test_shard_roundtrip_and_collector_http():
    print("\n[v3.22] shards: pack/unpack; POST to the collector; a repeat shard is not stored")
    import collector_server as CS  # tools/collector_server.py

    tmp = Path(tempfile.mkdtemp())
    recs = [_record(seed=i, plies=10) for i in range(3)]
    sid, payload = C.pack_shard(recs, device="dev1", app=TAG)
    man, back = C.unpack_shard(payload)
    assert man["games"] == 3 and man["positions"] == 30 and man["shard"] == sid
    assert [r.signature() for r in back] == [r.signature() for r in recs]
    assert len(payload) < 4096, "a 30-position shard should be tiny"

    col = CS.Collector(tmp / "store", log=_silent)
    srv, port = _free_port_server(CS.make_handler(col))
    try:
        tr = C.HttpTransport(f"http://127.0.0.1:{port}", device="dev1")
        assert tr.upload(sid, payload) is True
        assert col.total == 3, col.total
        # the same shard again: HTTP 409, but "delivered" (nothing new, nothing lost)
        assert tr.upload(sid, payload) is True
        assert col.total == 3, "the same games were stored twice"
        # a new shard with one known game + one new game: only the new one is stored
        sid2, payload2 = C.pack_shard([recs[0], _record(seed=99, plies=10)],
                                      device="dev2", app=TAG)
        assert tr.upload(sid2, payload2) is True
        assert col.total == 4, col.total
        lines = (col.incoming).read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 4
        st = col.stats()
        assert st["shards"] == 3 and st["total_games"] == 4
        # a broken body is a 400, not a crash
        assert C.HttpTransport(f"http://127.0.0.1:{port}").upload("x", b"not gzip") is False
        # offline: upload fails (the games stay in the queue)
        assert C.HttpTransport("http://127.0.0.1:1", timeout=0.5).upload(sid, payload) is False
        print(f"   3 games stored, the repeat shard ignored, 1 of 2 new stored; "
              f"collector total {col.total}")
    finally:
        srv.shutdown()


def test_contribution_cycle_uploads_then_trains():
    print("\n[v3.22] the worker: upload first, then teach the local network; nothing is lost")
    tmp = Path(tempfile.mkdtemp())

    class _Trainer:
        def __init__(self, ok: bool = True):
            self.ok = ok
            self.calls: list[int] = []

        def train(self, records):
            self.calls.append(len(records))
            return {"ok": self.ok, "games": len(records), "val_before": 5.0, "val_after": 4.2}

    tr = _Trainer(ok=True)
    outbox = tmp / "outbox"
    con = C.Contribution(home=tmp / "home", enabled=True, url=f"file:{outbox}", app=TAG,
                         trainer=tr, min_games_train=2, background=False, log=_silent)
    for i in range(3):
        assert con.store.add(_record(seed=10 + i, plies=12)) is True
    res = con.cycle()
    assert res["uploaded"] == 3, res
    assert tr.calls == [3], tr.calls
    files = list(outbox.glob("*.shard.gz"))
    assert len(files) == 1, files
    st = con.status()
    assert st["sent_games"] == 3 and st["trained_games"] == 3, st
    assert st["pending_games"] == 0, "a sent AND trained game must leave the queue"
    _, got = C.unpack_shard(files[0].read_bytes())
    assert len(got) == 3

    # training refused (the held-out loss got worse): the games stay queued, nothing is lost
    tr2 = _Trainer(ok=False)
    con2 = C.Contribution(home=tmp / "home2", enabled=True, url=None, app=TAG, trainer=tr2,
                          min_games_train=2, background=False, log=_silent)
    for i in range(2):
        con2.store.add(_record(seed=20 + i, plies=12))
    assert con2.cycle()["uploaded"] == 0              # no transport: local only
    assert con2.status()["pending_games"] == 2, "a game trained unsuccessfully must stay"
    assert tr2.calls == [2]
    # a switch-off means nothing is uploaded or trained
    con2.set_enabled(False)
    assert con2.cycle() == {"uploaded": 0, "trained": None}
    print("   uploaded -> trained -> queue empty; a refused training keeps the games")


# --------------------------------------------------------------------------- 7. local learning
def test_local_finetune_and_user_weights_preferred():
    print("\n[v3.22] local learning: a fine-tune on collected games; the app then uses them")
    tmp = Path(tempfile.mkdtemp())
    recs = [_record(seed=5, plies=16, result="1-0") for _ in range(4)]
    ds = OL.records_to_samples(recs, log=_silent)
    assert ds["n"] == 64 and ds["n_games"] == 4, (ds["n"], ds["n_games"])
    assert ds["pieces"].shape[1] == 64 and ds["y"].dtype == np.int16
    assert int((ds["t"] >= 0).sum()) == 64

    out = tmp / OL.USER_WEIGHTS
    res = OL.finetune(PlayNet.default_path(), ds, out, epochs=3, lr=2e-3, seed=0, log=_silent)
    assert res["ok"] is True, res
    assert res["val_after"] <= res["val_before"], res
    assert out.is_file()
    meta = OL.load_meta(out)
    assert meta["local_games"] == 4 and meta["local_positions"] == 64, meta
    assert meta["val_top1"] == PlayNet().meta["val_top1"], "the base metrics must survive"

    # the adapted weights load and still answer legally
    net = PlayNet(str(out))
    board = chess.Board()
    r = net.analyse(board, k=1)
    assert r["uci"] in {m.uci() for m in board.legal_moves}, r["uci"]

    # the app prefers them: resolve_weights + LiteBrain pick the user file
    assert OL.resolve_weights(None, home=tmp) == str(out)
    os.environ["CHESSVLM_LITE_HOME"] = str(tmp)
    try:
        brain = LiteBrain()
        assert Path(brain.path) == out, brain.path
        assert brain.post(chess.Board())["pv"], brain.info
    finally:
        os.environ.pop("CHESSVLM_LITE_HOME", None)

    # too few positions -> refused, no file
    tiny = OL.records_to_samples([_record(seed=6, plies=4)], log=_silent)
    res2 = OL.finetune(PlayNet.default_path(), tiny, tmp / "tiny.npz", log=_silent)
    assert res2["ok"] is False and "too few" in res2["reason"]
    print(f"   val {res['val_before']:.3f} -> {res['val_after']:.3f}, meta local_games "
          f"{meta['local_games']}, LiteBrain uses {Path(brain.path).name}")


# --------------------------------------------------------------------------- 8. the session
def test_session_collects_a_game_and_reports_busy():
    print("\n[v3.22] the session: tracked moves + timings become a game; is_busy() for restarts")
    from test_lite import FEN_OPENING, _board_warp, _screen, _session, _step_until

    tmp = Path(tempfile.mkdtemp())
    store = C.Store(tmp / "contrib", log=_silent)
    col = C.Collector(store, None, app=TAG, log=_silent, min_plies=1)
    frame = _screen(_board_warp(FEN_OPENING))
    sess, g = _session(frame, collector=col)
    try:
        sess.step()
        assert sess.stats["reads"] == 1, sess.stats
        assert sess.is_busy() is True, "the board was just read: a game is live"
        assert sess.is_busy(idle_s=0.0) is False

        after = sess.board.copy()
        after.push(chess.Move.from_uci("d2d4"))
        g.frame = _screen(_board_warp(after.fen()))
        assert _step_until(sess, lambda: sess.stats["changes"] == 2), sess.stats
        assert col._moves == ["d2d4"], col._moves
        assert col._times and col._times[0] >= 0.0, col._times
        # the tracker reads the pieces, the turn and the castling rights - the move counters
        # are not on the screen (see LiteTracker), so the start FEN is compared without them
        want = chess.Board(FEN_OPENING)
        start = chess.Board(col._start_fen)
        assert start.board_fen() == want.board_fen() and start.turn == want.turn, col._start_fen
        assert start.castling_xfen() == want.castling_xfen(), col._start_fen

        # an auto-played move has no human thinking time (the time head must not learn from it)
        after2 = after.copy()
        after2.push(chess.Move.from_uci("d7d5"))
        col.mark_auto_move()
        g.frame = _screen(_board_warp(after2.fen()))
        assert _step_until(sess, lambda: sess.stats["changes"] == 3), sess.stats
        assert col._moves[-1] == "d7d5", col._moves
        assert col._times[-1] == -1.0, col._times

        rec = col.finish("1/2-1/2")
        assert rec is not None and rec.moves == ["d2d4", "d7d5"], rec
        assert rec.result == "1/2-1/2" and rec.valid()
        assert len(store.queue()) == 1, "the finished game must be queued"
        assert store.queue()[0].signature() == rec.signature()
        print(f"   record: {rec.moves} times {rec.times} -> queued "
              f"({store.queue()[0].positions()} positions)")
    finally:
        sess.close()

    # the collector's own loop: a game from the start position, a reset starts a new one
    col2 = C.Collector(None, None, log=_silent, min_plies=2)
    b = chess.Board()
    col2.observe(b, None, now=1.0)
    for i, san in enumerate(["e4", "e5", "Nf3", "Nc6"]):
        b.push_san(san)
        col2.observe(b, san, now=2.0 + i)
    assert col2._moves == ["e2e4", "e7e5", "g1f3", "b8c6"], col2._moves
    assert col2._times[0] >= 0.0
    # a jump to an unrelated position = a new game: the old one is finished
    col2.observe(chess.Board(), None, now=20.0)
    assert col2.games == 1 and col2._moves == [], (col2.games, col2._moves)
    # checkmate is recorded as a result by the helper the session uses
    from boardvlm.lite import board_result
    from test_lite import FEN_MATE
    assert board_result(chess.Board(FEN_MATE)) == "0-1"
    assert board_result(chess.Board()) == "*"
    print("   reset/new game handled; board_result gives 0-1 on the mate")


# --------------------------------------------------------------------------- 9. imports
def test_lite_import_graph_has_no_new_heavy_modules():
    print("\n[v3.22] imports: no requests / pystray / the full build's tray+updater in the lite graph")
    code = (
        "import sys; sys.path.insert(0, %r); "
        "import boardvlm.lite, boardvlm.play_net, boardvlm.human_mouse, boardvlm.contrib, "
        "boardvlm.online_learn, boardvlm.updater_lite, boardvlm.tray_lite; "
        "mods = ['boardvlm.engine', 'boardvlm.live', 'boardvlm.updater', 'boardvlm.tray', "
        "'boardvlm.autoplay', 'requests', 'pystray']; "
        "print(','.join(m for m in mods if m in sys.modules))" % ROOT
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         timeout=180).stdout.strip()
    assert out == "", f"these modules must not be imported: {out}"

    # the bundled Bloom index is in the repo and knows the shipped dataset
    p = C.default_index_path()
    assert p is not None and p.is_file(), p
    bf = C.BloomFilter.load(p)
    assert bf.n_items >= 3000, bf.n_items
    assert bf.to_bytes()[:6] == C.BloomFilter.MAGIC
    print(f"   graph clean; contribution index: {p.name}, {bf.n_items} games, "
          f"{p.stat().st_size // 1024} KB")


def _main() -> int:
    tests = [
        test_versions_and_lite_tags,
        test_download_reports_progress_and_checks_sha,
        test_stage_writes_the_bat_with_the_command_line,
        test_manager_checks_downloads_stages_and_restarts_when_idle,
        test_manager_up_to_date_errors_and_disabled,
        test_menu_model_covers_every_state,
        test_contrib_dedupe_between_devices,
        test_shard_roundtrip_and_collector_http,
        test_contribution_cycle_uploads_then_trains,
        test_local_finetune_and_user_weights_preferred,
        test_session_collects_a_game_and_reports_busy,
        test_lite_import_graph_has_no_new_heavy_modules,
    ]
    for t in tests:
        t()
    print(f"\nV{TAG} TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
