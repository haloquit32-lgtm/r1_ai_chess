#!/usr/bin/env python3
"""Tests for v3.24.0-lite -- "Train the engine" and the shared pool.

What is checked here:

  * the pool (tools/collector_server.py) - v3.24.1: ONE shared pool for every device, but
    a device never gets a game it already had (the same pool, no repeats per device); the
    assignments survive a restart of the collector; the counters say how many games are
    left for a device;
  * GET /pool?device=<id>&want=<n> + contrib.PoolClient: a real HTTP round-trip, a shard
    back, "nothing new" is an empty list, not an error;
  * the training job (boardvlm.train_lite.EngineTrainer): pull -> train -> done, the
    trained signatures are remembered (never trained twice), the pool + the local games
    are one training set, "empty" when there is nothing new, training works WITHOUT a
    collector too (v3.24.1), a dead pool falls back to the local games;
  * the launcher: the window lives inside the overlay's Tk root (the tray opens it,
    v3.24.1).  v3.25: the "Train engine" button is GONE - the model is trained offline;
  * the tray (boardvlm.tray_lite): with `on_open` a click opens the launcher window
    instead of the old glass menu;
  * lite.py no longer builds a trainer (the engine comes from engine_sync, v3.25);
  * the import graph stays clean (no requests / pystray in the lite modules).
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from boardvlm import contrib as C  # noqa: E402
from boardvlm import launcher as LN  # noqa: E402
from boardvlm import train_lite as TR  # noqa: E402
from test_v322 import _free_port_server, _record  # noqa: E402
from test_v323 import _Ev, _FakeManager, _FakeTkModule, _PatchedTk  # noqa: E402

TAG = "3.24.1-lite"
BASE = {"state": "up_to_date", "current": "3.24.0", "latest": None, "progress": None}


def _silent(*_a, **_kw) -> None:
    pass


def _wait(pred, timeout: float = 10.0) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.01)
    return bool(pred())


class _FakeLearner:
    """Records what it was asked to train on; never touches numpy weights."""

    def __init__(self, ok: bool = True):
        self.ok = ok
        self.calls: list[list] = []

    def train(self, records) -> dict:
        recs = list(records)
        self.calls.append(recs)
        if not self.ok:
            return {"ok": False, "reason": "no improvement", "games": len(recs)}
        return {"ok": True, "games": len(recs), "val_before": 1.25, "val_after": 1.10}


class _FakeClient:
    """A pool that hands out prepared batches, one per call."""

    def __init__(self, batches=None, error: Exception | None = None):
        self.batches = list(batches or [])
        self.error = error
        self.calls: list[int] = []

    def fetch(self, want: int = 40):
        self.calls.append(int(want))
        if self.error is not None:
            raise self.error
        if not self.batches:
            return [], {"games": 0, "left": 0, "total": 0}
        return self.batches.pop(0)


# --------------------------------------------------------------------------- 1. the pool
def test_pool_is_shared_and_never_repeats_for_a_device():
    print("\n[v3.24.1] the pool: one shared pool, no device gets the same game twice")
    import collector_server as CS

    tmp = Path(tempfile.mkdtemp())
    col = CS.Collector(tmp / "store", log=_silent)
    recs = [_record(seed=i, plies=10) for i in range(6)]
    sid, payload = C.pack_shard(recs, device="dev0", app=TAG)
    res = col.accept(payload)
    assert res["new"] == 6 and res["total"] == 6, res

    got_a = col.take_pool("devA", 3)
    got_b = col.take_pool("devB", 3)
    sa = {r.signature() for r in got_a}
    sb = {r.signature() for r in got_b}
    assert len(got_a) == 3 and len(got_b) == 3, (len(got_a), len(got_b))
    assert sa == sb, "the pool must be the SAME for everyone (v3.24.1)"
    assert col.left("devA") == 3 and col.left("devB") == 3, (col.left("devA"), col.left("devB"))
    # the next click of the same device gets the OTHER games - never a repeat
    got_a2 = col.take_pool("devA", 3)
    sa2 = {r.signature() for r in got_a2}
    assert len(got_a2) == 3 and sa2.isdisjoint(sa), "devA got a game twice"
    assert col.take_pool("devA", 3) == [], "devA got the pool twice"
    assert col.left("devA") == 0 and col.left("devB") == 3
    # devB still has the second half waiting (the same one devA just took)
    got_b2 = col.take_pool("devB", 3)
    assert {r.signature() for r in got_b2} == sa2
    assert col.left() == 0, "every game reached at least one device"
    st = col.stats()
    assert st["pool_games"] == 6 and st["assigned"] == 12 and st["left"] == 0, st

    # the assignments survive a restart of the collector: no device gets a repeat
    col2 = CS.Collector(tmp / "store", log=_silent)
    assert col2.take_pool("devA", 6) == [], "assignments were forgotten on restart"
    assert col2.left("devB") == 0 and col2.stats()["assigned"] == 12
    # a brand-new device starts from the first game of the shared pool
    got_c = col2.take_pool("devC", 6)
    assert len(got_c) == 6 and {r.signature() for r in got_c} == sa | sa2
    print("   6 games: devA and devB get the SAME pool, each without repeats; remembered on restart")


def test_pool_http_endpoint_and_client():
    print("\n[v3.24] GET /pool + contrib.PoolClient over real HTTP")
    import collector_server as CS

    tmp = Path(tempfile.mkdtemp())
    col = CS.Collector(tmp / "store", log=_silent)
    srv, port = _free_port_server(CS.make_handler(col))
    try:
        recs = [_record(seed=i, plies=10) for i in range(6)]
        sid, payload = C.pack_shard(recs, device="dev0", app=TAG)
        assert C.HttpTransport(f"http://127.0.0.1:{port}", device="dev0").upload(sid, payload)

        url = f"http://127.0.0.1:{port}"
        a = C.PoolClient(url, device="devA")
        b = C.PoolClient(url, device="devB")
        ra, ma = a.fetch(4)
        rb, mb = b.fetch(4)
        # v3.24.1: the same pool for both devices, no repeats for one device
        assert len(ra) == 4 and len(rb) == 4, (len(ra), len(rb))
        assert {r.signature() for r in ra} == {r.signature() for r in rb}
        assert ma["games"] == 4 and ma["left"] == 2, ma
        assert mb["games"] == 4 and mb["left"] == 2, mb
        # the second fetch of the same device gets the games it has not had yet
        ra2, ma2 = a.fetch(4)
        assert len(ra2) == 2 and ma2["left"] == 0, (len(ra2), ma2)
        assert {r.signature() for r in ra2}.isdisjoint({r.signature() for r in ra})
        # nothing new for devA any more: an empty list, not an error
        rc, mc = a.fetch(4)
        assert rc == [] and mc["games"] == 0, (rc, mc)
        assert len(ra + rb + ra2) == 10
        # the games that came back are real, valid games
        assert all(r.valid() for r in ra + rb)
        # a dead collector is a PoolError (the launcher shows it, the app keeps running)
        dead = C.PoolClient("http://127.0.0.1:1", device="devA", timeout=0.4)
        try:
            dead.fetch(1)
            raise AssertionError("a dead pool must raise PoolError")
        except C.PoolError:
            pass
        print("   devA 4 + 2 new, devB the same 4, then 'nothing new'; dead pool -> PoolError")
    finally:
        srv.shutdown()


# --------------------------------------------------------------------------- 2. the trainer
def test_trainer_pulls_trains_and_remembers():
    print("\n[v3.24] the training job: pull -> train -> done, never the same game twice")
    tmp = Path(tempfile.mkdtemp())
    store = C.Store(tmp / "contrib", log=_silent)
    recs = [_record(seed=i, plies=10) for i in range(5)]
    learner = _FakeLearner()
    client = _FakeClient([(recs, {"games": 5, "left": 7, "total": 12})])
    tr = TR.EngineTrainer(home=tmp, client=client, learner=learner, store=store, log=_silent)

    assert tr.snapshot()["state"] == "idle"
    assert tr.start() is True
    assert _wait(lambda: tr.snapshot()["state"] in ("done", "empty", "error")), tr.snapshot()
    snap = tr.snapshot()
    assert snap["state"] == "done", snap
    assert snap["games"] == 5 and snap["positions"] == 50, snap
    assert snap["left"] == 7 and snap["learned"] == 5, snap
    assert abs(snap["val_after"] - 1.10) < 1e-6 and abs(snap["val_before"] - 1.25) < 1e-6
    assert len(learner.calls) == 1 and len(learner.calls[0]) == 5
    # the signatures are remembered: the same games are never trained twice on this PC
    trained = store._trained_sigs()
    assert trained == {r.signature() for r in recs}, trained

    # a second click with the same games in the pool -> "empty", nothing is trained again
    tr._client = _FakeClient([(recs, {"games": 5, "left": 0, "total": 5})])
    assert tr.start() is True
    assert _wait(lambda: tr.snapshot()["state"] in ("done", "empty", "error"))
    assert tr.snapshot()["state"] == "empty", tr.snapshot()
    assert len(learner.calls) == 1, "the same games were trained twice"
    print("   5 games / 50 positions -> done; the same pool again -> empty, no retraining")


def test_trainer_always_available_and_fallbacks():
    print("\n[v3.24.1] the training job: always available, pool offline -> local games, no games -> empty")
    tmp = Path(tempfile.mkdtemp())

    # no --contrib-url: training still works, on the games this PC has seen
    tr = TR.EngineTrainer(url="", home=tmp, log=_silent)
    assert tr.snapshot()["state"] == "idle", tr.snapshot()
    assert tr.snapshot()["pool"] is False
    assert tr.start() is True
    assert _wait(lambda: tr.snapshot()["state"] == "empty")
    assert tr.snapshot()["state"] == "empty"

    # the local games train without any collector
    store = C.Store(tmp / "c0", log=_silent)
    local = [_record(seed=i, plies=10) for i in range(4)]
    for r in local:
        assert store.add(r) is True
    learner = _FakeLearner()
    tr = TR.EngineTrainer(url="", home=tmp, store=store, learner=learner, log=_silent)
    assert tr.start() is True
    assert _wait(lambda: tr.snapshot()["state"] == "done"), tr.snapshot()
    assert tr.snapshot()["games"] == 4 and len(learner.calls) == 1, tr.snapshot()
    assert store._trained_sigs() == {r.signature() for r in local}

    # a dead pool with local games: it trains on the local ones (pool offline)
    store2 = C.Store(tmp / "c1", log=_silent)
    for r in local:
        assert store2.add(r) is True
    tr = TR.EngineTrainer(home=tmp, store=store2, log=_silent,
                          client=_FakeClient(error=C.PoolError("connection refused")),
                          learner=_FakeLearner())
    assert tr.start() is True
    assert _wait(lambda: tr.snapshot()["state"] in ("done", "error")), tr.snapshot()
    assert tr.snapshot()["state"] == "done", tr.snapshot()
    assert "pool offline" in tr.snapshot()["line"], tr.snapshot()

    # a dead pool and nothing local: "error" with a readable line, never an exception
    store3 = C.Store(tmp / "c3", log=_silent)
    tr = TR.EngineTrainer(home=tmp, store=store3, log=_silent,
                          client=_FakeClient(error=C.PoolError("connection refused")),
                          learner=_FakeLearner())
    assert tr.start() is True
    assert _wait(lambda: tr.snapshot()["state"] == "error")
    assert "unreachable" in tr.snapshot()["title"], tr.snapshot()

    # the model did not improve: the games stay untrained and the state says so
    store2 = C.Store(tmp / "c2", log=_silent)
    recs = [_record(seed=i, plies=10) for i in range(3)]
    tr = TR.EngineTrainer(home=tmp, store=store2, log=_silent,
                          client=_FakeClient([(recs, {"games": 3, "left": 0})]),
                          learner=_FakeLearner(ok=False))
    assert tr.start() is True
    assert _wait(lambda: tr.snapshot()["state"] == "error")
    assert tr.snapshot()["error"] == "no improvement", tr.snapshot()
    assert store2._trained_sigs() == set(), "a failed pass must not mark the games trained"
    print("   no pool / local only / pool offline -> local / unreachable + empty -> error")


# --------------------------------------------------------------------------- 3. the launcher
def test_launcher_has_no_train_button():
    print("\n[v3.25] the launcher: no Train engine button any more (the model is trained offline)")
    s_ = LN.launcher_state({**BASE})
    assert "train" not in s_ and "train_progress" not in s_ and "pool_line" not in s_, s_
    assert not hasattr(LN, "TRAIN_RECT") and not hasattr(LN, "_train_caption")
    man = _FakeManager({**BASE, "state": "available", "latest": "3.25.0"})
    win = LN.LauncherWindow(TAG, manager=man, log=_silent)
    fake = _FakeTkModule(on_mainloop=lambda: win._tick())
    with _PatchedTk(fake):
        win.show()
    assert "train" not in win._hit, win._hit
    assert "play" in win._hit and "update" in win._hit, win._hit
    assert not hasattr(win, "trainer")
    print("   Play + Update only; launcher_state has no train slot, the window has no trainer")


class _FakeRoot:
    """A stand-in for the overlay's Tk root: records the `after` callbacks."""

    def __init__(self):
        self.afters: list = []

    def after(self, delay: int, fn=None):
        self.afters.append(fn)
        return "after#1"


def test_launcher_can_live_inside_the_overlay_root():
    print("\n[v3.24.1] the launcher as a Toplevel of the overlay root (the tray path)")
    man = _FakeManager({**BASE})
    master = object()
    win = LN.LauncherWindow(TAG, manager=man, master=master, log=_silent)
    fake = _FakeTkModule()
    with _PatchedTk(fake):
        res = win.show()
    assert res == "open", res                      # it returns at once: the overlay runs the loop
    assert fake.created and fake.created[0][0] == "Toplevel", fake.created
    assert fake.created[0][1] is master
    assert not any("mainloop" in c for c in (win.root.calls if win.root else [])), "no own loop"
    win._tick()                                   # the overlay's loop drives the window
    assert "play" in win._hit and "train" not in win._hit, win._hit
    # Play in the tray window only closes the window: the overlay keeps running
    win._click_play()
    assert "destroy" in win.root.calls if win.root is not None else True
    assert "quit" not in fake.last.calls, "a Toplevel must never quit the overlay's main loop"
    print("   Toplevel of the overlay root, show() -> 'open', Play closes only the window")


def test_tray_click_opens_the_launcher_window():
    print("\n[v3.24.1] the tray: a click opens the launcher window, not the old glass menu")
    from boardvlm import tray_lite as TL

    root = _FakeRoot()
    called: list[str] = []
    tray = TL.TrayLite(TAG, model=lambda: [], actions={}, log=_silent, root=root,
                       on_open=lambda: called.append("window"))
    assert tray.show_menu() is True
    assert _wait(lambda: bool(root.afters)), "the click was not posted to the main loop"
    assert called == [], "the window is built on the main thread, not in the worker"
    root.afters.pop(0)()                          # the main loop runs the posted callback
    assert called == ["window"], called
    # without on_open the old glass menu path is untouched
    tray2 = TL.TrayLite(TAG, model=lambda: [], actions={}, log=_silent, root=None)
    assert tray2.on_open is None
    print("   click -> root.after -> on_open() on the main thread; no on_open -> glass menu")


# --------------------------------------------------------------------------- 4. wiring
def test_lite_has_no_trainer_and_syncs_weights():
    print("\n[v3.25] lite.py: no EngineTrainer; the published weights come from engine_sync")
    with open(os.path.join(ROOT, "lite.py"), encoding="utf-8") as fh:
        src = fh.read()
    assert "EngineTrainer" not in src and "train_lite" not in src, "the trainer left the app"
    assert "trainer=" not in src and "trainer" not in src, "no trainer object is wired anywhere"
    # the tray still opens the launcher window on the overlay's Tk root
    assert "on_open=" in src and "_open_launcher" in src
    assert "master=overlay_root" in src
    assert "engine_sync" in src and 'a.engine_sync == "on"' in src
    print("   no trainer in lite.py; tray -> launcher; engine_sync is wired")


def test_train_lite_import_graph_stays_clean():
    print("\n[v3.24] train_lite imports: no requests / pystray / the full build's modules")
    code = (
        "import sys; sys.path.insert(0, %r); "
        "import boardvlm.train_lite, boardvlm.launcher, boardvlm.contrib, boardvlm.online_learn; "
        "mods = ['boardvlm.engine', 'boardvlm.live', 'boardvlm.updater', 'boardvlm.tray', "
        "'boardvlm.autoplay', 'requests', 'pystray']; "
        "print(','.join(m for m in mods if m in sys.modules))" % ROOT
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         timeout=180).stdout.strip()
    assert out == "", f"these modules must not be imported: {out}"
    print("   graph clean")


def _main() -> int:
    tests = [
        test_pool_is_shared_and_never_repeats_for_a_device,
        test_pool_http_endpoint_and_client,
        test_trainer_pulls_trains_and_remembers,
        test_trainer_always_available_and_fallbacks,
        test_launcher_has_no_train_button,
        test_launcher_can_live_inside_the_overlay_root,
        test_tray_click_opens_the_launcher_window,
        test_lite_has_no_trainer_and_syncs_weights,
        test_train_lite_import_graph_stays_clean,
    ]
    for t in tests:
        t()
    print(f"\nV{TAG} TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
