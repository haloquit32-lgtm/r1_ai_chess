#!/usr/bin/env python3
"""Tests for v3.24.0-lite -- "Train the engine" and the shared pool.

What is checked here:

  * the pool (tools/collector_server.py): every game the collector holds is handed out to
    exactly ONE device - two people never get the same games; the assignments survive a
    restart of the collector; the counters say how many games are left;
  * GET /pool?device=<id>&want=<n> + contrib.PoolClient: a real HTTP round-trip, a shard
    back, "no games left" is an empty list, not an error;
  * the training job (boardvlm.train_lite.EngineTrainer): pull -> train -> done, the
    trained signatures are remembered (never trained twice), "empty" when the pool has
    nothing new, "unavailable" without a collector, "error" when the pool is unreachable;
  * the launcher: the Train button, its progress block (title + percent + bar), the
    caption line, and a click on the button starts the trainer;
  * lite.py hands the trainer to the launcher and reloads the brain after a training pass;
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

TAG = "3.24.0-lite"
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
def test_pool_gives_every_game_to_one_device_only():
    print("\n[v3.24] the pool: one game - one device")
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
    assert sa.isdisjoint(sb), "two devices were given the same games"
    assert col.left() == 0, col.left()
    assert col.take_pool("devC", 3) == [], "the pool handed out games twice"
    st = col.stats()
    assert st["pool_games"] == 6 and st["assigned"] == 6 and st["left"] == 0, st

    # the assignments survive a restart of the collector: nobody gets the same game again
    col2 = CS.Collector(tmp / "store", log=_silent)
    assert col2.take_pool("devD", 6) == [], "assignments were forgotten on restart"
    assert col2.stats()["assigned"] == 6
    print("   6 games -> devA 3, devB 3, nothing repeated, remembered across a restart")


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
        assert len(ra) == 4 and len(rb) == 2, (len(ra), len(rb))
        assert {r.signature() for r in ra}.isdisjoint({r.signature() for r in rb})
        assert ma["games"] == 4 and ma["left"] == 2, ma
        assert mb["left"] == 0, mb
        # the pool is empty now: an empty list, not an error
        rc, mc = a.fetch(4)
        assert rc == [] and mc["games"] == 0, (rc, mc)
        # the games that came back are real, valid games
        assert all(r.valid() for r in ra + rb)
        # a dead collector is a PoolError (the launcher shows it, the app keeps running)
        dead = C.PoolClient("http://127.0.0.1:1", device="devA", timeout=0.4)
        try:
            dead.fetch(1)
            raise AssertionError("a dead pool must raise PoolError")
        except C.PoolError:
            pass
        print("   devA 4 games, devB the other 2, then 'no games left'; dead pool -> PoolError")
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


def test_trainer_unavailable_and_errors():
    print("\n[v3.24] the training job: no collector, a dead collector, a model that did not improve")
    tmp = Path(tempfile.mkdtemp())

    # no --contrib-url: the launcher shows no Train button at all
    tr = TR.EngineTrainer(url="", home=tmp, log=_silent)
    assert tr.snapshot()["state"] == "unavailable", tr.snapshot()
    assert tr.start() is False

    # a dead pool -> "error" with a readable line, never an exception
    store = C.Store(tmp / "c1", log=_silent)
    tr = TR.EngineTrainer(home=tmp, store=store, log=_silent,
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
    print("   unavailable / unreachable pool / no improvement - all reported, nothing raised")


# --------------------------------------------------------------------------- 3. the launcher
def test_launcher_state_has_the_training_slot():
    print("\n[v3.24] the launcher model: Train button, progress block, caption")
    # no trainer at all (v3.23 behaviour): no training slot
    s = LN.launcher_state({**BASE})
    assert s["train"] is None and s["train_progress"] is None and s["pool_line"] == ""

    # idle: the button + the caption
    s = LN.launcher_state({**BASE}, {"state": "idle", "left": 120, "learned": 56})
    assert s["train"] == "Train engine" and s["train_progress"] is None, s
    assert "120 games left in the pool" in s["pool_line"] and "you learned 56" in s["pool_line"]

    # unavailable: no button, the caption says why
    s = LN.launcher_state({**BASE}, {"state": "unavailable"})
    assert s["train"] is None and "not configured" in s["pool_line"], s

    # pulling / training: the progress block replaces the button
    s = LN.launcher_state({**BASE}, {"state": "training", "frac": 0.55,
                                     "title": "Training the engine on 12 games",
                                     "line": "140 positions"})
    p = s["train_progress"]
    assert s["train"] is None and p is not None, s
    assert p["percent"] == 55 and p["title"].startswith("Training"), p
    assert p["line"] == "140 positions"

    # done: the button is back and the caption reports the pass
    s = LN.launcher_state({**BASE}, {"state": "done", "games": 12, "positions": 140,
                                     "val_before": 1.234, "val_after": 1.111})
    assert s["train"] == "Train engine", s
    assert "Trained on 12 games" in s["pool_line"] and "1.234" in s["pool_line"], s["pool_line"]

    # empty / error: the button stays, the caption explains
    s = LN.launcher_state({**BASE}, {"state": "empty"})
    assert s["train"] == "Train engine" and "No new games" in s["pool_line"]
    s = LN.launcher_state({**BASE}, {"state": "error", "error": "timed out"})
    assert s["train"] == "Train engine" and "timed out" in s["pool_line"]
    print("   idle / unavailable / training / done / empty / error")


class _FakeTrainer:
    def __init__(self, snap: dict):
        self.snap = dict(snap)
        self.calls: list[str] = []

    def snapshot(self) -> dict:
        return dict(self.snap)

    def start(self) -> bool:
        self.calls.append("start")
        self.snap = {**self.snap, "state": "pulling", "frac": 0.08,
                     "title": "Asking the shared pool", "line": "downloading games"}
        return True

    def stop(self) -> None:
        self.calls.append("stop")


def test_launcher_train_button_starts_the_trainer():
    print("\n[v3.24] the launcher: a click on Train engine starts the job")
    man = _FakeManager({**BASE})
    trainer = _FakeTrainer({"state": "idle", "left": 40, "learned": 0})
    win = LN.LauncherWindow(TAG, manager=man, trainer=trainer, log=_silent)
    tx = (LN.TRAIN_RECT[0] + LN.TRAIN_RECT[2]) / 2.0
    ty = (LN.TRAIN_RECT[1] + LN.TRAIN_RECT[3]) / 2.0

    def _play_user():
        win._tick()
        assert "train" in win._hit, win._hit
        win._on_press(_Ev(tx, ty))
        win._on_release(_Ev(tx, ty))
        win._tick()                       # the bar follows the job
        win._click_play()                 # the user presses Play next

    fake = _FakeTkModule(on_mainloop=_play_user)
    with _PatchedTk(fake):
        res = win.show()
    assert res == "play", res
    assert trainer.calls == ["start"], trainer.calls
    assert win._view["train_progress"] is not None, win._view
    assert win._view["train_progress"]["percent"] == 8, win._view
    assert "train" not in win._hit, "the button must be replaced by the progress block"
    print("   Train engine -> trainer.start() -> the progress block is drawn")


def test_launcher_without_trainer_has_no_training_slot():
    print("\n[v3.24] the launcher: no trainer -> no Train button, v3.23 layout intact")
    man = _FakeManager({**BASE, "state": "available", "latest": "3.24.1"})
    win = LN.LauncherWindow(TAG, manager=man, log=_silent)
    fake = _FakeTkModule(on_mainloop=lambda: win._tick())
    with _PatchedTk(fake):
        win.show()
    assert "train" not in win._hit, win._hit
    assert "update" in win._hit, "the Update button must still be there"
    print("   update slot untouched, no Train button without a pool")


# --------------------------------------------------------------------------- 4. wiring
def test_lite_passes_the_trainer_to_the_launcher():
    print("\n[v3.24] lite.py: EngineTrainer -> LauncherWindow, brain reloaded after a pass")
    with open(os.path.join(ROOT, "lite.py"), encoding="utf-8") as fh:
        src = fh.read()
    assert "from boardvlm.train_lite import EngineTrainer" in src
    assert "trainer=trainer" in src, "the launcher must get the training job"
    assert 'if LN.LauncherWindow(' in src, "v3.23's launcher call shape must stay"
    assert 'trainer.snapshot().get("state")' in src, "the brain is reloaded after training"
    assert "brain = LiteBrain(a.weights)" in src
    print("   lite.py: trainer -> launcher -> Play -> LiteBrain reloaded")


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
        test_pool_gives_every_game_to_one_device_only,
        test_pool_http_endpoint_and_client,
        test_trainer_pulls_trains_and_remembers,
        test_trainer_unavailable_and_errors,
        test_launcher_state_has_the_training_slot,
        test_launcher_train_button_starts_the_trainer,
        test_launcher_without_trainer_has_no_training_slot,
        test_lite_passes_the_trainer_to_the_launcher,
        test_train_lite_import_graph_stays_clean,
    ]
    for t in tests:
        t()
    print(f"\nV{TAG} TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
