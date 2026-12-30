"""v3.24.0-lite: "Train the engine" - the launcher's training job.

What it does (one click in the launcher):

    pull      GET <collector>/pool?device=<me>&want=<n>  -> the games of the ONE shared
              pool this device has not had yet (the collector never hands a device the
              same game twice, but every device trains on the same pool);
    train     `online_learn.LocalLearner` fine-tunes the play network on those games
              (policy = the moves people played, value = the result, time = the seconds
              they spent) and keeps the new weights only when the held-out loss improved;
    remember  the signatures of the trained games are stored (`Store.mark_trained`), so
              the same game is never trained twice on this PC either.

v3.24.1: the training is ALWAYS available.  Without a collector it trains on the games
this PC has seen (`Store.waiting_train()`); with one it trains on the shared pool plus the
local games that are not trained in yet.  Every device's games end up in the same pool
(they are uploaded as shards), so all users' games are learned in one place.

The job runs in a thread and reports its state to the launcher:

    snapshot() -> {state, title, line, frac, games, positions, left, learned, pool, error}

    state: idle | pulling | training | done | empty | error
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Callable

from .contrib import GameRecord, PoolClient, PoolError, Store, user_home

GameRecordLike = GameRecord

# how many games one "Train engine" click asks the pool for
DEFAULT_WANT = 40
# the pool is only asked when the collector is an HTTP endpoint
HTTP_PREFIXES = ("http://", "https://")


class EngineTrainer:
    """Background training job behind the launcher's "Train engine" button."""

    def __init__(self, *, url: str | None = None, home=None, want: int = DEFAULT_WANT,
                 app: str = "", log: Callable[[str], None] = print,
                 learner=None, client=None, store: Store | None = None):
        self.url = str(url or "").strip()
        self.home = Path(home) if home else user_home()
        self.want = int(want)
        self.app = str(app)
        self.log = log
        # the same store the collector writes into: the trained signatures and the counters
        # are one set of numbers for the whole app
        self.store = store or Store(self.home / "contrib", log=log)
        self._learner = learner
        if client is not None:
            self._client = client
        elif self.url.lower().startswith(HTTP_PREFIXES):
            self._client = PoolClient(self.url, device=self.store.device)
        else:
            self._client = None

        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

        # v3.24.1: training is always available - the pool is optional, not required
        self.state: str = "idle"
        self.title: str = ""
        self.line: str = ""
        self.frac: float = 0.0
        self.games: int = 0
        self.positions: int = 0
        self.left: int = 0
        self.error: str | None = None
        self.val_before: float | None = None
        self.val_after: float | None = None

    # ------------------------------------------------------------------ state
    def snapshot(self) -> dict:
        """What the launcher draws (cheap, never raises)."""
        with self._lock:
            st = self.store.stats()
            return {
                "state": self.state, "title": self.title, "line": self.line,
                "frac": float(self.frac), "games": int(self.games),
                "positions": int(self.positions), "left": int(self.left),
                "learned": int(st.get("trained") or 0),
                "pool": self._client is not None,          # v3.24.1: shared pool configured?
                "last_train": self.store._state.get("last_train"),
                "val_before": self.val_before, "val_after": self.val_after,
                "error": self.error,
            }

    def _set(self, state: str, title: str = "", line: str = "", frac: float = 0.0) -> None:
        with self._lock:
            self.state = state
            self.title = title
            self.line = line
            self.frac = float(frac)

    @property
    def busy(self) -> bool:
        return self.state in ("pulling", "training")

    # ------------------------------------------------------------------ run
    def start(self) -> bool:
        """Start a training pass.  False when a pass is already running (v3.24.1: always on)."""
        if self._thread is not None and self._thread.is_alive():
            return False
        self._stop.clear()
        with self._lock:
            self.error = None
            self.games = 0
            self.positions = 0
            self.val_before = self.val_after = None
        if self._client is not None:
            self._set("pulling", "Asking the shared pool", "downloading new games for you", 0.08)
        else:
            self._set("pulling", "Collecting this PC's games", "no shared pool configured", 0.08)
        self._thread = threading.Thread(target=self._run, name="chessvlm-lite-train", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop.set()

    def _learner_obj(self):
        if self._learner is None:
            from .online_learn import LocalLearner        # lazy: numpy + play_net only
            self._learner = LocalLearner(home=self.home, log=self.log)
        return self._learner

    def _run(self) -> None:
        try:
            # v3.24.1: the shared pool (games this device has not had yet) + the games this
            # PC has seen and not trained on yet - one training set, nothing learned twice
            trained = self.store._trained_sigs()
            recs: list[GameRecordLike] = []
            seen: set[str] = set()
            if self._client is not None:
                pool_recs, meta = self._client.fetch(self.want)
                self.left = int(meta.get("left") or 0)
                for r in pool_recs:
                    if r.valid() and r.signature() not in trained and r.signature() not in seen:
                        recs.append(r)
                        seen.add(r.signature())
            for r in self.store.waiting_train():
                if r.valid() and r.signature() not in trained and r.signature() not in seen:
                    recs.append(r)
                    seen.add(r.signature())
            if not recs:
                self._set("empty", "No new games to train on",
                          "play a game - it goes to the shared pool and comes back to train",
                          0.0)
                self.log("[train] nothing new to train on")
                return
            self.games = len(recs)
            self.positions = sum(r.positions() for r in recs)
            self._set("training", f"Training the engine on {self.games} games",
                      f"{self.positions} positions", 0.55)
            self.log(f"[train] training on {self.games} games / {self.positions} positions")
            res = self._learner_obj().train(recs)
            if not res or not res.get("ok"):
                reason = str((res or {}).get("reason") or "no improvement")
                self.error = reason
                self._set("error", "Training did not improve the model", reason, 0.0)
                return
            self.val_before = float(res.get("val_before") or 0.0)
            self.val_after = float(res.get("val_after") or 0.0)
            self.store.mark_trained([r.signature() for r in recs],
                                    counted=int(res.get("games") or self.games))
            self._set("done", f"Engine trained on {self.games} games",
                      f"val {self.val_before:.3f} -> {self.val_after:.3f} · "
                      f"{self.positions} positions", 1.0)
            self.log(f"[train] done: {self.games} games, val {self.val_before:.3f} -> "
                     f"{self.val_after:.3f}")
        except PoolError as e:
            # the pool is down: fall back to the games this PC has (if there are any)
            self.log(f"[train] pool error: {e} - training on this PC's games only")
            local = [r for r in self.store.waiting_train()
                     if r.valid() and r.signature() not in self.store._trained_sigs()]
            if local:
                try:
                    self.games = len(local)
                    self.positions = sum(r.positions() for r in local)
                    self._set("training", f"Training the engine on {self.games} games",
                              f"{self.positions} positions (pool offline)", 0.55)
                    res = self._learner_obj().train(local)
                    if res and res.get("ok"):
                        self.val_before = float(res.get("val_before") or 0.0)
                        self.val_after = float(res.get("val_after") or 0.0)
                        self.store.mark_trained([r.signature() for r in local],
                                                counted=int(res.get("games") or self.games))
                        self._set("done", f"Engine trained on {self.games} games",
                                  f"val {self.val_before:.3f} -> {self.val_after:.3f} · "
                                  f"{self.positions} positions · pool offline", 1.0)
                        return
                    self.error = str((res or {}).get("reason") or "no improvement")
                    self._set("error", "Training did not improve the model", self.error, 0.0)
                    return
                except Exception as e2:  # noqa: BLE001
                    self.log(f"[train] local fallback failed: {e2}")
            self.error = str(e)
            self._set("error", "The shared pool is unreachable", str(e)[:80], 0.0)
        except Exception as e:  # noqa: BLE001 - training must never hurt the app
            self.error = str(e)
            self._set("error", "Training failed", str(e)[:80], 0.0)
            self.log(f"[train] failed: {e}")
