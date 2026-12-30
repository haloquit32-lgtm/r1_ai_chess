"""v3.24.0-lite: "Train the engine" - the launcher's training job.

What it does (one click in the launcher):

    pull      GET <collector>/pool?device=<me>&want=<n>  -> the games the pool hands to
              THIS device: the collector gives every game to exactly one device, so two
              people never train on the same games;
    train     `online_learn.LocalLearner` fine-tunes the play network on those games
              (policy = the moves people played, value = the result, time = the seconds
              they spent) and keeps the new weights only when the held-out loss improved;
    remember  the signatures of the trained games are stored (`Store.mark_trained`), so
              the same game is never trained twice on this PC either.

The job runs in a thread and reports its state to the launcher:

    snapshot() -> {state, title, line, frac, games, positions, left, learned, error}

    state: idle | pulling | training | done | empty | error | unavailable

`unavailable` = no collector configured (`--contrib-url` / $CHESSVLM_CONTRIB_URL): the
launcher then shows no Train button at all, only the caption line.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Callable

from .contrib import PoolClient, PoolError, Store, user_home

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

        self.state: str = "idle" if self._client is not None else "unavailable"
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
        """Start a training pass.  False when there is no pool or a pass is already running."""
        if self._client is None:
            return False
        if self._thread is not None and self._thread.is_alive():
            return False
        self._stop.clear()
        with self._lock:
            self.error = None
            self.games = 0
            self.positions = 0
            self.val_before = self.val_after = None
        self._set("pulling", "Asking the shared pool", "downloading games nobody else got", 0.08)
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
            recs, meta = self._client.fetch(self.want)
            self.left = int(meta.get("left") or 0)
            # never train on a game this PC already learned (the pool should not hand it out
            # twice, but the local set is the last word)
            trained = self.store._trained_sigs()
            recs = [r for r in recs if r.valid() and r.signature() not in trained]
            if not recs:
                self._set("empty", "No new games for you",
                          "the pool has nothing new - play a game and it lands in the pool",
                          0.0)
                self.log("[train] the pool has no new games for this device")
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
            self.error = str(e)
            self._set("error", "The shared pool is unreachable", str(e)[:80], 0.0)
            self.log(f"[train] pool error: {e}")
        except Exception as e:  # noqa: BLE001 - training must never hurt the app
            self.error = str(e)
            self._set("error", "Training failed", str(e)[:80], 0.0)
            self.log(f"[train] failed: {e}")
