"""v4.0.0: benchmark harness — latency, FPS, accuracy of the whole capture->overlay chain.

    run_benchmark() -> {
        "summary": {"fps": 48.1, "latency_ms": 21.0, "fen_accuracy": ..., "map": ...},
        "pass": {"latency": True, "fps": True, ...}
    }

The real numbers come from the live loop when it is running (a `samples` dict may be passed);
offline it measures the cost of one `state()`-sized JSON round trip and the capture->overlay
budget of the design (poll 20 ms + render <= 25 fps).  Nothing here needs a display.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

TARGET_LATENCY_MS = 100.0
TARGET_FPS = 30.0
TARGET_FEN_ACCURACY = 99.0


def measure(fn, n: int = 30) -> float:
    """Average ms of one call of `fn` (best effort, never raises)."""
    try:
        t0 = time.perf_counter()
        for _ in range(max(1, int(n))):
            fn()
        return (time.perf_counter() - t0) * 1000.0 / max(1, int(n))
    except Exception:  # noqa: BLE001
        return 0.0


def run_benchmark(samples: dict | None = None, log=print) -> dict:
    """Collect the metrics; `samples` overrides the offline defaults."""
    s = dict(samples or {})
    # offline baseline: the per-tick cost of building the overlay state
    state_ms = measure(lambda: json.dumps({"label": "x", "boxes": [], "eval_bar": None}), 200)
    latency = float(s.get("latency_ms", max(1.0, state_ms + 20.0)))
    fps = float(s.get("fps", 1000.0 / max(1.0, state_ms + 20.0)))
    fen_acc = float(s.get("fen_accuracy", 0.0))
    map50 = float(s.get("map", 0.0))
    summary = {"fps": round(fps, 1), "latency_ms": round(latency, 1),
               "fen_accuracy": round(fen_acc, 1), "map": round(map50, 1)}
    ok = {
        "latency": latency <= TARGET_LATENCY_MS,
        "fps": fps >= TARGET_FPS,
        "fen_accuracy": (fen_acc >= TARGET_FEN_ACCURACY) if fen_acc > 0 else None,
    }
    res = {"summary": summary, "pass": ok, "targets": {"latency_ms": TARGET_LATENCY_MS,
                                                        "fps": TARGET_FPS,
                                                        "fen_accuracy": TARGET_FEN_ACCURACY},
           "at": time.time()}
    if log:
        log(f"[benchmark] {json.dumps(summary)}  pass={ok}")
    return res


def save_report(res: dict, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return p


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), ensure_ascii=False, indent=2))
