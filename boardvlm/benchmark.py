"""Report supplied measurements. Never infer capture performance from synthetic timings."""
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
    summary = {k: None if s.get(k) is None else round(float(s[k]), 3)
               for k in ("fps", "latency_ms", "fen_accuracy", "map")}
    ok = {"latency": None if summary["latency_ms"] is None else summary["latency_ms"] < TARGET_LATENCY_MS,
          "fps": None if summary["fps"] is None else summary["fps"] >= TARGET_FPS,
          "fen_accuracy": None if summary["fen_accuracy"] is None else summary["fen_accuracy"] >= TARGET_FEN_ACCURACY}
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
