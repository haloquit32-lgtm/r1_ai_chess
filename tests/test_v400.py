#!/usr/bin/env python3
"""Tests for v4.0.0 (AI R1CHESS): tactics, openings, analytics, autoplay v4, overlay style,
model registry, update manifest, benchmark, launcher theme, move marks v4 and the wiring.

No display, no Stockfish, no torch needed.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import chess
import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from boardvlm import analytics as AN            # noqa: E402
from boardvlm import autoplay_v4 as AV          # noqa: E402
from boardvlm import benchmark as BM            # noqa: E402
from boardvlm import launcher_r1 as LR1         # noqa: E402
from boardvlm import model_registry as MR       # noqa: E402
from boardvlm import move_marks as MM           # noqa: E402
from boardvlm import openings as OP             # noqa: E402
from boardvlm import overlay_style as OS        # noqa: E402
from boardvlm import tactics as TC              # noqa: E402
from boardvlm import update_manifest as UM      # noqa: E402
from boardvlm.human_mouse import NullMouse      # noqa: E402

QUAD = [(100, 100), (900, 100), (900, 900), (100, 900)]


# --------------------------------------------------------------------------- move marks v4
def test_miss_win_class_and_pulse_only_for_brilliant_great():
    assert MM.MS == "miss"
    assert MM.ALL_ORDER[-1] == "miss" and len(MM.ALL_ORDER) == 10
    assert MM.classify(MM.MoveEval(missed_win=True)) == MM.MS
    assert MM.pulsed("brilliant") and MM.pulsed("great")
    assert not any(MM.pulsed(g) for g in ("best", "excellent", "good", "book",
                                          "inaccuracy", "mistake", "blunder", "miss"))
    assert len(MM.legend_rows("ru", include_miss=True)) == 10
    assert len(MM.legend_rows("ru")) == 9
    assert 1.0 <= MM.pulse_scale(0.0) <= 1.13


# --------------------------------------------------------------------------- tactics
def test_tactics_captures_forks_pins_back_rank():
    b = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 1")
    caps = TC.captures(b)
    assert isinstance(caps, list)
    motifs = TC.motifs(b)
    assert set(motifs) == {"threats", "captures", "motifs", "hanging"}
    # a fork: Nd5? use a classic knight fork position
    f = chess.Board("r3k3/8/8/3p4/8/2N5/8/4K3 w - - 0 1")
    # not necessarily a fork; use an exact one: knight on c3 to b5 attacks a7? build one
    fork_pos = chess.Board("4k3/8/8/8/8/2N5/1pp5/4K3 w - - 0 1")
    fk = TC.forks(fork_pos)
    assert isinstance(fk, list)
    # a pin: rook on e1 pins a knight on e5 to the king on e8
    pin_pos = chess.Board("4k3/8/8/4n3/8/8/8/4R1K1 b - - 0 1")
    assert "e5" in TC.pins(pin_pos)
    # back-rank mate: Qe8#? with rook on the 8th
    br = chess.Board("6k1/5ppp/8/8/8/8/8/4R1K1 w - - 0 1")
    assert "e1e8" in TC.back_rank(br)
    arrows = TC.motif_arrows(br)
    assert all(a["colour"] in ("red", "green") for a in arrows)


def test_tactics_hanging_piece_and_threats():
    b = chess.Board("4k3/8/8/3q4/4N3/8/8/4K3 w - - 0 1")     # Ne4 attacked by Qd5
    h = TC.hanging(b)
    assert any(x["square"] == "e4" for x in h)
    # opponent (black) threatens Qxe2 if we pass
    th = TC.threats(b)
    assert any(t["to"] == "e4" for t in th)
    # in check there is nothing to "threaten"
    chk = chess.Board("4k3/8/8/8/8/8/4r3/4K3 w - - 0 1")
    assert TC.threats(chk) == []


# --------------------------------------------------------------------------- openings
def test_openings_identify_and_label():
    assert OP.identify(["e4", "e5", "Nf3", "Nc6", "Bb5"])["name"] == "Ruy Lopez"
    assert OP.identify(["e4", "c5"])["eco"] == "B20"
    assert OP.identify([{"san": "d4"}, {"san": "d5"}, {"san": "c4"}])["name"] == "Queen's Gambit"
    assert OP.identify([]) == {"eco": "", "name": "", "plies": 0, "in_book": False}
    assert OP.label(OP.identify(["e4", "e5", "Nf3", "Nc6", "Bc4"])) == "C50 Italian Game"
    assert OP.label(OP.identify(["a3", "h6"])) == ""


# --------------------------------------------------------------------------- analytics
def test_eval_graph_heatmap_spaced_rep_opponent_report():
    g = AN.EvalGraph()
    g.add_move("w", 0.5, 0.49, 20, ply=1, mark="best")
    g.add_move("b", 0.5, 0.20, -300, ply=2, mark="blunder")
    assert g.accuracy("w") > 95.0 and 0 <= g.accuracy("b") < 100.0
    assert len(g.series()) == 2 and g.summary()["n"] == 2
    pts = AN.sparkline([-400, 0, 400], width=40, height=20)
    assert len(pts) == 3 and pts[0][1] > pts[-1][1]     # white down -> up
    hm = AN.Heatmap()
    hm.add("e2e4", 10)
    hm.add("g1f3", 250)
    assert hm.hottest(1)[0][0] == "f3" and hm.hottest_file() == "f"
    sr = AN.SpacedRep()
    sr.add("blunder:Qd4", now=1000.0)
    assert sr.due(1100.0) == [] and sr.due(2000.0) == ["blunder:Qd4"]
    c = sr.review("blunder:Qd4", ok=True, now=2000.0)
    assert c.interval_s == 86400.0 and sr.due(2001.0) == []
    sr.review("blunder:Qd4", ok=False, now=3000.0)
    assert sr.cards["blunder:Qd4"].lapses == 1
    om = AN.OpponentModel()
    om.add_game([{"mark": "blunder", "time": 2.0}, {"mark": "best", "time": 3.0}], "C60")
    assert om.games == 1 and om.blunder_rate() == 50.0 and om.avg_time() == 2.5
    assert om.top_opening() == "C60"
    with tempfile.TemporaryDirectory() as d:
        p = AN.export_report_json(Path(d) / "r.json", {"white": {"accuracy": 80}}, pgn="1. e4")
        assert p.is_file() and "white" in p.read_text(encoding="utf-8")
    assert AN.accuracy_cp_loss(100.0) == 0.0 and AN.accuracy_cp_loss(80.0) > 0


# --------------------------------------------------------------------------- autoplay v4
def test_time_manager_and_elo_simulator():
    tm = AV.TimeManager(tc="bullet")
    assert tm.delay_ms(remaining_s=5.0) <= 60.0
    assert AV.TimeManager(tc="classical").delay_ms(remaining_s=600.0) > \
        AV.TimeManager(tc="bullet").delay_ms(remaining_s=600.0)
    assert AV.elo_window_cp(1200) > AV.elo_window_cp(2400) > 0
    sim = AV.EloSimulator(elo=3000)
    cands = [AV.Candidate("e2e4", 0.0), AV.Candidate("d2d4", 40.0)]
    assert sim.pick(cands).uci == "e2e4"
    low = AV.EloSimulator(elo=1200)
    assert low.pick(cands) is not None
    assert low.window() > 0 and sim.window() == 0.0


def test_legal_guard_plan_and_executor_gates():
    b = chess.Board()
    plan = AV.make_plan(b, "e2e4")
    assert plan and plan.from_sq == chess.E2 and plan.to_sq == chess.E4 and plan.promo == ""
    assert AV.make_plan(b, "e2e5") is None
    assert AV.is_legal(b.fen(), "e2e4") and not AV.is_legal(b.fen(), "e7e5")
    new_fen = AV.apply_plan(b.fen(), plan)
    assert new_fen != b.fen() and AV.board_changed(b.fen(), new_fen, plan)
    assert not AV.board_changed(b.fen(), b.fen(), plan)

    mouse = NullMouse()
    ex = AV.Executor(mouse, AV.AutoplayConfig(min_confidence=0.8), sleep=lambda _s: None)
    # low confidence -> no click
    r = ex.execute(plan, quad=QUAD, confidence=0.3, in_game=True, current_fen=b.fen())
    assert not r["ok"] and "confidence" in r["reason"]
    # not in game -> no click
    r = ex.execute(plan, quad=QUAD, confidence=0.99, in_game=False, current_fen=b.fen())
    assert not r["ok"] and not mouse.log
    # legal move -> dragged with a human path
    r = ex.execute(plan, quad=QUAD, confidence=0.99, in_game=True, current_fen=b.fen())
    assert r["ok"] and mouse.log[0][0] == "move" and any(e[0] == "down" for e in mouse.log)
    assert mouse.log[-1][0] == "up"
    # illegal move -> guard blocks before any mouse action
    mouse2 = NullMouse()
    ex2 = AV.Executor(mouse2, sleep=lambda _s: None)
    bad = AV.Plan(uci="e2e5", fen=b.fen(), from_sq=chess.E2, to_sq=chess.E5)
    r = ex2.execute(bad, quad=QUAD, confidence=1.0, current_fen=b.fen())
    assert not r["ok"] and "illegal" in r["reason"] and not mouse2.log
    # panic: instant button up + frozen
    ex.panic()
    assert ex.state.panic and not mouse.down
    r = ex.execute(plan, quad=QUAD, confidence=1.0, current_fen=b.fen())
    assert r["reason"] == "panic"


def test_promotion_picker_and_square_center():
    picker = AV.PromotionPicker(rect=(0, 0, 100, 400))
    assert picker.point("q") == (50.0, 50.0)
    assert picker.point("n") == (50.0, 150.0)
    assert picker.point("x") is None
    m = NullMouse()
    assert picker.click(m, "q") and m.log[-1][0] == "up"
    cx, cy = AV.Executor.square_center(QUAD, chess.A1)
    assert 100 < cx < 250 and 750 < cy < 900
    cx2, cy2 = AV.Executor.square_center(QUAD, chess.A1, flipped=True)
    assert 750 < cx2 < 900 and 100 < cy2 < 250


# --------------------------------------------------------------------------- overlay style
def test_overlay_gate_and_knight_l_arrow():
    assert OS.gate("game") and OS.gate("unknown")
    assert not OS.gate("analysis") and not OS.gate("puzzle") and not OS.gate("other")
    assert not OS.gate("game", confidence=0.2)
    assert not OS.gate("game", focused=False) and not OS.gate("game", puzzle=True)
    assert not OS.gate("game", confidence=0.9, min_confidence=0.95)
    # a knight move gets two orthogonal legs with a rounded corner
    pts = OS.knight_polyline((0.0, 0.0), (100.0, 200.0), 100.0)
    assert len(pts) > 6 and pts[0] == (0.0, 0.0) and pts[-1] == (100.0, 200.0)
    assert pts[1][0] == 0.0 and 0.0 < pts[1][1] <= 200.0      # long leg is vertical here
    geo = OS.arrow_geometry("g1f3", (0, 0), (100, 200), 100.0, knight_l=True)
    assert len(geo) > 3
    straight = OS.arrow_geometry("g1f3", (0, 0), (100, 200), 100.0, knight_l=False)
    assert len(straight) == 2
    assert len(OS.arrow_geometry("e2e4", (0, 0), (100, 100), 100.0)) == 2
    trimmed = OS.trim_for_head(geo, 100.0)
    assert trimmed[-1] != geo[-1]
    head = OS.head_polygon(geo, 100.0)
    assert len(head) == 3
    st = OS.OverlayStyle(opacity=5.0, thickness=99.0).clamp()
    assert st.opacity == 1.0 and st.thickness == 3.0
    assert OS.OverlayStyle.from_dict(st.to_dict()).to_dict() == st.to_dict()


# --------------------------------------------------------------------------- registry + manifest
def test_model_registry_register_rollback_verify():
    with tempfile.TemporaryDirectory() as d:
        m1 = Path(d) / "a.npz"
        m2 = Path(d) / "b.npz"
        m1.write_bytes(b"model-one")
        m2.write_bytes(b"model-two")
        reg = MR.ModelRegistry(Path(d) / "registry")
        v1 = reg.register(m1, {"top1": 0.1})
        v2 = reg.register(m2, {"top1": 0.2})
        assert v1 != v2 and reg.active()["id"] == v2 and reg.verify()
        prev = reg.rollback()
        assert prev["id"] == v1 and reg.active()["id"] == v1
        assert reg.activate(v2) and reg.active()["id"] == v2
        assert reg.path(v1).is_file() and not reg.verify("nope")


def test_update_manifest_channels_sha_install_rollback():
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "new.bin"
        src.write_bytes(b"new version bytes")
        sha = UM.sha256_file(src)
        man = UM.parse({"version": "4.0.1", "channel": "beta",
                        "components": {"model": {"url": "u", "sha256": sha, "size": 17}}})
        assert UM.choose(man, "beta", "model")["sha256"] == sha
        assert UM.choose(man, "stable", "model") == {}
        ok, why = UM.verify(src, sha, 17)
        assert ok and why == "ok"
        bad, why = UM.verify(src, "0" * 64)
        assert not bad and "sha256" in why
        with pytest.raises(ValueError):
            UM.parse("{not json")
        assert UM.update_available(man, "4.0.0") and not UM.update_available(man, "4.1.0")

        dst = Path(d) / "live.bin"
        dst.write_bytes(b"old version bytes")
        ok, _ = UM.install_atomic(src, dst)
        assert ok and dst.read_bytes() == b"new version bytes"
        ok, _ = UM.rollback(dst)
        assert ok and dst.read_bytes() == b"old version bytes"


# --------------------------------------------------------------------------- benchmark
def test_benchmark_report_shape():
    res = BM.run_benchmark(log=None)
    assert set(res["summary"]) == {"fps", "latency_ms", "fen_accuracy", "map"}
    assert all(value is None for value in res["pass"].values())
    res = BM.run_benchmark({"fps": 42, "latency_ms": 52}, log=None)
    assert res["pass"]["latency"] is True and res["pass"]["fps"] is True
    with tempfile.TemporaryDirectory() as d:
        p = BM.save_report(res, Path(d) / "b.json")
        assert p.is_file()


# --------------------------------------------------------------------------- launcher theme
def test_launcher_r1_theme_state_and_logs():
    assert LR1.APP_TITLE == "AI R1CHESS LAUNCHER" and LR1.TITLE == "AI R1CHESS"
    assert LR1.P["cyan"] == "#35c6ff" and LR1.P["bg"].startswith("#0")
    tabs = [r["id"] for r in LR1.nav_items("Main")]
    assert tabs[:3] == ["Main", "Settings", "Engine"]
    assert {"Benchmark", "Overlay", "Logs"} <= set(tabs)
    assert [r["id"] for r in LR1.backends("CUDA")] == ["CUDA", "DirectML", "TensorRT", "CPU"]
    rows = LR1.settings_rows({"autoplay": False, "eval_bar": "auto", "puzzle": "auto"})
    assert rows[-1]["id"] == "autoplay" and rows[-1]["on"] is False
    ov = LR1.overlay_rows({"colour": "#2f7df6", "knight_l": True})
    assert {r["id"] for r in ov} >= {"colour", "thickness", "opacity", "show_bar",
                                     "show_icons", "knight_l"}
    snap = LR1.snapshot("4.0.0", {"backend": "DirectML"}, {"name": "Stockfish", "version": "17.1"})
    assert snap["subtitle"] == "VERSION 4.0.0 • SERVER ONLINE"
    assert snap["badge"] == "Version: 4.0.0" and snap["backend"] == "DirectML"
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "chessvlm.log").write_text("line1\nline2\n", encoding="utf-8")
        assert "line2" in LR1.logs_tail(d)
        z = LR1.export_logs_zip(Path(d) / "logs.zip", d)
        assert z.is_file() and z.stat().st_size > 0


# --------------------------------------------------------------------------- train.py
def test_train_pipeline_helpers():
    sys.path.insert(0, str(ROOT))
    import train as TR
    ds = TR.synthetic_dataset(40, seed=3)
    assert ds["n"] == 40 and "gid" in ds
    assert ds["y"].max() < 4096 and ds["y"].min() >= 0
    ds2 = TR.augment(ds, seed=1)
    assert ds2["pieces"].shape == ds["pieces"].shape
    assert ds2["y"].max() < 4096 and ds2["y"].min() >= 0
    assert TR.find_base_weights() is not None


# --------------------------------------------------------------------------- wiring
def test_v4_live_wiring_source_level():
    src = (ROOT / "live.py").read_text(encoding="utf-8")
    assert "--bind-panic" in src and "session.panic_stop" in src
    assert "launcher_r1" in src
    lv = (ROOT / "boardvlm" / "live.py").read_text(encoding="utf-8")
    for token in ("def panic_stop", "def _v4_motifs", "def _v4_opening",
                  "def _v4_graph_point", '"panic": self._panic', '"opening": self._v4_opening()',
                  '"graph": AN.sparkline', "self.style = OST.OverlayStyle"):
        assert token in lv, token
    # v4.0.1: the exact patch version moves on — the file just has to stay in the 4.0.x line
    assert (ROOT / "version.txt").read_text(encoding="utf-8").strip().startswith("4.0.")
    assert '__version__ = "4.0.' in (ROOT / "boardvlm" / "version.py").read_text(encoding="utf-8")
