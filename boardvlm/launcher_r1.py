"""v4.0.0: the AI R1CHESS launcher — the sci-fi launcher from the reference picture.

Layout (same as the reference):

    ┌ title bar:  AI R1CHESS LAUNCHER                         _  □  × ┐
    │ ┌ sidebar ─────┐  ┌ banner (futuristic board) ──────────────┐   │
    │ │ ♞ AI R1CHESS │  │  AI R1CHESS CLIENT                      │   │
    │ │  Main        │  │  VERSION 4.0.0 • SERVER ONLINE          │   │
    │ │  Settings    │  └─────────────────────────────────────────┘   │
    │ │  Engine      │            ┌ Version: 4.0.0 ┐  ┌ ▶ PLAY ┐      │
    │ │  Benchmark   │            └────────────────┘  │ LAUNCH │      │
    │ │  Overlay     │                                └────────┘      │
    │ │  Logs        │                                                │
    │ └──────────────┘                                                │
    └─────────────────────────────────────────────────────────────────┘

Theme: dark navy `#0b1826`, panels `#122338`, cyan accent `#35c6ff`, glow `#7fe6ff`.

Pure state functions (`nav_items`, `settings_rows`, `backends`, `overlay_rows`,
`snapshot`) are tested without a display; `LauncherR1.show()` is the Tk window.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from . import settings as ST

APP_TITLE = "AI R1CHESS LAUNCHER"
TITLE = "AI R1CHESS"
CLIENT = "AI R1CHESS CLIENT"

# --------------------------------------------------------------------------- theme
P = {
    "bg": "#07121e",          # the window
    "panel": "#0e1f33",       # sidebar / cards
    "panel2": "#122a44",
    "panel_hi": "#17395a",
    "border": "#1f4566",
    "hair": "#2a5b83",
    "text": "#e8f6ff",
    "muted": "#7da6c4",
    "cyan": "#35c6ff",
    "cyan_hi": "#7fe6ff",
    "cyan_lo": "#1795d6",
    "blue": "#2f7df6",
    "ok": "#3ddc84",
    "warn": "#f7a63b",
    "bad": "#ff5f6d",
    "off": "#274358",
}

W, H = 1120, 680
SIDEBAR_W = 210
TITLE_H = 46

TABS = ("Main", "Settings", "Engine", "Benchmark", "Overlay", "Logs")
BACKENDS = ("CUDA", "DirectML", "TensorRT", "CPU")


def nav_items(active: str = "Main") -> list[dict]:
    """Sidebar rows: the four reference tabs first, then the extra v4 tabs."""
    order = ["Main", "Settings", "Engine", "Benchmark", "Overlay", "Logs"]
    return [{"id": t, "on": t == active} for t in order]


def backends(active: str = "CUDA") -> list[dict]:
    return [{"id": b, "on": b.casefold() == str(active).casefold()} for b in BACKENDS]


def settings_rows(st: dict) -> list[dict]:
    """The Settings tab: the same toggles as v3.27 (all on except autoplay)."""
    rows = [
        ("move_marks", "Move marks", bool(st.get("move_marks", True))),
        ("eval_bar", "Eval bar", str(st.get("eval_bar", "auto")) != "off"),
        ("pgn_export", "PGN hotkey", bool(st.get("pgn_export", True))),
        ("game_detect", "My game only", bool(st.get("game_detect", True))),
        ("game_review", "Game review", bool(st.get("game_review", True))),
        ("puzzle", "Puzzle mode", str(st.get("puzzle", "auto")) != "off"),
        ("threats", "Threats & motifs", bool(st.get("threats", True))),
        ("autoplay", "Auto-play", bool(st.get("autoplay", False))),
    ]
    return [{"id": k, "title": t, "on": v} for k, t, v in rows]


def overlay_rows(style: dict) -> list[dict]:
    """Overlay Editor rows (colour, thickness, opacity, eval bar, icons, knight L-arrow)."""
    return [
        {"id": "colour", "title": "Arrow colour", "value": style.get("colour", "#2f7df6")},
        {"id": "thickness", "title": "Thickness", "value": style.get("thickness", 1.0)},
        {"id": "opacity", "title": "Opacity", "value": style.get("opacity", 0.88)},
        {"id": "show_bar", "title": "Eval bar", "value": bool(style.get("show_bar", True))},
        {"id": "show_icons", "title": "Move icons", "value": bool(style.get("show_icons", True))},
        {"id": "knight_l", "title": "Knight L-arrow", "value": bool(style.get("knight_l", True))},
        {"id": "glow", "title": "Glow", "value": bool(style.get("glow", True))},
    ]


def snapshot(version: str, st: dict, engine: dict | None = None,
             online: bool | None = None) -> dict:
    """Banner texts and the badge (pure, tests read it)."""
    eng = engine or {}
    return {
        "title": APP_TITLE,
        "client": CLIENT,
        "version": str(version),
        "online": True if online is None else bool(online),
        "subtitle": f"VERSION {version} • SERVER {'ONLINE' if (online is None or online) else 'OFFLINE'}",
        "badge": f"Version: {version}",
        "engine": str(eng.get("name") or "Stockfish"),
        "engine_version": str(eng.get("version") or "pre-release"),
        "backend": str(st.get("backend") or "CUDA"),
        "channel": str(st.get("channel") or "stable"),
        "autoplay": bool(st.get("autoplay", False)),
    }


def logs_tail(folder: str | Path | None = None, n: int = 40) -> str:
    """The last lines of the app log (Logs tab)."""
    base = Path(folder) if folder else (Path(os.environ.get("LOCALAPPDATA") or
                                             Path.home() / ".chessvlm") / "ChessVLM")
    for name in ("chessvlm.log", "live.log"):
        f = base / name
        try:
            if f.is_file():
                lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
                return "\n".join(lines[-int(n):])
        except Exception:  # noqa: BLE001
            continue
    return "(no log yet)"


def export_logs_zip(dst: str | Path, folder: str | Path | None = None) -> Path:
    """One-click log export: zip the log folder (no telemetry, just local files)."""
    import zipfile
    base = Path(folder) if folder else (Path(os.environ.get("LOCALAPPDATA") or
                                             Path.home() / ".chessvlm") / "ChessVLM")
    out = Path(dst)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        if base.is_dir():
            for p in sorted(base.glob("*.log")):
                z.write(p, arcname=p.name)

    return out


# --------------------------------------------------------------------------- the window
class LauncherR1:
    """The AI R1CHESS launcher window (Tk canvas, 1120x680)."""

    def __init__(self, version: str = "4.0.2", *, master=None, sf_path: str | None = None,
                 log=print):
        self.version = str(version)
        self.master = master
        self.sf_path = sf_path
        self.log = log
        self.root = None
        self.cv = None
        self.checks = None
        self.bench_text = "Not measured"
        self.tab = "Main"
        self.result = "quit"
        self.st = ST.load()
        self.hit: dict[str, tuple[float, float, float, float]] = {}
        self._drag = None

    # ------------------------------------------------------------------ geometry helpers
    def _rect(self, cv, x0, y0, x1, y1, r=12, fill=None, outline=None, width=1, tags=()):
        r = max(0, min(r, (x1 - x0) / 2, (y1 - y0) / 2))
        pts = [x0 + r, y0, x1 - r, y0, x1, y0, x1, y0 + r, x1, y1 - r, x1, y1,
               x1 - r, y1, x0 + r, y1, x0, y1, x0, y1 - r, x0, y0 + r, x0, y0]
        return cv.create_polygon(pts, smooth=True, fill=fill or "", outline=outline or "",
                                 width=width, tags=tags)

    def _button(self, cv, key, x0, y0, x1, y1, text, accent=False, sub="", font_size=11):
        self._rect(cv, x0, y0, x1, y1, 10,
                   fill=P["cyan"] if accent else P["panel2"],
                   outline=P["cyan_hi"] if accent else P["border"])
        cv.create_text((x0 + x1) / 2, (y0 + y1) / 2 - (7 if sub else 0), text=text,
                       fill="#04121e" if accent else P["text"],
                       font=("Segoe UI", font_size, "bold"))
        if sub:
            cv.create_text((x0 + x1) / 2, (y0 + y1) / 2 + 10, text=sub,
                           fill="#0b2537" if accent else P["muted"],
                           font=("Segoe UI", 8))
        self.hit[key] = (x0, y0, x1, y1)

    # ------------------------------------------------------------------ drawing
    def _draw(self) -> None:
        cv = self.cv
        cv.delete("all")
        self.hit = {}
        cv.configure(bg=P["bg"])
        # window frame
        self._rect(cv, 1, 1, W - 1, H - 1, 14, fill=P["bg"], outline=P["border"], width=2)
        # title bar
        cv.create_text(24, TITLE_H / 2, anchor="w", text=APP_TITLE,
                       fill=P["text"], font=("Segoe UI", 12, "bold"))
        cv.create_text(W - 24, 23, anchor="e", text="LOCAL  /  WINDOWS", fill=P["muted"],
                       font=("Consolas", 10))

        # sidebar
        sx0, sy0, sx1, sy1 = 16, TITLE_H + 8, 16 + SIDEBAR_W, H - 18
        self._rect(cv, sx0, sy0, sx1, sy1, 14, fill=P["panel"], outline=P["border"], width=2)
        cv.create_text(sx0 + 26, sy0 + 32, text="♞", fill=P["cyan_hi"],
                       font=("Segoe UI", 20, "bold"))
        cv.create_text(sx0 + 54, sy0 + 32, anchor="w", text=TITLE, fill=P["text"],
                       font=("Segoe UI", 14, "bold"))
        cv.create_line(sx0 + 16, sy0 + 58, sx1 - 16, sy0 + 58, fill=P["hair"])
        y = sy0 + 76
        for row in nav_items(self.tab):
            on = row["on"]
            self._rect(cv, sx0 + 12, y, sx1 - 12, y + 38, 9,
                       fill=P["panel_hi"] if on else P["panel"],
                       outline=P["cyan"] if on else P["border"])
            if on:
                cv.create_rectangle(sx0 + 12, y + 8, sx0 + 15, y + 30, fill=P["cyan"], outline="")
            icon = {"Main": "⌂", "Settings": "⚙", "Engine": "◎", "Benchmark": "▤",
                    "Overlay": "◈", "Logs": "▣"}.get(row["id"], "•")
            cv.create_text(sx0 + 34, y + 19, anchor="w", text=f"{icon}  {row['id']}",
                           fill=P["cyan_hi"] if on else P["text"], font=("Segoe UI", 11))
            self.hit[f"tab:{row['id']}"] = (sx0 + 12, y, sx1 - 12, y + 38)
            y += 46

        # content area
        cx0, cy0, cx1, cy1 = sx1 + 16, TITLE_H + 8, W - 16, H - 84
        if self.tab == "Main":
            self._draw_main(cx0, cy0, cx1, cy1)
        elif self.tab == "Settings":
            self._draw_settings(cx0, cy0, cx1, cy1)
        elif self.tab == "Engine":
            self._draw_engine(cx0, cy0, cx1, cy1)
        elif self.tab == "Overlay":
            self._draw_overlay(cx0, cy0, cx1, cy1)
        elif self.tab == "Benchmark":
            self._draw_benchmark(cx0, cy0, cx1, cy1)
        else:
            self._draw_logs(cx0, cy0, cx1, cy1)

        # bottom bar: badge + PLAY/LAUNCH GAME (always visible, like the reference)
        if self.checks:
            self._button(cv, "updates", 245, H-70, 550, H-26, self.checks.label(), sub="CHECK FOR UPDATES")
        snap = snapshot(self.version, self.st)
        bx0, by0 = W - 330, H - 70
        self._rect(cv, bx0, by0, bx0 + 120, by0 + 44, 9, fill=P["panel2"], outline=P["border"])
        cv.create_text(bx0 + 60, by0 + 22, text=snap["badge"], fill=P["text"],
                       font=("Segoe UI", 10, "bold"))
        self._button(cv, "play", bx0 + 132, by0 - 2, W - 24, by0 + 46, "▶  PLAY",
                     accent=True, sub="LAUNCH GAME", font_size=13)

    def _draw_main(self, x0, y0, x1, y1) -> None:
        cv = self.cv
        self._rect(cv, x0, y0, x1, y1, 14, fill="#091c30", outline=P["border"])
        x, y = x1 - 210, y0 + 254
        for radius in (184, 162, 140):
            cv.create_oval(x-radius, y-radius, x+radius, y+radius,
                           outline="#164360", width=1)
        cv.create_arc(x-184, y-184, x+184, y+184, start=25, extent=76,
                      style="arc", width=3, outline=P["cyan"])
        # Faceted knight, drawn without system emoji fonts or downloaded artwork.
        faces = [((-93,-41,-45,-90,-51,-129,-11,-105,20,-104,-21,-31),"#bdfaff"),
                 ((-93,-41,-21,-31,-41,1,-94,19,-113,-4),"#4bd9fa"),
                 ((20,-104,69,-65,93,18,71,94,-21,-31),"#126dbe"),
                 ((20,-104,69,-65,-21,-31),"#279ee4"),
                 ((-21,-31,71,94,-84,94,-66,59,-18,21),"#26bfe8"),
                 ((-21,-31,71,94,-7,65),"#1679be"),
                 ((-84,94,71,94,94,118,-103,118),"#95f2ff"),
                 ((-63,-57,-40,-65,-49,-50),"#081c31")]
        for coords, color in faces:
            cv.create_polygon(*[v + (x if i % 2 == 0 else y) for i,v in enumerate(coords)],
                              fill=color, outline=color)
        left = x0 + 44
        for dy, text, color, font in [
            (84, "01    /    ANALYSIS WORKSPACE", P["cyan"], ("Consolas", -15)),
            (190, "AI R1CHESS", P["text"], ("Segoe UI", -52, "bold")),
            (252, "Chess analysis client", P["muted"], ("Segoe UI", -23)),
            (352, "ENGINE", P["muted"], ("Consolas", -14)),
            (385, "Stockfish  /  depth %s" % self.st.get("max_depth",28)
             if self.sf_path else "Engine not located", P["text"], ("Segoe UI", -20))]:
            cv.create_text(left, y0+dy, anchor="w", text=text, fill=color, font=font)
        cv.create_line(left,y0+305,left+310,y0+305,fill=P["border"])

    def _draw_settings(self, x0, y0, x1, y1) -> None:
        cv = self.cv
        self._rect(cv, x0, y0, x1, y1, 14, fill=P["panel"], outline=P["border"], width=2)
        cv.create_text(x0 + 22, y0 + 24, anchor="w", text="Settings", fill=P["text"],
                       font=("Segoe UI", 15, "bold"))
        y = y0 + 54
        for row in settings_rows(self.st):
            cv.create_text(x0 + 24, y + 14, anchor="w", text=row["title"], fill=P["text"],
                           font=("Segoe UI", 11))
            tx0, ty0, tx1, ty1 = x1 - 84, y + 2, x1 - 28, y + 28
            on = row["on"]
            self._rect(cv, tx0, ty0, tx1, ty1, 14, fill=P["cyan"] if on else P["off"])
            kx = tx1 - 13 if on else tx0 + 13
            cv.create_oval(kx - 9, ty0 + 4, kx + 9, ty0 + 22, fill=P["text"], outline="")
            self.hit[f"st:{row['id']}"] = (x0 + 16, y, x1 - 16, y + 34)
            y += 40
        # PGN bind + channel
        cv.create_text(x0 + 24, y + 16, anchor="w",
                       text=f"PGN key: {self.st.get('bind_pgn', 'F9')}", fill=P["cyan_hi"],
                       font=("Segoe UI", 10, "bold"))
        self.hit["bindpgn"] = (x0 + 16, y, x0 + 260, y + 34)
        cv.create_text(x0+300, y+16, anchor="w", text="Updates: Stable", fill=P["muted"])

    def _draw_engine(self, x0, y0, x1, y1) -> None:
        cv = self.cv
        self._rect(cv, x0, y0, x1, y1, 14, fill=P["panel"], outline=P["border"], width=2)
        cv.create_text(x0 + 22, y0 + 24, anchor="w", text="Engine", fill=P["text"],
                       font=("Segoe UI", 15, "bold"))
        cv.create_text(x0 + 24, y0 + 60, anchor="w",
                       text=f"Stockfish: {self.sf_path or 'auto-find'}", fill=P["muted"],
                       font=("Segoe UI", 10))
        cv.create_text(x0 + 24, y0 + 84, anchor="w",
                       text=f"Default depth: {self.st.get('max_depth', 28)}   "
                            f"(click to cycle 20 / 28 / 48)", fill=P["muted"],
                       font=("Segoe UI", 10))
        self.hit["depth"] = (x0 + 16, y0 + 70, x0 + 460, y0 + 96)
        cv.create_text(x0 + 24, y0 + 124, anchor="w", text="Backend", fill=P["text"],
                       font=("Segoe UI", 13, "bold"))
        y = y0 + 146
        for row in backends(str(self.st.get("backend", "CUDA"))):
            on = row["on"]
            self._rect(cv, x0 + 20, y, x0 + 300, y + 36, 9,
                       fill=P["panel_hi"] if on else P["panel2"],
                       outline=P["cyan"] if on else P["border"])
            cv.create_text(x0 + 38, y + 18, anchor="w", text=row["id"],
                           fill=P["cyan_hi"] if on else P["text"], font=("Segoe UI", 11))
            self.hit[f"bk:{row['id']}"] = (x0 + 20, y, x0 + 300, y + 36)
            y += 44

    def _draw_overlay(self, x0, y0, x1, y1) -> None:
        cv = self.cv
        self._rect(cv, x0, y0, x1, y1, 14, fill=P["panel"], outline=P["border"], width=2)
        cv.create_text(x0 + 22, y0 + 24, anchor="w", text="Overlay Editor", fill=P["text"],
                       font=("Segoe UI", 15, "bold"))
        style = {
            "colour": self.st.get("arrow_colour", "#2f7df6"),
            "thickness": self.st.get("arrow_thickness", 1.0),
            "opacity": self.st.get("arrow_opacity", 0.88),
            "show_bar": self.st.get("eval_bar", "auto") != "off",
            "show_icons": bool(self.st.get("move_marks", True)),
            "knight_l": bool(self.st.get("knight_l", True)),
            "glow": bool(self.st.get("overlay_glow", True)),
        }
        y = y0 + 56
        for row in overlay_rows(style):
            cv.create_text(x0 + 24, y + 16, anchor="w", text=row["title"], fill=P["text"],
                           font=("Segoe UI", 11))
            val = row["value"]
            text = ("ON" if val else "OFF") if isinstance(val, bool) else str(val)
            cv.create_text(x1 - 24, y + 16, anchor="e", text=text, fill=P["cyan_hi"],
                           font=("Segoe UI", 11, "bold"))
            self.hit[f"ov:{row['id']}"] = (x0 + 16, y, x1 - 16, y + 32)
            y += 38

    def _draw_benchmark(self, x0, y0, x1, y1) -> None:
        cv = self.cv
        self._rect(cv, x0, y0, x1, y1, 14, fill=P["panel"], outline=P["border"], width=2)
        cv.create_text(x0 + 22, y0 + 24, anchor="w", text="Benchmark", fill=P["text"],
                       font=("Segoe UI", 15, "bold"))
        lines = ["Local benchmark  /  settings serialization", self.bench_text,
                 "Capture latency, FPS and recognition accuracy require live samples."]
        y = y0 + 62
        for ln in lines:
            cv.create_text(x0 + 24, y, anchor="w", text=ln, fill=P["muted"],
                           font=("Consolas", 10))
            y += 26
        self._button(cv, "bench", x0 + 20, y + 10, x0 + 240, y + 46, "Run benchmark")

    def _draw_logs(self, x0, y0, x1, y1) -> None:
        cv = self.cv
        self._rect(cv, x0, y0, x1, y1, 14, fill=P["panel"], outline=P["border"], width=2)
        cv.create_text(x0 + 22, y0 + 24, anchor="w", text="Logs", fill=P["text"],
                       font=("Segoe UI", 15, "bold"))
        txt = logs_tail()[-2000:]
        cv.create_text(x0 + 20, y0 + 50, anchor="nw", text=txt, fill=P["muted"],
                       font=("Consolas", 9), width=(x1 - x0 - 40))
        self._button(cv, "logzip", x1 - 200, y0 + 12, x1 - 20, y0 + 46, "Export logs (.zip)")

    # ------------------------------------------------------------------ events
    def _click(self, key: str) -> None:
        if key.startswith("tab:"):
            self.tab = key[4:]
        elif key.startswith("st:"):
            rid = key[3:]
            if rid == "eval_bar":
                self.st["eval_bar"] = "off" if str(self.st.get("eval_bar", "auto")) != "off" else "auto"
            elif rid == "puzzle":
                self.st["puzzle"] = "off" if str(self.st.get("puzzle", "auto")) != "off" else "auto"
            else:
                self.st[rid] = not bool(self.st.get(rid, ST.DEFAULTS.get(rid, False)))
        elif key.startswith("bk:"):
            self.st["backend"] = key[3:]
        elif key.startswith("ov:"):
            rid = key[3:]
            if rid == "colour":
                cols = ["#2f7df6", "#35c6ff", "#3ddc84", "#f7a63b"]
                cur = str(self.st.get("arrow_colour", "#2f7df6"))
                self.st["arrow_colour"] = cols[(cols.index(cur) + 1) % len(cols)] if cur in cols else cols[0]
            elif rid == "thickness":
                vals = [0.7, 1.0, 1.4, 1.8]
                cur = float(self.st.get("arrow_thickness", 1.0))
                self.st["arrow_thickness"] = vals[(min(range(len(vals)), key=lambda i: abs(vals[i] - cur)) + 1) % len(vals)]
            elif rid == "opacity":
                vals = [0.6, 0.75, 0.88, 1.0]
                cur = float(self.st.get("arrow_opacity", 0.88))
                self.st["arrow_opacity"] = vals[(min(range(len(vals)), key=lambda i: abs(vals[i] - cur)) + 1) % len(vals)]
            elif rid == "show_bar":
                self.st["eval_bar"] = "off" if str(self.st.get("eval_bar", "auto")) != "off" else "auto"
            elif rid == "show_icons":
                self.st["move_marks"] = not bool(self.st.get("move_marks", True))
            else:
                key_name = "overlay_glow" if rid == "glow" else rid
                self.st[key_name] = not bool(self.st.get(key_name, True))
        elif key == "bindpgn":
            self.st["bind_pgn"] = "F9" if self.st.get("bind_pgn") != "F9" else "F10"
        elif key == "channel":
            self.st["channel"] = "beta" if str(self.st.get("channel", "stable")) == "stable" else "stable"
        elif key == "depth":
            d = int(self.st.get("max_depth", 28) or 0)
            self.st["max_depth"] = {20: 28, 28: 48, 48: 20}.get(d, 28)
        elif key == "logzip":
            try:
                out = Path.home() / "ChessVLM_logs.zip"
                export_logs_zip(out)
                self.log(f"[launcher] logs exported: {out}")
            except Exception as e:  # noqa: BLE001
                self.log(f"[launcher] log export failed: {e}")
        elif key == "bench":
            try:
                from . import benchmark as BM
                elapsed = BM.measure(lambda: json.dumps(self.st), 500)
                self.bench_text = f"Settings JSON: {elapsed * 1000:.1f} us per call"
                res = {"summary": self.bench_text}
                self.log(f"[launcher] benchmark: {json.dumps(res.get('summary', {}))}")
            except Exception as e:  # noqa: BLE001
                self.log(f"[launcher] benchmark failed: {e}")
        elif key == "updates" and self.checks:
            self.checks.poll(force=True)
        elif key == "play":
            ST.save(self.st)
            self.result = "play"
            self._close()
            return
        elif key == "close":
            ST.save(self.st)
            self.result = "quit"
            self._close()
            return
        elif key in ("min", "max"):
            pass
        self._draw()

    def _on_press(self, ev) -> None:
        if ev.y <= TITLE_H:
            self._drag = (ev.x_root, ev.y_root, self.root.winfo_x(), self.root.winfo_y())

    def _on_drag(self, ev) -> None:
        if not self._drag:
            return
        rx, ry, wx, wy = self._drag
        self.root.geometry(f"+{wx + ev.x_root - rx}+{wy + ev.y_root - ry}")

    def _on_release(self, ev) -> None:
        self._drag = None
        for key, (x0, y0, x1, y1) in self.hit.items():
            if x0 <= ev.x <= x1 and y0 <= ev.y <= y1:
                self._click(key)
                return

    def _on_move(self, ev) -> None:
        self.cv.configure(cursor="hand2" if any(
            x0 <= ev.x <= x1 and y0 <= ev.y <= y1 for x0, y0, x1, y1 in self.hit.values()) else "")

    def _close(self) -> None:
        try:
            if self.root is not None:
                self.root.destroy()
        except Exception:  # noqa: BLE001
            pass
        self.root = None

    def show(self) -> str:
        import tkinter as tk
        standalone = self.master is None
        root = tk.Tk() if standalone else tk.Toplevel(self.master)
        self.root = root
        root.title(APP_TITLE)
        root.configure(bg=P["bg"])
        root.protocol("WM_DELETE_WINDOW", lambda: self._click("close"))
        root.geometry(f"{W}x{H}")
        try:
            sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
            root.geometry(f"{W}x{H}+{max(0, (sw - W) // 2)}+{max(0, (sh - H) // 2)}")
        except Exception:  # noqa: BLE001
            pass
        self.cv = tk.Canvas(root, width=W, height=H, bg=P["bg"], highlightthickness=0, bd=0)
        self.cv.pack(expand=True)
        self.cv.bind("<Button-1>", self._on_press)
        self.cv.bind("<B1-Motion>", self._on_drag)
        self.cv.bind("<ButtonRelease-1>", self._on_release)
        self.cv.bind("<Motion>", self._on_move)
        root.bind("<Escape>", lambda _e: self._click("close"))
        self._draw()
        if self.checks:
            def refresh(previous=None):
                self.checks.poll()
                status = self.checks.label()
                if previous != status:
                    self._draw()
                root.after(750, refresh, status)
            refresh()
        root.lift()
        if standalone:
            try:
                root.focus_force()
            except Exception:  # noqa: BLE001
                pass
            root.mainloop()
        return self.result
