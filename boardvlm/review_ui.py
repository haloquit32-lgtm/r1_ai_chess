"""v3.27: окно Game Review внутри лаунчера — разбор партии как на chess.com.

Что делает окно:

  * вставляешь PGN (или открываешь файл / берёшь последний сохранённый `pgn/*.pgn`);
  * «Разобрать» — Stockfish считает каждую позицию, каждая твоя ошибка получает значок
    (Блестящий / Лучший / Ошибка / Зевок ...) и процент точности, как на chess.com;
  * слева — легенда значков, справа — таблица ходов, сверху — точность обоих сторон.

Чистая часть (`review_from_pgn`) от Tk не зависит и тестируется без экрана.
"""
from __future__ import annotations

import re
import threading
from pathlib import Path

from . import game_review as GR
from . import move_marks as MM
from . import pgn_export as PGNX

BG = "#0b0f17"
CARD = "#121826"
CARD2 = "#0f1520"
BORDER = "#1f2937"
TEXT = "#e8eefc"
MUTED = "#8794ad"
ACCENT = "#7c5cff"
ACCENT2 = "#22d3ee"


def review_from_pgn(pgn: str, evaluate, *, sf=None, depth: int = 12,
                    progress=None) -> GR.ReviewResult:
    """PGN-текст -> ReviewResult (ошибки не бросает: возвращает result.error)."""
    moves, fen, result = PGNX.parse_pgn_moves(pgn or "")
    if not moves:
        res = GR.ReviewResult(result=result or "*")
        res.error = "в PGN не нашлось ходов" if not str(pgn or "").strip() else "ходы не разобраны"
        return res
    return GR.review_game(moves, evaluate, start_fen=fen, result=result or "*",
                          depth=depth, sf=sf, progress=progress)


def row_text(mv: dict, lang: str = "ru") -> str:
    """Одна строка таблицы разбора: '12. Nf3  ✓ Неплохой  (−0.3)'."""
    glyph, _col, ru, en = MM.category(str(mv.get("mark") or ""))
    name = ru if str(lang).lower().startswith("ru") else en
    return f"{mv.get('san', '?'):>7}  {glyph:>2} {name:<14}  {mv.get('accuracy', 0):5.1f}%"


def counts_text(counts: dict, lang: str = "ru") -> str:
    """'★★ 4  ✓ 12  ?! 2  ?? 1' — сводка по классам (только ненулевые, по порядку)."""
    parts = []
    for gid in MM.ORDER:
        n = int((counts or {}).get(gid, 0) or 0)
        if n:
            glyph = MM.category(gid)[0]
            parts.append(f"{glyph} {n}")
    return "  ".join(parts)


# --------------------------------------------------------------------------- the window
class ReviewWindow:
    """Окно разбора: PGN -> оценки -> таблица значков (Tk)."""

    W, H = 980, 720

    def __init__(self, master=None, sf_path: str | None = None, depth: int = 12,
                 lang: str = "ru", log=print):
        self.master = master
        self.sf_path = sf_path
        self.depth = int(depth)
        self.lang = lang
        self.log = log
        self.root = None
        self.result: GR.ReviewResult | None = None
        self._busy = False

    def _evaluator(self):
        if not self.sf_path:
            raise RuntimeError("Stockfish не найден: укажи --engine путь к движку")
        return GR.StockfishEvaluator(self.sf_path, depth=self.depth)

    # -- pure-ish formatting used by the widget and the tests
    def table_lines(self, res: GR.ReviewResult) -> list[str]:
        out: list[str] = []
        num = 1
        line: list[str] = []
        for mv in res.moves:
            if mv.get("side") == "w":
                line = [f"{num:>3}."]
            line.append(f"{mv.get('san', '?'):>8} {MM.category(str(mv.get('mark')))[0]:<2}")
            if mv.get("side") == "b":
                out.append("  ".join(line))
                num += 1
                line = []
        if line:
            out.append("  ".join(line))
        return out

    def show(self) -> str:
        """Открыть окно (блокирует до закрытия). Возвращает 'closed'."""
        import tkinter as tk
        standalone = self.master is None
        root = tk.Tk() if standalone else tk.Toplevel(self.master)
        self.root = root
        root.title("ChessVLM — Разбор партии")
        root.configure(bg=BG)
        root.geometry(f"{self.W}x{self.H}")
        try:
            root.attributes("-topmost", True)
        except Exception:  # noqa: BLE001
            pass

        head = tk.Frame(root, bg=BG)
        head.pack(fill="x", padx=22, pady=(18, 8))
        tk.Label(head, text="Разбор партии", bg=BG, fg=TEXT,
                 font=("Segoe UI", 20, "bold")).pack(side="left")
        self.lbl_sum = tk.Label(head, text="вставь PGN и нажми «Разобрать»", bg=BG, fg=MUTED,
                                font=("Segoe UI", 11))
        self.lbl_sum.pack(side="right")

        card = tk.Frame(root, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
        card.pack(fill="both", expand=True, padx=22, pady=(6, 16))

        top = tk.Frame(card, bg=CARD)
        top.pack(fill="x", padx=14, pady=10)
        self.txt = tk.Text(top, height=5, bg=CARD2, fg=TEXT, insertbackground=TEXT,
                           relief="flat", highlightbackground=BORDER, highlightthickness=1,
                           font=("Consolas", 10))
        self.txt.pack(side="left", fill="both", expand=True)
        self.txt.insert("1.0", "[Event \"ChessVLM\"]\n\n1. e4 e5 2. Nf3 Nc6 3. Bb5 a6\n")

        side = tk.Frame(top, bg=CARD)
        side.pack(side="left", fill="y", padx=(10, 0))
        self.btn_review = self._button(side, "Разобрать", self._start, accent=True)
        self.btn_review.pack(fill="x", pady=(0, 8))
        self._button(side, "Последний PGN", self._load_last).pack(fill="x", pady=(0, 8))
        self._button(side, "Файл…", self._load_file).pack(fill="x")

        self.bar = tk.Frame(card, bg=CARD2, height=4)
        self.bar.pack(fill="x", padx=14)
        self.bar.fill = tk.Frame(self.bar, bg=ACCENT, width=0)
        self.bar.fill.place(x=0, y=0, relheight=1.0)

        body = tk.Frame(card, bg=CARD)
        body.pack(fill="both", expand=True, padx=14, pady=10)

        legend = tk.Frame(body, bg=CARD2, highlightbackground=BORDER, highlightthickness=1)
        legend.pack(side="left", fill="y", padx=(0, 10))
        tk.Label(legend, text="Значки", bg=CARD2, fg=MUTED,
                 font=("Segoe UI", 10, "bold")).pack(anchor="w", padx=10, pady=(8, 4))
        for gid, glyph, name in MM.legend_rows(self.lang):
            _g, colour, _ru, _en = MM.category(gid)
            row = tk.Frame(legend, bg=CARD2)
            row.pack(fill="x", padx=10, pady=2)
            tk.Label(row, text=glyph, bg=colour, fg="#ffffff", width=3,
                     font=("Segoe UI", 10, "bold")).pack(side="left")
            tk.Label(row, text=name, bg=CARD2, fg=TEXT,
                     font=("Segoe UI", 10)).pack(side="left", padx=8)

        self.out = tk.Text(body, bg=CARD2, fg=TEXT, relief="flat", wrap="none",
                           highlightbackground=BORDER, highlightthickness=1,
                           font=("Consolas", 11))
        self.out.pack(side="left", fill="both", expand=True)
        self.out.tag_configure("acc", foreground=ACCENT2, font=("Consolas", 11, "bold"))
        self.out.tag_configure("muted", foreground=MUTED)
        self.out.insert("end", "Здесь появится разбор: точность и значок каждого хода.\n", "muted")
        self.out.configure(state="disabled")

        root.bind("<Escape>", lambda _e: self._close())
        if standalone:
            try:
                root.focus_force()
            except Exception:  # noqa: BLE001
                pass
            root.mainloop()
        return "closed"

    def _button(self, parent, text: str, command, accent: bool = False):
        import tkinter as tk
        b = tk.Label(parent, text=text, bg=ACCENT if accent else CARD2, fg="#ffffff",
                     padx=16, pady=8, cursor="hand2",
                     font=("Segoe UI", 10, "bold"), highlightbackground=BORDER,
                     highlightthickness=1)
        b.bind("<Button-1>", lambda _e: command())
        return b

    def _close(self) -> None:
        try:
            if self.root is not None:
                self.root.destroy()
        except Exception:  # noqa: BLE001
            pass
        self.root = None

    def _load_last(self) -> None:
        files = sorted(PGNX.default_dir().glob("*.pgn"), key=lambda p: p.stat().st_mtime)
        if not files:
            self._set_sum("PNG-файлов ещё нет — сохрани партию клавишей PGN")
            return
        self._set_text(files[-1].read_text(encoding="utf-8"))

    def _load_file(self) -> None:
        from tkinter import filedialog
        path = filedialog.askopenfilename(title="Открыть PGN",
                                          filetypes=[("PGN", "*.pgn"), ("Все файлы", "*.*")])
        if path:
            self._set_text(Path(path).read_text(encoding="utf-8", errors="replace"))

    def _set_text(self, text: str) -> None:
        self.txt.delete("1.0", "end")
        self.txt.insert("1.0", text)

    def _set_sum(self, text: str) -> None:
        try:
            self.lbl_sum.configure(text=text)
        except Exception:  # noqa: BLE001
            pass

    def _progress(self, i: int, n: int) -> None:
        frac = i / max(1, n)
        try:
            self.bar.fill.place_configure(width=int(max(1, self.bar.winfo_width() * frac)))
            self._set_sum(f"считаю… {i}/{n}")
            self.root.update_idletasks()
        except Exception:  # noqa: BLE001
            pass

    def _start(self) -> None:
        if self._busy:
            return
        pgn = self.txt.get("1.0", "end")
        self._busy = True
        self._set_sum("считаю…")
        threading.Thread(target=self._work, args=(pgn,), daemon=True).start()

    def _work(self, pgn: str) -> None:
        try:
            ev = self._evaluator()
            try:
                res = review_from_pgn(pgn, ev, sf=ev.sf, depth=self.depth,
                                      progress=self._progress)
            finally:
                ev.close()
        except Exception as e:  # noqa: BLE001 - ошибка -> в заголовок, не в консоль
            res = GR.ReviewResult()
            res.error = str(e)
        self.result = res
        try:
            self.root.after(0, lambda: self._show_result(res))
        except Exception:  # noqa: BLE001
            pass

    def _show_result(self, res: GR.ReviewResult) -> None:
        self._busy = False
        self.out.configure(state="normal")
        self.out.delete("1.0", "end")
        if res.error:
            self._set_sum("не вышло: " + res.error)
            self.out.insert("end", res.error + "\n", "muted")
            self.out.configure(state="disabled")
            return
        self._set_sum(GR.summary_line(res, self.lang))
        self.out.insert("end", GR.summary_line(res, self.lang) + "\n", "acc")
        self.out.insert("end", f"Белые: {counts_text(res.white['counts'], self.lang)}\n", "muted")
        self.out.insert("end", f"Чёрные: {counts_text(res.black['counts'], self.lang)}\n\n",
                        "muted")
        for line in self.table_lines(res):
            self.out.insert("end", line + "\n")
        self.out.configure(state="disabled")
