"""v3.27: лаунчер full-сборки — современная тёмная тема, галочки, разбор партии.

Тема: «тёмное стекло» (dark glass / neon accent) — то, что сейчас в тренде у таких
приложений, как Raycast, Linear, Arc: почти чёрный фон, карточки со скруглением, один
неоново-фиолетовый акцент `#7c5cff` и голубой `#22d3ee`, мягкая рамка, крупные заголовки.

Что внутри:
  * карточка «Играть» — запускает оверлей (как раньше);
  * карточка «Разбор партии» — открывает `review_ui.ReviewWindow` (Game Review);
  * список переключателей (Настройки):
        - значки ходов (move_marks)
        - шкала оценки (eval_bar)
        - сохранять PGN по клавише (pgn_export)
        - разбор партии (game_review)
        - задачи (puzzle)
        - детект «своя партия» (game_detect)
        - автоплей (autoplay) — ПО УМОЛЧАНИЮ ВЫКЛЮЧЕН
    + выбор горячей клавиши PGN (клик — «нажми клавишу») и глубины движка;
  * всё пишется в `settings.json` (`boardvlm.settings`), движок читает файл при старте.

Логика (какие переключатели, их подписи, что вернёт `apply`) — чистые функции, тесты
проверяют их без дисплея.
"""
from __future__ import annotations

from . import settings as ST

APP_NAME = "ChessVLM"
TITLE = "ChessVLM"

# --------------------------------------------------------------------------- theme
PALETTE = {
    "bg": "#07090f",
    "bg2": "#0b0f17",
    "card": "#121826",
    "card2": "#0f1520",
    "card_hi": "#182134",
    "border": "#1f2937",
    "hair": "#263042",
    "text": "#e8eefc",
    "muted": "#8794ad",
    "accent": "#7c5cff",
    "accent2": "#22d3ee",
    "ok": "#3ddc84",
    "warn": "#f7a63b",
    "bad": "#ff5f6d",
    "off": "#3a465c",
}

W, H = 520, 640
PAD = 24
RADIUS = 18


def toggle_rows(st: dict, lang: str = "ru") -> list[dict]:
    """Строки-переключатели лаунчера: id, подпись, состояние, подсказка.

    Автоплей идёт последним и по умолчанию выключен — как просил хозяин:
    «при запуске нейросети все функции включены кроме autoplay».
    """
    ru = str(lang).lower().startswith("ru")
    rows = [
        {"id": "move_marks", "on": bool(st.get("move_marks", True)),
         "title": "Значки ходов" if ru else "Move marks",
         "hint": "как на chess.com: !!, ★, ?! …" if ru else "chess.com style badges"},
        {"id": "eval_bar", "on": str(st.get("eval_bar", "auto")) != "off",
         "title": "Шкала оценки" if ru else "Eval bar",
         "hint": "только когда идёт партия" if ru else "only during a game"},
        {"id": "pgn_export", "on": bool(st.get("pgn_export", True)),
         "title": "PGN по клавише" if ru else "PGN hotkey",
         "hint": f"клавиша {st.get('bind_pgn', 'F9')}" if ru else f"key {st.get('bind_pgn', 'F9')}"},
        {"id": "game_detect", "on": bool(st.get("game_detect", True)),
         "title": "Только своя партия" if ru else "My game only",
         "hint": "не цеплять видео и анализ" if ru else "skip videos and analysis"},
        {"id": "game_review", "on": bool(st.get("game_review", True)),
         "title": "Разбор партии" if ru else "Game review",
         "hint": "как на chess.com" if ru else "chess.com style"},
        {"id": "puzzle", "on": str(st.get("puzzle", "auto")) != "off",
         "title": "Режим задач" if ru else "Puzzle mode",
         "hint": "ждать ответ задачи" if ru else "wait for the puzzle reply"},
        {"id": "autoplay", "on": bool(st.get("autoplay", False)),
         "title": "Автоплей" if ru else "Auto-play",
         "hint": "по умолчанию выкл" if ru else "off by default"},
    ]
    return rows


def toggle(st: dict, key: str) -> bool:
    """Переключить строку настроек (eval_bar/puzzle — из строки в bool) и вернуть новое."""
    if key == "eval_bar":
        st["eval_bar"] = "off" if str(st.get("eval_bar", "auto")) != "off" else "auto"
        return str(st["eval_bar"]) != "off"
    if key == "puzzle":
        st["puzzle"] = "off" if str(st.get("puzzle", "auto")) != "off" else "auto"
        return str(st["puzzle"]) != "off"
    st[key] = not bool(st.get(key, ST.DEFAULTS.get(key, False)))
    return bool(st[key])


def cli_args(st: dict) -> list[str]:
    """Во что превращаются настройки при запуске `live.py` (чисто, тестируется)."""
    args = ["--max-depth", str(int(st.get("max_depth", 28) or 0))]
    if not st.get("move_marks", True):
        args.append("--no-marks")
    args += ["--eval-bar", str(st.get("eval_bar", "auto"))]
    args += ["--bind-pgn", str(st.get("bind_pgn", "F9") or "")]
    args += ["--game-detect", "on" if st.get("game_detect", True) else "off"]
    args += ["--puzzle", str(st.get("puzzle", "auto"))]
    if st.get("side") in ("w", "b"):
        args += ["--side", str(st["side"])]
    if st.get("bind_play"):
        args += ["--bind-play", str(st["bind_play"])]
    if st.get("bind_autoplay"):
        args += ["--bind-autoplay", str(st["bind_autoplay"])]
    if st.get("autoplay"):
        args.append("--play")          # автоплей только если включён галочкой
    return args


class LauncherFull:
    """Лаунчер full-сборки (Tk).  `show()` возвращает 'play' | 'review' | 'quit'."""

    def __init__(self, master=None, *, sf_path: str | None = None, depth: int = 12,
                 log=print):
        self.master = master
        self.sf_path = sf_path
        self.depth = depth
        self.log = log
        self.root = None
        self.result = "quit"
        self.st = ST.load()
        self.hit: dict[str, tuple[int, int, int, int]] = {}
        self._capture: str | None = None
        self._hover: str | None = None
        self._review_win = None

    # ------------------------------------------------------------------ drawing helpers
    def _round_rect(self, cv, x0, y0, x1, y1, r, **kw):
        r = max(0, min(r, (x1 - x0) / 2, (y1 - y0) / 2))
        pts = [x0 + r, y0, x1 - r, y0, x1, y0, x1, y0 + r, x1, y1 - r, x1, y1,
               x1 - r, y1, x0 + r, y1, x0, y1, x0, y1 - r, x0, y0 + r, x0, y0]
        return cv.create_polygon(pts, smooth=True, **kw)

    def _draw(self) -> None:
        import tkinter as tk
        cv = self.cv
        cv.delete("all")
        self.hit = {}
        cv.configure(bg=PALETTE["bg"])
        # фон-градиент (две мягкие полосы)
        cv.create_rectangle(0, 0, W, 140, fill=PALETTE["bg2"], outline="")
        cv.create_rectangle(0, 140, W, H, fill=PALETTE["bg"], outline="")

        # шапка
        self._round_rect(cv, PAD, 18, PAD + 44, 62, 12, fill=PALETTE["accent"], outline="")
        cv.create_text(PAD + 22, 40, text="♞", fill="#fff", font=("Segoe UI", 22, "bold"))
        cv.create_text(PAD + 58, 30, text=TITLE, anchor="w", fill=PALETTE["text"],
                       font=("Segoe UI", 18, "bold"))
        cv.create_text(PAD + 58, 52, text="лаунчер · движок как человек", anchor="w",
                       fill=PALETTE["muted"], font=("Segoe UI", 9))
        cv.create_text(W - PAD, 30, text="v3.27", anchor="e", fill=PALETTE["accent2"],
                       font=("Segoe UI", 10, "bold"))

        # кнопки
        y = 84
        for key, title, sub, accent in (
            ("play", "Играть", "оверлей: стрелки, значки, шкала", True),
            ("review", "Разбор партии", "Game Review как на chess.com", False),
        ):
            x0, y0, x1, y1 = PAD, y, W - PAD, y + 62
            self._round_rect(cv, x0, y0, x1, y1, 14,
                             fill=PALETTE["accent"] if accent else PALETTE["card"],
                             outline=PALETTE["accent"] if accent else PALETTE["border"])
            cv.create_text(x0 + 20, y0 + 22, text=title, anchor="w",
                           fill="#ffffff" if accent else PALETTE["text"],
                           font=("Segoe UI", 13, "bold"))
            cv.create_text(x0 + 20, y0 + 43, text=sub, anchor="w",
                           fill="#e9e4ff" if accent else PALETTE["muted"],
                           font=("Segoe UI", 9))
            self.hit[key] = (x0, y0, x1, y1)
            y += 72

        # карточка настроек
        card_y0 = y + 4
        rows = toggle_rows(self.st)
        card_h = 46 + len(rows) * 38 + 44
        self._round_rect(cv, PAD, card_y0, W - PAD, card_y0 + card_h, 16,
                         fill=PALETTE["card"], outline=PALETTE["border"])
        cv.create_text(PAD + 18, card_y0 + 22, text="НАСТРОЙКИ", anchor="w",
                       fill=PALETTE["muted"], font=("Segoe UI", 9, "bold"))
        ry = card_y0 + 44
        for row in rows:
            rid = row["id"]
            cv.create_text(PAD + 18, ry + 12, text=row["title"], anchor="w",
                           fill=PALETTE["text"], font=("Segoe UI", 11))
            cv.create_text(PAD + 18, ry + 27, text=row["hint"], anchor="w",
                           fill=PALETTE["muted"], font=("Segoe UI", 8))
            # тумблер
            tx0, ty0, tx1, ty1 = W - PAD - 62, ry + 6, W - PAD - 14, ry + 32
            on = bool(row["on"])
            col = PALETTE["accent"] if on else PALETTE["off"]
            self._round_rect(cv, tx0, ty0, tx1, ty1, 16, fill=col, outline="")
            kx = tx1 - 13 if on else tx0 + 13
            cv.create_oval(kx - 9, ty0 + 4, kx + 9, ty0 + 22, fill="#ffffff", outline="")
            self.hit["t:" + rid] = (tx0 - 120, ty0, tx1, ty1)
            ry += 38

        # нижняя строка: PGN-клавиша, глубина, закрыть
        by = card_y0 + card_h + 14
        self._round_rect(cv, PAD, by, PAD + 190, by + 38, 10, fill=PALETTE["card2"],
                         outline=PALETTE["border"])
        cv.create_text(PAD + 12, by + 19, anchor="w", fill=PALETTE["muted"],
                       text="PGN клавиша", font=("Segoe UI", 9))
        cv.create_text(PAD + 178, by + 19, anchor="e", fill=PALETTE["accent2"],
                       text=(self._capture or str(self.st.get("bind_pgn", "F9"))),
                       font=("Segoe UI", 10, "bold"))
        self.hit["pgnkey"] = (PAD, by, PAD + 190, by + 38)

        x2 = PAD + 204
        self._round_rect(cv, x2, by, x2 + 150, by + 38, 10, fill=PALETTE["card2"],
                         outline=PALETTE["border"])
        cv.create_text(x2 + 12, by + 19, anchor="w", fill=PALETTE["muted"],
                       text="глубина движка", font=("Segoe UI", 9))
        cv.create_text(x2 + 138, by + 19, anchor="e", fill=PALETTE["accent2"],
                       text=str(self.st.get("max_depth", 28)),
                       font=("Segoe UI", 10, "bold"))
        self.hit["depth"] = (x2, by, x2 + 150, by + 38)

        self._round_rect(cv, W - PAD - 90, by, W - PAD, by + 38, 10, fill=PALETTE["card2"],
                         outline=PALETTE["border"])
        cv.create_text(W - PAD - 45, by + 19, text="Закрыть", fill=PALETTE["muted"],
                       font=("Segoe UI", 9))
        self.hit["quit"] = (W - PAD - 90, by, W - PAD, by + 38)

    # ------------------------------------------------------------------ events
    def _click(self, x: float, y: float) -> None:
        for key, (x0, y0, x1, y1) in self.hit.items():
            if x0 <= x <= x1 and y0 <= y <= y1:
                if key.startswith("t:"):
                    toggle(self.st, key[2:])
                elif key == "pgnkey":
                    self._capture = "…нажми клавишу…"
                    self.cv.focus_set()
                elif key == "depth":
                    d = int(self.st.get("max_depth", 28) or 0)
                    self.st["max_depth"] = 20 if d >= 28 else (28 if d < 20 else 48)
                elif key == "play":
                    ST.save(self.st)
                    self.result = "play"
                    self._close()
                    return
                elif key == "review":
                    ST.save(self.st)
                    self._open_review()
                    return
                elif key == "quit":
                    ST.save(self.st)
                    self.result = "quit"
                    self._close()
                    return
                self._draw()
                return

    def _key(self, ev) -> None:
        if self._capture is not None:
            name = str(ev.keysym or "").upper()
            if name not in ("SHIFT_L", "CONTROL_L", "ALT_L"):
                self.st["bind_pgn"] = name or "F9"
                self._capture = None
                self._draw()
            return
        if ev.keysym == "Escape":
            self.result = "quit"
            self._close()

    def _open_review(self) -> None:
        from . import review_ui as RU
        self._review_win = RU.ReviewWindow(master=self.root, sf_path=self.sf_path,
                                           depth=self.depth, lang=str(self.st.get("lang", "ru")),
                                           log=self.log)
        self._review_win.show()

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
        root.title(APP_NAME)
        root.configure(bg=PALETTE["bg"])
        root.overrideredirect(True)
        root.geometry(f"{W}x{H}")
        try:
            sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
            root.geometry(f"{W}x{H}+{max(0, (sw - W) // 2)}+{max(0, (sh - H) // 2)}")
        except Exception:  # noqa: BLE001
            pass
        self.cv = tk.Canvas(root, width=W, height=H, bg=PALETTE["bg"],
                            highlightthickness=0, bd=0)
        self.cv.pack()
        self.cv.bind("<Button-1>", lambda e: self._click(e.x, e.y))
        self.cv.bind("<Motion>",
                     lambda e: self.cv.configure(cursor="hand2"
                                                 if any(x0 <= e.x <= x1 and y0 <= e.y <= y1
                                                        for x0, y0, x1, y1 in self.hit.values())
                                                 else ""))
        root.bind("<Key>", self._key)
        root.bind("<Escape>", lambda _e: (setattr(self, "result", "quit"), self._close()))
        self._draw()
        if standalone:
            try:
                root.focus_force()
            except Exception:  # noqa: BLE001
                pass
            root.mainloop()
        return self.result
