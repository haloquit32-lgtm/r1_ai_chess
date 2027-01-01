# chess-vlm — chess board screenshot → FEN → Stockfish

Live assistant for chess on screen: it reads the board with a local CNN (no server),
asks Stockfish and draws the best move as an arrow over the board.

## v4.0.1 — значки ходов у фигуры + дообученная модель

* **Значок хода теперь висит у фигуры до следующего хода** (как на chess.com): раньше он
  жил 1.5 секунды и исчезал. Pop-анимация при появлении, пульс/glow только у `!!` и `!`,
  без затухания и без «уплывания». Для не-пульсирующих классов анимация замирает после
  pop — оверлей не перерисовывается зря.
* **Значок появляется даже без оценки движка до хода**: если движок не успел оценить
  позицию, используется статическая оценка (`premove.quick_eval`), а когда приходит
  настоящая оценка (с глубины 6) — значок пересчитывается. Кэш оценок по FEN
  (`_cp_cache`) закрывает случай, когда линия движка не успела опубликоваться.
* **Сброс значка при новой партии / смене доски не ходом** (`mv is None` → `_mark = None`).
* **Miss Win** (`!!`-классы, v4.0.0) теперь реально детектируется в live-цикле:
  был форсированный выигрыш (win prob ≥ 0.90) и упущен (≤ 0.60, потеря ≥ 25 п.п.).
* **Фикс репертуара** (`play_net.repertoire_moves`): гамбит Гёринга проверялся на
  полуходе 3/5 вместо 4/6 и не срабатывал — теперь `3.d4` после `1.e4 e5 2.Nf3 Nc6` и
  `4.c3` после `3...exd4` действительно выбираются.
* **Дообучение play-сети**: `play-net-3` — дообучение на `data/tc_cache_big.npz`
  (20k позиций, 2 эпохи, lr 5e-5), отложенная выборка 40k: top-1 **0.1973 → 0.2060**,
  top-3 **0.3772 → 0.3862**. Опубликовано в `boardvlm/data/play_net.npz` + `play_net.json`
  (sha256/size совпадают). CNN распознавания доски переобучалась, но не побила baseline
  (1.0602 < 1.0923) — оставлена прежняя `cnn.npz`.
* `online_learn.finetune`: value-проход по чанкам 2048 — обучение на больших выборках
  больше не упирается в память.
* `train.py`: `--max-positions`, чтение кэшей `train_*` из `data/tc_cache*.npz`.

## v4.0.0 — AI R1CHESS

Большой апдейт «AI R1CHESS» (структура и поведение как в референсе):

**Тактика и угрозы** (`boardvlm/tactics.py`): висящие фигуры, взятия (зелёные стрелки),
угрозы соперника (красные), мотивы Fork / Pin / Skewer / Discovered Attack / Back-Rank Mate
/ Hanging Piece — всё на чистом python-chess, кэш по FEN.

**Дебюты** (`boardvlm/openings.py`): ECO + название (Ruy Lopez, Sicilian, Queen's Gambit…) по
истории ходов, подпись на оверлее.

**Аналитика** (`boardvlm/analytics.py`): live eval-график (cp/ply + sparkline), accuracy
обоих игроков, mistake heatmap (поля/линии), spaced repetition по зевкам, модель соперника,
экспорт отчёта JSON.

**Классификация ходов + Miss Win** (`boardvlm/move_marks.py`): 10-я иконка «Miss Win»
(упущенный форсированный выигрыш/мат), glow/pulse только у `!!` и `!` (`pulse_scale`).

**Оверлей** (`boardvlm/overlay_style.py`): L-стрелка коня (два ортогональных сегмента +
скруглённый угол + наконечник), стиль (цвет/толщина/прозрачность/glow/шкала/иконки),
строгий `gate()` — рисование только в подтверждённой партии, не в анализе/пазле/при низкой
уверенности/без фокуса.

**Autoplay v4** (`boardvlm/autoplay_v4.py`): legal-move guard по FEN, human-путь (Bezier,
jitter, dwell 40–120 мс), clock-aware TimeManager (bullet/blitz/rapid/classical + остаток
часов), Elo-симулятор окна centipawn-loss (1200–2800), post-move validation, PromotionPicker,
panic stop (отпускает мышь и замораживает autoplay).

**Лаунчер AI R1CHESS** (`boardvlm/launcher_r1.py`): тёмно-синяя/циановая sci-fi тема из
референса — заголовок `AI R1CHESS LAUNCHER`, сайдбар `♞ AI R1CHESS` + вкладки Main /
Settings / Engine / Benchmark / Overlay / Logs, баннер `AI R1CHESS CLIENT` с
`VERSION 4.0.0 • SERVER ONLINE`, бейдж `Version: 4.0.0`, светящаяся кнопка
`▶ PLAY / LAUNCH GAME`, backend-селектор (CUDA/DirectML/TensorRT/CPU), Overlay Editor,
каналы stable/beta, экспорт логов в zip.

**Обновления и модели** (`boardvlm/update_manifest.py`, `boardvlm/model_registry.py`):
manifest JSON с каналами и SHA-256, атомарная установка с `.bak` и rollback, реестр версий
моделей с метриками и откатом.

**Пайплайн обучения** (`train.py`): `python train.py --dry-run` →
ingest → augment (flip) → train (numpy finetune) → evaluate (top-1/value MAE) →
export ONNX (если есть torch) → swap в реестр моделей; `--rollback` откатывает.

**Бенчмарк** (`boardvlm/benchmark.py`): latency / FPS / FEN accuracy цели, JSON-отчёт.

**Failsafe**: `--bind-panic` (default `ctrl+alt+x`) — мгновенно скрывает оверлей, отпускает
кнопку мыши и останавливает autoplay; шкала/значки/стрелки не рисуются вне активной партии.

## v3.27.0 — значки ходов как на chess.com, Game Review, лаунчер, «своя партия»

**Разметка ходов.** Каждый твой ход получает значок рядом с фигурой (анимация: значок
выскакивает с лёгким «поп»-эффектом, всплывает и растворяется за 1.5 с) и цвет ровно
как на chess.com: `!!` Блестящий, `!` Замечательный, `★` Лучший, `👍` Отличный,
`✓` Неплохой, `📖` Теоретический, `?!` Неточность, `?` Ошибка, `??` Зевок.
Классификация — по падению win-probability (та же кривая K=0.00368208, что у шкалы),
плюс жертва/единственный ход/теория (`boardvlm/move_marks.py`).

**Движок глубже 21.** Дефолт `--max-depth` поднят с 20 до **28**, `0` = без ограничения.

**Подпись над доской без чёрной заливки.** Убрана чёрная плашка: белый текст с мягкой
тенью-контуром (3 смещённых текста), доска просвечивает.

**Шкала оценки — только когда идёт партия.** `boardvlm/game_detect.py` (автомат по
последовательности позиций): цепочка легальных ходов от начальной позиции = `game`;
прыжок доски = `puzzle`/`analysis`; 3 хода быстрее 0.8 с подряд = `other` (видео/демо).
В `analysis/other/puzzle` шкала и значки не рисуются — сайт показывает свою.

**PGN по одной клавише.** `--bind-pgn` (default `F9`): история ходов -> PGN с часами
(`{[%ct 1.2]}`), файл в `pgn/game_YYYYMMDD_HHMMSS.pgn` (`boardvlm/pgn_export.py`).

**Game Review в лаунчере.** Вставляешь PGN (или «Последний PGN»/«Файл…»), Stockfish
считает, окно показывает точность белых/чёрных и таблицу ходов со значками, легенда —
как на chess.com (`boardvlm/game_review.py`, `boardvlm/review_ui.py`).

**Лаунчер.** Новая тёмная тема (dark glass + неоновые акценты `#7c5cff`/`#22d3ee`),
кнопки «Играть» / «Разбор партии», переключатели всех функций (по умолчанию **включено
всё, кроме `autoplay`**), выбор клавиши PGN, глубина движка; настройки в
`settings.json` (`boardvlm/settings.py`, `boardvlm/launcher_full.py`).

**Задачи (puzzles).** В режиме задачи не ставятся премувы, ждётся ответ сайта, «Next»
нажимается после тишины; детектор помечает такие доски `puzzle` -> шкала/значки скрыты.

## v3.26.0 lite — the thinking time depends on the time control (bullet / blitz / rapid)

Before this version the time head answered "how long does a person think here" without
knowing **what** you are playing: the same position got the same time in bullet and in
rapid. Now the control is an input of the time head (`--tc bullet|blitz|rapid`, default
`blitz`; `--tc-base 180` if you want to name the exact base in seconds), and the answer is
a different number for every class — while the **move and the evaluation stay identical**
(the control never enters the policy or the value head).

Release: tag **`v3.26.0-lite`**; weights **`play-net-2`**, published to
`boardvlm/data/play_net.npz` and picked up by the running app (`engine_sync`, no new exe).

### The data: 100 000 human games instead of 3 000

| | v3.25 (`play-net-1`) | v3.26 (`play-net-2`) |
|---|---|---|
| games | 3 029 (chess.com) | **125 325** (100 000 Lichess dump + 25 325 chess.com) |
| positions | 222 522 | **320 000** (300 000 train + 20 000 held out) |
| Elo of both players | 1650–1950 | 1650–1950 (average 1787) |
| time classes | blitz + rapid | **bullet 30 032 / blitz 54 080 / rapid 15 888** |
| clocks (`%clk`) | blitz, rapid | **100 % of positions** |

`tools/fetch_lichess_dump.py` streams the open monthly Lichess PGN dump
(`database.lichess.org`), keeps the games where **both** players are in 1650–1950, the clock
comments are present and the base is a known class, and stops as soon as 100 000 games are
collected (30 s, 240 MB). `tools/prepare_tc_dataset.py` turns the PGNs into a compact npz
cache (300 000 positions, uniform reservoir sample over all games, ~7 MB) so training does
not re-parse PGN every time.

Human average time per move in that data — the thing the head is asked to reproduce:

| control | average | median |
|---|---|---|
| bullet | 1.65 s | 1.00 s |
| blitz | 4.68 s | 2.20 s |
| rapid | 9.44 s | 5.00 s |

### What the trained head answers now

| control | v3.25 | v3.26 | after calibration | real average |
|---|---|---|---|---|
| bullet | 3.63 s | 1.19 s | **1.68 s** | 1.65 s |
| blitz | 3.63 s | 2.95 s | **4.69 s** | 4.68 s |
| rapid | 3.63 s | 5.59 s | **9.50 s** | 9.44 s |

Same position, three controls: the move is the same, the win share is the same to 1e-6, the
time differs 5x. Held-out games (never seen by either model): CE **4.19 -> 3.56**, top-1
**18.8 % -> 20.6 %**, top-3 35.4 % -> 38.2 %, median time error 1.86 s -> 1.24 s.

* the head learns MSE in `log1p(seconds)`, so `expm1(prediction)` is closer to the median
  than to the mean. The trainer measures the ratio **true mean / predicted mean** per class
  on the held-out games and stores it in `meta.time_scale` (bullet x1.41, blitz x1.59,
  rapid x1.70); `PlayNet.analyse` applies it, so the **average** the app shows matches the
  average a 1800 player really spends;
* **the 12 original arrays keep their shapes** (`Wt0` is still 256x32). The control lives in
  two additional arrays: `Wg` (4x32, bias of the time bottleneck — the shift depends on the
  position) and `Wc` (4x4096, direct shift of `log1p(seconds)`). An older build that
  downloads these weights simply ignores them and keeps working; a new build that loads the
  old weights zero-fills them and behaves exactly as before (`knows_tc=False` — the
  calibration is then not applied either);
* `online_learn` (the on-device fine-tuner) sees the same change: `load_params` zero-fills
  the missing arrays, `loss_and_grads` returns gradients for `Wg`/`Wc`, `_adam_step`
  iterates `ALL_PARAM_NAMES` (it used to walk `PARAM_NAMES` only and silently skipped the
  new weights — the first training run learned nothing because of that).

### Usage

```bash
python lite.py --tc bullet            # 1+0 / 2+1: the app "thinks" ~1.7 s a move
python lite.py --tc blitz             # 3+0 .. 5+5 (default): ~4.7 s
python lite.py --tc rapid --tc-base 600   # 10+0: ~9.5 s
```

`LiteSession(tc=...)` / `LiteBrain(tc=...)` take the same argument; without it the model
answers as an "average" player of the whole dataset.

## v3.21.0 lite — no Stockfish: our own network plays like a 1800 human, and a human mouse

The lite build has **no Stockfish at all** now (no binary, no process, no `go infinite`).
The move, the evaluation and the thinking time come from **our own network**
(`boardvlm/play_net.py`, pure numpy, ~5 ms a position), and the lite build can **play the
move for you** with the mouse — slowly, after the time a person would think, along a path
that is not a straight line. Release: tag **`v3.21.0-lite`**.

### The network (`boardvlm/play_net.py`, one trunk 1152-256-256, three heads)

| head | what it answers | trained on |
|---|---|---|
| policy (4096 = from\*64+to) | the move a ~1800-Elo person plays here | **real human games only** (behaviour cloning) |
| value (tanh, white win) | the evaluation bar | **Stockfish's score** (the teacher; depth 8) |
| time (4096, log1p s) | how long people think before the move | the games' own clocks (`%clk`) |

* **the moves are people's moves.** 3 029 rated chess.com blitz/rapid games of players
  **1650–1950 Elo** (average 1814), 222 522 positions, filtered to the openings asked for:
  white **1.e4 / 1.d4** + the **Goering Gambit** (1.e4 e5 2.Nf3 Nc6 3.d4 exd4 4.c3), black
  **Caro-Kann**, the **French Defence**, the **Modern Defence**. No engine move is in the
  policy — that is what would make it a bot; Stockfish only teaches the *evaluation*.
* **repertoire** (`play_net.repertoire_moves`): the first moves are narrowed to those
  openings and the network picks among them by its own probabilities — white 1.e4 (69 %) / 1.d4
  (31 %); black against 1.e4: French / Caro-Kann / Modern, against 1.d4: the Modern Defence;
  1.e4 e5 2.Nf3 Nc6 -> 3.d4 (the gambit). After the opening it is the network's own game.
* **the time head** remembers which moves people think about and which they play at once:
  `think_time(board, uci)` / `analyse(board)["time_s"]`. On held-out games the median error of
  the predicted thinking time is 1.75 s.
* **honest metrics** (5 % of the games held out): top-1 **22.2 %**, top-3 **42.3 %** among
  legal moves, value sign **71.2 %**. (The full-build `human_engine` notes top-1 26 % / top-2
  40 % on 2300+ games and then blunders 24 % of the time without a guard — this net is
  trained at the requested 1800 level and, unlike that one, its first move is what the
  evaluation bar shows.)
* weights: `boardvlm/data/play_net.npz` (2.8 MB, float16) — in the repo, so the lite build
  needs no download.

### Auto-play (`python lite.py --play`)

* **the wait is the network's think time** for that position (`--play-time` scales it, ±18 %
  jitter, clamped to 0.35–25 s) — one drag per position, only on your turn, never on a
  finished game;
* **the cursor moves like a hand** (`boardvlm/human_mouse.py`): a quadratic Bezier curve with
  a random sideways bend (5–19 % of the distance), a small tremor, an overshoot on long
  moves, an eased speed profile (slow start, fast middle, slow end) with per-step jitter
  (log-normal), an occasional hesitation pause; the cursor goes to the piece first, presses,
  drags along a second curve, holds a moment and releases exactly on the centre of the
  target square;
* `--play-dry-run` logs the drags instead of moving the real mouse; `--play-seed` makes it
  reproducible.

### What else changed

* `boardvlm/lite.py`: `LiteEngine` (Stockfish) is gone -> `LiteBrain` (our network);
  `--engine/--threads/--hash/--depth/--engine-help` are gone, `--weights`, `--play`,
  `--play-time`, `--play-seed`, `--play-dry-run` are new; the label shows the predicted
  thinking time instead of a depth; `boardvlm.lite` no longer imports `boardvlm.engine` at
  all (the two tiny score-formatting helpers are local copies), so the lite import graph is
  unchanged for the test that guards it;
* `chessvlm_lite.spec` + `release-lite.yml`: no Stockfish download, `play_net.npz` is
  bundled, the smoke test fails the build if any `stockfish*` file is in the bundle;
* `tools/fetch_games_1800.py` (collect ~1800-Elo games, opening tag per game),
  `tools/train_play.py` (the trainer: numpy, Adam, weighted sampling of the wanted openings,
  Stockfish depth-8 labels for the value, clocks for the time, honest held-out metrics);
* bugs found while training: the `analyse()` time came from the first legal move instead of
  the chosen one (a move index vs a position in the filtered list); fixed.

Tests: `tests/test_v321.py` (the net's contract, the bar from its win share, the time head,
the repertoire, the human mouse path/speed/press-release, the auto-play timing and the drag,
"no Stockfish in the lite build") + `tests/test_lite.py` (now without Stockfish).

## v3.20.2 lite — the small build: the evaluation bar and the best-move arrow, nothing else

A cut-down build of 3.20.1 for anyone who only wants **the bar and the hint**, as fast and as
light as the code allows. Release: tag **`v3.20.2-lite`**, asset `ChessVLM-Lite-win64.zip`
(built by `release-lite.yml` + `chessvlm_lite.spec`, entry point `lite.py`; the lite build has
its own version line `LITE_BASE` in `boardvlm/lite.py`, the main build's version is untouched;
the lite release is published as a pre-release so the main app's updater never sees it).

Kept (the stable core, the same code and geometry as the full build):
* board detection — `cv_board.find_board` (contour + mask passes, pattern fallback);
* recognition — the local CNN (`CnnVision`: orientation, king recovery, last-move highlight)
  and `LiteTracker` (one legal move at a time, castling, castling rights guessed from pieces);
* the evaluation bar — same 0.18-square geometry, same Lichess curve, same round corners,
  the score written inside the leading part; `--eval-bar off` hides it;
* the best-move arrow — `arrow_style` flat blue look (`#2f7df6`); the opponent's move is
  light blue (`#46a6dd`) and the label says `opponent:`; `--side w|b` says which colour you are;
* Stockfish `go infinite`, streamed, stopped at `--depth` (default 18).

### Fixed in v3.20.2-lite

* **whose move it is** — the side to move is read from the site's last-move highlight (any
  colour: the tint of a square is compared with the median of the same-parity squares):
  * the same picture, but the highlight names the other colour = the tracked turn was stale
    (a misread frame, a reset) → `side to move corrected (by highlight)`, the engine is
    re-posted; before, the tracker returned "unchanged" and kept the wrong turn;
  * a reset (an undo, two plies at once with no highlight) keeps the tracked side to move
    instead of forcing white — after the user's own move the arrow no longer claimed it was
    `your move` again;
  * `turn_known` is true only when the highlight really named the side (two tinted squares AND
    a side to move read from them).
* **a dragged piece is not a move** — `--settle-ms` (default 120): the picture must stay the
  same before it is read; while the left mouse button is held (`GetAsyncKeyState` on Windows)
  nothing is counted at all; a change that touches exactly ONE square (a piece lifted off the
  board) is ignored — every chess move changes at least two squares. The bar no longer jumps
  and the engine is no longer restarted while a piece is in the air.
* **castling, check, draw** — castling (the king's two-square move) is tracked and its rights
  are only lost: a small reset (a missed ply) can no longer hand back a right that is gone;
  a check is named in the label (`... (check)`); checkmate, stalemate, insufficient material
  and 75-move / fivefold draws end the game with no arrow and no engine start.
* **the engine no longer hangs on a move** — `LiteEngine._search` used to start `go infinite`
  for a position that had already been replaced (a move arrives while Stockfish is still
  starting) and then drained an endless search: the new position was never analysed and the
  arrow kept the move of the position before it. A superseded search is now never started
  (and is stopped if it had begun).

Left out on purpose: auto-play, premoves, puzzle mode, the site's widgets (promotion chooser /
Next button), hotkeys, tray, self-update, the arrows reader and the thought stream.
`boardvlm/lite.py` imports only `cv_board + synth + arrow_style + think + engine` — it never
imports `boardvlm.live` (a test checks that: no live/autoplay/premove/puzzle/site_ui/hotkeys/
tray/updater/requests in the lite import graph).

Optimisations (why it is cheaper than the full loop):
* the board is searched **once**, then only the board area is grabbed (`grab_rect`, ~2 MB
  instead of the 6 MB full screen), and an unchanged screen returns the same array object;
* the cached quad is kept while the checkerboard score of the warp stays >= 0.90 — a new
  `find_board` runs only when the board moves / gets covered (and at most every `--detect-ms`);
* the homography is cached for the quad; the 800x800 warp is compared with the previous one
  by `np.array_equal` (±1 rounding noise tolerated) — the CNN runs only when the picture
  really changed, so 10 ticks on a still board = 1 detection, 1 read, 1 engine start;
* one long-lived Stockfish process (`new_game=False`, transposition table reused between
  moves); the search stops at `--depth` — 0 % CPU while the board waits;
* the overlay is redrawn only when something visible changed (bar-only changes at most
  ~25 fps); polling is 20 ms while active, 40 ms while the board is silent.

Usage:
```powershell
python lite.py                          # screen -> CNN -> Stockfish -> the bar + the arrow
python lite.py --region 0,0,1280,800    # only a part of the screen
python lite.py --overlay cv2            # a normal OpenCV window (any OS)
python lite.py --depth 16 --side b --eval-bar off
python lite.py --once --png out.png     # one frame: print the position and the best move
python lite.py --version                # chess-vlm lite 3.21.0-lite
python lite.py --settle-ms 200          # wait longer before a changed board is counted as a move
```

* Tests: `tests/test_lite.py` (the import graph, one detection / one read / a move = a read,
  a change off the board costs no read, the state: arrow colour for you / the opponent, the
  bar left of the board, the bar maths and clamping, a mate, the Tk overlay draw and its
  redraw short-circuit, the OpenCV bar inside its rect, castling + the highlight fallback,
  a dragged piece is not a move, the side to move from the highlight, castling rights,
  stalemate + check, the CLI `--version` / `--once`).

## v3.20.1 — a puzzle waits for the site's move; the eval bar has soft corners

Two bugs on a RoChess (Roblox) puzzle page and one look:

* **the bot moved before the site did.** RoChess loads a puzzle with its **own** opening move
  still to come, and plays its reply after your move with a short animation. While that move
  is on its way the board still reads as "my move is next" (the tint of the site's move has not
  appeared yet), so the session dragged the next solution move at once: the drag was eaten by
  the animation or it landed on a position that was about to change. Now a **puzzle page** is
  recognised whatever side is to move (`puzzle.is_puzzle_page`: a jump to a new, non-initial
  position - before, only a page with *you* to move counted, so a page where the site moves
  first stayed a normal game with premoves on), and our move is **held** for
  `--puzzle-wait-ms` (default **800 ms**) after every position change, when puzzle mode turns
  on and right after our own drag: if the site moves inside that window the board changes and
  the next move is decided on the new position; if nothing happens the hold expires and the
  move is played, so a puzzle that really waits for you is never stalled. A normal game is
  never delayed (`--puzzle-wait-ms 0` turns the hold off);
* **pawn arrows pointed backwards** - the same wrong-side line: the move was computed for a
  position the site was still changing (or the wrong colour to move). With the hold the board
  is final before anything is drawn, and the pawn push on the real RoChess board goes the way
  the pawn goes. `state()` reports `puzzle` as before; the log says
  `[puzzle] waiting for the site's move before playing`;
* **the evaluation bar is rounded** (v3.20.1): Tk draws it as two polygons whose outer ends
  are round (the white/black split stays a straight line), the OpenCV overlay fills rounded
  shapes for the same look, and neither paints a pixel outside the bar's rect.

* Tests: `tests/test_v3201.py` (the puzzle page with the site to move, the hold before a move
  / its re-arming / its expiry / never on a normal game, `--puzzle-wait-ms`, the pawn arrow on
  the real RoChess board, the rounded bar in both overlays and its exact rect).

## v3.20.0 — the site's own widgets: the promotion chooser and the puzzle "Next", and a board that is always found

Three things on a RoChess (Roblox) puzzle page were still done by hand, and one of them broke
the board detection completely:

* **`find_board` did not see a board with the promotion chooser on it.** `checkerboard_score`
  seeded its 1D 2-means with the min and max brightness of the 64 cells: the chooser (a pure
  white column over one file) became the "light" centre at 255, every real light square turned
  "dark", and a perfect board scored **0.53** — "no board on screen" about a board right in
  front of it. The two square colours are the **median** brightness of each parity now, so a
  few bright cells cannot move them: the board keeps **0.97** with the chooser open, and a
  board really covered by a result dialog still drops under 0.90 (`_covered_check`);
* **a dimmed board / a dialog over the page was never found.** The contour and bright-mask
  passes need contrast between the board and the page. `_pattern_quads` scans the screen for
  the 8x8 alternating texture itself (8x8 block averages, no edges at all) and `find_board`
  falls back to it when the normal passes found nothing; `_phase_fix` then picks the grid
  phase one whole square away when `_refine_quad` stopped on a shifted grid (`_grid_metric`
  cannot tell them apart, the checkerboard score can);
* **the promotion chooser was left to the player.** The app dragged the pawn to the last rank
  and said "pick the piece". `site_ui.chooser_cells` now finds the white column of four
  cells on the straightened board and reads the glyph in every cell: the **outline of the
  filled silhouette** is normalised to 32x32 and matched against four templates (IoU 1.0 for
  the right piece, ≤ 0.12 for a wrong one — the filled blobs are ~0.7 alike, the outlines
  are not). `_promo_tick` clicks the cell of the piece the move needs (the uci ends with it),
  once per `PROMO_PICK_EVERY_S`, for `PROMO_PICK_S` after the drag. The chooser is recognised
  only in a run of white cells that **contains the promotion square** and has the most
  recognised pieces — a white-theme board has runs of empty light squares too. A glyph that
  matches no template is **not** clicked: the log says so and the pick stays manual;
* **the puzzle "Next" button needed `--puzzle-next x,y`.** `site_ui.find_next_button` finds
  it: a saturated blue rounded rectangle, wider than tall (a board square is 1:1), filled
  solid (a ring is not a button), with white text inside, not drawn over the board. The search
  runs on a half-resolution copy (~4 ms on a 1080p frame instead of ~30 ms) and is throttled
  to one per 0.75 s. `--puzzle-next` still wins when given;
* **the noise gate counted samples without looking at their shape.** v3.19.1 compared the
  mean |difference| on a 1/8 grid — diluted by the frame size: a whole move on a 300 px board
  in a 1080p frame is 0.045, below the 0.15 floor, and was never seen. v3.20 counts the
  changed SAMPLES, and a bare count cannot separate a 32 px cursor from a piece on a 300 px
  board (16 vs 12-22 samples) — the **shape** can: a cursor is ONE compact lump, a move is
  TWO OR MORE (measured 160 px to 800 px, quiet moves, captures and castling). The periodic
  CNN verification (`_cnn_verify_due`) stays as the safety net, and now also runs while the
  picture is "quiet" — it used to run only on a frame that already differed.

* Tests: `tests/test_v320.py` (the checkerboard under the chooser and under a dialog,
  `find_board` on such a frame, the chooser read back q/n/r/b + an unreadable glyph not
  guessed + the anchor, the click on the wanted piece and the cooldown, the Next button and
  the click with the grab origin, the small-board move against a cursor).

## v3.19.1 — the idle loop costs nothing, even when the screen is not frozen

v3.19 stopped the engine and slowed the polling down. Two things still burned CPU while the
board simply waited for a move:

* **any changed pixel was a change.** `np.array_equal` compared 1.9 MB every tick (0.43 ms)
  and — worse — a cursor over the board or a clock ticking inside the crop sent the loop
  through `warp_board` (1.3 ms) + the checkerboard test + the square diff on **every** poll.
  A frame is now compared on a 1/8 grid (0.13 ms) and the mean |difference| is compared with
  the noise floor: a cursor is ~0.04, a selection highlight ~0.4, a real move ~0.6, the
  threshold is `FRAME_NOISE = 0.15`. A noise frame is "the same picture": no warp at all
  (measured: 2.5 ms -> 0.26 ms a tick on a cursor-over-board frame);
* **the periodic CNN check** counted as "due" every 800 ms whenever the frame differed at all
  — 30 ms of CNN a call, ~4 % of a core for a board that had not changed. Now it is **skipped**
  when the straightened board is the picture the CNN read last time, and the interval doubles
  while it keeps finding nothing (800 -> 1600 -> 3200 -> 6400 ms); a real move resets it;
* a third idle tier: a board silent for 40 s is polled at **120 ms** (20 -> 35 -> 60 -> 120);
* `state()` builds the FEN **once a tick** — `in_game()` and the eval bar's "same position"
  key used to build it again (~0.05 ms each, 60 ticks a second);
* the OpenCV overlay got the same "same picture -> do not redraw" short-circuit the Tk overlay
  has had since v3.7 (it copied 6 MB and called `imshow` every tick).

* Tests: `tests/test_v3191.py` (the noise floor against a real move, no warp on a noise
  frame, the CNN backoff and the skip of the same picture, the 120 ms tier, one FEN a tick,
  the OpenCV overlay short-circuit).

## v3.19.0 — CPU: the engine stops at depth 20, the idle board is polled less

The program kept the CPU busy all the time, and the biggest reason was not the loop:
**Stockfish ran `go infinite` on 2-4 threads for the whole game** — including the seconds when
the board simply waited for a move. Measured on this machine: `go infinite` with 2 threads
uses **200 % of one core** non-stop, while `go depth 20` takes ~1 s and then the same process
sits at **0 %**.

* **`--max-depth N` (default 20, `0` = search forever).** The search is stopped at that depth
  (a `stop` is sent once every MultiPV line of that depth is in); the last lines stay in the
  session — the arrows and the eval bar remain, nothing is cleared. The engine idles at 0 %
  until the next position. `--min-depth 12`, auto-play and premoves are untouched (they read
  the first lines at depth 1, not depth 20).
* **Adaptive polling (`--no-idle-poll` turns it off).** 20 ms while something happens → 35 ms
  after 1.5 s of silence → 60 ms after 8 s; the first real change snaps back to 20 ms. Noise
  (a cursor over the board, a clock ticking inside the crop) is *not* a change: the timer is
  reset only by a new board detection, a move (`board_changed`) or the result window — before,
  any pixel diff kept the loop at 20 ms warping an unchanged board forever.
* **The grabber returns the same array when the screen did not change** (the raw BGRA shot is
  compared byte-for-byte): the BGRA→BGR conversion is skipped and `frame is prev_frame`
  short-circuits the 1 MB pixel compare. Idle tick: **0.32 ms → 0.07 ms**, and it now runs
  3× less often.
* **The Tk overlay redraws a bar-only change at most ~25 fps** — the streaming engine changed
  the bar colour every few ms and every change deleted and redrew the whole canvas. A new
  arrow or a new label is still drawn at once.
* **The crop rectangle is computed once per detection**, not on every tick.
* **The premove decision** (the UI-thread stutter on the opponent's turn): cached for the same
  position + the same engine lines (it was recomputed every cooldown tick, ~40 ms each time);
  `_same_move` no longer builds the whole move list (a masked generation + `is_legal` for
  castling / en passant); `quick_eval` asks the board once instead of three times.
  `premove.decide`: 42 → 35 ms, and usually not called at all.
* `--cnn-check-ms` default 400 → 800 (the periodic "did the board really change" CNN pass,
  ~20 ms a call, only when the picture differs at all).

* Tests: `tests/test_v319.py` (the search stops at max-depth and the worker ends, adaptive
  polling incl. noise NOT resetting the timer, the grabber cache, the 1 MB compare skipped,
  the crop memo, the overlay throttling, the premove cache and castling/en-passant detection).

## v3.18.1 — `--puzzle-next` accepts every spelling of the point

`"640,700"`, `"640, 700"`, `"640 700"`, `"640x700"`, `"640;700"` and a `(640, 700)` pair are all
read now (a space or a semicolon used to be rejected silently: no point, no click).

## v3.18.0 — puzzles are not games; a promotion goes to the last rank

### Puzzle mode (`--puzzle auto|on|off`, auto by default)

A puzzle page is not a game, and the session now knows it. **A puzzle is detected** as a board
that *jumped* to a new position (no single move of the last picture explains it), that is not
the initial position, with **your** move to make; the flag is dropped the moment the initial
position is read again (a normal game started).

* **The puzzle's reply is awaited.** The site plays the opponent's reply by itself. While the
  session thought "he is thinking" it put the *next* solution move on the board as a **premove**
  — and the site played it the instant its own reply appeared. When that reply was not the one
  the engine had predicted (a puzzle has its own scripted line), the premove was still played
  if it was legal: a wrong move, the puzzle failed. In puzzle mode there are no premoves.
* **The next puzzle.** chess.com and lichess load it by themselves — the board jumps (a reset)
  and the session simply reads the new position. rochess (Roblox) waits for a click on its
  **Next** button: `--puzzle-next x,y` is that point on the screen. The session clicks it when
  the puzzle has stopped answering — it is the opponent's turn (your move was just played) and
  the board has not changed for `--puzzle-idle-ms` (2500 ms), one click per `--puzzle-click-ms`
  (1500 ms), at most 5 tries per position.
* `state()` reports `"puzzle": true/false`; the log says `[puzzle] puzzle mode ON (reset …)`.

### Promotion: the pawn is dragged to the last rank

Auto-play used to refuse a promotion ("promotion — play this move yourself") and do nothing.
Now a promoting move is played the way a person plays it: the pawn is **dragged to the last
rank** (`e7 -> e8`), the site opens its piece chooser, and the piece is picked there. Until a
piece is picked the pawn still stands on its square (the board does not change), so the drag
is not repeated for 20 s (`PROMO_WAIT_S`) — the chooser stays open for you. `--no-promo-drag`
keeps the old behaviour: the arrow points to the last rank and nothing is dragged. The arrow
and the box of a promotion always point to the promotion square (`e7e8q` -> `e7 -> e8`,
label `e8=Q`).

* Tests: `tests/test_v318.py` (detection, no premove in a puzzle, the Next click and its
  cooldowns, promotion drag to the last rank, arrow-only mode).

## v3.17.0 — a premove is not a move (the eval bar and the phantom arrow)

Two bugs the user saw, one root cause.

*When the bot premoved the eval bar dropped sharply*, and *a premove that was never played was
taken as played: the arrows were drawn from a square the piece had only just left.*

A premove on the site is a picture: our piece already stands on its destination square while it
is still the opponent's turn. The quick path `_detect_with_other_side` read that picture as "my
piece moved" — and, because the site tints the premove squares too, accepted it as a real move
and flipped the tracked turn to my colour. The CNN read that followed then saw "my turn + my
piece on the premove square": `detect_premove` refused (it is my turn!), and the tracker applied
the premove as a move. The engine started on the position **with the premove played** — a
position that does not exist until he moves — so the eval bar dropped, and the next arrows were
drawn from a square that was empty on the real board.

* **`_detect_with_other_side`** never mutates the tracked turn for a move of my colour: a move
  of mine while he is to move is a premove, tinted or not — it is registered (`_set_premove`) and
  the tracked board stays where it is.
* **`BoardTracker.update(..., my_side=...)`** returns `"premove <uci>"` for such a picture (a
  capture premove included) and keeps the position; the "side to move corrected" branch stays for
  a real wrong guess (the first frame / a reset without a highlight).
* **`_cnn_sync`** handles that status: the premove is kept, the board does not change, the engine
  is not restarted, the eval bar keeps the score of the real position.
* **The worker** (a full re-read of a frame with the premove on it) does the same, and the
  session no longer drops the engine lines and the arrows for such a read.
* **`_premove_base`** remembers the position before the premove while it waits for his move.
* Tests: `tests/test_v317.py` — the premove is never a move (tinted or not), the CNN read after
  the quick path keeps the position and never restarts the engine, the eval bar keeps its score,
  the tracker names the premove (Nf3 and dxc5), the position before the premove is remembered and
  cleared, his move + the premove at once still applies both, a premove killed by a check
  (`...Bb4+`) leaves his move only.

## v3.16.0 — the board's own letters and numbers decide the orientation; the pieces say who moved

**Puzzle bug (arrows mirrored a white move).** A puzzle board is shown from the solver's side
and flips between puzzles. The app's orientation memory could turn the board the wrong way for
a moment (a fast flip, a sparse position, the highlight arriving one frame late) — the arrows
then pointed the other way and an auto-play drag went to a mirrored square. The rank numbers and
file letters printed on the board are a fixed reference that does not depend on the position at
all: the top-left square carries the rank number **8** when white is at the bottom and **1**
when the board is turned around, and the glyph "8" has about twice the ink of "1".

* `cv_board.coord_orientation()`: reads the small glyph in the corner of the squares (the piece
  is a much bigger blob than the glyph, the plain square colour is the median of the cell's
  border ring). It only trusts coordinates the board really has: a glyph on squares that hold
  **no piece** must appear in at least 3 cells of the left column / bottom row, and the corner
  glyphs must match the line's own glyph size (a piece detail is not a coordinate). Otherwise
  `None` — no coordinates on the board (a site setting), no answer.
* `CnnVision` stores it per frame (`last_coord_flip`) and applies it **after** the position
  score and the highlight rule: the coordinates are the strongest source there is, so they
  override both, on a new position and mid-game alike.
* **Who moved** is now read from the pieces themselves (`_mover_from_diff`): which colour left
  squares and arrived on new ones, both halves required (a misread square can never name a
  mover). It works when the highlight is missing, stale or a third square is lit; a frame where
  two colours moved at once (his move + our premove) names nobody and the old tint rule answers.
* Tests: `tests/test_v316.py` (real chess.com screenshot -> white at the bottom; synthetic
  labelled boards normal/turned; no coordinates -> `None`; the reader follows the coordinates
  even in a sparse endgame; the mover from the pieces, and the two-moves-in-one-frame case).

## v3.15.0 — every premove is confirmed by Stockfish before it is dragged

The premove check of v3.12 was a static evaluation (material + piece-square) over every answer
of his. It sees a hung piece, it cannot see a tactic. The user stood at +5, the scan said
"this premove costs 0 cp", the premove went on the board — and the position was lost: his
knight was hanging to Qxc3, the premove ignored it, and `...Ne2+` forked the king and the
queen. The new tests rebuild exactly that position (the static scan still says "free", the
engine says −6).

* **`boardvlm/premove_verify.py`**: a small Stockfish of its own (1 thread, 16 MB hash, started
  lazily) re-scores the worst answers of his — the static scan's worst few plus his engine
  lines. For each: the position after **his move alone** against the position after **his move
  + our premove**. The difference is what the premove really costs; above `--premove-slack`
  (60 cp) the premove is refused and the move is played normally after his move.
* **Fail closed**: no verdict from the engine (it is dead or missing) — no premove.
* **`premove.worst_answers`** names his most punishing answers to one premove (the cheap static
  scan), so the engine only has to look at a handful of positions: ~130–300 ms per decision,
  once per position while he thinks, and the shared analysis engine is not disturbed.
* **`--no-premove-verify`** restores the v3.12 static-only behaviour, `--premove-verify-depth`
  (default 10) sets the confirmation depth.
* Tests: `tests/test_v315.py` (the fork position refused, a normal premove confirmed, no
  engine → no premove, the session refuses the fork premove with the check on and drags the
  same move with it off).

## v3.14.0 — the right piece is picked up, the board no longer turns over mid-game

Three symptoms, one game: after a castling drag the next move ("Nc6") dragged the **king** to
c6; the arrows pointed the other way; and the app tried to play the opponent's move again.

* **The button goes down only when the cursor is proven to be on the source square.**
  After a drag the cursor rests on the piece that was just moved (after castling — the king).
  `WinMouse.move_to` used to teleport with `SetCursorPos` when the absolute mapping was a few
  pixels off; a teleport gives the page no mouse-move event, so the site still had the old
  square under the cursor and picked that piece up. Now the error is measured, the absolute
  coordinates are corrected and a **real move event** is sent again (up to 3 attempts);
  `SetCursorPos` stays the last resort for a blocked injection (an elevated window).
  `drag_move` waits for the cursor (`cursor_pos`, ≤ 250 ms), then *nudges* it — two relative
  1-px moves there and back, real move events on the source square — and only then presses.
* **The orientation is not re-decided while a premove is on the board.** The site executes a
  premove the instant his move lands, so one frame shows two plies at once. That looked like
  "a new position" and `_decide_flipped` re-decided the orientation from the last-move
  highlight ("the side to move is at the bottom") — true for a puzzle, wrong in a game where
  the opponent is to move. The board turned 180° inside the app while the screen did not:
  every arrow pointed the other way and the mouse dragged to mirrored squares (the mirror of
  b8 is g1 — the king after castling). `CnnVision.lock_orient` (set by the live session while
  `self.premove` is set) skips the orientation decision on those frames.
* **A move that was just applied is never dragged again.** An engine line computed before that
  move still names it; `_is_last_played` (the tracked board's last move) refuses it in both
  `_play_move` and the premove lines.

## v3.13.0 — auto-play never gives up after two drags, and the drag is 1.5x faster

* **Retry budget: 5 attempts instead of 2.** Auto-play used to drag a move twice and then stop
  on that position for good (`tries >= 2`). If the site swallowed both drags (an unfocused
  browser eats the first click, the page is still animating his move), the game stalled.
  Now `PLAY_MAX_TRIES = 5` attempts with a growing pause (`--play-retry-ms`, default 800 ms:
  0.8 s, 1.1 s, 1.4 s, 1.8 s), and after `PLAY_RESET_S = 6 s` the budget is restored —
  auto-play never stalls on a position for good. The log names the attempt:
  `[play] dragged (attempt 2/5): Nf3  (450, 420) -> (450, 270)`.
* **The same budget for premoves**: a premove the site dropped is put again, the pause grows
  with the attempt, and the old positions are pruned from `_play_tries` (a long game does not
  grow the dict).
* **The drag gesture is 1.5x faster**: 390 ms -> 254 ms. The same 16-step path (the browser
  needs a real sequence of move events), the pauses cut from 90/70 ms to 60/45 ms and the
  step from 10 ms to 6.5 ms.

## v3.12.0 — a premove is checked against EVERY answer of his

In a game 1.e4 c5 2.Nf3 Nc6 3.Bb5 the app premoved the castle and the opponent played 3...a6!,
taking the bishop on b5 next. The premove itself was legal, but the check behind it was wrong:
the worst case was measured over the engine's `MultiPV` lines only, while the site plays a
premove after **any** move of his that leaves it legal. A human plays the move no engine line
had.

* **Every legal answer of his is scored** (`premove._premove_worst`, 25+ boards per candidate):
  the position after our premove, with his best reply. 3...a6 is in that set now, so `O-O`
  costs 305 cp (the bishop) and is refused.
* **The cost is measured per line.** Before, a premove was compared with the standing before
  his move, so any move of his that won material (or even improved a piece-square value) made
  every premove look bad. Now each answer counts only what the premove itself costs relative to
  his move alone. An answer that makes the premove illegal drops it on the site — no premove,
  no cost (the old `CANCEL_PENALTY` is gone).
* **`--premove-slack` (default 60 cp) is that cost bar.** A recapture that only becomes legal
  after his capture (3.d4 cxd4 4.Nxd4) costs 0 and is still premoved; a speculative move next
  to it (Nc3, ...cxd4 and ...Bg4 punish it) costs 175 cp and is not dragged at all.
* **His best reply = his captures and checks, plus our recapture** on the same square
  (`_answer_score`): …Bb4 2.Nc3 Bxc3+ 3.bxc3 is a piece trade, not a 320 cp loss. Only captures
  and checks are tried, so the scan over every answer stays cheap; `quick_eval` now walks the
  piece bitboards instead of `piece_map()` (1.8x faster) and the scan stops as soon as the cost
  bar is broken.
* **A mate guess goes through the same check**: a mate that only works after his likely answer
  is not premoved when another answer refutes it (1...Kg8 2.Qb8# is mate, but after 1...Kg6 the
  same move loses to ...h1=Q — 745 cp, refused). A forced mate premove (every answer mated)
  and a forced answer (his only legal move) are unchanged.
* A finished game (checkmate/stalemate) is never premoved; `decide` and `safe_premove` return
  `None` there.

## v3.11.1 — the drag is a real drag (mouse move events)

Auto-play moved the cursor with `SetCursorPos`, which only teleports the cursor: the browser
receives no mouse-move messages, so the page saw "button down" on the piece and "button up" on
the target square with nothing in between — a click, not a drag, and the piece was never
picked up. Now every step of the path is a real mouse input event:

* `WinMouse.move_to` sends `mouse_event(MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE |
  MOUSEEVENTF_VIRTUALDESK, ...)` — the browser gets `pointermove` while the button is held,
  and the coordinates are normalised over the whole virtual desktop (multi-monitor, DPI-aware
  process: the same physical pixels as the screen grab);
* `drag_move` is a hand-like press-and-hold: cursor on the piece → button DOWN → a
  short pause → a grab move of at least 4 px towards the target (the first move with the
  button held — a 0-px step never starts a drag in the browser) → the smooth path
  (16 steps, 10 ms each) → a 70 ms hold on the target → button UP;
* if input injection is blocked (an elevated browser: UIPI), the cursor still follows the path
  through `SetCursorPos` instead of freezing in one spot, and the log says so once:
  `[mouse] mouse input is blocked (the game window runs as administrator?)` — run this app
  as administrator too then.

## v3.11.0 — premoves and auto-play on a key

While the opponent thinks, the app puts a premove on the board: the site plays it the moment his
move arrives, so the reply is instantaneous. One press of a key (default `a`) makes the mouse
play the whole game by itself.

* **A premove is recognised from the position, not from the site.** A move of MY colour that
  appears on the board while it is the opponent's turn can only be a premove — the same code
  works on any site. The tracked game does not change, the premove is remembered and drawn as an
  orange arrow (`#ff9f1c`). When his move and the premove appear together the tracker applies
  both at once (from the last-move tint or from the premove itself); when his move makes the
  premove illegal the site drops it and the app plays on as usual. A finished game
  (checkmate/stalemate) and a promotion are never premoved.
* **What to premove.** A mate premove first: our move that is checkmate right after his move —
  the forced one (every answer of his is mated) or the guess over his two most likely engine
  answers. Otherwise the SAFEST move: every candidate is scored in the worst case over his
  likely answers (the `MultiPV` lines: `pv[0]` = his move, `pv[1]` = our reply) with HIS best
  reply counted (`_answer_score`). A premove that costs more than `--premove-slack` centipawns
  (default 60) in the worst case is refused, and a premove the answer made illegal is scored as
  "the site drops it" (a small penalty). A capture that only becomes legal after his move
  (exd5 after ...d5) is a candidate too.
* **Auto-play does not wait for `--play-depth` anymore.** The engine lines of ANY depth are kept
  (`_eng_fast`); when `--auto-budget-ms` (default 120 ms) has passed, the best move known at that
  moment is dragged. `--play-depth` / `--play-delay` still apply when the engine gets there first.
* **The autoplay key** (`--bind-autoplay`, default `a`). A bare key is *polled*
  (`GetAsyncKeyState`), not registered, so it keeps typing in every other window; a chord
  (`ctrl+shift+p`) is registered globally as before. A held key counts as one press (300 ms
  debounce): one press = auto-play on, the next one = off.
* `--no-premove` turns premoves off — auto-play then only plays on your own turn.

## v3.10.0 — the board knows whose move it is (puzzles with alternating sides)

Puzzle boards alternate sides: one puzzle is solved as White (white at the bottom), the next
one as Black (the whole board is rotated 180). Keeping the previous orientation read the new
puzzle upside down — a legal-looking but rotated position, so the app suggested moves for the
wrong colour. Fixed from three sides:

* **A new position drops the remembered orientation.** `_one_move_like()` tells a move from a
  new position: a move relocates pieces of ONE colour (a capture replaces the enemy piece on
  the landing square, castling moves a king + rook), so both sides standing on new squares at
  once is a new puzzle, not a move — the orientation is decided from the position itself again.
* **The last-move tint names the bottom side.** On a fresh puzzle the site highlights the
  opponent's move and the solver is to move: a white piece on the tinted square means Black is
  at the bottom. This still works in a sparse endgame where a king in the enemy half outvotes
  the home-army score. The tint is only trusted when the position score is weak
  (`|score| >= 8` always wins), only while the position is fresh (a move played ends it), and
  a weak first decision is re-checked as soon as the tint appears. A weak score can no longer
  flip the board in the middle of a game.
* **Same pieces, other side to move is adopted.** `_cnn_sync()` used to return "unchanged" for
  the same placement, so a side-of-move correction never reached the session. Now the tint's
  side (`last_turn_geom`, the geometric two-square read) is applied, the engine is restarted
  on the corrected position, and a manual "flip board" only flips the orientation — a flip
  never changes whose turn it is.

Also in 3.10:

* **Frame cache**: the same board picture is read twice on every new position (the live loop's
  local sync and the worker that re-reads the same frame, plus the periodic check). The
  network pass is deterministic, so its output is kept for the last frame: a warm read is
  0.4 ms instead of 9 ms, identical labels.
* **The worker reads its own fork**: `CnnVision.fork()` shares the weights and starts with the
  live frame cache, but owns its orientation memory — a slow worker finishing an old frame
  can no longer rewrite the live "previous picture".
* **`_looks_flipped()` removed** (dead code, `_orient_score` replaced it in 3.9) and the
  two-ply search skips moves that cannot start on a changed square (35-45 legal moves ->
  2-6 candidates).
* **`stats["side_changes"]`** counts the side-of-move adoptions.

## v3.9.0 — latency pass: the whole live loop is 3-15x cheaper

Everything on the hot path (screen grab -> board warp -> change check -> CNN -> engine ->
overlay) was profiled and rewritten around the numbers. No behaviour change: the same
tests, the same recognition, the same arrows.

* **Identical frame = instant poll (6.0 ms -> 0.4 ms per tick).** The loop now compares the
  grabbed frame with the previous one: if not a single pixel changed (the board waits for a
  move — the common case) there is nothing to warp, no checkerboard test, no CNN check.
* **Screen capture reads only the board area** once the quad is known (~2 MB instead of
  ~6 MB) and converts BGRA -> BGR with one OpenCV SIMD pass (11 ms -> 0.4 ms per 1080p
  frame; the old `np.asarray(shot)[:, :, :3].copy()` was a strided copy).
* **Highlight read is vectorised and called once**: `highlight_squares()` over all 64 cells
  in one median (3.6 ms -> 0.4 ms) and CNN `read_labels()` no longer calls it twice.
* **Checkerboard score** no longer resizes the 800x800 board to 200x200 every time
  (1.7 ms -> 0.5 ms); the ring is sampled with a stride.
* **Board detection 2x faster** (175 ms -> 90 ms): the bright-mask pass runs on a
  half-resolution copy, and candidate quads are deduplicated in 4-px buckets.
* **CNN forward** reuses per-thread scratch buffers for the im2col convolution (bit-exact,
  ~25% off `_forward`); `read_labels()` went 16 ms -> 9 ms.
* **Move detection**: `_move_cells`/`find_move`/`_single_move` no longer copy and push every
  legal move (all 48 legal moves: 2.4 ms -> 0.08 ms) — a candidate must touch a changed
  square.
* **Engine**: MultiPV is sent only when it changes, and the `position`/`go` preamble goes
  out in one write; the shared engine keeps its transposition table across moves.
* **Timing**: Tk tick and `run()` count the step time inside the poll interval (a 6 ms step
  used to poll every 26 ms instead of 20); Windows gets a 1 ms timer resolution
  (`timeBeginPeriod`) so a 20 ms poll really is 20 ms instead of ~31 ms.
* **Overlay**: the OpenCV fallback copies the 1080p frame only when something is drawn on
  it; the periodic CNN "did anything slip?" check is skipped on a pixel-identical frame.

## v3.8.1 — the launcher is gone, the engine fixes stay

The blue launcher window that came with 3.8.0 was removed: the tray icon (click -> Exit /
Check for updates / Open the log file / Open the program folder) and the global
**Ctrl+Alt+Q** are the control again, exactly as in 3.7.1. `launcher.py`,
`boardvlm/launcher_ui.py`, `boardvlm/versions.py`, `boardvlm/engine_config.py` and the
banner are not in the build any more.

What stays from 3.8.0:

* **eval sign fixed** — every engine line carries the side to move it was searched for
  (`_turn`), so the score can no longer flip when the tracked board has already moved on
  (the "-6 became +6" bug); the label shows the real move ("move Nf3"), not "move (local)".
* **game over is understood at once** — checkmate / stalemate / insufficient material /
  repetition are announced for the player ("Checkmate - you won" / "you lost", "Stalemate -
  draw"). When the site's result window drops over the board, the checkerboard test notices
  a covered board in ~0.25 s and clears the arrows and the eval bar at once; the overlay says
  "Game over - the result window is on the board" (or the exact result when the last position
  had a mate in one). A new game clears the notice by itself.

## v3.7.1 — tray icon (Exit), self-healing update, deeper blue icon

* **You can close the app again.** The overlay is frameless, click-through and never takes
  keyboard focus, so `Esc` could not reach it and the only way out was Task Manager. Now there
  is a **notification-area icon** (bottom-right, next to the clock): click it ->
  `Exit` / `Check for updates` / `Open the log file` / `Open the program folder`. A global key
  **Ctrl+Alt+Q** does the same (`--exit-hotkey`, `''` turns it off), and `--tray off` hides the icon.
* **The update actually installs.** Three blockers are gone: (1) the app never exited, so the
  `.bat` never got its turn; (2) the `.bat` gave up after an hour of waiting for the app's PID —
  it now waits a day; (3) a dropped 157 MB download put the updater into a 6-hour cooldown — the
  download now resumes with `Range: bytes=N-`, retries 3 times and logs its progress, and the
  cooldown is 30 minutes. A version that was unpacked but not applied is installed on the next
  start: the app relaunches the `.bat` with its own PID and quits at once, so the swap follows a
  second later and the new exe starts by itself. After a successful download the tray says:
  "Version X is downloaded - it installs when you exit the app".
* **New icon.** The pale rook is gone: `tools/make_icon.py` draws the same rook on a deep-blue
  gradient (`#3f8cf8 -> #1f5cd0`, white rook, blue keyhole) and writes `assets/chessvlm.ico`
  (16/24/32/48/64/128/256) + `assets/chessvlm.png`. The icon is embedded in the exe
  (`icon=` in `chessvlm.spec`), so Explorer, the taskbar and any desktop shortcut take it
  automatically; `ChessVLM.ico` is also shipped next to the exe for pinning by hand.

## v3.7.0 — reference arrows in blue, castling fixed, 3x eval bar with the score inside

Three things from the v3.7 brief:

* **The arrows look like the reference overlay, in blue.** Measured on the reference
  screenshot and copied 1:1 (`boardvlm/arrow_style.py`): a constant-width shaft (0.21 of a
  square), a plain triangular head (0.63 wide, 0.47 long), a round tail cap that starts
  0.315 of a square after the piece, the tip stopping 0.085 of a square before the target
  centre, a sharp 90-degree corner for a knight move and a flat fill at 80 % opacity — no
  gradient, no glow. The colour is blue (`#2f7df6`, opponent `#46a6dd`) instead of orange.
  `--arrow-scale` is now 1.0 by default (the reference size).
* **Castling works.** A screenshot never shows the castling rights, so the tracked game had
  none: Stockfish could not suggest O-O / O-O-O and the king's arrow was never drawn. The
  rights are now inferred from the position (king and rook still on their home squares) and
  dropped by python-chess as soon as one of them moves; `--castling KQkq` still overrides
  the guess. The king's arrow crosses **two** squares (e1 -> g1, e1 -> c1, e8 -> g8,
  e8 -> c8), and the "last move" highlight of the site (only the king's two squares) no
  longer rejects the detected castle.
* **The evaluation bar is 3x wider and way more accurate.** 0.18 of a square (18 px on an
  800 px board) instead of 0.06; the share comes from the Lichess logistic curve
  (`1 / (1 + exp(-0.00368 * cp))`) instead of a tanh that saturated around +4; a new score
  of the same position (the search went deeper) is eased in, so the bar stops jumping
  between +0.2 and -0.2. The score itself is written inside the bar, rotated 90 degrees, on
  the side that leads: dark digits in the white part when white is better, white digits in
  the black part when black is better (flipped board: the same rule, white at the top).

## v3.6.1 — rollback to the 3.6 Python build, auto-update fixed, English only, no console

This release is the v3.6 code base (the C++ rewrite of v4.x is dropped) with three fixes:

* **Auto-update works again.** The swap script now waits for the running app to exit
  (it polls `tasklist` for the app's PID) before it touches the folders: Windows keeps
  `chessvlm-live.exe` locked while the program is open, so the old "swap right after the
  download" always failed. If `api.github.com` is rate-limited (HTTP 403) or unreachable,
  the updater falls back to `version.txt` on the `main` branch and the deterministic
  release asset URL, so no GitHub API quota is needed at all.
* **English only.** Every string, log line, help text and document is English; the
  `--lang` flag is accepted and ignored.
* **No console window.** The Windows build is a windowed app (`console=False`). Its log
  is written to `%LOCALAPPDATA%\ChessVLM\chessvlm.log`; `python live.py` from a terminal
  still prints to the terminal as before.

## Quick start (run from source)

```powershell
pip install -r requirements.txt
# Stockfish (Windows): setup_windows.ps1 puts it into bin\stockfish\
# or download stockfish-windows-x86-64-avx2.exe by hand and drop it into bin\stockfish\
python live.py                  # local CNN reader, transparent overlay, Stockfish arrows
```

Nothing else is needed: the CNN weights (`boardvlm/data/cnn.npz`) and the piece sprites
are in the repository.

### Optional: a VLM backend instead of the CNN

```powershell
# local Qwen-VL through Ollama (slower, seconds per frame)
ollama pull qwen3-vl:8b
python live.py --backend ollama --model qwen3-vl:8b

# OpenAI-compatible server (vLLM, LM Studio, ...)
python live.py --backend openai --base-url http://localhost:8080/v1 --model Qwen/Qwen3-VL-8B-Instruct

# offline smoke test: no network, no model; the board is taken from --mock-fen
python live.py --backend mock --mock-fen "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1" --once --png out.png
```

## Key flags

| flag | what it does |
|---|---|
| `--backend cnn\|ollama\|openai\|mock` | reader: local CNN (default, milliseconds per board) or a VLM server |
| `--tiles 1\|2\|4` | VLM only: 1 = whole board per request, 2 = 4 quadrants (default), 4 = 16 tiles |
| `--bbox x0,y0,x1,y1` | manual board box in screen coordinates (when auto-detect fails: 3D board, cut edge) |
| `--region x0,y0,x1,y1` | watch only part of the screen |
| `--turn w\|b`, `--castling KQkq`, `--en-passant e3` | position details that are not visible on a screenshot (`--castling -`, the default, guesses the rights from the placement) |
| `--movetime MS`, `--depth N` | Stockfish search time / fixed depth |
| `--multipv N` | how many best lines to show (default 1 — one arrow) |
| `--min-depth N` | live mode: draw the arrow only after this Stockfish depth (default 12) |
| `--play` | auto-play: on your turn the mouse drags the best move itself |
| `--play-depth N`, `--play-delay MS`, `--play-dry-run` | auto-play depth, pause before dragging, print-only mode |
| `--arrow-scale F` | arrow size relative to the reference arrow (default 1.0) |
| `--eval-bar auto\|left\|right\|off` | vertical evaluation bar next to the board, the score is written inside it |
| `--bind-play F8` | global hotkey: one press drags the best move once (Windows) |
| `--bind-autoplay a` | global key: press → auto-play on, press again → off. A bare key is polled, so it keeps typing everywhere else (`off` = no key) |
| `--premove` / `--no-premove` | with auto-play: put a premove on the board while the opponent thinks (on by default) |
| `--premove-slack N` | how many centipawns a safe premove may cost in the worst case (default 60) |
| `--auto-budget-ms N` | auto-play drags the best move it has after this many ms (default 120; no waiting for `--play-depth`) |
| `--hide-arrows` | start with the arrows hidden |
| `--bot human` | pick the move with the human-policy network (two arrows, `--human-guard off` to disable the blunder guard) |
| `--no-opponent-arrows` | show nothing while it is the opponent's move |
| `--overlay auto\|tk\|cv2\|none` | transparent always-on-top window (Windows), a normal OpenCV window, or no overlay |
| `--no-think` | do not print the thought stream to the log |
| `--diagnose` | grab one frame, report what the detector sees, save `diag_screen.png` / `diag_board.png` |
| `--once --png out.png` | analyse one frame and save the annotated picture |
| `--version` | print the version and exit |
| `--repo owner/name` | GitHub repository for auto-update (default: `haloquit32-lgtm/r1_ai_chess`) |
| `--update-check on\|off` | background update check in live mode (default on) |
| `--update-now` | check, download and stage an update right now, then exit |
| `--update-restart` | after the swap on exit, start the new version again |
| `--lang en\|ru` | deprecated, ignored: the app is English only |

## Live mode: watch the screen and draw arrows

```powershell
python live.py
```

* The board is found automatically (Canny contours + a checkerboard score, then the corners
  are refined on the grid contrast). Score below 0.90 means "no board on screen" and nothing
  is sent to the engine.
* The position is re-read whenever the window moves or is resized; a broken reading is
  rejected and the last valid position stays.
* Side to move and the last move come from the site's two tinted squares, with the CNN's
  own highlight head as a fallback; every next position is matched as one legal move.
* While the left mouse button is held (a piece is being dragged) the position is not
  accepted: the frame is not a finished move yet.
* The arrow is the reference arrow in blue: constant-width shaft, plain triangular head,
  round tail cap, L-shaped for a knight move (`#2f7df6` for your move, `#46a6dd` for the
  opponent's). Castling is drawn as the king's two-square arrow (e1 -> g1). The evaluation
  bar sits left of the board, its score is written inside it on the leading side.
* `--play` drags the best move for you; `--bind-play F8` does one move per key press.
* `--bind-autoplay` (default `a`) switches auto-play on and off at any moment; with it on the
  mouse answers every move and, while the opponent thinks, puts a safe premove on the board.
* `--bot human` shows two candidate moves from the human-policy network (`boardvlm/data/human_policy.npz`).

## How accurate it is

* Board detection: 24 synthetic screens (8 colour themes x 3 sizes), corner error <= 3 px,
  score >= 0.90; the real screenshots in `tests/data` are detected as well.
* Piece reading (CNN on the warped 800x800 board): ~99% of squares on the synthetic
  renderings of 63 piece sets, 90%+ on real screenshots.
* It is a hint tool, not a cheating engine for rated games: use it where engine assistance
  is allowed.

## What a screenshot cannot tell you

Castling rights, the en-passant square and the half-move clock are not visible on a board
picture; they are tracked from the moves seen (`--castling`, `--en-passant` seed the first
frame). If the opponent's move happened off-screen, press the rewind (the position is
re-read from scratch) — see `--once` / `--diagnose` for a quick check.

## Auto-update

See [AUTO_UPDATE.md](AUTO_UPDATE.md). In short:

```powershell
chessvlm-live.exe --version         # chess-vlm 3.7.1
chessvlm-live.exe --update-now      # check, download, stage, exit
chessvlm-live.exe --update-check off
```

In live mode the app checks GitHub Releases in the background, downloads
`ChessVLM-win64.zip`, verifies SHA-256, unpacks it next to the installed folder and writes
`apply_update.bat`. The script waits for the app to exit, then swaps `ChessVLM` →
`ChessVLM.old`, `new` → `ChessVLM`, and restores the old folder if anything fails. Nothing
is replaced while you are playing: the next start is the new version.

## Local CNN: how it works and how to retrain on your theme

* `boardvlm/cnn_vision.py` — the network (13 classes: empty + 6 white + 6 black pieces),
  reads the warped board square by square; `recover_kings` puts a king back when the
  network does not recognise a custom piece.
* `boardvlm/synth.py` — the renderer that produced the training data (piece sprites, board
  palettes, highlights, augmentation).
* `tools/fetch_styles.py`, `tools/make_sprites.py`, `tools/train_cnn.py` — build a dataset
  for your own piece set / board theme and train a new `boardvlm/data/cnn.npz`.
* Take the screenshot on the **starting position** with the whole board visible.

## Build the Windows exe

```powershell
build_exe.bat          # or: pip install pyinstaller; pyinstaller --noconfirm chessvlm.spec
```

Result: `dist\ChessVLM\chessvlm-live.exe` (windowed, no console) + `_internal\`.
GitHub Actions does the same on a tag push and publishes `ChessVLM-win64.zip` + `.sha256`.

## Tests

```powershell
python tests/test_v29.py       # thought stream, dragging, rewind, arrow geometry
python tests/test_v30.py       # board of any colour/size, scene description, English only
python tests/test_v32.py       # eval bar, arrow detector, castling, check/mate
python tests/test_v33.py       # arrows, hotkey parsing
python tests/test_v34.py       # human policy, guard, score conversion
python tests/test_v35.py       # arrow look, knight arrow, arrow reader
python tests/test_v36.py       # auto-update: version, release parsing, HTTP round-trip, staging, .bat
python tests/test_v37.py       # reference arrows in blue, castling 2-square arrow, 3x eval bar with the score inside
python tests/test_v310.py      # puzzle sides alternate: orientation, side to move, my side, worker fork, frame cache
python tests/test_v319.py      # CPU: max depth, adaptive polling, grabber cache, overlay throttle
python tests/test_v320.py      # the site's widgets: promotion chooser, puzzle Next, board always found
python tests/test_v3201.py     # puzzle waits for the site's move; rounded eval bar
python tests/test_lite.py      # the lite build: only the eval bar + the best-move arrow
```

`tests/test_v36.py` runs without the network (a local HTTP server) and checks the update
flow end to end: download, SHA-256, unpack, `apply_update.bat`, cooldown, error paths.

## Troubleshooting

* **"board not found (score < 0.90)"** — a window covers the board, or the board is cut off.
  Run `python live.py --diagnose`, look at `diag_screen.png`, or pass `--bbox x0,y0,x1,y1`.
* **No arrows** — the position must be a real game position (not the start) and the depth
  must reach `--min-depth` (default 12). `--once` prints the FEN and the best move.
* **No console window / where is the log** — `%LOCALAPPDATA%\ChessVLM\chessvlm.log`.
* **Update did not apply** — close the app completely; the swap happens after the exit.
  The staging folder is `.chessvlm-update` next to `ChessVLM`; a failed attempt leaves
  `failed.txt` there.
