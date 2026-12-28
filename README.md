# r1chess AI 4.1 — C++ rewrite

r1chess AI reads the chess board from the screen, asks Stockfish for the best line and draws
the result over the game: blue best-move arrows in the chess.com look and an evaluation bar
twice as wide as before, with the score digits on top or at the bottom.

Everything is C++20 + Win32 (GDI+ for the overlay, WinHTTP for updates) — no Python, no
OpenCV, no numpy at runtime.

## What it does

* **Board recognition** — the board is found on the screen (8x8 checkerboard search, edge
  refinement to the pixel), warped to 800x800 and read by a small CNN (`data/cnn.bin`,
  24x24 input, 13 piece classes + last-move highlight head). A board shown rotated 180
  (black at the bottom) is detected and un-rotated.
* **Best-move arrows** — drawn **blue only**, in the chess.com style: tapered shaft with a
  rounded tail, swept head with a concave back edge. The arrow runs **exactly from the centre
  of the piece's square to the centre of the target square**; a knight move goes along the
  **L-shaped (Г) path** through the corner square. Only the best lines from Stockfish are
  shown (MultiPV 1 by default), nothing else.
* **Game check** — arrows are drawn only while a real game is in progress: the position
  must be legal (one king each, pawns not on the back ranks, the side that just moved is not
  in check) and not finished (no checkmate / stalemate / dead draw).
* **Evaluation bar** — **2x wider** than in v3.x (`clamp(cell * 0.12, 6, 20)` px instead of
  `clamp(cell * 0.06, 3, 10)`), white from the bottom, the score label **"#N" / "+0.35"**
  is placed **at the top of the bar when Black is winning and at the bottom when White is
  winning**. If the chess site already draws its own evaluation bar, ChessVLM detects it
  and hides its own bar (the site's bar stays untouched).
* **r1chess AI launcher** — dark blue custom-drawn Win32/GDI+ window: icon sidebar
  (Home, Settings, Hotkeys, Updates, Exit), artwork card with the version, LAUNCH / STOP and
  a spinner. **Everything is on by default**; the Settings page has switches for the
  best-move arrows, the evaluation bar and the game check (no engine binds). **Hotkeys**, and
  **UPDATES**: check GitHub for a new release, download the installer, verify its SHA-256 and
  run it.
* **UI language: English only** — every user-visible string is English.

## Hotkeys (defaults, editable in the launcher)

| Key | Action |
|-----|--------|
| F1  | toggle the overlay |
| F2  | toggle best-move arrows |
| F3  | toggle the evaluation bar |
| F8  | select the board area with the mouse |
| F5  | re-analyze now |
| F9  | quit |

## Files

```
chessvlm.exe           live overlay (console: prints board/FEN/eval log)
NursultanClient.exe    r1chess AI launcher
data/cnn.bin           CNN weights (converted from the old cnn.npz)
bin/stockfish/…exe     Stockfish (downloaded by CI)
```

Settings live in `%APPDATA%\ChessVLM\chessvlm.ini`.

## Command line

```
chessvlm.exe --overlay        live overlay (default)
chessvlm.exe --version        prints "r1chess AI 4.1"
chessvlm.exe --check-update   checks GitHub for a newer release
chessvlm.exe --init-config    writes the default settings file
```

## Repository layout

```
src/core/       chess rules, UCI parser, JSON, version, geometry, arrows, eval bar,
                CNN, board reader, board finder, pipeline, config, engine lines
src/platform/   Win32: screen capture, layered overlay window, WinHTTP, hotkeys,
                Stockfish process, region selector
src/app/        live overlay loop
src/launcher/   r1chess AI launcher
tests/          C++ tests (chess perft, UCI, JSON/version, eval bar, arrows, CNN,
                board detection, pipeline, config) + board fixtures
data/cnn.bin    weights (built by tools/npz2bin.py from the legacy cnn.npz)
tools/          npz2bin.py, upload_to_github.ps1
```

## Build (Windows, Visual Studio 2022)

```
cmake -S . -B build -A x64
cmake --build build --config Release --parallel
build\bin\Release\chessvlm_tests.exe .
```

Tests also build on Linux/macOS (the core is portable C++20):

```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
./build/bin/chessvlm_tests .
```

## Release

Push a tag matching `version.txt` (e.g. `v4.1`) or run the `release` workflow by hand.
CI builds both exes, runs the C++ tests, downloads Stockfish 17.1, packs
`ChessVLM-win64.zip`, builds the Inno Setup installer `ChessVLM-setup-4.1.exe`, writes
SHA-256 files and publishes the GitHub Release.
