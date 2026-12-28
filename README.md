# r1chess AI 4.3 — C++ rewrite

r1chess AI reads the chess board from the screen, asks Stockfish for the best line and draws
the result over the game: blue best-move arrows in the chess.com look and an evaluation bar
twice as wide as before, with the score digits on top or at the bottom.

Everything is C++20 + Win32 (GDI+ for the overlay, WinHTTP for updates) — no Python, no
OpenCV, no numpy at runtime.

## What it does

* **The board finds itself** — no manual board area: the v3.6 detector
  (`boardvlm/cv_board.py`) is ported 1:1 to C++. Canny contours (30/90 and 60/160) + bright/dark
  region quads (threshold 80/125, bounding box and min-area rectangle) are scored with the
  colour-agnostic checkerboard test on a 200x200 warp; the best candidate is snapped to the
  8x8 grid by coordinate descent on the four edges (grid contrast across the 14 inner lines)
  with a sub-pixel parabola finish, and a centred square is the fallback when nothing is
  found. A score below 0.90 means "no board on screen" (the window must not cover it) and the
  detector simply retries. The board is re-detected whenever the window moves or resizes
  (the checkerboard test runs on every 2nd frame, like v3.6).
* **Board recognition** — the warped 800x800 board is read by a small CNN (`data/cnn.bin`,
  24x24 input, 13 piece classes + last-move highlight head). A board shown rotated 180
  (black at the bottom) is detected and un-rotated. The CNN (v4.2) was retrained on 77
  piece sets (63 lichess sets + chess.com neo/classic/wood/glass/gothic/icy_sea/newspaper
  and their 3D variants) over 26 board palettes: 98.9% validation, 98.3% on unseen boards,
  64/64 squares on the real chess.com screenshots.
* **Game tracking (v3.6 live.py)** — the side to move and the last move come from the site's
  two tinted squares; after the first position every following position is matched as one
  legal move (or castling, or the highlighted move when a frame was missed), so the turn,
  castling rights and en-passant are exact and Stockfish always gets a legal FEN. A move is
  also found locally without the CNN (cell diff -> the one legal move that explains it) and
  only a picture that stays still for the settle time (60 ms) is treated as a move: a piece
  being dragged (left mouse button held) or an animation is ignored. A broken reading (no
  king) is rejected and the last valid game stays. Every 400 ms the board is re-read even
  when the pixels say "nothing changed". A move that is not legal on the current board is
  never drawn (no stale arrows after your own move).
* **Best-move arrows** — drawn **blue only**, in the chess.com style: tapered shaft with a
  rounded tail, swept head with a concave back edge. The arrow runs **exactly from the centre
  of the piece's square to the centre of the target square**; a knight move goes along the
  **L-shaped (Г) path** through the corner square. Only the best lines from Stockfish are
  shown (MultiPV 1 by default), nothing else.
* **Game check** — decided from the interface itself: nothing is drawn on the initial setup
  (no move made yet). As soon as a move is played the arrows and the evaluation bar appear
  and stay on while the game is on; the board must be a real position (one king each, no
  pawns on the back ranks, a legal reply exists for the side that just moved) and not
  finished (checkmate / stalemate / dead draw). Check, checkmate, stalemate and draw are
  recognised and shown in the corner label. Castling rights are inferred from the placement
  (king and rook on their home squares), so Stockfish suggests castling and the arrow spans
  the full two squares (e.g. e1 → g1, centre to centre).
* **Evaluation bar** — **2x wider** than in v3.x (`clamp(cell * 0.12, 6, 20)` px instead of
  `clamp(cell * 0.06, 3, 10)`), white from the bottom, the score label **"#N" / "+0.35"**
  is placed **at the top of the bar when Black is winning and at the bottom when White is
  winning**. If the chess site already draws its own evaluation bar, ChessVLM detects it
  and hides its own bar (the site's bar stays untouched).
* **r1chess AI launcher** — dark blue custom-drawn Win32/GDI+ window: icon sidebar
  (Home, Settings, Updates, Exit), artwork card with the version, LAUNCH / STOP and
  a spinner. The title bar shows just the name (no badge). **Everything is on by default**; the Settings page has switches for the
  best-move arrows, the evaluation bar and the game check (no engine binds, no editable
  hotkeys). **UPDATES**: read `version.txt` from the repository (no GitHub API, so no 403
  rate limit), download the installer of the new version, verify its SHA-256 and run it.
* **UI language: English only** — every user-visible string is English.

## Hotkeys (fixed)

| Key | Action |
|-----|--------|
| F1  | toggle the overlay |
| F2  | toggle best-move arrows |
| F3  | toggle the evaluation bar |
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
chessvlm.exe --version        prints "r1chess AI 4.3"
chessvlm.exe --check-update   checks GitHub for a newer release
chessvlm.exe --init-config    writes the default settings file
```

## Repository layout

```
src/core/       chess rules, UCI parser, JSON, version, geometry, arrows, eval bar,
                CNN, board reader, board finder (v3.6 find_board), game tracker
                (BoardTracker + local move detection), pipeline, config, engine lines
src/platform/   Win32: screen capture, layered overlay window, WinHTTP, hotkeys,
                Stockfish process, region selector
src/app/        live overlay loop
src/launcher/   r1chess AI launcher
tests/          C++ tests (chess perft, UCI, JSON/version, eval bar, arrows, CNN,
                board detection, tracker/diff/castling, pipeline, config) + board fixtures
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

Push a tag matching `version.txt` (e.g. `v4.3`) or run the `release` workflow by hand.
CI builds both exes, runs the C++ tests, downloads Stockfish 17.1, packs
`ChessVLM-win64.zip`, builds the Inno Setup installer `ChessVLM-setup-4.3.exe`, writes
SHA-256 files and publishes the GitHub Release.
