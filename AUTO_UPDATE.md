# Auto-update through GitHub Releases

The scheme is simple and free: no own server, only GitHub Releases.

```
you: git tag v3.7 && git push --tags
        |
GitHub Actions (.github/workflows/release.yml)
        |  1. tag == boardvlm/version.py?
        |  2. python tests/test_v36.py
        |  3. PyInstaller -> dist/ChessVLM/chessvlm-live.exe
        |  4. ChessVLM-win64.zip + .sha256
        |  5. softprops/action-gh-release -> Release "v3.7"
        v
the running app (background thread):
        GET https://api.github.com/repos/<owner>/<repo>/releases/latest
        fallback: https://raw.githubusercontent.com/<owner>/<repo>/main/version.txt
        tag v3.7 > 3.6  ->  download ChessVLM-win64.zip, check SHA-256
        ->  unpack to <install>/.chessvlm-update/new  (pending.json: version, attempts)
        ->  tray notification: "Version X is downloaded - it installs when you exit"
        ->  on exit the app writes apply_update.bat with its own PID and leaves
        ->  the .bat waits for the PID (tasklist), swaps the folders, starts the new exe
```

Nothing is replaced in the middle of a game: the download runs in a background thread and the
swap happens only after the app has exited (the .bat polls `tasklist` for the app's PID).
If the swap fails, the old folder is restored and `<staging>/failed.txt` is written.

**v3.7.1 — what makes the round-trip reliable:**

* the .bat waits up to a day for the PID (it used to give up after an hour, so a session left
  open longer than that never updated);
* an update that was unpacked but not applied (the app was killed in Task Manager, the machine
  was switched off) is installed on the **next start**: the app launches the .bat with its own
  PID and exits at once, so the swap follows a second later and the new exe starts by itself.
  `attempts` in `pending.json` caps that at 3 tries, so a broken swap can never put the app
  into a start/exit loop;
* a staging older than the running version is thrown away instead of being "applied";
* `download_asset()` resumes after a dropped link (`Range: bytes=N-`), retries 3 times and
  logs each failure; the cooldown is 30 minutes instead of 6 hours;
* the overlay is closed from the tray icon (click -> Exit) or by the global key Ctrl+Alt+Q —
  the frameless click-through window cannot receive `Esc`.

## One-time setup

The repository must be **public** (the app asks the GitHub API without a token; for a
private repository `releases/latest` answers 404). If `api.github.com` is rate-limited
(HTTP 403, 60 requests/hour per IP) or blocked, the updater falls back to
`version.txt` on `main` and the deterministic asset URL
`https://github.com/<owner>/<repo>/releases/download/v<version>/ChessVLM-win64.zip`,
so the API quota is not required at all.

The repository name is configured in one place — `boardvlm/updater.py`:

```python
DEFAULT_REPO = "haloquit32-lgtm/r1_ai_chess"
```

It can also be overridden with `--repo owner/name` or the environment variable
`CHESSVLM_UPDATE_REPO`.

## Publishing a release

```powershell
# 1. bump the version in ONE place
notepad boardvlm\version.py          # __version__ = "3.7"
notepad version.txt                  # 3.7   (the fallback the app reads without the API)
git commit -am "v3.7"
git tag v3.7
git push origin main --tags
```

Workflow checks that the tag matches `boardvlm/version.py` (it fails with a clear message
otherwise), runs `tests/test_v36.py`, builds the exe, checks `--version`, packs
`ChessVLM-win64.zip` + `.sha256` and publishes the release.

The release must be **published** (not a draft) and not a prerelease: `releases/latest`
returns only published, non-prerelease releases. The workflow publishes immediately.

## App flags

```powershell
chessvlm-live.exe --version              # print the version and exit
chessvlm-live.exe --update-now           # check, download, stage right now, then exit
chessvlm-live.exe --update-check off     # no background check
chessvlm-live.exe --update-restart       # after the swap on exit, start the new version
chessvlm-live.exe --repo owner/name      # which repository to look at
```

In `--once`, `--diagnose` and `--backend mock` the update check is not started. Running
from source (`python live.py`) has updates disabled — use `git pull` there.

## Files

* `boardvlm/updater.py` — release check, download with progress, SHA-256, safe unzip,
  `apply_update.bat` generation, the background thread.
* `boardvlm/version.py` — the single source of truth for the version.
* `version.txt` — the same version as a plain file, read by the fallback path.
* `tests/test_v36.py` — the updater tests (local HTTP server, no network needed).
* State: `%LOCALAPPDATA%\ChessVLM\update_state.json` (last check / last attempt, 6-hour
  cooldown after a failed or staged update).

## Checking it by hand

```powershell
python tests/test_v36.py
python live.py --update-now
```
