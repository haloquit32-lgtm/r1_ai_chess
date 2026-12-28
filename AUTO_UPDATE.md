# Автообновление через GitHub Releases (v3.6)

Схема простая и бесплатная, без своего сервера:

```
вы: git tag v3.7 && git push --tags
        │
        ▼
GitHub Actions (.github/workflows/release.yml)
   ставит Python + зависимости + Stockfish 17.1
   собирает exe (PyInstaller) -> dist/ChessVLM
   пакует ChessVLM-win64.zip + ChessVLM-win64.zip.sha256
   создаёт Release с тегом v3.7 и прикрепляет оба файла
        │
        ▼
у пользователя (chessvlm-live.exe, v3.6):
   при старте в фоне спрашивает https://api.github.com/repos/<вы>/<репо>/releases/latest
   видит v3.7 > 3.6 -> качает zip, сверяет sha256
   распаковывает рядом в .chessvlm-update\new и пишет apply_update.bat
   когда пользователь закрывает программу -> .bat подменяет папку ChessVLM
   следующий запуск — уже v3.7
```

Ничего не подменяется посреди партии: скачивание идёт в фоновом потоке, замена папки —
только после выхода из программы.

---

## 1. Что один раз сделать на GitHub

### 1.1 Репозиторий

Репозиторий должен быть **публичным** (приложение ходит в GitHub API без токена;
для приватного репозитория `releases/latest` отдаст 404).

### 1.2 Какие файлы залить

В репозиторий идут **исходники** (всё, что в папке проекта, кроме перечисленного в
`.gitignore`):

```
live.py  cli.py  patcher.py  chessvlm.spec  build_exe.bat  setup_windows.ps1  start_live.bat
requirements.txt  README.md  MANIFEST.txt  AUTO_UPDATE.md  .gitignore
boardvlm/            (весь пакет, включая boardvlm/data/*.npz — cnn, human_policy, sprites, styles)
tools/               (train_cnn.py, train_human.py, fetch_*.py, eval_*.py, make_sprites.py)
assets/              (chessvlm.ico, chessvlm.png)
tests/               (все тесты + tests/data)
data/human/eval_report.json, data/human/titles.json  (мелочь, по желанию)
.github/workflows/release.yml
```

**Не заливать** (уже в `.gitignore`):

- `dist/`, `build/` — это результаты сборки, их делает CI;
- `bin/stockfish/*` — Stockfish 80 МБ, CI скачает его сам (локально — `setup_windows.ps1`);
- `data/human/games_*.jsonl`, `data/human/cache/` — 35 МБ обучающих партий;
- `tests/out/`, `__pycache__/`, `*.zip`, `diag_*.png`.

Команды (в папке проекта, PowerShell):

```powershell
git init
git add .
git commit -m "chess-vlm v3.6"
git branch -M main
git remote add origin https://github.com/ВАШ_НИК/ИМЯ_РЕПО.git
git push -u origin main
```

Если репозиторий уже создан на сайте с README — сначала `git pull --rebase origin main`
или просто залейте через веб-интерфейс (Add file → Upload files), но **обязательно
сохраните путь `.github/workflows/release.yml`** — иначе Actions не увидит workflow.
Проще всего через git, как выше.

### 1.3 Настройки репозитория (обязательно)

1. **Settings → Actions → General → Actions permissions**: «Allow all actions and
   reusable workflows».
2. **Settings → Actions → General → Workflow permissions**: выбрать
   **«Read and write permissions»** → Save.
   Без этого шаг «Publish GitHub Release» упадёт с `403 Resource not accessible by
   integration` — workflow создаёт релиз от имени `GITHUB_TOKEN`.
3. **Settings → General → Features → Releases**: ничего включать не надо, Releases есть
   по умолчанию.
4. Проверьте, что Actions не заблокированы: вкладка **Actions** должна показать
   workflow **release**.

### 1.4 Вписать свой репозиторий в код (одна строка)

В `boardvlm/updater.py`:

```python
DEFAULT_REPO = "OWNER/chess-vlm"     # <-- замените на "ваш_ник/имя_репо"
```

например `DEFAULT_REPO = "vasya/chess-vlm"`. Это единственное место.
Альтернативы без правки кода: флаг `--repo vasya/chess-vlm` или переменная окружения
`CHESSVLM_UPDATE_REPO=vasya/chess-vlm`.

> `OWNER/chess-vlm` (заглушка) намеренно не считается настроенным: приложение напишет
> «репозиторий не настроен» и ничего не будет качать.

---

## 2. Как выпустить версию (каждый раз 3 команды)

1. Поднимите версию в **`boardvlm/version.py`** (единственный источник правды):
   ```python
   __version__ = "3.7"
   ```
2. Закоммитьте и поставьте тег **с `v`**:
   ```powershell
   git add -A
   git commit -m "v3.7: ..."
   git tag v3.7
   git push origin main
   git push origin v3.7
   ```
3. Смотрите вкладку **Actions → release**: ~5–10 минут, в конце появится Release
   `v3.7` с файлами `ChessVLM-win64.zip` и `ChessVLM-win64.zip.sha256`.

Workflow сам проверит, что тег совпадает с `version.py` (иначе упадёт с понятной
ошибкой), прогонит `tests/test_v36.py`, соберёт exe, проверит
`chessvlm-live.exe --version` и только потом опубликует релиз.

Релиз должен быть **опубликован** (не draft): `releases/latest` отдаёт только
опубликованные и не-prerelease релизы. Workflow публикует сразу.

---

## 3. Что происходит у пользователя

- Просто запускает `chessvlm-live.exe` как раньше. В консоли при старте:
  ```
  [update] доступна версия 3.7 (у вас 3.6) — скачиваю…
  [update] распаковано в C:\...\ChessVLM\.chessvlm-update\new\ChessVLM
  [update] версия 3.7 установится после закрытия программы
  ...
  [update] при следующем запуске будет версия 3.7
  ```
- Закрыл программу (Esc / Ctrl+C / закрыл окно) → bat ждёт освобождения папки
  (до ~40 с, обычно мгновенно), меняет `ChessVLM` → `ChessVLM.old`, `new` → `ChessVLM`,
  удаляет `.old`. Следующий запуск — новая версия.
- Если что-то пошло не так (папку держит проводник/антивирус) — bat вернёт старую
  папку на место и положит `.chessvlm-update\failed.txt`. Программа останется рабочей,
  повторная попытка — не раньше чем через 6 часов (кулдаун в `update_state.json`).
- Если у пользователя папка `ChessVLM` в `Program Files` (без прав записи) — staging
  уйдёт в `%TEMP%\ChessVLM-update`, подмена всё равно сработает, если есть права на
  запись в саму папку; иначе сработает `failed.txt`.

### Флаги

| флаг | что делает |
|---|---|
| `--update-check on\|off` | вкл/выкл фоновую проверку (по умолчанию `on`) |
| `--update-now` | проверить и скачать прямо сейчас, выйти (без live-цикла) |
| `--update-restart` | после подмены на выходе запустить новую версию снова |
| `--repo owner/name` | репозиторий для обновлений (перекрывает `DEFAULT_REPO`) |
| `--version` | напечатать `chess-vlm 3.6` и выйти |

В `--once`, `--diagnose` и `--backend mock` проверка обновлений не запускается
(чтобы не мешать тестам и диагностике). Из исходников (`python live.py`) автообновление
выключено — там `git pull`.

Проверка вручную, без экрана:

```powershell
dist\ChessVLM\chessvlm-live.exe --version
dist\ChessVLM\chessvlm-live.exe --update-now
```

---

## 4. Если что-то не так

| симптом | причина / что делать |
|---|---|
| `релизы не найдены: ... (репозиторий публичный? есть ли Release?)` | репо приватный, неверный `DEFAULT_REPO`/`--repo`, или ещё нет ни одного **опубликованного** Release |
| `GitHub API: превышен лимит запросов (60/час на IP)` | лимит анонимного API; подождать час |
| `sha256 не совпал` | скачался битый/подменённый файл; повторится при следующем запуске (кулдаун 6 ч) |
| `в архиве нет chessvlm-live.exe` | в релиз прикреплён не тот zip (нужен `ChessVLM-win64.zip` из workflow) |
| в консоли нет строк `[update]` | `--update-check off`, `--once/--diagnose/mock`, запуск из исходников, или `DEFAULT_REPO` всё ещё `OWNER/...` |
| обновление скачалось, но версия старая | посмотрите `.chessvlm-update\failed.txt`; закройте проводник с папкой `ChessVLM`, проверьте антивирус |
| Action упал на «Publish GitHub Release» с 403 | Settings → Actions → General → Workflow permissions → **Read and write** |
| Action упал на «Check tag == version.py» | тег не совпадает с `boardvlm/version.py`: поднимите версию, `git tag -f vX.Y`, `git push -f origin vX.Y` |

---

## 5. Как это устроено в коде (для правок)

`boardvlm/updater.py` — весь апдейтер, чистые функции + тонкая обвязка:

- `parse_version` / `is_newer` — сравнение `3.7 > 3.6`, `3.6.1 > 3.6`;
- `parse_release(payload)` — JSON релиза → `Release` (берёт `ChessVLM-win64.zip`,
  sha256 из `digest` или из `<zip>.sha256`; нет zip — `None`);
- `latest_release(repo)` / `check_for_update(current)` — запрос к GitHub API;
- `download_asset(url, dest, sha256=...)` — качает в `.part`, сверяет sha256, только
  потом переименовывает;
- `stage_update(zip, install_dir)` — распаковка в `.chessvlm-update\new` с защитой от
  zip-slip, поиск `chessvlm-live.exe`, генерация `apply_update.bat`;
- `apply_bat_text(...)` — текст bat (пути в кавычках, 20 попыток `move` с паузой 2 с,
  откат при ошибке);
- `launch_apply(stage, restart=...)` — запуск bat без окна (`CREATE_NO_WINDOW`);
- `auto_update(current, ...)` — оркестрация: репо → кулдаун → релиз → скачать →
  распаковать → запустить bat; возвращает `{"status": "scheduled", "version": ...}`;
- `UpdateThread` / `start_update_thread(...)` — фоновый поток для live-режима.

`live.py`: флаги `--update-check/--update-now/--update-restart/--repo/--version`,
поток стартует после разбора аргументов, `update_thread.finish()` — в `finally`.

`chessvlm.spec`: в сборку добавлены `human_policy.npz` (раньше exe с `--bot human`
не находил веса!) и hiddenimports `boardvlm.updater`, `boardvlm.version`,
`boardvlm.human_engine`, `boardvlm.arrow_style`, `boardvlm.autoplay`.

`.github/workflows/release.yml` — сборка и релиз (описан в шапке файла).

Тесты: `python tests/test_v36.py` (локальный HTTP-сервер, полный цикл
релиз → скачивание → sha256 → распаковка → bat; без сети).
