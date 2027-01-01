"""v3.27: пользовательские настройки (settings.json), общие для лаунчера и движка.

Лаунчер пишет файл, `live.py` его читает при старте.  Всё, что просил хозяин:

    * при первом запуске включено ВСЁ, кроме автоплея (`autoplay: false`);
    * PGN сохраняется по горячей клавише, клавиша выбирается в лаунчере (`bind_pgn`);
    * перемещениями и разметкой ходов можно управлять галочками (`move_marks`, `eval_bar`).

Файл лежит в `%LOCALAPPDATA%/ChessVLM/settings.json` (или `~/.chessvlm/settings.json`).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

DEFAULTS: dict = {
    "backend": "CPU", "channel": "stable", "threats": True,
    "arrow_colour": "#2f7df6", "arrow_thickness": 1.0, "arrow_opacity": 0.88,
    "overlay_glow": True, "knight_l": True,
    # игра
    "autoplay": False,            # по умолчанию автоплей ВЫКЛЮЧЕН
    "move_marks": True,           # значки ходов (chess.com-стиль) — включены
    "eval_bar": "auto",           # шкала оценки — включена (только когда идёт игра)
    "pgn_export": True,           # партию можно сохранить в PGN
    "game_review": True,          # разбор партии в лаунчере
    "puzzle": "auto",             # режим задач
    "game_detect": True,          # не цеплять чужие партии/видео
    # горячие клавиши
    "bind_play": "F8",
    "bind_pgn": "F9",
    "bind_review": "F10",
    "bind_autoplay": "a",
    "exit_hotkey": "ctrl+alt+q",
    # движок
    "max_depth": 28,              # глубина по умолчанию (раньше было 20-21)
    "engine_threads": 0,          # 0 = авто
    "side": "",                   # "" = авто, "w" / "b"
    "lang": "ru",
    "tc": "blitz",
}


def config_dir(base: str | None = None) -> Path:
    """Папка настроек (та же, что у lite-логики: LOCALAPPDATA/ChessVLM)."""
    if base:
        return Path(base)
    root = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    name = "ChessVLM" if os.environ.get("LOCALAPPDATA") else ".chessvlm"
    return Path(root) / name


def settings_path(base: str | None = None) -> Path:
    return config_dir(base) / "settings.json"


def load(base: str | None = None) -> dict:
    """Прочитать настройки: неизвестные ключи отбрасываются, недостающие берутся из DEFAULTS."""
    out = dict(DEFAULTS)
    path = settings_path(base)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - нет файла / битый JSON -> дефолты
        return out
    if isinstance(raw, dict):
        for k, v in raw.items():
            if k in DEFAULTS:
                out[k] = v
    return out


def save(values: dict, base: str | None = None) -> Path:
    """Записать настройки (накладываются на DEFAULTS). Возвращает путь файла."""
    merged = load(base)
    for k, v in (values or {}).items():
        if k in DEFAULTS:
            merged[k] = v
    path = settings_path(base)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def toggle(values: dict, key: str) -> bool:
    """Переключить булеву настройку, вернуть новое значение (не сохраняет)."""
    if key in DEFAULTS and isinstance(DEFAULTS[key], bool):
        values[key] = not bool(values.get(key))
        return bool(values[key])
    return bool(values.get(key))
