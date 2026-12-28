"""Global hotkey for live mode (v3.3): press -> the program drags the best move once.

Default bind: F8. Every press = one drag ("нажал бинд — перетащила, ещё раз нажал — следующую").
The key is registered by the live process itself (there is no launcher any more).

Windows: ctypes User32.RegisterHotKey in a dedicated thread (no extra packages).
Other systems: the hotkey is not available (the live session can still be driven with
`session.request_move()` / `--play`); parse_bind() works everywhere and is covered by tests.
"""
from __future__ import annotations

import sys
import threading

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000

_MODS = {
    "alt": MOD_ALT,
    "ctrl": MOD_CONTROL, "control": MOD_CONTROL,
    "shift": MOD_SHIFT,
    "win": MOD_WIN, "cmd": MOD_WIN, "super": MOD_WIN,
}

_HOTKEY_MSG = 0x0312      # WM_HOTKEY
_WM_QUIT = 0x0012


def parse_bind(text: str | None) -> tuple[int, int] | None:
    """'F8' / 'ctrl+shift+p' -> (modifiers, virtual-key code). None for 'off' / '' / None.

    Supported keys: F1..F24, a single ASCII letter or digit, with optional ctrl/alt/shift/win.
    Raises ValueError for anything else.
    """
    if text is None:
        return None
    t = str(text).strip().lower().replace(" ", "")
    if t in ("", "off", "none", "no", "0", "выкл", "нет"):
        return None
    parts = [p for p in t.split("+") if p]
    mods = 0
    key = None
    for part in parts:
        if part in _MODS:
            mods |= _MODS[part]
            continue
        key = part
    if key is None:
        raise ValueError(f"no key in bind: {text!r}")
    if len(key) >= 2 and key[0] == "f" and key[1:].isdigit():
        n = int(key[1:])
        if 1 <= n <= 24:
            return mods, 0x6F + n        # VK_F1 = 0x70
        raise ValueError(f"unsupported function key in bind: {text!r}")
    if len(key) == 1 and key.isascii() and (key.isalpha() or key.isdigit()):
        return mods, ord(key.upper())
    raise ValueError(f"unsupported key in bind: {text!r}")


def bind_title(text: str | None) -> str:
    """Human-readable form of a bind ('f8' -> 'F8', 'ctrl+shift+p' -> 'Ctrl+Shift+P')."""
    if text is None:
        return ""
    t = str(text).strip()
    if not t:
        return ""
    names = {"ctrl": "Ctrl", "control": "Ctrl", "alt": "Alt", "shift": "Shift", "win": "Win",
             "cmd": "Win", "super": "Win"}
    out = []
    for p in [x for x in t.replace(" ", "").split("+") if x]:
        low = p.lower()
        if low in names:
            out.append(names[low])
        elif len(low) >= 2 and low[0] == "f" and low[1:].isdigit():
            out.append("F" + low[1:])
        else:
            out.append(p.upper())
    return "+".join(out)


def key_down(bind) -> bool:
    """True while the key (with its modifiers, if any) is held right now.

    v3.9: the threat map is shown while this returns True. Windows: GetAsyncKeyState,
    which works without focus (same as the global hotkey). Other systems: always False.
    """
    if sys.platform != "win32":
        return False
    try:
        parsed = parse_bind(bind)
    except ValueError:
        return False
    if parsed is None:
        return False
    mods, vk = parsed
    try:
        import ctypes
        u32 = ctypes.windll.user32
        def _down(code: int) -> bool:
            return bool(u32.GetAsyncKeyState(code) & 0x8000)
        if not _down(vk):
            return False
        if mods & MOD_CONTROL and not (_down(0x11) or _down(0xA2) or _down(0xA3)):
            return False
        if mods & MOD_ALT and not (_down(0x12) or _down(0xA4) or _down(0xA5)):
            return False
        if mods & MOD_SHIFT and not (_down(0x10) or _down(0xA0) or _down(0xA1)):
            return False
        if mods & MOD_WIN and not (_down(0x5B) or _down(0x5C)):
            return False
        return True
    except Exception:  # noqa: BLE001 - a key probe must never break the loop
        return False


class GlobalHotkey:
    """One global key (Windows) -> callback(). Works only while the object is started."""

    def __init__(self, bind, callback, log=print):
        self.bind = bind
        self.callback = callback
        self.log = log
        self._thread: threading.Thread | None = None
        self._started = threading.Event()
        self._ok = False
        self._thread_id = 0

    @property
    def active(self) -> bool:
        return bool(self._ok and self._thread is not None and self._thread.is_alive())

    def start(self) -> bool:
        """Register the key; True when it is now active. Only Windows (RegisterHotKey)."""
        try:
            parsed = parse_bind(self.bind)
        except ValueError as e:
            self.log(f"[bind] {e}")
            return False
        if parsed is None:
            return False
        if sys.platform != "win32":
            self.log("[bind] глобальная клавиша работает только на Windows "
                     "(на других системах ход можно делать через --play)")
            return False
        self._started.clear()
        self._ok = False
        self._thread = threading.Thread(target=self._win_loop, args=(parsed,), daemon=True)
        self._thread.start()
        self._started.wait(1.5)
        return self._ok

    def stop(self) -> None:
        """Unregister the key (PostThreadMessage(WM_QUIT) to the hotkey thread)."""
        tid, self._thread_id = self._thread_id, 0
        if sys.platform == "win32" and tid:
            try:
                import ctypes
                ctypes.windll.user32.PostThreadMessageW(tid, _WM_QUIT, 0, 0)
            except Exception:  # noqa: BLE001
                pass
        self._ok = False

    def _win_loop(self, parsed: tuple[int, int]) -> None:
        import ctypes
        from ctypes import wintypes
        u32 = ctypes.windll.user32
        mods, vk = parsed
        try:
            self._thread_id = int(ctypes.windll.kernel32.GetCurrentThreadId())
        except Exception:  # noqa: BLE001
            self._thread_id = 0
        ok = bool(u32.RegisterHotKey(None, 1, mods | MOD_NOREPEAT, vk))
        self._ok = ok
        self._started.set()
        if not ok:
            self.log(f"[bind] не удалось занять клавишу {bind_title(self.bind)} "
                     "(её уже использует другая программа?)")
            return
        self.log(f"[bind] клавиша {bind_title(self.bind)}: лучший ход мышкой "
                 "(нажали — перетащила один ход, ещё раз — следующий)")
        msg = wintypes.MSG()
        try:
            while u32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                if msg.message == _HOTKEY_MSG:
                    try:
                        self.callback()
                    except Exception as e:  # noqa: BLE001 - a callback error must not kill the loop
                        self.log(f"[bind] error: {e}")
        finally:
            try:
                u32.UnregisterHotKey(None, 1)
            except Exception:  # noqa: BLE001
                pass
            self._ok = False
