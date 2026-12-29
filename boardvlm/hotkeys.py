"""Global hotkey for live mode (v3.3): press -> the program drags the best move once.

Default bind: F8. Every press = one drag ("pressed the bind - it dragged, pressed again - the next one").
The key is registered by the live process itself (there is no launcher any more).

Windows: ctypes User32.RegisterHotKey in a dedicated thread (no extra packages).
Other systems: the hotkey is not available (the live session can still be driven with
`session.request_move()` / `--play`); parse_bind() works everywhere and is covered by tests.
"""
from __future__ import annotations

import sys
import threading
import time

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
    if t in ("", "off", "none", "no", "0"):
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
            self.log("[bind] the global hotkey works on Windows only "
                     "(on other systems use --play to make the moves)")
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
            self.log(f"[bind] could not take the key {bind_title(self.bind)} "
                     "(is another program using it?)")
            return
        self.log(f"[bind] key {bind_title(self.bind)}: play the best move with the mouse "
                 "(pressed - it dragged one move, again - the next one)")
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


class KeyPoller:
    """A single key (no modifiers) polled with GetAsyncKeyState - the key is NOT registered.

    `RegisterHotKey` takes the key away from every other window: a bind on a bare letter (the
    autoplay bind 'a') would stop typing that letter everywhere. Polling asks Windows "was the
    key pressed since the last poll?" (the low bit of GetAsyncKeyState) and leaves the key
    alone, so it keeps working in every other program.

    `reader` is the "was it pressed?" function: the Windows one by default, a fake in tests.
    """

    def __init__(self, bind="a", callback=None, log=print, reader=None, interval_ms: int = 25,
                 debounce_ms: int = 0):
        self.bind = bind
        self.callback = callback
        self.log = log
        self._reader = reader
        self.interval_ms = int(interval_ms)
        self.debounce_ms = int(debounce_ms)     # a held key = ONE press (auto-repeat)
        self._last_fire = 0.0
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._vk = 0
        self._ok = False

    @property
    def active(self) -> bool:
        return bool(self._ok and self._thread is not None and self._thread.is_alive())

    @staticmethod
    def _win_reader(vk: int):
        """Windows: True when the key was pressed since the previous call."""
        import ctypes
        u32 = ctypes.windll.user32
        return lambda: bool(u32.GetAsyncKeyState(int(vk)) & 0x0001)

    def start(self) -> bool:
        """Begin polling. True when the key is being watched."""
        try:
            parsed = parse_bind(self.bind)
        except ValueError as e:
            self.log(f"[bind] {e}")
            return False
        if parsed is None:
            return False
        _mods, vk = parsed
        self._vk = vk
        if self._reader is None:
            if sys.platform != "win32":
                self.log("[bind] the global key works on Windows only "
                         "(on other systems use --play to make the moves)")
                return False
            try:
                self._reader = self._win_reader(vk)
            except Exception as e:  # noqa: BLE001
                self.log(f"[bind] {e}")
                return False
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        self._ok = True
        return True

    def poll(self) -> bool:
        """One look at the key: True when it fired (the thread calls this; tests too)."""
        try:
            if self._reader is not None and self._reader():
                now = time.time()
                if self.debounce_ms and (now - self._last_fire) * 1000.0 < self.debounce_ms:
                    return False               # the key is still held: the same press
                self._last_fire = now
                if self.callback is not None:
                    self.callback()
                return True
        except Exception as e:  # noqa: BLE001 - a callback error must not kill the loop
            self.log(f"[bind] error: {e}")
        return False

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.poll()
            self._stop.wait(self.interval_ms / 1000.0)

    def stop(self) -> None:
        self._stop.set()
        self._ok = False
        t = self._thread
        self._thread = None
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=0.3)


class _NoKey:
    """A key that is off ('off' / an unparsable bind): start() says no, stop() is harmless."""

    def __init__(self, bind=None, log=print):
        self.bind = bind
        self.log = log

    @property
    def active(self) -> bool:
        return False

    def start(self) -> bool:
        return False

    def stop(self) -> None:
        pass


def make_watcher(bind, callback, log=print):
    """The right watcher for a bind (v3.11).

    A bind with modifiers is registered globally (RegisterHotKey - nobody types Ctrl+Shift+P
    by accident). A bare key ('a') is polled (KeyPoller) so that it keeps working in every
    other program. 'off' / a bad bind gives a watcher that never fires.
    """
    try:
        parsed = parse_bind(bind)
    except ValueError as e:
        log(f"[bind] {e}")
        return _NoKey(bind, log=log)
    if parsed is None:
        return _NoKey(bind, log=log)
    mods, _vk = parsed
    if mods:
        return GlobalHotkey(bind, callback, log=log)
    # a held bare key repeats: one press must toggle auto-play once, not thirty times
    return KeyPoller(bind, callback, log=log, debounce_ms=300)
