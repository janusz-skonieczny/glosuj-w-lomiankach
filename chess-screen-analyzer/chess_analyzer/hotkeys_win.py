"""Global hotkeys on Windows using RegisterHotKey (no extra packages, no admin).

The hotkeys live on their own background thread with its own Windows message
loop. Qt is not involved, so nothing here can crash the overlay window.
Callbacks run on that background thread: they should only emit a Qt signal.
"""
from __future__ import annotations

import sys
import threading

MOD = {"alt": 0x1, "ctrl": 0x2, "control": 0x2, "shift": 0x4, "win": 0x8}
MOD_NOREPEAT = 0x4000
WM_HOTKEY = 0x0312
WM_QUIT = 0x0012
NAMED_VK = {
    "space": 0x20, "pageup": 0x21, "pagedown": 0x22, "end": 0x23, "home": 0x24,
    "insert": 0x2D, "delete": 0x2E, "pause": 0x13, "scrolllock": 0x91, "printscreen": 0x2C,
    "tab": 0x09, "esc": 0x1B, "escape": 0x1B, "enter": 0x0D,
}


def parse_hotkey(text: str) -> tuple[int, int]:
    """'ctrl+shift+F9' -> (modifiers, virtual key code)."""
    mods, vk = 0, None
    for part in (p.strip().lower() for p in text.split("+") if p.strip()):
        if part in MOD:
            mods |= MOD[part]
        elif part.startswith("f") and part[1:].isdigit() and 1 <= int(part[1:]) <= 24:
            vk = 0x70 + int(part[1:]) - 1
        elif part in NAMED_VK:
            vk = NAMED_VK[part]
        elif len(part) == 1 and part.isalnum():
            vk = ord(part.upper())
        else:
            raise ValueError(f"Unknown key '{part}' in hotkey '{text}'")
    if vk is None:
        raise ValueError(f"Hotkey '{text}' has no main key")
    return mods, vk


class HotkeyThread(threading.Thread):
    """Registers hotkeys and waits for them on a dedicated thread."""

    def __init__(self, bindings: list[tuple[str, object]]):
        super().__init__(daemon=True, name="hotkeys")
        self.bindings = [(t, cb) for t, cb in bindings if t]
        self.available = sys.platform == "win32"
        self.errors: list[str] = []
        self.registered: list[str] = []
        self.ready = threading.Event()
        self._thread_id = 0

    def start(self) -> None:
        if not self.available:
            self.ready.set()
            return
        super().start()
        self.ready.wait(3)

    def run(self) -> None:
        import ctypes
        from ctypes import wintypes
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        user32.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
        user32.RegisterHotKey.restype = wintypes.BOOL
        user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
        user32.UnregisterHotKey.restype = wintypes.BOOL
        user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
        user32.GetMessageW.restype = wintypes.BOOL
        user32.PeekMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND,
                                        wintypes.UINT, wintypes.UINT, wintypes.UINT]
        user32.PeekMessageW.restype = wintypes.BOOL
        kernel32.GetCurrentThreadId.restype = wintypes.DWORD

        msg = wintypes.MSG()
        # Make sure this thread has a message queue before anyone posts to it.
        user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)
        self._thread_id = kernel32.GetCurrentThreadId()

        callbacks: dict[int, object] = {}
        for hid, (text, cb) in enumerate(self.bindings, start=1):
            try:
                mods, vk = parse_hotkey(text)
            except ValueError as e:
                self.errors.append(str(e))
                continue
            if user32.RegisterHotKey(None, hid, mods | MOD_NOREPEAT, vk):
                callbacks[hid] = cb
                self.registered.append(text)
            else:
                self.errors.append(f"Hotkey {text} is already used by another program - "
                                   "pick another in config.json")
        self.ready.set()

        while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            if msg.message == WM_HOTKEY:
                cb = callbacks.get(int(msg.wParam))
                if cb is not None:
                    try:
                        cb()
                    except Exception as e:  # never let a callback kill the hotkey thread
                        print(f"[hotkey] error: {e}", flush=True)
        for hid in callbacks:
            user32.UnregisterHotKey(None, hid)

    def stop(self) -> None:
        if self.available and self._thread_id:
            import ctypes
            from ctypes import wintypes
            post = ctypes.windll.user32.PostThreadMessageW
            post.argtypes = [wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
            post.restype = wintypes.BOOL
            post(self._thread_id, WM_QUIT, 0, 0)


def exclude_from_capture(hwnd: int) -> bool:
    """Hide a window from screenshots (Windows 10 2004+), so the overlay never
    covers the board in our own captures. Returns False if not supported."""
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes
    WDA_EXCLUDEFROMCAPTURE = 0x11
    try:
        fn = ctypes.windll.user32.SetWindowDisplayAffinity
        fn.argtypes = [wintypes.HWND, wintypes.DWORD]
        fn.restype = wintypes.BOOL
        return bool(fn(hwnd, WDA_EXCLUDEFROMCAPTURE))
    except Exception:
        return False
