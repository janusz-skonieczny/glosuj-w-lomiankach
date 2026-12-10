"""Global hotkeys on Windows using RegisterHotKey (no extra packages, no admin)."""
from __future__ import annotations

import sys

MOD = {"alt": 0x1, "ctrl": 0x2, "control": 0x2, "shift": 0x4, "win": 0x8}
MOD_NOREPEAT = 0x4000
WM_HOTKEY = 0x0312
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


class HotkeyManager:
    """Register hotkeys on a window; call handle_native_event from QWidget.nativeEvent."""

    def __init__(self, hwnd: int):
        self.hwnd = hwnd
        self.callbacks: dict[int, callable] = {}
        self.errors: list[str] = []
        self._next = 1
        self.available = sys.platform == "win32"
        if self.available:
            import ctypes
            from ctypes import wintypes
            self._user32 = ctypes.windll.user32
            self._user32.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
            self._user32.RegisterHotKey.restype = wintypes.BOOL
            self._user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]

    def register(self, text: str, callback) -> bool:
        if not self.available or not text:
            return False
        try:
            mods, vk = parse_hotkey(text)
        except ValueError as e:
            self.errors.append(str(e))
            return False
        hid = self._next
        self._next += 1
        if not self._user32.RegisterHotKey(self.hwnd, hid, mods | MOD_NOREPEAT, vk):
            self.errors.append(f"Hotkey {text} is already used by another program - pick another in config.json")
            return False
        self.callbacks[hid] = callback
        return True

    def handle_native_event(self, message) -> bool:
        if not self.available:
            return False
        import ctypes.wintypes
        msg = ctypes.wintypes.MSG.from_address(int(message))
        if msg.message == WM_HOTKEY and msg.wParam in self.callbacks:
            self.callbacks[msg.wParam]()
            return True
        return False

    def unregister_all(self) -> None:
        if self.available:
            for hid in self.callbacks:
                self._user32.UnregisterHotKey(self.hwnd, hid)
        self.callbacks.clear()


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
