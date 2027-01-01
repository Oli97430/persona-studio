"""A key combination that works while another application has the focus (Windows)."""

from __future__ import annotations

import ctypes
import sys
from typing import Callable

from PySide6.QtCore import QAbstractNativeEventFilter, QCoreApplication

_WM_HOTKEY = 0x0312
_MOD_ALT, _MOD_CONTROL, _MOD_NOREPEAT = 0x0001, 0x0002, 0x4000
_ID = 0x5053


class GlobalHotkey(QAbstractNativeEventFilter):
    """Ctrl+Alt+``letter``, only taken from the other applications while it is on."""

    def __init__(self, letter: str, action: Callable[[], None]):
        super().__init__()
        self._letter = letter.upper()
        self._action = action
        self._on = False

    def turn_on(self) -> bool:
        """False when the combination is not available outside our window."""
        if self._on:
            return True
        if sys.platform != "win32":
            return False
        modifiers = _MOD_CONTROL | _MOD_ALT | _MOD_NOREPEAT
        if not ctypes.windll.user32.RegisterHotKey(None, _ID, modifiers, ord(self._letter)):
            return False
        QCoreApplication.instance().installNativeEventFilter(self)
        self._on = True
        return True

    def turn_off(self) -> None:
        if self._on:
            self._on = False
            QCoreApplication.instance().removeNativeEventFilter(self)
            ctypes.windll.user32.UnregisterHotKey(None, _ID)

    def nativeEventFilter(self, _event_type, message):
        from ctypes import wintypes
        event = wintypes.MSG.from_address(int(message))
        if event.message == _WM_HOTKEY and event.wParam == _ID:
            self._action()
            return True, 0
        return False, 0
