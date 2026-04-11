"""Hotkey handling via pynput — push-to-talk, hands-free toggle, command mode."""

import threading
from collections.abc import Callable

from pynput import keyboard


class HotkeyManager:
    """Manages global hotkeys using pynput."""

    def __init__(self) -> None:
        self._hotkeys: dict[str, Callable] = {}
        self._listener: keyboard.GlobalHotKeys | None = None
        self._thread: threading.Thread | None = None

    def register(self, hotkey: str, callback: Callable) -> None:
        """Register a hotkey combination with a callback."""
        self._hotkeys[hotkey] = callback

    def start(self) -> None:
        """Start listening for hotkeys in a daemon thread."""
        if not self._hotkeys:
            return
        self._listener = keyboard.GlobalHotKeys(self._hotkeys)
        self._listener.daemon = True
        self._listener.start()

    def stop(self) -> None:
        """Stop listening for hotkeys."""
        if self._listener is not None:
            self._listener.stop()
            self._listener = None
