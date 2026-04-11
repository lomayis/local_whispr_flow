"""Hotkey handling via pynput Listener with double-tap detection."""

import threading
import time
from collections.abc import Callable

from pynput import keyboard

# Normalize left/right modifiers to their generic form
_MODIFIER_NORMALIZE: dict[keyboard.Key, keyboard.Key] = {
    keyboard.Key.ctrl_l: keyboard.Key.ctrl,
    keyboard.Key.ctrl_r: keyboard.Key.ctrl,
    keyboard.Key.alt_l: keyboard.Key.alt,
    keyboard.Key.alt_r: keyboard.Key.alt,
    keyboard.Key.alt_gr: keyboard.Key.alt,
    keyboard.Key.shift_l: keyboard.Key.shift,
    keyboard.Key.shift_r: keyboard.Key.shift,
    keyboard.Key.cmd_l: keyboard.Key.cmd,
    keyboard.Key.cmd_r: keyboard.Key.cmd,
}

# Map string names to pynput Key objects
_KEY_NAMES: dict[str, keyboard.Key | keyboard.KeyCode] = {
    "ctrl": keyboard.Key.ctrl,
    "alt": keyboard.Key.alt,
    "shift": keyboard.Key.shift,
    "cmd": keyboard.Key.cmd,
    "super": keyboard.Key.cmd,
    "space": keyboard.Key.space,
    "enter": keyboard.Key.enter,
    "return": keyboard.Key.enter,
    "tab": keyboard.Key.tab,
    "esc": keyboard.Key.esc,
    "escape": keyboard.Key.esc,
    "backspace": keyboard.Key.backspace,
    "delete": keyboard.Key.delete,
    "up": keyboard.Key.up,
    "down": keyboard.Key.down,
    "left": keyboard.Key.left,
    "right": keyboard.Key.right,
    "home": keyboard.Key.home,
    "end": keyboard.Key.end,
    "page_up": keyboard.Key.page_up,
    "page_down": keyboard.Key.page_down,
}


def parse_hotkey(hotkey_str: str) -> frozenset:
    """Parse a hotkey string like '<ctrl>+<alt>+space' into a frozenset of keys."""
    parts = hotkey_str.split("+")
    keys = set()
    for part in parts:
        name = part.strip().strip("<>").lower()
        if name in _KEY_NAMES:
            keys.add(_KEY_NAMES[name])
        elif len(name) == 1:
            keys.add(keyboard.KeyCode.from_char(name))
        else:
            keys.add(keyboard.KeyCode.from_char(name))
    return frozenset(keys)


def _normalize_key(key: keyboard.Key | keyboard.KeyCode) -> keyboard.Key | keyboard.KeyCode:
    """Normalize left/right modifier variants to their generic form."""
    if isinstance(key, keyboard.Key):
        return _MODIFIER_NORMALIZE.get(key, key)
    return key


class _HotkeyBinding:
    """A single hotkey registration with optional double-tap callback."""

    def __init__(
        self,
        keys: frozenset,
        on_press: Callable,
        on_double_tap: Callable | None = None,
        double_tap_interval: float = 0.3,
    ) -> None:
        self.keys = keys
        self.on_press = on_press
        self.on_double_tap = on_double_tap
        self.double_tap_interval = double_tap_interval
        self._last_trigger_time: float = 0
        self._pending_timer: threading.Timer | None = None
        self._lock = threading.Lock()

    def trigger(self) -> None:
        """Called when the hotkey combo is detected."""
        now = time.monotonic()
        elapsed = now - self._last_trigger_time
        self._last_trigger_time = now

        with self._lock:
            if self.on_double_tap and elapsed < self.double_tap_interval:
                # Double-tap detected — cancel pending single-press action
                if self._pending_timer is not None:
                    self._pending_timer.cancel()
                    self._pending_timer = None
                self.on_double_tap()
            elif self.on_double_tap:
                # Might be first tap of a double-tap — delay single-press action
                if self._pending_timer is not None:
                    self._pending_timer.cancel()
                timer = threading.Timer(self.double_tap_interval, self._fire_single_press)
                timer.daemon = True
                timer.start()
                self._pending_timer = timer
            else:
                # No double-tap registered — fire immediately
                self.on_press()

    def _fire_single_press(self) -> None:
        """Fire the single-press callback after the double-tap window expires."""
        with self._lock:
            self._pending_timer = None
        self.on_press()


class HotkeyManager:
    """Manages global hotkeys using pynput Listener with double-tap detection."""

    def __init__(self, double_tap_interval: float = 0.3) -> None:
        self._double_tap_interval = double_tap_interval
        self._bindings: list[_HotkeyBinding] = []
        self._pressed_keys: set = set()
        self._listener: keyboard.Listener | None = None
        self._triggered: set[frozenset] = set()

    def register(
        self,
        hotkey: str,
        callback: Callable,
        on_double_tap: Callable | None = None,
    ) -> None:
        """Register a hotkey with a callback. Optionally add a double-tap callback."""
        keys = parse_hotkey(hotkey)
        binding = _HotkeyBinding(
            keys=keys,
            on_press=callback,
            on_double_tap=on_double_tap,
            double_tap_interval=self._double_tap_interval,
        )
        self._bindings.append(binding)

    def start(self) -> None:
        """Start listening for hotkeys in a daemon thread."""
        if not self._bindings:
            return
        self._listener = keyboard.Listener(
            on_press=self._on_press,
            on_release=self._on_release,
        )
        self._listener.daemon = True
        self._listener.start()

    def stop(self) -> None:
        """Stop listening for hotkeys."""
        if self._listener is not None:
            self._listener.stop()
            self._listener = None

    def _on_press(self, key: keyboard.Key | keyboard.KeyCode | None) -> None:
        if key is None:
            return
        normalized = _normalize_key(key)
        self._pressed_keys.add(normalized)

        for binding in self._bindings:
            if binding.keys <= self._pressed_keys and binding.keys not in self._triggered:
                self._triggered.add(binding.keys)
                binding.trigger()

    def _on_release(self, key: keyboard.Key | keyboard.KeyCode | None) -> None:
        if key is None:
            return
        normalized = _normalize_key(key)
        self._pressed_keys.discard(normalized)

        # Clear triggered state for any binding that lost a key
        self._triggered = {keys for keys in self._triggered if keys <= self._pressed_keys}
