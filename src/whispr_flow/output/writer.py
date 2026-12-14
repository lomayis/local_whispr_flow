"""Text output to a local desktop session."""

import subprocess
import threading
import time

from whispr_flow.output import wayland
from whispr_flow.output.window import Window, focused_window, is_wayland

# Linux input-event-codes.h keycode, since ydotool's `key` only accepts raw
# keycodes (no symbolic names like xdotool's "Return").
_KEY_ENTER = 28


def resolve_method(method: str) -> str:
    if method == "auto":
        return "wayland" if is_wayland() else "xdotool"
    if method not in {"wayland", "ydotool", "xdotool", "xclip"}:
        raise ValueError(f"Unknown OUTPUT_METHOD {method!r}")
    return method


class OutputWriter:
    """Types or pastes text into the active window.

    - wayland: Unicode clipboard paste with wl-clipboard and PyWayland.
    - ydotool: character-by-character typing via the uinput-level ydotoold
               daemon. Works on Wayland, where xdotool cannot.
    - xdotool: character-by-character typing with --clearmodifiers (X11 only).
    - xclip:   copies text to clipboard, simulates Ctrl+V, then restores
               the previous clipboard contents (X11 only).

    Keeps the last output in memory for paste-last functionality.
    """

    def __init__(self, method: str = "ydotool", typing_delay_ms: int = 12) -> None:
        self._method = resolve_method(method)
        self._typing_delay_ms = typing_delay_ms
        self._last_output: str | None = None
        self._lock = threading.Lock()

    @property
    def last_output(self) -> str | None:
        return self._last_output

    @property
    def output_method(self) -> str:
        return self._method

    @output_method.setter
    def output_method(self, method: str) -> None:
        self._method = resolve_method(method)

    def type_text(
        self, text: str, press_enter: bool = False, *, target: Window | None = None
    ) -> None:
        """Type text into the active window and optionally press Enter."""
        if not text and not press_enter:
            return

        with self._lock:
            if text:
                self._last_output = text
            if not text:
                self._send_key("Return")
                return
            if self._method == "wayland":
                window = target or focused_window()
                wayland.paste(text, window.app_id, window.id)
            elif self._method == "xclip":
                self._paste_via_xclip(text)
            elif self._method == "ydotool":
                self._type_via_ydotool(text)
            else:
                self._type_via_xdotool(text)

            if press_enter and (not target or not target.id or focused_window().id == target.id):
                self._send_key("Return")

    def remember(self, text: str) -> None:
        """Make a transcript available for manual recovery after a focus change."""
        if text:
            with self._lock:
                self._last_output = text

    def paste_last(self) -> None:
        """Re-type the last output."""
        if self._last_output:
            self.type_text(self._last_output)

    def _type_via_xdotool(self, text: str) -> None:
        """Type text character-by-character using xdotool.

        Uses --clearmodifiers to release held keys (Ctrl/Alt from the hotkey)
        before typing. Handles newlines by sending Return key presses.
        """
        # Split on newlines — xdotool type doesn't handle \n well
        lines = text.split("\n")
        for i, line in enumerate(lines):
            if line:
                subprocess.run(
                    [
                        "xdotool",
                        "type",
                        "--clearmodifiers",
                        "--delay",
                        str(self._typing_delay_ms),
                        "--",
                        line,
                    ],
                    check=True,
                    timeout=30,
                )
            if i < len(lines) - 1:
                self._send_key("Return")

    def _type_via_ydotool(self, text: str) -> None:
        """Type text character-by-character using ydotool.

        Escaping is disabled so literal backslashes in transcribed/LLM text
        (e.g. Windows paths) aren't reinterpreted. Handles newlines by
        sending Enter key events, same as the xdotool path.
        """
        lines = text.split("\n")
        for i, line in enumerate(lines):
            if line:
                subprocess.run(
                    [
                        "ydotool",
                        "type",
                        "--escape",
                        "0",
                        "--key-delay",
                        str(self._typing_delay_ms),
                        "--",
                        line,
                    ],
                    check=True,
                    timeout=30,
                )
            if i < len(lines) - 1:
                self._send_key("Return")

    def _paste_via_xclip(self, text: str) -> None:
        """Paste text via xclip, saving and restoring the clipboard."""
        # Save current clipboard
        old_clipboard = self._get_clipboard()

        # Set new clipboard content
        subprocess.run(
            ["xclip", "-selection", "clipboard"],
            input=text.encode(),
            check=True,
            timeout=5,
        )

        # Small delay to let xclip finish
        time.sleep(0.05)

        # Simulate Ctrl+V with --clearmodifiers
        subprocess.run(
            ["xdotool", "key", "--clearmodifiers", "ctrl+v"],
            check=True,
            timeout=5,
        )

        # Wait for paste to complete, then restore old clipboard
        time.sleep(0.1)
        if old_clipboard is not None:
            subprocess.run(
                ["xclip", "-selection", "clipboard"],
                input=old_clipboard,
                check=True,
                timeout=5,
            )

    @staticmethod
    def _get_clipboard() -> bytes | None:
        """Read the current clipboard contents via xclip."""
        try:
            result = subprocess.run(
                ["xclip", "-selection", "clipboard", "-o"],
                capture_output=True,
                timeout=5,
            )
            if result.returncode == 0:
                return result.stdout
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
            pass
        return None

    def _send_key(self, key: str) -> None:
        """Send a single key press via the active output method."""
        if self._method == "wayland":
            wayland.shortcut("enter")
        elif self._method == "ydotool":
            self._send_key_ydotool(key)
        else:
            self._send_key_xdotool(key)

    @staticmethod
    def _send_key_xdotool(key: str) -> None:
        """Send a single key press via xdotool."""
        subprocess.run(
            ["xdotool", "key", "--clearmodifiers", key],
            check=True,
            timeout=5,
        )

    @staticmethod
    def _send_key_ydotool(key: str) -> None:
        """Send the Enter key via ydotool using its raw keycode."""
        subprocess.run(
            ["ydotool", "key", f"{_KEY_ENTER}:1", f"{_KEY_ENTER}:0"],
            check=True,
            timeout=5,
        )
