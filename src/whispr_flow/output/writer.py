"""Text output via xdotool or xclip."""

import subprocess
import threading
import time


class OutputWriter:
    """Types or pastes text into the active window.

    Two methods:
    - xdotool: character-by-character typing with --clearmodifiers.
    - xclip:   copies text to clipboard, simulates Ctrl+V, then restores
               the previous clipboard contents.

    Keeps the last output in memory for paste-last functionality.
    """

    def __init__(self, method: str = "xdotool", typing_delay_ms: int = 12) -> None:
        self._method = method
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
        self._method = method

    def type_text(self, text: str, press_enter: bool = False) -> None:
        """Type text into the active window and optionally press Enter."""
        if not text:
            return

        with self._lock:
            self._last_output = text

            if self._method == "xclip":
                self._paste_via_xclip(text)
            else:
                self._type_via_xdotool(text)

            if press_enter:
                self._send_key("Return")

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
                    check=False,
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
            check=False,
            timeout=5,
        )

        # Small delay to let xclip finish
        time.sleep(0.05)

        # Simulate Ctrl+V with --clearmodifiers
        subprocess.run(
            ["xdotool", "key", "--clearmodifiers", "ctrl+v"],
            check=False,
            timeout=5,
        )

        # Wait for paste to complete, then restore old clipboard
        time.sleep(0.1)
        if old_clipboard is not None:
            subprocess.run(
                ["xclip", "-selection", "clipboard"],
                input=old_clipboard,
                check=False,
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

    @staticmethod
    def _send_key(key: str) -> None:
        """Send a single key press via xdotool."""
        subprocess.run(
            ["xdotool", "key", "--clearmodifiers", key],
            check=False,
            timeout=5,
        )
