"""Near-instant Unicode insertion via the Wayland clipboard and virtual keyboard."""

import subprocess
import time

from whispr_flow.output.keyboard import shortcut
from whispr_flow.output.window import focused_window

_TERMINALS = {
    "alacritty",
    "kitty",
    "foot",
    "footclient",
    "wezterm",
    "ghostty",
    "konsole",
    "gnome-terminal",
    "org.gnome.console",
    "org.gnome.ptyxis",
    "com.mitchellh.ghostty",
    "org.wezfurlong.wezterm",
}


def _read(*args: str) -> bytes | None:
    result = subprocess.run(["wl-paste", "--no-newline", *args], capture_output=True, timeout=3)
    return result.stdout if result.returncode == 0 else None


def _copy(data: bytes, mime: str) -> None:
    # wl-copy forks to serve data. Don't hold pipes open in the child.
    subprocess.run(
        ["wl-copy", "--sensitive", "--type", mime],
        input=data,
        check=True,
        timeout=3,
    )


class FocusChangedError(RuntimeError):
    """The original target lost focus while preparing output."""


def paste(text: str, app_id: str, window_id: str = "") -> None:
    """Paste as one unit, so embedded newlines don't send individual Enter keys."""
    types = (_read("--list-types") or b"").decode().splitlines()
    old_type = next((t for t in types if t.startswith("text/plain")), None)
    if not old_type and types:
        old_type = "image/png" if "image/png" in types else types[0]
    old = _read("--type", old_type) if old_type else None
    if old_type and old is None:
        raise RuntimeError("Could not preserve the clipboard")
    payload = text.encode()
    _copy(payload, "text/plain;charset=utf-8")
    try:
        if _read("--type", "text") != payload:
            raise RuntimeError("Clipboard changed before pasting")
        if window_id and focused_window().id != window_id:
            raise FocusChangedError
        shortcut("terminal" if app_id.lower() in _TERMINALS else "paste")
        time.sleep(0.15)
    finally:
        # Never replace something the user copied during processing.
        if _read("--type", "text") == payload:
            if old is not None:
                _copy(old, old_type)
            else:
                subprocess.run(["wl-copy", "--clear"], check=True, timeout=3)
