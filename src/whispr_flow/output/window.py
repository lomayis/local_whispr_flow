"""Focused window identity and primary selection on Niri and X11."""

import json
import os
import subprocess
from dataclasses import dataclass

TERMINALS = {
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


def is_terminal(name: str) -> bool:
    """Accept an app ID, or a window name that starts with one."""
    return name.partition(" ")[0].lower() in TERMINALS


def is_wayland() -> bool:
    return bool(os.getenv("WAYLAND_DISPLAY")) or os.getenv("XDG_SESSION_TYPE") == "wayland"


def _read(*args: str) -> str:
    try:
        result = subprocess.run(list(args), capture_output=True, text=True, timeout=2)
        return result.stdout if result.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired, UnicodeError):
        return ""


@dataclass(frozen=True)
class Window:
    id: str = ""
    name: str = "unknown"
    app_id: str = ""
    pid: int | None = None


def focused_window() -> Window:
    if os.getenv("NIRI_SOCKET"):
        try:
            data = json.loads(_read("niri", "msg", "--json", "focused-window"))
        except ValueError:
            return Window()
        if not isinstance(data, dict) or "id" not in data:
            return Window()
        app = data.get("app_id") or ""
        title = data.get("title") or ""
        return Window(str(data["id"]), f"{app} {title}".strip() or "unknown", app, data.get("pid"))
    if is_wayland():
        return Window()
    window_id = _read("xdotool", "getactivewindow").strip()
    name = _read("xdotool", "getwindowname", window_id).strip() or "unknown"
    pid = _read("xdotool", "getwindowpid", window_id).strip()
    return Window(window_id, name, pid=int(pid) if pid.isdigit() else None)


def get_active_window_name() -> str:
    return focused_window().name


def get_selected_text() -> str:
    """Use PRIMARY, never stale data from the regular copy/paste clipboard."""
    if is_wayland():
        return _read("wl-paste", "--primary", "--no-newline", "--type", "text")
    return _read("xclip", "-selection", "primary", "-o")
