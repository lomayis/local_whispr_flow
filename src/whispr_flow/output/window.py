"""Active window detection via xdotool."""

import subprocess


def get_active_window_name() -> str:
    """Return the name of the currently focused window.

    Uses xdotool under X11. Returns "unknown" if xdotool is not installed,
    not running under X11, or any other error occurs.
    """
    try:
        result = subprocess.run(
            ["xdotool", "getactivewindow", "getwindowname"],
            capture_output=True,
            text=True,
            timeout=2,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        pass
    return "unknown"
