"""Right Alt on Niri versions without release bindings."""

import json
import os
import socket


def right_alt_held() -> bool:
    """Read only the active XKB group, and only after Niri sent the press binding.

    The installer configures two identical US groups with grp:switch. The second
    group is active only while Right Alt is down. A stale press or a disconnected
    compositor must never leave the microphone open.
    """
    path = os.getenv("NIRI_SOCKET")
    if not path:
        return False
    try:
        with socket.socket(socket.AF_UNIX) as client:
            client.settimeout(0.2)
            client.connect(path)
            client.sendall(b'"KeyboardLayouts"\n')
            with client.makefile("rb") as stream:
                layouts = json.loads(stream.readline(4096))["Ok"]["KeyboardLayouts"]
        return layouts["current_idx"] == 1 and layouts["names"] == ["English (US)"] * 2
    except (OSError, ValueError, KeyError, TypeError):
        return False
