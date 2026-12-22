"""Niri hold-to-talk setup and release detection."""

import json
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import pytest

from whispr_flow.hotkeys.niri import right_alt_held


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        ({"names": ["English (US)"] * 2, "current_idx": 0}, False),
        ({"names": ["English (US)"] * 2, "current_idx": 1}, True),
        ({"names": ["English (US)", "German"], "current_idx": 1}, False),
        ({}, False),
    ],
)
def test_niri_only_uses_the_dedicated_group(monkeypatch, state, expected):
    monkeypatch.setenv("NIRI_SOCKET", "test")
    payload = json.dumps({"Ok": {"KeyboardLayouts": state}}).encode()
    with patch("whispr_flow.hotkeys.niri.socket.socket") as sock:
        client = sock.return_value.__enter__.return_value
        client.makefile.return_value = BytesIO(payload)
        assert right_alt_held() == expected
        client.sendall.assert_called_once_with(b'"KeyboardLayouts"\n')


def test_disconnected_niri_cannot_leave_mic_open(monkeypatch):
    monkeypatch.setenv("NIRI_SOCKET", "test")
    with patch("whispr_flow.hotkeys.niri.socket.socket", side_effect=TimeoutError):
        assert not right_alt_held()


def test_niri_install_and_upgrade(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from install_niri import configure

    launcher = Path("/a directory/run.sh")
    base = "input {\n    keyboard {\n        xkb {}\n    }\n}\nbinds {\n"
    existing = '    Mod+T { spawn "terminal"; }\n}\n'
    for middle in ["", "    // Whispr Flow shortcuts\n"]:
        updated = configure(base + middle + existing, launcher)
        assert updated.count('options "grp:switch"') == 1
        assert updated.count('"/a directory/run.sh" "right-alt"') == 1
        assert updated.count('"/a directory/run.sh" "assistant-hold"') == 1
        old = "".join(
            line for line in updated.splitlines(keepends=True) if "Ctrl+Mode_switch" not in line
        )
        assert configure(old, launcher) == updated
        assert updated.count('"/a directory/run.sh" "fix"') == 1
        before_fix = "".join(
            line for line in updated.splitlines(keepends=True) if "Ctrl+Alt+F" not in line
        )
        assert configure(before_fix, launcher).count('"fix"') == 1
        taken = before_fix.replace(existing, '    Ctrl+Alt+F { spawn "files"; }\n' + existing)
        assert configure(taken, launcher) == taken
        assert "Mode_switch repeat=false" in updated
        assert existing in updated
        assert configure(updated, launcher) == updated
    with pytest.raises(ValueError):
        configure(base.replace("xkb {}", 'xkb { layout "de"; }') + existing, launcher)
