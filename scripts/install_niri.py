"""Install local shortcuts without replacing the rest of the user's Niri configuration."""

import json
import os
import re
import shutil
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

BINDINGS = {
    "Space": ("toggle", "Dictate"),
    "H": ("hands-free", "Hands-free dictation"),
    "C": ("command", "Edit selected text by voice"),
    "V": ("paste", "Paste last dictation"),
    "Escape": ("cancel", "Cancel dictation"),
}


def configure(original: str, launcher: Path) -> str:
    """Add a dedicated hold binding. Leave unrelated keyboards and binds alone."""
    marker = "// Whispr Flow shortcuts"
    path = json.dumps(str(launcher), ensure_ascii=False)
    hold = (
        '    Mode_switch repeat=false hotkey-overlay-title="Dictate (hold Right Alt)" '
        f'{{ spawn {path} "right-alt"; }}'
    )
    assistant = (
        '    Ctrl+Mode_switch repeat=false hotkey-overlay-title="Ask (Ctrl + Right Alt)" '
        f'{{ spawn {path} "assistant-hold"; }}'
    )
    fix = (
        '    Ctrl+Alt+F repeat=false hotkey-overlay-title="Fix last dictation" '
        f'{{ spawn {path} "fix"; }}'
    )
    if fix not in original and re.search(r"(?mi)^\s*Ctrl\+Alt\+F\b", original):
        fix = ""  # The user already has something on this key.
    if assistant not in original and re.search(r"(?mi)^\s*Ctrl\+Mode_switch\b", original):
        raise ValueError("Ctrl+Mode_switch is already bound in this config.")
    if hold in original:
        missing = [line for line in (assistant, fix) if line and line not in original]
        return original.replace(hold, "\n".join([hold, *missing]), 1)
    hold = "\n".join(line for line in (hold, assistant, fix) if line)
    if re.search(r"(?mi)^\s*Mode_switch\b", original):
        raise ValueError("Mode_switch is already bound in this config.")
    xkb = re.search(r"(?m)^(?P<indent>[ \t]*)xkb\s*\{\s*\}", original)
    if not xkb:
        raise ValueError("Custom keyboard configuration detected. Leaving it unchanged.")
    indent = xkb["indent"]
    keyboard = "\n".join(
        [
            f"{indent}xkb {{",
            f"{indent}    // Whispr Flow uses group 2 only while Right Alt is held.",
            f'{indent}    layout "us,us"',
            f'{indent}    options "grp:switch"',
            f"{indent}}}",
        ]
    )
    updated = original[: xkb.start()] + keyboard + original[xkb.end() :]
    if marker in original:
        return updated.replace(marker, marker + "\n" + hold, 1)
    lines = [
        f'    Ctrl+Alt+{key} repeat=false hotkey-overlay-title="{title}" '
        f'{{ spawn {path} "{action}"; }}'
        for key, (action, title) in BINDINGS.items()
        if f"ctrl+alt+{key.lower()} " not in original.lower()
    ]
    block = "\n".join(["", "    " + marker, hold, *lines, ""])
    binds = re.search(r"(?m)^\s*binds\s*\{", updated)
    if not binds:
        raise ValueError("Cannot find the Niri binds block")
    return updated[: binds.end()] + block + updated[binds.end() :]


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    config_dir = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    config = Path(os.environ.get("NIRI_CONFIG", config_dir / "niri/config.kdl")).resolve()
    original = config.read_text()
    try:
        updated = configure(original, root / "run.sh")
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if updated == original:
        print(f"The shortcuts are already set up in {config}")
        return
    current = json.loads(subprocess.check_output(["niri", "msg", "-j", "keyboard-layouts"]))
    upgrading = '"right-alt";' in original and current["names"] == ["English (US)"] * 2
    if current["names"] != ["English (US)"] and not upgrading:
        raise SystemExit("Automatic setup requires a single US layout. No changes made.")
    with tempfile.NamedTemporaryFile(dir=config.parent, suffix=".kdl", delete=False) as staged:
        candidate = Path(staged.name)
    try:
        candidate.write_text(updated)
        shutil.copymode(config, candidate)
        subprocess.run(["niri", "validate", "-c", str(candidate)], check=True)
        if config.read_text() != original:
            raise SystemExit("Config changed while validating. Run this command again.")
        backup = config.with_name(f"{config.name}.bak-whispr-{datetime.now():%Y%m%d-%H%M%S}")
        shutil.copy2(config, backup)
        candidate.replace(config)
        print(f"Installed shortcuts in {config}. Backup at {backup}")
    finally:
        candidate.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
