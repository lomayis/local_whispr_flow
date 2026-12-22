"""Expand explicit voice templates once, after cleanup. Never evaluate arbitrary expressions."""

import re
import subprocess
from collections.abc import Callable
from datetime import datetime, timedelta

from whispr_flow.output.window import is_wayland

BUILTINS = {
    "today's date": "{{date}}",
    "todays date": "{{date}}",
    "current date": "{{date}}",
    "insert the current date": "{{date}}",
    "tomorrow's date": "{{tomorrow}}",
    "current time": "{{time}}",
    "insert the current time": "{{time}}",
    "current year": "{{year}}",
    "insert clipboard": "{{clipboard}}",
}
_VARIABLE = re.compile(r"{{\s*([a-zA-Z_][a-zA-Z_0-9]*)\s*}}")


def clipboard() -> str:
    args = (
        ["wl-paste", "--no-newline", "--type", "text"]
        if is_wayland()
        else ["xclip", "-selection", "clipboard", "-o"]
    )
    try:
        with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
            try:
                output = proc.communicate(timeout=0.5)[0]
            except subprocess.TimeoutExpired:
                proc.kill()
                raise
            if proc.returncode or len(output) > 16384:
                return ""
            return output.decode()
    except (OSError, UnicodeError, subprocess.SubprocessError):
        return ""


def render(
    template: str,
    variables: dict[str, str],
    read_clipboard: Callable[[], str] = clipboard,
    now: datetime | None = None,
) -> str:
    now = now or datetime.now()
    values = {
        **variables,
        "date": now.strftime("%B %-d, %Y"),
        "tomorrow": (now + timedelta(days=1)).strftime("%B %-d, %Y"),
        "time": now.strftime("%-I:%M %p"),
        "year": str(now.year),
        "iso_date": now.date().isoformat(),
        "weekday": now.strftime("%A"),
    }

    def expand(match):
        name = match[1].lower()
        if name == "clipboard" and name not in values:
            values[name] = read_clipboard()
        if name not in values or not values[name]:
            raise ValueError("Snippet variable unavailable")
        return values[name]

    return _VARIABLE.sub(expand, template)


def mask(text: str, snippets: dict[str, str]) -> tuple[str, dict[str, str]]:
    """Standalone triggers need no cue. In prose require 'insert' to avoid surprise expansions."""
    key = text.strip().lower().rstrip(".,!?;:").replace("\u2019", "'")
    if key in snippets or key.removeprefix("insert ") in snippets:
        template = snippets[key] if key in snippets else snippets[key.removeprefix("insert ")]
        return "WFSLOT1", {"WFSLOT1": template}
    if "insert " not in key or "wfslot" in key:
        return text, {}
    keys = {k.removeprefix("insert "): v for k, v in snippets.items() if k}
    if not keys:
        return text, {}
    expr = "|".join(
        re.escape(k).replace("'", "['\u2019]") for k in sorted(keys, key=len, reverse=True)
    )
    slots = {}

    def hide(match):
        token = f"WFSLOT{len(slots) + 1}"
        slots[token] = keys[match[1].lower().replace("\u2019", "'")]
        return token

    return re.sub(rf"\binsert ({expr})(?!\w)", hide, text, flags=re.I), slots


def expand_slots(text: str, slots: dict[str, str], variables: dict[str, str]) -> str:
    """Only tokens derived from speech can request a template or clipboard value."""
    cached = None

    def get_clip():
        nonlocal cached
        if cached is None:
            cached = clipboard()
        return cached

    def replace(match):
        return render(slots[match[0]], variables, get_clip)

    return re.sub(r"\bWFSLOT\d+\b", replace, text)
