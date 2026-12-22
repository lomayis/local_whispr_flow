"""Isolated system-Python helper for one application's focused editable field."""

import contextlib
import json
import socket
import sys
import time
from collections import deque

import gi

gi.require_version("Atspi", "2.0")

from gi.repository import Atspi, GLib  # noqa: E402

STATE = Atspi.StateType


def allowed(node) -> bool:
    state = node.get_state_set()
    if not (state.contains(STATE.FOCUSED) and state.contains(STATE.EDITABLE)):
        return False
    if node.get_role() in (Atspi.Role.PASSWORD_TEXT, Atspi.Role.TERMINAL):
        return False
    if not node.is_text() or state.contains(STATE.READ_ONLY):
        return False
    attributes = Atspi.Accessible.get_attributes(node) or {}
    return not any(
        str(value).lower()
        in {
            "password",
            "true-password",
            "pin",
            "one-time-code",
            "current-password",
            "new-password",
            "cc-number",
            "cc-csc",
        }
        for value in attributes.values()
    )


def focused(pid: int):
    desktop = Atspi.get_desktop(0)
    deadline = time.monotonic() + 0.55
    for i in range(desktop.get_child_count()):
        app = desktop.get_child_at_index(i)
        if not app or app.get_process_id() != pid:
            continue
        queue = deque()
        for n in range(min(app.get_child_count(), 64)):
            top = app.get_child_at_index(n)
            if top and top.get_state_set().contains(STATE.ACTIVE):
                queue.append((top, top))
        while queue and time.monotonic() < deadline:
            node, top = queue.popleft()
            state = node.get_state_set()
            if state.contains(STATE.FOCUSED) and allowed(node):
                return node, top
            if node.get_role() in (Atspi.Role.TERMINAL, Atspi.Role.PASSWORD_TEXT):
                continue
            for n in range(min(100, node.get_child_count())):
                child = node.get_child_at_index(n)
                if child:
                    queue.append((child, top))
    return None


def capture(node, context):
    caret = node.get_caret_offset()
    total = node.get_character_count()
    start = end = caret
    if node.get_n_selections():
        sel = Atspi.Text.get_selection(node, 0)
        start, end = sorted((sel.start_offset, sel.end_offset))
    if not 0 <= start <= end <= total:
        raise ValueError
    before = Atspi.Text.get_text(node, max(0, start - 256), start) if context and start else ""
    after = Atspi.Text.get_text(node, end, min(end + 128, total)) if context and end < total else ""
    return dict(start=start, end=end, total=total, before=before, after=after)


def serve(channel: socket.socket, pid: int, context: bool):
    Atspi.set_timeout(100, 200)
    target = focused(pid)
    if not target:
        return
    node, top = target
    initial = capture(node, context)
    channel.send(json.dumps(initial).encode())
    # The caller closes the socket on cancellation, new dictation or timeout.
    while action := channel.recv(32):
        loop = GLib.MainContext.default()
        for _ in range(50):
            if not loop.pending():
                break
            loop.iteration(False)
        node.clear_cache()
        top.clear_cache()
        if not top.get_state_set().contains(STATE.ACTIVE) or not allowed(node):
            return
        if action == b"check":
            channel.send(b"same" if initial == capture(node, context) else b"changed")
        elif action == b"span":
            # Only inspect the just-inserted region. Ignore edits elsewhere.
            start = initial["start"]
            delta = node.get_character_count() - initial["total"]
            end = initial["end"] + delta
            if not start <= end <= start + 1024 or not start <= node.get_caret_offset() <= end:
                return
            channel.send(json.dumps(Atspi.Text.get_text(node, start, end)).encode())
        else:
            return


if __name__ == "__main__":
    with (
        socket.socket(fileno=0) as channel,
        contextlib.suppress(OSError, GLib.Error, ValueError, TypeError, AttributeError),
    ):
        serve(channel, int(sys.argv[1]), sys.argv[2] == "1")
