"""Small per-user command channel for compositor shortcuts. No audio or text on the wire."""

import contextlib
import fcntl
import os
import socket
import tempfile
from collections.abc import Iterator
from pathlib import Path

ACTIONS = (
    "toggle",
    "command",
    "assistant",
    "assistant-hold",
    "hands-free",
    "hold",
    "right-alt",
    "release",
    "stop",
    "cancel",
    "paste",
    "fix",
    "status",
    "quit",
)


def _path() -> Path:
    base = os.getenv("XDG_RUNTIME_DIR") or tempfile.gettempdir()
    directory = Path(base) / f"whispr-flow-{os.getuid()}"
    directory.mkdir(mode=0o700, exist_ok=True)
    if (
        directory.is_symlink()
        or directory.stat().st_uid != os.getuid()
        or directory.stat().st_mode & 0o077
    ):
        raise PermissionError(f"Expected a private runtime directory at {directory}")
    return directory / "control.sock"


def request(action: str) -> str | None:
    """Return None only when no daemon accepted the command."""
    with socket.socket(socket.AF_UNIX) as client:
        client.settimeout(15)
        try:
            client.connect(str(_path()))
        except (FileNotFoundError, ConnectionRefusedError):
            return None
        client.sendall(action.encode())
        client.shutdown(socket.SHUT_WR)
        return client.recv(256).decode()


@contextlib.contextmanager
def listen() -> Iterator[socket.socket]:
    path = _path()
    with path.with_suffix(".lock").open("w") as lock, socket.socket(socket.AF_UNIX) as server:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Whispr Flow is already running") from exc
        path.unlink(missing_ok=True)
        server.bind(str(path))
        server.listen()
        server.settimeout(0.04)
        try:
            yield server
        finally:
            path.unlink(missing_ok=True)


def receive(server: socket.socket, state: str) -> str | None:
    """Acknowledge receipt without blocking the event loop on slow clients."""
    try:
        client, _ = server.accept()
    except TimeoutError:
        return None
    with client, contextlib.suppress(OSError):
        client.settimeout(0.2)
        action = client.recv(64).decode("ascii", errors="replace")
        if action in ACTIONS:
            client.sendall((state if action == "status" else "ok").encode())
            return action
    return None
