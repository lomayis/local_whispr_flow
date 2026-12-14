"""Pass mode, volume and the latest caption to the overlay over a private socket."""

import contextlib
import socket
import subprocess
from pathlib import Path


class Indicator:
    def __init__(self) -> None:
        self._socket, child = socket.socketpair(type=socket.SOCK_SEQPACKET)
        self._mode = "idle"
        with child:
            self._process = subprocess.Popen(
                ["/usr/bin/python3", "-I", str(Path(__file__).with_name("overlay.py"))],
                stdin=child,
                stderr=subprocess.DEVNULL,
            )
        self._socket.settimeout(2)
        try:
            if self._socket.recv(16) != b"ready":
                raise OSError("GTK layer shell unavailable")
        except OSError:
            self.close()
            raise
        self._socket.setblocking(False)

    def update(self, mode: str, level: float, caption: str = "") -> None:
        if self._mode == mode == "idle":
            return
        with contextlib.suppress(BlockingIOError):
            text = "" if mode == "idle" else " ".join(caption[-320:].split())
            self._socket.send(f"{mode} {level:.4f} {text}".encode())
            self._mode = mode

    def close(self) -> None:
        self._socket.close()
        try:
            self._process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            self._process.terminate()
            self._process.wait(timeout=1)
