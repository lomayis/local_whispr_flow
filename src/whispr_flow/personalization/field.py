"""Read limited text around the insertion point only while dictating or verifying an edit."""

import json
import socket
import subprocess
import time
from pathlib import Path
from threading import Event

from whispr_flow.output.window import Window, focused_window
from whispr_flow.personalization.learning import correction


class Field:
    def __init__(self, window: Window, context: bool):
        self.window = window
        self.sock, child = socket.socketpair(type=socket.SOCK_SEQPACKET)
        self.proc = None
        try:
            with child:
                self.proc = subprocess.Popen(
                    [
                        "/usr/bin/python3",
                        "-I",
                        str(Path(__file__).with_name("atspi.py")),
                        str(window.pid),
                        str(int(context)),
                    ],
                    stdin=child,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            self.sock.settimeout(1)
            self.snapshot = json.loads(self.sock.recv(8192))
            self.sock.settimeout(0.07)
        except BaseException:
            self.close()
            raise

    def close(self):
        self.sock.close()
        if self.proc:
            try:
                self.proc.wait(timeout=0.3)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()

    def unchanged(self) -> bool:
        try:
            self.sock.send(b"check")
            return self.sock.recv(16) == b"same"
        except OSError:
            return False

    def watch(self, inserted: str, stop: Event) -> str | None:
        """Anchor to a verified paste and wait for a stable, single spelling edit."""
        if not 3 <= len(inserted) <= 960:
            return None
        until = time.monotonic() + 30
        verified = False
        last = inserted
        stable_since = 0.0
        while not stop.is_set() and time.monotonic() < until:
            if focused_window().id != self.window.id:
                return None
            self.sock.send(b"span")
            sample = json.loads(self.sock.recv(16384))
            if not verified:
                if sample != inserted:
                    return None
                verified = True
            elif sample != last:
                if sample.startswith(inserted) and sample != inserted:
                    return None
                last = sample
                stable_since = time.monotonic()
            elif sample != inserted and time.monotonic() - stable_since >= 1.25:
                return sample if correction(inserted, sample) else None
            stop.wait(0.4)
        return None
