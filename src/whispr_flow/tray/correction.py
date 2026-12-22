"""Open the correction window without blocking dictation. Text only goes through pipes."""

import json
import subprocess
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path


class CorrectionWindow:
    def __init__(self) -> None:
        self._process: subprocess.Popen | None = None
        self._reply: Future[tuple[str, str]] | None = None
        self._pool = ThreadPoolExecutor(max_workers=1)

    @property
    def is_open(self) -> bool:
        return self._reply is not None

    @property
    def done(self) -> bool:
        return self._reply is not None and self._reply.done()

    def open(self, text: str, note: str) -> None:
        self._process = subprocess.Popen(
            ["/usr/bin/python3", "-I", str(Path(__file__).with_name("editor.py"))],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        request = json.dumps({"text": text, "note": note})
        self._reply = self._pool.submit(self._process.communicate, request)

    def result(self) -> str | None:
        """Return the edited text, or None if the user cancelled."""
        reply, process = self._reply, self._process
        self._reply = self._process = None
        output = reply.result()[0]
        if process.returncode:
            raise OSError("The correction window failed to open")
        return json.loads(output)["text"] if output else None

    def close(self) -> None:
        if self._process and self._process.poll() is None:
            self._process.terminate()
        self._pool.shutdown(wait=False, cancel_futures=True)
