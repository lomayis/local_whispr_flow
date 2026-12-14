"""Run TensorRT in its own CUDA environment, exchanging only PCM and UTF-8 over a socket pair."""

import os
import socket
import subprocess
import sys
from pathlib import Path
from typing import BinaryIO

import numpy as np


def _read(stream: BinaryIO) -> bytes:
    header = stream.read(4)
    if len(header) != 4:
        raise EOFError
    size = int.from_bytes(header)
    data = stream.read(size)
    if len(data) != size:
        raise EOFError
    return data


def _send(sock: socket.socket, data: bytes) -> None:
    sock.sendall(len(data).to_bytes(4))
    sock.sendall(data)


class CohereWorker:
    """Single caller, with bounded startup and inference waits. No network listener."""

    def __init__(self, size: str, language: str) -> None:
        root = Path(sys.prefix) / "cohere"
        python = root / "runtime/bin/python"
        bundle = root / size
        if not (bundle / "model_config.yaml").is_file():
            raise FileNotFoundError(f"Missing Cohere bundle, run scripts/install_cohere.py {size}")
        env = dict(os.environ, CUPY_CACHE_DIR=str(root / "cupy"), OMP_NUM_THREADS="2")
        env.pop("LD_LIBRARY_PATH", None)  # run.sh supplies CUDA 12 libraries for Whisper only.
        self._socket, child = socket.socketpair()
        self._socket.settimeout(30)
        self._reader = self._socket.makefile("rb")
        self._process = None
        try:
            with child:
                fd = child.fileno()
                self._process = subprocess.Popen(
                    [python, "-I", __file__, str(fd), str(bundle), language],
                    pass_fds=(fd,),
                    env=env,
                )
            if _read(self._reader) != b"ready":
                raise OSError("Cohere failed to initialize")
        except BaseException:
            self.close()
            raise

    def decode(self, audio: np.ndarray) -> str:
        _send(self._socket, audio.astype("<f4", copy=False).tobytes())
        return _read(self._reader).decode().strip()

    def close(self) -> None:
        self._reader.close()
        self._socket.close()
        if self._process:
            try:
                self._process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()


def _serve(fd: int, bundle: str, language: str) -> None:
    from fast_gpu_asr import CohereASR

    with socket.socket(fileno=fd) as sock, sock.makefile("rb") as reader:
        model = CohereASR(bundle)
        model.prompt_ids(language, "verbatim")
        _send(sock, b"ready")
        while True:
            try:
                audio = np.frombuffer(_read(reader), dtype="<f4")
            except EOFError:
                return
            result = model([audio], language=language, transcript_mode="verbatim")[0]
            _send(sock, result.encode())


if __name__ == "__main__":
    _serve(int(sys.argv[1]), sys.argv[2], sys.argv[3])
