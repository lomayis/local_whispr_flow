"""Keep the latest dictation in memory, and write it to disk only when the user fixes it."""

import json
import os
import secrets
import tempfile
import wave
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import BinaryIO

import numpy as np


def _example_name() -> str:
    return f"{datetime.now():%Y%m%d-%H%M%S}-{secrets.token_hex(3)}"


@dataclass(frozen=True)
class Dictation:
    heard: str = field(repr=False)
    inserted: str = field(repr=False)
    audio: np.ndarray | None = field(default=None, repr=False, compare=False)
    corrected: str = field(default="", repr=False)
    # Fixing the same dictation again replaces its saved example.
    name: str = field(default_factory=_example_name)

    @property
    def text(self) -> str:
        return self.corrected or self.inserted


def write_private(path: Path, write: Callable[[BinaryIO], object]) -> None:
    """Create an owner-only file in one step, so a failure never leaves half an example."""
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".", delete=False) as f:
        tmp = Path(f.name)
        try:
            write(f)
            f.flush()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def write_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()

    def write(f: BinaryIO) -> None:
        with wave.open(f, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(sample_rate)
            wav.writeframes(pcm)

    write_private(path, write)


def save_example(
    folder: Path, dictation: Dictation, sample_rate: int, details: dict[str, str]
) -> Path:
    """Save the recording and all three versions of its text. The window is never recorded."""
    if dictation.audio is None:
        raise ValueError("The recording was not kept")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    data = {
        "audio": f"{dictation.name}.wav",
        "heard": dictation.heard,
        "inserted": dictation.inserted,
        "corrected": dictation.corrected,
        **details,
    }
    write_wav(folder / data["audio"], dictation.audio, sample_rate)
    # The text goes last. An example is complete once its JSON file exists.
    path = folder / f"{dictation.name}.json"
    write_private(path, lambda f: f.write(json.dumps(data, ensure_ascii=False, indent=2).encode()))
    return path
