"""Microphone capture with continuous silence segmentation for hands-free mode."""

import contextlib
import queue
import threading
from collections import deque

import numpy as np
import sounddevice as sd


class AudioRecorder:
    def __init__(
        self,
        sample_rate: int = 16000,
        device_index: int | None = None,
        silence_threshold: float = 0.03,
        silence_duration: float = 1.5,
    ) -> None:
        self.level = 0.0
        self._sample_rate = sample_rate
        self._device_index = device_index
        self._silence_threshold = silence_threshold
        self._silence_samples = int(silence_duration * sample_rate)
        self._chunks: list[np.ndarray] = []
        self._segments: queue.SimpleQueue[list[np.ndarray]] = queue.SimpleQueue()
        self._preroll: deque[np.ndarray] = deque(maxlen=12)
        self._silent = 0
        self._stream: sd.InputStream | None = None
        self._recording = threading.Event()
        self._cancel = threading.Event()

    @property
    def is_recording(self) -> bool:
        return self._recording.is_set()

    def cancel(self) -> None:
        self._cancel.set()

    def start(self, *, hands_free: bool = False) -> None:
        """Called on the control thread. Only the callback mutates chunks while running."""
        if self.is_recording:
            return
        self._chunks = []
        self._segments = queue.SimpleQueue()
        self._preroll.clear()
        self._silent = 0
        self._cancel.clear()
        stream = sd.InputStream(
            samplerate=self._sample_rate,
            blocksize=self._sample_rate // 50,
            channels=1,
            dtype="float32",
            device=self._device_index,
            callback=self._segment_callback if hands_free else self._audio_callback,
        )
        try:
            stream.start()
        except Exception:
            stream.close()
            raise
        self._stream = stream
        self._recording.set()

    def stop(self) -> np.ndarray | None:
        """Close the mic first, then flush any complete segments and trailing speech."""
        stream, self._stream = self._stream, None
        self._recording.clear()
        self.level = 0.0
        if stream is None:
            return None
        try:
            stream.stop()
        finally:
            stream.close()
        self._preroll.clear()
        if self._cancel.is_set():
            self._chunks.clear()
            self._segments = queue.SimpleQueue()
            return None
        if not self._segments.empty():
            chunks = []
            while not self._segments.empty():
                chunks.extend(self._segments.get())
            chunks.extend(self._chunks)
            self._chunks = chunks
        return self._consume_chunks()

    def next_segment(self) -> np.ndarray | None:
        with contextlib.suppress(queue.Empty):
            return np.concatenate(self._segments.get_nowait())
        return None

    def snapshot(self) -> np.ndarray | None:
        """Read the active utterance without taking any audio away from stop()."""
        # The callback appends immutable blocks. Copy their references before concatenating.
        blocks = self._chunks.copy()
        return np.concatenate(blocks) if blocks else None

    def record_until_silence(self) -> np.ndarray | None:
        """Blocking one-shot mode. The desktop session uses next_segment instead."""
        self.start(hands_free=True)
        try:
            while not self._cancel.wait(0.05):
                audio = self.next_segment()
                if audio is not None:
                    return audio
            return None
        finally:
            self.stop()

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        self.level = float(np.sqrt(np.mean(indata**2)))
        self._chunks.append(indata[:, 0].copy())

    def _segment_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        chunk = indata[:, 0].copy()
        self.level = float(np.sqrt(np.mean(chunk**2)))
        if self.level >= self._silence_threshold:
            self._chunks.extend(self._preroll)
            self._preroll.clear()
            self._silent = 0
        elif not self._chunks:
            self._preroll.append(chunk)
            return
        else:
            self._silent += frames
        self._chunks.append(chunk)
        if self._silent >= self._silence_samples:
            self._segments.put(self._chunks)
            self._chunks = []
            self._silent = 0

    def _consume_chunks(self) -> np.ndarray | None:
        chunks, self._chunks = self._chunks, []
        return np.concatenate(chunks) if chunks else None
