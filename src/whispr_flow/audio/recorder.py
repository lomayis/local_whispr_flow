"""Microphone capture using sounddevice."""

import threading

import numpy as np
import sounddevice as sd


class AudioRecorder:
    """Records audio from the microphone as PCM float32 at a given sample rate.

    Supports two modes:
    - Manual: call start() to begin, stop() to end. Returns the recorded buffer.
    - Continuous: call record_until_silence() which listens until silence is detected,
      then returns the buffer. Can be cancelled via cancel().
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        device_index: int | None = None,
        silence_threshold: float = 0.03,
        silence_duration: float = 1.5,
    ) -> None:
        self._sample_rate = sample_rate
        self._device_index = device_index
        self._silence_threshold = silence_threshold
        self._silence_duration = silence_duration

        self._chunks: list[np.ndarray] = []
        self._stream: sd.InputStream | None = None
        self._recording = threading.Event()
        self._cancel = threading.Event()
        self._lock = threading.Lock()

    @property
    def is_recording(self) -> bool:
        return self._recording.is_set()

    def cancel(self) -> None:
        """Cancel an ongoing record_until_silence call."""
        self._cancel.set()

    # ── Manual mode ────────────────────────────────────────────

    def start(self) -> None:
        """Start recording. Call stop() to finish and get audio."""
        with self._lock:
            if self._recording.is_set():
                return
            self._chunks = []
            self._recording.set()
            self._stream = sd.InputStream(
                samplerate=self._sample_rate,
                channels=1,
                dtype="float32",
                device=self._device_index,
                callback=self._audio_callback,
            )
            self._stream.start()

    def stop(self) -> np.ndarray | None:
        """Stop recording and return the audio buffer. Clears internal state."""
        with self._lock:
            if not self._recording.is_set():
                return None
            self._recording.clear()
            if self._stream is not None:
                self._stream.stop()
                self._stream.close()
                self._stream = None
            return self._consume_chunks()

    # ── Continuous mode (hands-free) ───────────────────────────

    def record_until_silence(self) -> np.ndarray | None:
        """Record until silence is detected or cancel() is called.

        Blocks the calling thread. Returns the audio buffer once
        silence_duration seconds of silence have passed, or None if
        cancelled or no speech was captured.
        """
        self._chunks = []
        self._cancel.clear()
        silence_samples = int(self._silence_duration * self._sample_rate)
        silent_count = 0
        has_speech = False
        done = threading.Event()

        def callback(indata: np.ndarray, frames: int, time_info, status) -> None:
            nonlocal silent_count, has_speech
            chunk = indata[:, 0].copy()
            rms = np.sqrt(np.mean(chunk**2))

            if rms >= self._silence_threshold:
                has_speech = True
                silent_count = 0
                self._chunks.append(chunk)
            elif has_speech:
                silent_count += frames
                self._chunks.append(chunk)
                if silent_count >= silence_samples:
                    done.set()
            # Ignore silence before any speech

        stream = sd.InputStream(
            samplerate=self._sample_rate,
            channels=1,
            dtype="float32",
            device=self._device_index,
            callback=callback,
        )
        self._recording.set()
        stream.start()
        try:
            while not done.is_set() and not self._cancel.is_set():
                done.wait(timeout=0.1)
        finally:
            self._recording.clear()
            stream.stop()
            stream.close()

        if self._cancel.is_set() or not has_speech:
            self._chunks.clear()
            return None
        return self._consume_chunks()

    # ── Internal ───────────────────────────────────────────────

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        if self._recording.is_set():
            self._chunks.append(indata[:, 0].copy())

    def _consume_chunks(self) -> np.ndarray | None:
        """Concatenate chunks, clear internal buffers, return audio array."""
        if not self._chunks:
            return None
        audio = np.concatenate(self._chunks)
        # Wipe buffers from memory
        self._chunks.clear()
        return audio
