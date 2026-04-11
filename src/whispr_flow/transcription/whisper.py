"""Speech-to-text using faster-whisper with CUDA."""

from dataclasses import dataclass

import numpy as np
from faster_whisper import WhisperModel


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    language: str


class Transcriber:
    """Wraps faster-whisper for local speech-to-text with CUDA."""

    def __init__(
        self,
        model_size: str = "base",
        device: str = "auto",
        compute_type: str = "float16",
        language: str = "auto",
        dictionary_terms: list[str] | None = None,
    ) -> None:
        self._language = None if language == "auto" else language
        self._initial_prompt = self._build_initial_prompt(dictionary_terms)

        print(f"Loading whisper model '{model_size}' (device={device}, compute={compute_type})...")
        try:
            self._model = WhisperModel(model_size, device=device, compute_type=compute_type)
        except (RuntimeError, OSError) as e:
            if device == "cpu":
                raise
            print(f"WARNING: Failed to load model on {device}: {e}")
            print("Falling back to CPU (this will be slower)...")
            self._model = WhisperModel(model_size, device="cpu", compute_type="int8")
        print("Model loaded.")

    def transcribe(self, audio: np.ndarray) -> TranscriptionResult | None:
        """Transcribe audio array to text.

        Args:
            audio: PCM float32 numpy array at the expected sample rate.

        Returns:
            TranscriptionResult with text and detected language, or None if empty.
        """
        segments, info = self._model.transcribe(
            audio,
            language=self._language,
            initial_prompt=self._initial_prompt,
            vad_filter=True,
        )
        text = "".join(seg.text for seg in segments).strip()
        if not text:
            return None
        return TranscriptionResult(text=text, language=info.language)

    @staticmethod
    def _build_initial_prompt(terms: list[str] | None) -> str | None:
        """Build an initial prompt from dictionary terms to bias recognition."""
        if not terms:
            return None
        return ", ".join(terms)
