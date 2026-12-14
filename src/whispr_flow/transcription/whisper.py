"""Local speech recognition. Prefer cached models and recover from CUDA failures."""

from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np
import onnxruntime
from faster_whisper import WhisperModel
from faster_whisper.utils import download_model
from faster_whisper.vad import get_speech_timestamps
from huggingface_hub.errors import LocalEntryNotFoundError

from whispr_flow.transcription.cohere import CohereWorker


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    language: str


def resample(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    if sample_rate == 16000 or not audio.size:
        return audio
    frame = av.AudioFrame.from_ndarray(audio[None, :], format="flt", layout="mono")
    frame.sample_rate = sample_rate
    converter = av.AudioResampler(format="flt", layout="mono", rate=16000)
    frames = converter.resample(frame) + converter.resample(None)
    return np.concatenate([f.to_ndarray()[0] for f in frames]) if frames else audio[:0]


class Transcriber:
    def __init__(
        self,
        model_size: str = "base",
        device: str = "auto",
        compute_type: str = "float16",
        language: str = "auto",
        dictionary_terms: list[str] | None = None,
        asr: str = "whisper",
    ) -> None:
        if asr not in {"whisper", "cohere-full", "cohere-nano"}:
            raise ValueError("WHISPR_ASR must be whisper, cohere-full or cohere-nano")
        self._language = None if language == "auto" else language
        self._initial_prompt = self._build_initial_prompt(dictionary_terms)
        onnxruntime.disable_telemetry_events()
        self._whisper_options = (model_size, device, compute_type)
        self._cohere: CohereWorker | None = None
        if asr != "whisper" and device != "cpu":
            try:
                self._cohere = CohereWorker(asr.removeprefix("cohere-"), language)
                self.engine = asr
                return
            except (OSError, EOFError) as exc:
                print(f"Cohere unavailable ({type(exc).__name__}). Using Whisper.", flush=True)
        self._load_whisper()

    def _load_whisper(self) -> None:
        model_size, device, compute_type = self._whisper_options
        self.engine = f"Whisper {model_size}"
        self._path = _model_path(model_size)
        if device == "cpu" and compute_type in {"float16", "int8_float16"}:
            compute_type = "int8"
        try:
            self._model = self._load(device, compute_type)
        except (RuntimeError, OSError, ValueError) as exc:
            if device == "cpu" or not _device_error(exc):
                raise
            self._use_cpu()

    @property
    def device(self) -> str:
        return "cuda" if self._cohere else self._model.model.device

    @property
    def preview_interval(self) -> float:
        if self._cohere:
            return 0.16
        return 0.32 if self.device == "cuda" else 0.9

    def close(self) -> None:
        if self._cohere:
            self._cohere.close()
            self._cohere = None

    def _load(self, device: str, compute_type: str) -> WhisperModel:
        return WhisperModel(
            self._path, device=device, compute_type=compute_type, local_files_only=True
        )

    def _use_cpu(self) -> None:
        print("GPU unavailable. Using CPU int8.", flush=True)
        self._model = self._load("cpu", "int8")

    def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> TranscriptionResult | None:
        audio = resample(audio, sample_rate)
        if not audio.size:
            return None
        try:
            return self._decode(audio)
        except (RuntimeError, OSError) as exc:
            # CTranslate2 can load a model before loading CUDA libraries on first use.
            if self.device != "cuda" or not _device_error(exc):
                raise
            self._use_cpu()
            return self._decode(audio)

    def preview(self, audio: np.ndarray) -> TranscriptionResult | None:
        """Quick, revisable pass on a 16 kHz window already checked for speech."""
        return self._decode(
            audio,
            beam_size=1,
            best_of=1,
            temperature=0,
            without_timestamps=True,
            condition_on_previous_text=False,
            vad_filter=False,
        )

    def _decode(self, audio: np.ndarray, **options) -> TranscriptionResult | None:
        options.setdefault("vad_filter", True)
        if self._cohere:
            if options["vad_filter"] and not get_speech_timestamps(audio):
                return None
            try:
                text = self._cohere.decode(audio)
                return TranscriptionResult(text, self._language or "auto") if text else None
            except (OSError, EOFError, UnicodeError):
                self.close()
                print("Cohere stopped. Retrying the recording with Whisper.", flush=True)
                self._load_whisper()
        segments, info = self._model.transcribe(
            audio,
            language=self._language,
            initial_prompt=self._initial_prompt,
            **options,
        )
        text = "".join(seg.text for seg in segments).strip()
        return TranscriptionResult(text, info.language) if text else None

    @staticmethod
    def _build_initial_prompt(terms: list[str] | None) -> str | None:
        return ", ".join(terms) if terms else None


def _device_error(exc: Exception) -> bool:
    return any(
        word in str(exc).lower() for word in ("cuda", "cublas", "cudnn", "compute type", "gpu")
    )


def _model_path(size: str) -> str:
    """Resolve locally, including the tokenizer that Whisper would otherwise fetch."""
    try:
        path = (
            Path(size) if Path(size).is_dir() else Path(download_model(size, local_files_only=True))
        )
    except LocalEntryNotFoundError as exc:
        raise RuntimeError(
            f"Whisper {size!r} is not cached. See README for offline setup."
        ) from exc
    for name in ("model.bin", "config.json", "tokenizer.json"):
        if not (path / name).is_file():
            raise RuntimeError(f"Local Whisper model {size!r} is missing {name}")
    return str(path)
