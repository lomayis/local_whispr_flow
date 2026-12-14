"""Exercise GPU-worker boundaries without a GPU, installed weights or user recordings."""

from io import BytesIO
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from whispr_flow.transcription.cohere import _read
from whispr_flow.transcription.whisper import Transcriber, TranscriptionResult


def test_worker_response_requires_a_complete_frame():
    assert _read(BytesIO(b"\x00\x00\x00\x02Hi")) == b"Hi"
    for frame in (b"", b"\x00\x00", b"\x00\x00\x00\x03Hi"):
        with pytest.raises(EOFError):
            _read(BytesIO(frame))


def test_cohere_skips_silence_and_preserves_language():
    with (
        patch("whispr_flow.transcription.whisper.CohereWorker") as worker,
        patch("whispr_flow.transcription.whisper.get_speech_timestamps") as vad,
    ):
        engine = Transcriber(asr="cohere-full", language="en")
        worker.assert_called_once_with("full", "en")
        assert engine.preview_interval == 0.16
        vad.return_value = []
        assert engine.transcribe(np.zeros(16000)) is None
        worker.return_value.decode.assert_not_called()
        worker.return_value.decode.return_value = "Hello"
        assert engine.preview(np.ones(10000)) == TranscriptionResult("Hello", "en")
        vad.return_value = [{"start": 0, "end": 15000}]
        assert engine.transcribe(np.ones(16000)).text == "Hello"
        engine.close()
        worker.return_value.close.assert_called_once()


@pytest.mark.parametrize("startup", [True, False])
def test_worker_failure_uses_local_whisper_with_same_audio(startup):
    with (
        patch("whispr_flow.transcription.whisper.CohereWorker") as worker,
        patch("whispr_flow.transcription.whisper.get_speech_timestamps", return_value=[{}]),
        patch("whispr_flow.transcription.whisper._model_path", return_value="/cached"),
        patch.object(Transcriber, "_load") as load,
    ):
        if startup:
            worker.side_effect = FileNotFoundError()
        else:
            worker.return_value.decode.side_effect = EOFError()
        load.return_value.transcribe.return_value = (
            [MagicMock(text="Hello")],
            MagicMock(language="en"),
        )
        engine = Transcriber(model_size="turbo", asr="cohere-nano", language="en")
        audio = np.ones(16000)
        assert engine.transcribe(audio) == TranscriptionResult("Hello", "en")
        assert engine.engine == "Whisper turbo"
        assert load.return_value.transcribe.call_args.args[0] is audio
        if not startup:
            worker.return_value.close.assert_called_once()


def test_unknown_speech_model_is_rejected():
    with pytest.raises(ValueError, match="WHISPR_ASR"):
        Transcriber(asr="other")
