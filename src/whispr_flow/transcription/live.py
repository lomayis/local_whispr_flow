"""Incremental dictation. One instance per recording, owned by the ASR worker."""

import numpy as np
from faster_whisper.vad import VadOptions, get_speech_timestamps

from whispr_flow.transcription.whisper import Transcriber, TranscriptionResult, resample

_RATE = 16000
_WINDOW = 12 * _RATE
_PAUSE = VadOptions(min_silence_duration_ms=280, speech_pad_ms=150)


class LiveTranscript:
    """Revisit recent words, keeping full-quality results across natural pauses."""

    def __init__(self, transcriber: Transcriber, sample_rate: int) -> None:
        self.transcriber = transcriber
        self.sample_rate = sample_rate
        self._offset = 0
        self._prefix: TranscriptionResult | None = None
        self._settled: TranscriptionResult | None = None
        self._settled_end = 0
        self.paused: TranscriptionResult | None = None

    def _join(self, tail: TranscriptionResult | None) -> TranscriptionResult | None:
        if not self._prefix:
            return tail
        if not tail:
            return self._prefix
        return TranscriptionResult(self._prefix.text + " " + tail.text, self._prefix.language)

    def update(self, snapshot: np.ndarray) -> str:
        """A draft is display-only. Only a full decode at a pause can be reused."""
        self.paused = None
        audio = resample(snapshot, self.sample_rate)[self._offset :]
        spans = get_speech_timestamps(audio, _PAUSE)

        # While speech continues, commit earlier phrases at a gap, never mid-word.
        # Leave short utterances together so the model can use the surrounding context.
        if len(spans) > 1 and spans[-2]["end"] >= 6 * _RATE:
            cut = spans[-2]["end"]
            if cut == self._settled_end:
                complete = self._settled
            else:
                complete = self.transcriber.transcribe(audio[:cut])
            if complete:
                self._prefix = self._join(complete)
                self._offset += cut
                self._settled = None
                self._settled_end = 0
                audio = audio[cut:]
                spans = get_speech_timestamps(audio, _PAUSE)

        if not spans:
            return self._prefix.text if self._prefix else ""
        end = spans[-1]["end"]
        if end < audio.size:
            if self._settled_end != end:
                self._settled = self.transcriber.transcribe(audio[:end])
                self._settled_end = end
            draft = self._join(self._settled)
            if self._settled:
                self.paused = draft
        else:
            # Never replay old words across a very long uninterrupted monologue.
            start = max(spans[0]["start"], end - _WINDOW)
            if end - start < _RATE * 0.4:
                return self._prefix.text if self._prefix else ""
            partial = self.transcriber.preview(audio[start:end])
            draft = partial if start > spans[0]["start"] else self._join(partial)
        return draft.text if draft else ""

    def finish(self, recording: np.ndarray) -> TranscriptionResult | None:
        """Recheck the final speech boundary even if release races a preview."""
        audio = resample(recording, self.sample_rate)[self._offset :]
        if self._settled:
            spans = get_speech_timestamps(audio, _PAUSE)
            if spans and spans[-1]["end"] == self._settled_end:
                return self._join(self._settled)
        return self._join(self.transcriber.transcribe(audio))
