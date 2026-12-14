"""The caption can change freely. Only finalized speech is eligible for pasting."""

import socket
from concurrent.futures import Future
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from whispr_flow.audio.recorder import AudioRecorder
from whispr_flow.llm.processor import ProcessedText
from whispr_flow.output.window import Window
from whispr_flow.session import Session
from whispr_flow.transcription.live import LiveTranscript
from whispr_flow.transcription.whisper import TranscriptionResult
from whispr_flow.tray.indicator import Indicator


def test_snapshot_can_be_read_repeatedly_without_consuming_audio():
    recorder = AudioRecorder()
    recorder._audio_callback(np.ones((320, 1)), 320, None, None)
    first = recorder.snapshot()
    first[:] = 0
    recorder._audio_callback(np.ones((320, 1)), 320, None, None)
    assert recorder.snapshot().size == 640
    assert np.all(recorder._consume_chunks() == 1)
    assert recorder.snapshot() is None


def test_preview_window_is_bounded_and_final_includes_last_syllable():
    transcriber = MagicMock()
    transcriber.preview.return_value = TranscriptionResult("I'll send it", "en")
    transcriber.transcribe.return_value = TranscriptionResult("I'll send it tomorrow.", "en")
    live = LiveTranscript(transcriber, 16000)
    audio = np.zeros(18 * 16000, dtype=np.float32)
    with patch(
        "whispr_flow.transcription.live.get_speech_timestamps",
        return_value=[{"start": 0, "end": audio.size}],
    ):
        assert live.update(audio) == "I'll send it"
    assert transcriber.preview.call_args.args[0].size == 12 * 16000
    assert live.paused is None
    assert live.finish(audio).text == "I'll send it tomorrow."
    assert transcriber.transcribe.call_args.args[0].size == audio.size


def test_silence_never_generates_a_caption():
    transcriber = MagicMock()
    live = LiveTranscript(transcriber, 16000)
    with patch("whispr_flow.transcription.live.get_speech_timestamps", return_value=[]):
        assert live.update(np.zeros(16000)) == ""
    transcriber.preview.assert_not_called()
    transcriber.transcribe.assert_not_called()


def test_reuse_full_pass_at_pause_and_only_decode_new_audio():
    transcriber = MagicMock()
    transcriber.transcribe.side_effect = [
        TranscriptionResult("First part.", "en"),
        TranscriptionResult("Second part.", "en"),
    ]
    transcriber.preview.return_value = TranscriptionResult("Second", "en")
    live = LiveTranscript(transcriber, 16000)
    audio = np.zeros(10 * 16000, dtype=np.float32)
    first = {"start": 0, "end": 7 * 16000}
    with patch("whispr_flow.transcription.live.get_speech_timestamps") as vad:
        vad.side_effect = [
            [first],
            [first],
            [first, {"start": 130000, "end": audio.size}],
            [{"start": 18000, "end": 48000}],
        ]
        assert live.update(audio[:128000]) == "First part."
        assert live.update(audio[:129000]) == "First part."
        assert transcriber.transcribe.call_count == 1
        assert live.update(audio) == "First part. Second"
        assert live.finish(audio).text == "First part. Second part."
        assert transcriber.transcribe.call_args.args[0].size == 3 * 16000


@pytest.fixture
def active(monkeypatch):
    monkeypatch.setattr("whispr_flow.session.focused_window", lambda: Window("1", "Editor"))
    recorder, transcriber, processor = MagicMock(), MagicMock(), MagicMock()
    recorder.snapshot.return_value = np.ones(16000, dtype=np.float32)
    recorder.stop.return_value = np.ones(22000, dtype=np.float32)
    transcriber.device = "cuda"
    transcriber.preview_interval = 0.32
    processor.process.side_effect = lambda text, **kw: ProcessedText(text, False, "Editor")
    session = Session(
        recorder,
        lambda: (transcriber, processor),
        MagicMock(),
        16000,
        MagicMock(),
        live_preview=True,
    )
    session.models.result()
    session.handle("hold")
    session._next_preview = 0
    yield session, transcriber, processor
    session.close()


@pytest.mark.parametrize("resumed", [True, False])
def test_early_cleanup_only_pasted_if_final_speech_matches(active, resumed):
    session, transcriber, processor = active
    transcriber.transcribe.side_effect = [
        TranscriptionResult("Call John.", "en"),
        TranscriptionResult("Call Sarah.", "en"),
    ]
    with patch("whispr_flow.transcription.live.get_speech_timestamps") as vad:
        vad.side_effect = [
            [{"start": 0, "end": 12000}],
            [{"start": 0, "end": 22000 if resumed else 12000}],
        ]
        session.tick()
        session._draft.result(timeout=1)
        session.tick()
        assert session.caption == "Call John."
        session._prepared.future.result(timeout=1)
        session.writer.type_text.assert_not_called()
        session.handle("release")
        session.pending.result(timeout=1)
        session.tick()
    assert session.caption == ""
    assert processor.process.call_count == (2 if resumed else 1)
    session.writer.type_text.assert_called_once_with(
        "Call Sarah." if resumed else "Call John.", press_enter=False, target=Window("1", "Editor")
    )


def test_cancel_discards_running_draft_and_never_pastes(active):
    session, *_ = active
    old = Future()
    old.set_running_or_notify_cancel()
    session._draft = old
    session.caption = "Draft only"
    session.tick()
    session.recorder.snapshot.assert_not_called()
    session.handle("cancel")
    old.set_result("Stale")
    session.handle("hold")
    session.tick()
    assert session.caption == ""
    session.writer.type_text.assert_not_called()


def test_preview_error_still_uses_full_audio(active):
    session, transcriber, _ = active
    transcriber.transcribe.return_value = TranscriptionResult("Everything.", "en")
    session._draft = Future()
    session._draft.set_exception(RuntimeError("preview failed"))
    session.tick()
    session.handle("release")
    session.pending.result(timeout=1)
    session.tick()
    assert session.writer.type_text.call_args.args[0] == "Everything."


def test_overlay_transports_bounded_plain_text_and_clears_at_idle():
    indicator = Indicator.__new__(Indicator)
    indicator._mode = "idle"
    sender, receiver = socket.socketpair(type=socket.SOCK_SEQPACKET)
    with sender, receiver:
        indicator._socket = sender
        indicator.update("recording", 0.5, "古" * 500 + "\nhello <b>🙂")
        packet = receiver.recv(2048).decode()
        assert packet.endswith("hello <b>🙂")
        assert len(packet.split(" ", 2)[2]) <= 320
        indicator.update("idle", 0, "stale")
        assert receiver.recv(2048) == b"idle 0.0000 "
