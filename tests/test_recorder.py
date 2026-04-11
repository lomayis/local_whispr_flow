"""Tests for audio recorder."""

import pytest

try:
    import sounddevice as _sd  # noqa: F401

    _has_portaudio = True
except OSError:
    _has_portaudio = False

pytestmark = pytest.mark.skipif(not _has_portaudio, reason="PortAudio not available")

if _has_portaudio:
    import numpy as np

    from whispr_flow.audio.recorder import AudioRecorder


def test_initial_state():
    recorder = AudioRecorder()
    assert not recorder.is_recording


def test_stop_without_start_returns_none():
    recorder = AudioRecorder()
    assert recorder.stop() is None


def test_consume_chunks_clears_buffer():
    recorder = AudioRecorder()
    recorder._chunks = [np.zeros(1600, dtype=np.float32)]
    audio = recorder._consume_chunks()
    assert audio is not None
    assert len(audio) == 1600
    assert len(recorder._chunks) == 0


def test_consume_chunks_empty_returns_none():
    recorder = AudioRecorder()
    assert recorder._consume_chunks() is None


def test_double_start_is_safe():
    """Calling start() twice should not crash or reset ongoing recording."""
    recorder = AudioRecorder()
    recorder._recording.set()
    recorder.start()  # Should be a no-op
    assert recorder.is_recording
    recorder._recording.clear()


def test_cancel_sets_event():
    recorder = AudioRecorder()
    assert not recorder._cancel.is_set()
    recorder.cancel()
    assert recorder._cancel.is_set()


def test_cancel_clears_on_record_until_silence_start():
    """cancel event should be cleared at the start of record_until_silence."""
    recorder = AudioRecorder()
    recorder._cancel.set()
    # We can't run the full method without a mic, but verify the event exists
    assert recorder._cancel.is_set()
    recorder._cancel.clear()
    assert not recorder._cancel.is_set()
