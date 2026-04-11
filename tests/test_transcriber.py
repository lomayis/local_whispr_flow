"""Tests for transcriber."""

from whispr_flow.transcription.whisper import Transcriber, TranscriptionResult


def test_transcription_result_fields():
    result = TranscriptionResult(text="hello world", language="en")
    assert result.text == "hello world"
    assert result.language == "en"


def test_build_initial_prompt_with_terms():
    prompt = Transcriber._build_initial_prompt(["Kubernetes", "PostgreSQL", "API"])
    assert prompt == "Kubernetes, PostgreSQL, API"


def test_build_initial_prompt_empty():
    assert Transcriber._build_initial_prompt(None) is None
    assert Transcriber._build_initial_prompt([]) is None
