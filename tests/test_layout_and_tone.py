"""Automatic lists and paragraphs, and question marks from a rising voice."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from whispr_flow.audio import tone
from whispr_flow.config.settings import Settings, load_settings
from whispr_flow.llm.formatting import as_question, could_be_question, format_dictation
from whispr_flow.llm.processor import TextProcessor
from whispr_flow.output.window import Window
from whispr_flow.personalization import tuning
from whispr_flow.personalization.service import Personalization, question_mark
from whispr_flow.session import Session
from whispr_flow.transcription.whisper import TranscriptionResult


def _layout(text):
    return format_dictation(text, lambda part: part, automatic=True)


@pytest.mark.parametrize(
    "spoken,expected",
    [
        (
            "There are three things to do. First, fix the login bug. Second, update the docs. "
            "And third, send the invoice.",
            "There are three things to do:\n1. Fix the login bug\n2. Update the docs\n"
            "3. Send the invoice",
        ),
        (
            "First, open the app. Second, sign in. Finally, press save. Tell me if it works.",
            "1. Open the app\n2. Sign in\n3. Press save\n\nTell me if it works.",
        ),
        (
            "I have two questions, first, who pays for it, and second, when does it start",
            "I have two questions:\n1. Who pays for it\n2. When does it start",
        ),
        (
            "First, call Sam. He has the key. Second, open the shed. Third, get the mower.",
            "1. Call Sam. He has the key.\n2. Open the shed\n3. Get the mower",
        ),
    ],
)
def test_counted_items_become_a_list(spoken, expected):
    assert _layout(spoken) == expected


@pytest.mark.parametrize(
    "prose",
    [
        "First, I went home. Second, I slept.",
        "The first, second, and third floors are closed.",
        "First place went to Sam, second place went to Kim, third place went to Lee.",
        "My first job was hard. My second job was easier. My third job was fun.",
        "Wait a second, this is the first time and the third try.",
        "At first, it was slow. Then it got better. Finally, it worked.",
    ],
)
def test_ordinary_prose_is_not_a_list(prose):
    assert _layout(prose) == prose


def test_lists_are_automatic_only_when_asked():
    text = "First, open it. Second, sign in. Third, save it."
    assert format_dictation(text, lambda part: part) == text


SENTENCES = [
    "The roof is leaking again over the kitchen.",
    "Water came in last night and soaked the floor.",
    "Can you call the builder and ask for a price?",
    "Mom's party is on Sunday at Dr. Lee's house.",
    "We still need to order a large cake for her.",
    "I can pick it up if you pay for it.",
]


@pytest.mark.parametrize(
    "reply,breaks",
    [("4", {4}), ("0", set()), ("1, 4", {4}), ("4, 5", {4}), ("6", set()), ("Sentence 4", set())],
)
def test_paragraphs_only_change_whitespace(reply, breaks):
    text = " ".join(SENTENCES)
    processor = TextProcessor(auto_format=True)
    with patch.object(processor, "_chat", side_effect=[text, reply]) as chat:
        result = processor.process(text, window_name="Editor").text
    assert chat.call_args.args[1].count("\n") == len(SENTENCES) - 1  # "Dr. Lee" stays whole.
    assert result.split() == text.split()
    expected = {i for i, s in enumerate(SENTENCES, 1) if f"\n\n{s}" in result}
    assert expected == breaks


def test_short_spoken_and_terminal_layout_skip_paragraphs():
    text = " ".join(SENTENCES)
    counted = "First, open it. Second, sign in. Third, save it."
    processor = TextProcessor(auto_format=True)
    with patch.object(processor, "_chat", side_effect=lambda prompt, message, limit: message[12:]):
        for spoken, window in [
            ("One line. Then another.", "Editor"),
            (text, "Alacritty claude"),
            (counted, "Alacritty claude"),
        ]:
            assert "\n" not in processor.process(spoken, window_name=window).text
        assert "\n" in processor.process(counted, window_name="Editor").text
        everywhere = TextProcessor(auto_format=True, format_terminals=True)
        with patch.object(everywhere, "_chat", side_effect=lambda p, message, n: message[12:]):
            assert "\n" in everywhere.process(counted, window_name="Alacritty claude").text


@pytest.mark.parametrize(
    "text,possible",
    [
        ("You're coming tomorrow.", True),
        ("The build passed.", True),
        ("So we can ship it on Friday.", True),
        ("Claude Code fixed it.", True),
        ("Really.", True),
        ("Tomorrow at 3 p.m.", True),
        ("I read your notes. You're free on Thursday.", True),
        ("Is it working?", False),
        ("Please restart the server.", False),
        ("Okay, fix the login bug.", False),
        ("Thanks for the help.", False),
        ("I'll send it tomorrow.", False),
        ("I\u2019m going home.", False),
        ("We need to talk about the budget.", False),
        ("The plan is to move the", False),
        ("He was not sure...", False),
        ('He said "it works."', False),
        ("To do:\n1. Open the app", False),
        ("The man who lived in the old house walked down the long road to the sea.", False),
        ("", False),
    ],
)
def test_wording_that_could_be_a_question(text, possible):
    assert could_be_question(text) is possible


def test_question_mark_replaces_only_the_period():
    assert as_question("It works now.") == "It works now?"
    assert as_question("Tomorrow at 3 p.m.") == "Tomorrow at 3 p.m.?"


def _voice(start, end, seconds=1.0):
    """A buzzing vowel that glides from one pitch to another."""
    n = int(seconds * 16000)
    level = np.full(n * 2 // 3, float(start))
    pitch = np.concatenate([level, np.geomspace(start, end, n - level.size)])
    phase = 2 * np.pi * np.cumsum(pitch) / 16000
    return (0.3 * sum(np.sin(k * phase) / k for k in range(1, 12))).astype("f4")


@pytest.mark.parametrize("low", [90, 200])
def test_rise_is_measured_at_the_end_of_speech(low):
    def rise(audio, end=None):
        spans = [{"start": 0, "end": end or audio.size}]
        with patch.object(tone, "get_speech_timestamps", return_value=spans):
            return tone.final_rise(audio)

    assert rise(_voice(low, low * 1.4)) == pytest.approx(5.8, abs=1)
    assert rise(_voice(low, low)) == pytest.approx(0, abs=0.5)
    assert rise(_voice(low, low / 1.4)) < 1
    # Holding the key after the question must not hide the rise.
    quiet = np.zeros(32000, dtype="f4")
    assert rise(np.concatenate([_voice(low, low * 1.4), quiet]), 16000) > 4
    noise = np.random.default_rng(0).normal(0, 0.1, 16000).astype("f4")
    assert rise(noise) is None
    with patch.object(tone, "get_speech_timestamps", return_value=[]):
        assert tone.final_rise(noise) is None


def test_limit_fits_the_speaker_or_turns_off():
    limit, caught, mistaken = tuning.choose_rise([5, 6, 7, 5.5], [0.2, 1, 2, None])
    assert (limit, caught, mistaken) == (3.5, 4, 0)
    assert tuning.choose_rise([5, 6, 0.1, 7, 5], [0, 0, 0, 0, 1])[1:] == (4, 0)
    assert tuning.choose_rise([1, 2, 1, 2], [1, 2, 1, 2])[0] is None
    assert tuning.choose_rise([None] * 4, [None] * 4)[0] is None


@pytest.fixture
def settings(tmp_path):
    return Settings(
        dictionary_path=tmp_path / "manual.yml",
        learned_path=tmp_path / "learned.yml",
        snippets_path=tmp_path / "snippets.yml",
        tone_path=tmp_path / "config" / "tone.yml",
        tone_recordings_path=tmp_path / "tone",
        project_vocabulary=False,
    )


def test_saved_limit(settings):
    path = settings.tone_path
    assert tuning.load_rise(path) == tuning.DEFAULT_RISE
    for rise in (2.5, None):
        tuning.save_rise(path, rise)
        assert tuning.load_rise(path) == rise
    for broken in ("rise: high", "rise: -2", "[", "4"):
        path.write_text(broken)
        assert tuning.load_rise(path) == tuning.DEFAULT_RISE


def _tune(settings, answers, clips):
    said = []
    answers = iter(answers)
    clips = iter(clips)
    done = tuning.tune(
        settings.tone_recordings_path,
        settings.tone_path,
        lambda: next(clips),
        16000,
        ask=lambda prompt: next(answers, ""),
        say=said.append,
    )
    return done, said


def test_tuning_session(settings):
    flat, rising = np.zeros(1600, dtype="f4"), np.ones(1600, dtype="f4")
    with patch.object(tuning, "final_rise", side_effect=lambda audio, rate: 5.0 * audio[0]):
        # Miss one, redo one, then finish.
        clips = [None, flat, flat, rising, *[flat, rising] * 9]
        done, said = _tune(settings, ["", "", "r"], clips)
    assert done
    assert "10/10" in said[-2] and "0/10" in said[-2]
    assert 1.5 <= tuning.load_rise(settings.tone_path) < 5
    files = list(settings.tone_recordings_path.iterdir())
    assert len(files) == 20
    assert all(f.stat().st_mode & 0o777 == 0o600 for f in files)


def test_quitting_or_a_flat_voice_never_guesses(settings):
    flat = np.zeros(1600, dtype="f4")
    done, _ = _tune(settings, ["", "q"], [flat] * 2)
    assert not done
    assert not settings.tone_path.exists() and not settings.tone_recordings_path.exists()
    with patch.object(tuning, "final_rise", return_value=0.0):
        done, said = _tune(settings, [], [flat] * 20)
    assert not done
    assert "question tone is off" in said[-1]
    assert tuning.load_rise(settings.tone_path) is None


@pytest.mark.parametrize(
    "heard,rise,typed",
    [
        ("You're coming tomorrow.", 5.0, "You're coming tomorrow?"),
        ("You're coming tomorrow.", 1.0, "You're coming tomorrow."),
        ("You're coming tomorrow.", None, "You're coming tomorrow."),
        ("You're coming tomorrow period.", 5.0, "You're coming tomorrow."),
        ("Send it to Sam.", 5.0, "Send it to Sam."),
        ("You're coming tomorrow press enter.", 5.0, "You're coming tomorrow"),
    ],
)
def test_rising_voice_in_a_dictation(monkeypatch, settings, heard, rise, typed):
    monkeypatch.setenv("NIRI_SOCKET", "test")
    monkeypatch.setattr("whispr_flow.session.focused_window", lambda: Window("1", "Editor"))
    mic = MagicMock()
    mic.stop.return_value = np.zeros(1600, dtype="f4")
    transcriber = MagicMock()
    transcriber.transcribe.return_value = TranscriptionResult(heard, "en")
    session = Session(
        mic,
        lambda: (transcriber, TextProcessor(ollama_model="")),
        MagicMock(),
        16000,
        MagicMock(),
        personalization=Personalization(settings),
    )
    try:
        with patch("whispr_flow.personalization.service.final_rise", return_value=rise):
            session.handle("toggle")
            session.handle("stop")
            session.pending.result(timeout=2)
            session.tick()
        assert session.writer.type_text.call_args.args[0] == typed
    finally:
        session.close()


def test_tone_can_be_turned_off(settings, monkeypatch):
    text = "You're coming tomorrow."
    with patch("whispr_flow.personalization.service.final_rise", return_value=9.0) as measure:
        assert question_mark(settings, text, text, None, 16000).endswith("?")
        tuning.save_rise(settings.tone_path, None)
        assert question_mark(settings, text, text, None, 16000) == text
        measure.assert_called_once()
    monkeypatch.setenv("WHISPR_QUESTION_TONE", "0")
    monkeypatch.setenv("WHISPR_AUTO_FORMAT", "0")
    loaded = load_settings()
    assert not loaded.question_tone and not loaded.auto_format and not loaded.format_terminals
