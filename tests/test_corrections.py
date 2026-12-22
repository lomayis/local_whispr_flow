"""Restore misheard names from context, and learn from explicitly fixed dictations."""

import json
import wave
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from whispr_flow.config.settings import Settings, load_settings
from whispr_flow.llm.processor import TextProcessor
from whispr_flow.output.window import Window
from whispr_flow.personalization import names
from whispr_flow.personalization.context import Context
from whispr_flow.personalization.corrections import Dictation, save_example
from whispr_flow.personalization.learning import LearnedWords
from whispr_flow.personalization.service import Personalization, vocabulary
from whispr_flow.session import Session
from whispr_flow.transcription.whisper import TranscriptionResult

NAMES = {"Claude Code": ("cloud code",), "Claude": ("cloud",), "Supabase": (), "Qwen": ()}


@pytest.fixture
def settings(tmp_path):
    return Settings(
        dictionary_path=tmp_path / "manual.yml",
        learned_path=tmp_path / "learned.yml",
        snippets_path=tmp_path / "snippets.yml",
        corrections_path=tmp_path / "corrections",
        project_vocabulary=False,
        save_corrections=True,
    )


@pytest.mark.parametrize(
    "heard,written,alike",
    [
        ("cloud", "Claude", True),
        ("cooda", "CUDA", True),
        ("sequel", "SQL", True),
        ("post gress q l", "PostgreSQL", True),
        ("zoey", "Zo\u00eb", True),
        ("can", "Qwen", False),
        ("good", "CUDA", False),
        ("", "Claude", False),
    ],
)
def test_sounds_alike(heard, written, alike):
    assert names.sounds_alike(heard, written) is alike


def test_collect_leaves_out_private_or_long_values():
    found = names.collect(
        [
            ("my mail", "sam@example.com"),
            ("site", "https://example.com"),
            ("card", "Card 12345678"),
            ("intro", "A long sentence that is not a name"),
            ("cloud", "Claude"),
            ("Claude", "Claude"),
            ("clawed", "Claude"),
        ]
    )
    assert found == {"Claude": ("cloud", "clawed")}


def test_only_relevant_names_reach_the_model():
    processor = TextProcessor()
    context = Context(names=NAMES)
    with patch.object(processor, "_chat", return_value="Ask Claude to look.") as chat:
        result = processor.process("ask cloud to look", window_name="", context=context)
        assert result.text == "Ask Claude to look."
        prompt = chat.call_args.args[0]
        assert "- Claude (heard as cloud)" in prompt
        assert "Supabase" not in prompt
        chat.return_value = "Lunch is ready now."
        processor.process("lunch is ready now", window_name="", context=context)
        assert "Names this speaker uses" not in chat.call_args.args[0]


def test_made_up_name_is_edited_again_without_the_list():
    processor = TextProcessor()
    with patch.object(
        processor, "_chat", side_effect=["Ask Claude about Qwen.", "Ask Cloud about lunch."]
    ) as chat:
        result = processor.process(
            "ask cloud about lunch", window_name="", context=Context(names=NAMES)
        )
        # Qwen was not offered, so only offered names are checked for a source.
        assert chat.call_count == 1
        assert result.text == "Ask Claude about Qwen."
    assert names.restored("ask about lunch", "Ask Claude about lunch.", NAMES) is None
    with (
        patch.object(names, "relevant", return_value=NAMES),
        patch.object(
            processor, "_chat", side_effect=["Ask Qwen about lunch.", "Ask about lunch."]
        ) as chat,
    ):
        result = processor.process("ask about lunch", window_name="", context=Context(names=NAMES))
        assert result.text == "Ask about lunch."
        assert "Names this speaker uses" not in chat.call_args.args[0]


def test_whole_phrase_can_become_a_name():
    processor = TextProcessor()
    with patch.object(processor, "_chat", return_value="Supabase."):
        result = processor.process("super base", window_name="", context=Context(names=NAMES))
    assert result.text == "Supabase."
    assert names.restored("open cloud code", "Open Claude Code.", NAMES) == "open Claude Code"


@pytest.mark.parametrize(
    "inserted,corrected,found",
    [
        ("Ask cloud to look.", "Ask Claude to look.", [("cloud", "Claude")]),
        ("Open Cloud Code now.", "Open Claude Code now.", [("cloud code", "Claude Code")]),
        (
            "Use super base and versel.",
            "Use Supabase and Vercel.",
            [("super base", "Supabase"), ("versel", "Vercel")],
        ),
        ("Try next JS.", "Try Next.js.", [("next js", "Next.js")]),
        ("Restart niri.", "Restart Niri.", [("niri", "Niri")]),
        ("Ask Zoey now.", "Ask Zo\u00eb now.", [("zoey", "Zo\u00eb")]),
        # Grammar, rewrites, numbers, weekdays and ambiguous sentence starts are not names.
        ("I like there house.", "I like their house.", []),
        ("Affect is a word.", "Effect is a word.", []),
        ("Maybe ill go.", "Maybe I'll go.", []),
        ("Call me at 5.", "Call me at 6.", []),
        ("See you monday.", "See you Monday.", []),
        ("Ask Bob to look.", "Ask Claude to look.", []),
        ("Mail cloud@example.com.", "Mail Claude@example.com.", []),
        ("Hello.", "Hello there Claude.", []),
    ],
)
def test_names_found_in_a_fix(inserted, corrected, found):
    assert names.fixed_names(inserted, corrected) == found


def test_known_name_is_learned_at_a_sentence_start():
    edit = "Cloud, please look.", "Claude, please look."
    assert names.fixed_names(*edit) == []
    assert names.fixed_names(*edit, known=NAMES) == [("cloud", "Claude")]


def test_learned_names_are_hints_not_replacements(settings):
    store = LearnedWords(settings.learned_path)
    store.save("super base", "Supabase")
    assert store.add_names([("cloud", "Claude"), ("niri", "Niri")]) == 2
    assert store.add_names([("cloud", "Claude"), ("clawed", "Claude")]) == 1
    assert settings.learned_path.stat().st_mode & 0o777 == 0o600
    context = vocabulary(settings)
    assert context.names["Claude"] == ("cloud", "clawed")
    assert context.names["Supabase"] == ("super base",)
    assert context.correct("A cloud over super base.") == "A cloud over Supabase."
    assert store.save("cloud", None)
    assert vocabulary(settings).names["Claude"] == ("clawed",)
    assert store.save("claude", None)
    assert "Claude" not in vocabulary(settings).names
    assert not store.save("claude", None)


def test_saved_example_is_private_and_complete(tmp_path):
    folder = tmp_path / "data" / "corrections"
    audio = np.array([0, 0.5, -1, 2], dtype="f4")
    dictation = Dictation("ask cloud", "Ask Cloud.", audio, "Ask Claude.")
    path = save_example(folder, dictation, 16000, {"speech_model": "test"})
    save_example(folder, dictation, 16000, {"speech_model": "test"})
    files = sorted(folder.iterdir())
    assert [f.suffix for f in files] == [".json", ".wav"]
    assert folder.stat().st_mode & 0o777 == 0o700
    assert all(f.stat().st_mode & 0o777 == 0o600 for f in files)
    data = json.loads(path.read_text())
    assert (data["heard"], data["inserted"], data["corrected"]) == (
        "ask cloud",
        "Ask Cloud.",
        "Ask Claude.",
    )
    with wave.open(str(folder / data["audio"])) as wav:
        assert (wav.getframerate(), wav.getnchannels(), wav.getnframes()) == (16000, 1, 4)
        assert np.frombuffer(wav.readframes(4), "<i2").tolist() == [0, 16383, -32767, 32767]
    assert "ask cloud" not in repr(dictation).lower()


class FakeWindow:
    """Stand in for the GTK window, answering with whatever the test sets."""

    def __init__(self):
        self.reply = None
        self.shown = []
        self.is_open = self.done = False

    def open(self, text, note):
        self.shown.append((text, note))
        self.is_open = True

    def answer(self, reply):
        self.reply, self.done = reply, True

    def result(self):
        self.is_open = self.done = False
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply

    def close(self):
        pass


@pytest.fixture
def make_session(monkeypatch, settings):
    monkeypatch.setenv("NIRI_SOCKET", "test")
    window = Window("1", "Alacritty")
    monkeypatch.setattr("whispr_flow.session.focused_window", lambda: window)
    opened = []

    def make(settings=settings):
        mic = MagicMock()
        mic.stop.return_value = np.zeros(1600, dtype="f4")
        mic.next_segment.return_value = None
        transcriber = MagicMock(engine="test-engine")
        session = Session(
            mic,
            lambda: (transcriber, TextProcessor(ollama_model="")),
            MagicMock(),
            16000,
            MagicMock(),
            personalization=Personalization(settings),
        )
        session.fixer.close()
        session.fixer = FakeWindow()
        opened.append(session)
        return session

    yield make
    for session in opened:
        session.close()


def _dictate(session, text, mode="toggle"):
    session.models.result()[0].transcribe.return_value = TranscriptionResult(text, "en")
    session.handle(mode)
    session.handle("stop")
    session.pending.result(timeout=2)
    session.tick()


def _fix(session, reply):
    session.handle("fix")
    session.fixer.answer(reply)
    session.tick()
    return session.notify.call_args.args[0]


def test_fix_saves_learns_and_updates_paste_last(make_session, settings):
    session = make_session()
    _dictate(session, "Ask cloud to look.")
    assert not settings.corrections_path.exists()  # Nothing is saved without a fix.
    message = _fix(session, "Ask Claude to look.\n")
    assert message.startswith("Correction saved. Learned 1 name.")
    assert "Claude" not in message
    assert "Saves this recording" in session.fixer.shown[0][1]
    session.writer.remember.assert_called_with("Ask Claude to look.")
    assert vocabulary(settings).names["Claude"] == ("cloud",)
    # Fixing it again starts from the corrected text and replaces the same example.
    _fix(session, "Ask Claude to look now.")
    assert session.fixer.shown[1][0] == "Ask Claude to look."
    (example,) = settings.corrections_path.glob("*.json")
    data = json.loads(example.read_text())
    assert data["corrected"] == "Ask Claude to look now."
    assert data["heard"] == data["inserted"] == "Ask cloud to look."
    assert data["speech_model"] == "test-engine"


@pytest.mark.parametrize("reply", [None, "Ask cloud to look.", "  ", OSError()])
def test_cancelled_or_unchanged_fix_saves_nothing(make_session, settings, reply):
    session = make_session()
    _dictate(session, "Ask cloud to look.")
    _fix(session, reply)
    assert not settings.corrections_path.exists()
    assert not settings.learned_path.exists()
    session.writer.remember.assert_not_called()


def test_recording_is_not_kept_unless_saving_is_on(make_session, tmp_path):
    assert Settings().save_corrections is False
    off = Settings(
        dictionary_path=tmp_path / "manual.yml",
        learned_path=tmp_path / "learned.yml",
        snippets_path=tmp_path / "snippets.yml",
        corrections_path=tmp_path / "corrections",
        project_vocabulary=False,
    )
    session = make_session(off)
    _dictate(session, "Ask cloud to look.")
    assert session._last.audio is None
    assert "Learned 1 name" in _fix(session, "Ask Claude to look.")
    assert "not saved" in session.fixer.shown[0][1]
    assert not off.corrections_path.exists()


def test_snippets_and_private_windows_are_never_kept(make_session, settings, monkeypatch):
    settings.snippets_path.write_text("snippets:\n  my email: sam@example.com\n")
    session = make_session()
    _dictate(session, "Ask cloud to look.")
    _dictate(session, "Send it to insert my email.")
    session.handle("fix")
    assert session.notify.call_args.args[0] == "No dictation to fix"
    monkeypatch.setattr(
        "whispr_flow.session.focused_window", lambda: Window("1", "Bitwarden password")
    )
    _dictate(session, "Ask cloud to look.")
    session.handle("fix")
    assert session.notify.call_args.args[0] == "No dictation to fix"
    assert not session.fixer.shown


def test_fix_waits_for_dictation_and_keeps_its_own_target(make_session, settings):
    session = make_session()
    _dictate(session, "Ask cloud to look.")
    session.handle("toggle")
    session.handle("fix")
    assert "Finish dictating" in session.notify.call_args.args[0]
    session.handle("cancel")
    session.handle("fix")
    session.handle("fix")
    assert "already open" in session.notify.call_args.args[0]
    _dictate(session, "Another one.")
    session.fixer.answer("Ask Claude to look.")
    session.tick()
    (example,) = settings.corrections_path.glob("*.json")
    assert json.loads(example.read_text())["heard"] == "Ask cloud to look."
    assert session._last.inserted == "Another one."


def test_correction_settings(monkeypatch, tmp_path):
    monkeypatch.setenv("WHISPR_SAVE_CORRECTIONS", "1")
    monkeypatch.setenv("WHISPR_CORRECTIONS_PATH", str(tmp_path))
    loaded = load_settings()
    assert loaded.save_corrections and loaded.corrections_path == tmp_path
