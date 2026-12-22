"""Regression coverage for offline cleanup and desktop dictation."""

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch

import httpx
import numpy as np
import pytest

from whispr_flow import control
from whispr_flow.audio.recorder import AudioRecorder
from whispr_flow.llm.processor import ProcessedText, TextProcessor
from whispr_flow.output import wayland
from whispr_flow.output.window import Window, focused_window, get_selected_text
from whispr_flow.output.writer import resolve_method
from whispr_flow.session import Session
from whispr_flow.transcription.whisper import Transcriber, TranscriptionResult, resample
from whispr_flow.tray.icon import TrayState


@pytest.mark.parametrize(
    ("spoken", "expected"),
    [
        ("um, Let's meet Tuesday, no wait Friday.", "Let's meet Friday."),
        ("Um. Let's meet Tuesday. No, Thursday.", "Let's meet Thursday."),
        ("Meet at three fifteen. I mean three twenty.", "Meet at three twenty."),
        ("I'll be there at seven, wait, make that eight.", "I'll be there at eight."),
        ("Meet at 2, actually 3.", "Meet at 3."),
        ("On the fifteenth I mean the sixteenth of March.", "On the sixteenth of March."),
        ("Hey comma Sam exclamation point.", "Hey, Sam!"),
        ("First. New paragraph. Next. New line. Done.", "First.\n\nNext.\nDone."),
        ("New paragraph.", "\n\n"),
        ("Number one, check mail. Number 2, send review.", "1. check mail\n2. send review"),
        ("Rooms 1, 2, and 5.", "Rooms 1, 2, and 5."),
        ("One day, two weeks.", "One day, two weeks."),
        (
            "Shopping list, one milk, two eggs, three apples.",
            "Shopping list:\n1. milk\n2. eggs\n3. apples",
        ),
        ("Tasks. 1. Check mail. 2. Send report.", "Tasks:\n1. Check mail\n2. Send report"),
        ("Bullet point red, bullet point blue", "- red\n- blue"),
        ("I like the trial period.", "I like the trial period."),
        ("Um.", ""),
    ],
)
def test_local_formatting(spoken, expected):
    processor = TextProcessor(ollama_model="")
    assert processor.process(spoken, window_name="").text == expected


def test_replacements_and_snippets_are_literal():
    processor = TextProcessor(
        ollama_model="",
        replacements={"api": "API", "app": r"C:\apps", "api key": "access key", "key": "KEY"},
        snippets={"signature": "Thanks,\nA. press enter"},
    )
    result = processor.process("Insert signature.", window_name="")
    assert result.text == "Thanks,\nA. press enter"
    assert not result.press_enter
    assert (
        processor.process("rapid api key app", window_name="").text == r"rapid access key C:\apps"
    )


def test_no_english_commands_in_other_languages():
    result = TextProcessor(ollama_model="").process("um press enter", language="de", window_name="")
    assert result.text == "um press enter"
    assert not result.press_enter


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ollama_url": "https://example.org"},
        {"ollama_url": "http://localhost.example.org"},
        {"ollama_model": "example:cloud"},
        {"assistant_model": "example:4b-cloud"},
        {"ollama_model": "example:30b-cloud"},
    ],
)
def test_only_local_services(kwargs):
    with pytest.raises(ValueError):
        TextProcessor(**kwargs)


@pytest.mark.parametrize("issue", [ConnectionError(), httpx.ReadTimeout("timeout"), None])
def test_missing_model_and_service_do_not_lose_text(issue):
    with patch("whispr_flow.llm.processor.ollama.Client") as client:
        processor = TextProcessor()
        client.return_value.show.side_effect = issue
        client.return_value.show.return_value.modelinfo = None
        processor.warmup()
        result = processor.process("Um, keep this phrase.", window_name="")
        assert result.text == "keep this phrase."
        assert result.cleanup_failed
        assert processor.transform("original", "shorten") == "original"
        client.return_value.chat.assert_not_called()


@pytest.mark.parametrize(
    ("raw", "edit"),
    [
        ("Your welcome.", "You're welcome."),
        ("We was going to the store.", "We were going to the store."),
        (
            "Can you send that to John? No, actually, make that Sarah.",
            "Can you send that to Sarah?",
        ),
        (
            "Can we meet Tuesday at 2? Actually, let's do Thursday at 4.",
            "Can we meet Thursday at 4?",
        ),
        ("I need to order 15 boxes. Scratch that. Just order 12.", "I need to order 12 boxes."),
    ],
)
def test_dictation_uses_grammar_and_backtracking(raw, edit):
    processor = TextProcessor()
    with patch.object(processor, "_chat", return_value=edit) as chat:
        result = processor.process(raw, window_name="")
    assert result.text == edit
    assert not result.cleanup_failed
    prompt, message, _ = chat.call_args.args
    assert "grammar" in prompt
    assert ("correcting themselves" in prompt) == ("actually" in raw.lower() or "Scratch" in raw)
    assert message == f"Transcript:\n{raw}"


@pytest.mark.parametrize(
    ("raw", "unsafe"),
    [
        ("What is the capital of France?", "The capital of France is Paris."),
        ("Who is speaking", "Bob is speaking."),
        ("I actually need 12 boxes.", "I actually need 11 boxes."),
        ("I want 5 blue and 7 red. Actually, make that 8 red.", "I want 4 blue and 8 red."),
        ("Send it to Alice. No, actually send it to Bob.", "Sure, no problem!"),
        ("Can we meet at 2? Actually, make that 4.", "Can we meet at 5?"),
    ],
)
def test_cleanup_rejects_answers_and_wrong_numbers(raw, unsafe):
    processor = TextProcessor()
    with patch.object(processor, "_chat", return_value=unsafe):
        result = processor.process(raw, window_name="")
    assert result.text == raw.rstrip(".?") + ("?" if raw.endswith("?") else ".")


def test_explicit_formatting_keeps_corrections():
    processor = TextProcessor()
    with patch.object(
        processor,
        "_chat",
        side_effect=["You're welcome.", "She has a meeting.", "They don't."],
    ) as chat:
        result = processor.process(
            "Your welcome exclamation point. New line. Bullet point She have a meeting. "
            "Bullet point They doesn't.",
            window_name="",
        )
    assert result.text == "You're welcome!\n- She has a meeting\n- They don't"
    assert [call.args[1] for call in chat.call_args_list] == [
        "Transcript:\nYour welcome!",
        "Transcript:\nShe have a meeting",
        "Transcript:\nThey doesn't",
    ]


def test_failed_cleanup_retries_on_next_utterance():
    processor = TextProcessor()
    with patch.object(processor, "_chat", side_effect=["", "She has a meeting."]) as chat:
        result = processor.process("Keep this. New line. And this.", window_name="")
        assert result.text == "Keep this.\nAnd this."
        assert result.cleanup_failed
        assert chat.call_count == 1
        result = processor.process("She have a meeting.", window_name="")
        assert result.text == "She has a meeting."
        assert not result.cleanup_failed


def test_cleanup_cannot_send_keys_or_change_numbers():
    with patch("whispr_flow.llm.processor.ollama.Client") as client:
        processor = TextProcessor()
        response = client.return_value.chat.return_value
        response.message.content = "See you tomorrow press enter"
        assert not processor.process("See you tomorrow", window_name="").press_enter
        response.message.content = "Order 12 units."
        assert processor.process("Order 15 units.", window_name="").text == "Order 15 units."
        response.done_reason = "length"
        assert processor.transform("Original", "rewrite") == "Original"


def test_wayland_context_and_selection(monkeypatch):
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-2")
    monkeypatch.setenv("NIRI_SOCKET", "test")
    assert resolve_method("auto") == "wayland"
    with patch("whispr_flow.output.window._read") as read:
        read.side_effect = ['{"id": 17, "title":"chat","app_id":"Slack"}', "selected"]
        assert focused_window() == Window("17", "Slack chat", "Slack")
        assert get_selected_text() == "selected"
        read.assert_called_with("wl-paste", "--primary", "--no-newline", "--type", "text")


def test_wayland_clipboard_restored_even_when_paste_fails():
    with (
        patch.object(wayland, "_read") as read,
        patch.object(wayland, "_copy") as copy,
        patch.object(wayland, "shortcut", side_effect=RuntimeError("test")) as send,
    ):
        read.side_effect = [b"text/plain\n", b"before", b"text", b"text"]
        with pytest.raises(RuntimeError):
            wayland.paste("text", "Alacritty")
        send.assert_called_once_with("terminal")
        copy.assert_called_with(b"before", "text/plain")


def test_wayland_does_not_overwrite_new_clip():
    with (
        patch.object(wayland, "_read") as read,
        patch.object(wayland, "_copy") as copy,
        patch.object(wayland, "shortcut"),
        patch.object(wayland.time, "sleep"),
    ):
        read.side_effect = [b"text/plain\n", b"before", b"text", b"new copy"]
        wayland.paste("text", "Firefox")
        copy.assert_called_once_with(b"text", "text/plain;charset=utf-8")


def test_control_channel(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    assert control.request("status") is None
    with control.listen() as server, ThreadPoolExecutor(1) as pool:
        server.settimeout(2)
        response = pool.submit(control.request, "status")
        assert control.receive(server, "recording") == "status"
        assert response.result() == "recording"
        with pytest.raises(RuntimeError), control.listen():
            pass
    assert control.request("status") is None


def test_mic_error_is_recoverable():
    mic = AudioRecorder()
    with patch("whispr_flow.audio.recorder.sd.InputStream") as stream:
        stream.return_value.start.side_effect = OSError("unavailable")
        with pytest.raises(OSError):
            mic.start()
        stream.return_value.close.assert_called_once()
        assert not mic.is_recording
        stream.return_value.start.side_effect = None
        mic.start()
        assert mic.is_recording
        mic.stop()


def test_hands_free_keeps_capturing_while_processing():
    mic = AudioRecorder(silence_duration=0.02)
    with patch("whispr_flow.audio.recorder.sd.InputStream") as stream:
        mic.start(hands_free=True)
        callback = stream.call_args.kwargs["callback"]
        for level in [0, 1, 0, 2, 0, 3]:
            callback(np.full((320, 1), level, dtype=np.float32), 320, None, None)
        assert mic.next_segment().size == 960
        assert mic.next_segment().max() == 2
        assert mic.stop().max() == 3


def test_resample():
    audio = np.ones(48000, dtype=np.float32)
    result = resample(audio, 48000)
    assert result.dtype == np.float32
    assert len(result) == 16000


def test_cuda_failure_when_iterating_segments_retries_on_cpu():
    with (
        patch("whispr_flow.transcription.whisper._model_path"),
        patch.object(Transcriber, "_load") as load,
    ):
        gpu, cpu = MagicMock(), MagicMock()
        gpu.model.device = "cuda"
        segments = MagicMock()
        segments.__iter__.side_effect = RuntimeError("libcublas.so")
        gpu.transcribe.return_value = (segments, MagicMock())
        cpu.transcribe.return_value = ([MagicMock(text=" Hi")], MagicMock(language="en"))
        load.side_effect = [gpu, cpu]
        t = Transcriber()
        assert t.transcribe(np.ones(16000)) == TranscriptionResult("Hi", "en")
        load.assert_called_with("cpu", "int8")


@pytest.fixture
def session(monkeypatch):
    monkeypatch.setenv("NIRI_SOCKET", "test")
    monkeypatch.setattr("whispr_flow.session.focused_window", lambda: Window("1", "Editor"))
    mic = MagicMock()
    mic.stop.return_value = np.ones(16000)
    mic.next_segment.return_value = None
    transcriber = MagicMock()
    transcriber.transcribe.return_value = TranscriptionResult("Hello", "en")
    session = Session(
        mic, lambda: (transcriber, TextProcessor(ollama_model="")), MagicMock(), 16000, MagicMock()
    )
    yield session
    session.close()


def test_focus_change_keeps_recoverable_text(session, monkeypatch):
    session.handle("toggle")
    session.handle("toggle")
    session.pending.result()
    monkeypatch.setattr("whispr_flow.session.focused_window", lambda: Window("2", "Chat"))
    session.tick()
    session.writer.type_text.assert_not_called()
    session.writer.remember.assert_called_once_with("Hello")
    assert session.state == TrayState.IDLE


def test_failed_cleanup_warns_once_and_still_pastes(session):
    fallback = ProcessedText("Raw words.", False, "", cleanup_failed=True)
    success = ProcessedText("Corrected words.", False, "")
    with patch.object(
        session.models.result()[1], "process", side_effect=[fallback, fallback, success, fallback]
    ):
        for _ in range(4):
            session.handle("hold")
            session.handle("release")
            session.pending.result()
            session.tick()
    assert session.writer.type_text.call_count == 4
    warnings = [
        call for call in session.notify.call_args_list if "correction unavailable" in call.args[0]
    ]
    assert len(warnings) == 2


def test_cancel_after_stop_suppresses_output(session):
    session.handle("hold")
    session.handle("release")
    session.handle("cancel")
    session.tick()
    session.writer.type_text.assert_not_called()
    assert session.state == TrayState.IDLE


def test_missing_selection_never_starts_mic(session):
    with patch("whispr_flow.session.get_selected_text", return_value=""):
        session.handle("command")
        session.recorder.start.assert_not_called()


def test_changed_selection_never_overwritten(session):
    with (
        patch("whispr_flow.session.get_selected_text", side_effect=["first", "second"]),
        patch.object(session.models.result()[1], "transform", return_value="Edited"),
    ):
        session.handle("command")
        session.handle("command")
        session.pending.result()
        session.tick()
        session.writer.type_text.assert_not_called()


def test_hands_free_preserves_tail_and_spacing(session):
    session.recorder.next_segment.return_value = np.ones(16000)
    session.handle("hands-free")
    session.tick()
    session.handle("stop")
    session.pending.result()
    session.tick()
    session.pending.result()
    session.tick()
    assert [call.args[0] for call in session.writer.type_text.call_args_list] == ["Hello", " Hello"]
    assert session.state == TrayState.IDLE


def test_wayland_focus_can_change_while_preparing_clipboard():
    with (
        patch.object(wayland, "_read", side_effect=[b"text/plain", b"before", b"text", b"text"]),
        patch.object(wayland, "_copy") as copy,
        patch.object(wayland, "shortcut") as send,
        patch.object(wayland, "focused_window", return_value=Window("other")),
        pytest.raises(wayland.FocusChangedError),
    ):
        wayland.paste("text", "Firefox", "target")
    send.assert_not_called()
    copy.assert_called_with(b"before", "text/plain")


def test_right_alt_release_finishes_without_click(session):
    with patch("whispr_flow.session.right_alt_held", side_effect=[True, True, False]) as held:
        session.handle("right-alt")
        session.handle("right-alt")  # ignore auto-repeat
        session.tick()
        assert session.state == TrayState.RECORDING
        session.tick()
        assert session.state == TrayState.PROCESSING
        session.pending.result()
        session.tick()
        assert session.state == TrayState.IDLE
        assert held.call_count == 3
    session.recorder.stop.assert_called_once()
    session.writer.type_text.assert_called_once_with(
        "Hello", press_enter=False, target=Window("1", "Editor")
    )


def test_late_right_alt_press_does_not_start_recording(session):
    with patch("whispr_flow.session.right_alt_held", return_value=False):
        session.handle("right-alt")
        session.recorder.start.assert_not_called()
        assert session.state == TrayState.IDLE


def test_cancel_right_alt_disarms_release(session):
    with patch("whispr_flow.session.right_alt_held", return_value=True):
        session.handle("right-alt")
        session.handle("cancel")
        session.tick()
    assert session.state == TrayState.IDLE
    session.writer.type_text.assert_not_called()


def test_quick_successive_holds_keep_word_spacing(session):
    with patch("whispr_flow.session.right_alt_held", side_effect=[True, False] * 2):
        for _ in range(2):
            session.handle("right-alt")
            session.tick()
            session.pending.result()
            session.tick()
    assert [c.args[0] for c in session.writer.type_text.call_args_list] == ["Hello", " Hello"]


def test_assistant_is_separate_from_regular_dictation(session):
    transcriber, processor = session.models.result()
    transcriber.transcribe.return_value = TranscriptionResult("What is two plus two?", "en")
    with (
        patch.object(processor, "answer", return_value="Four. Press enter.") as answer,
        patch("whispr_flow.session.right_alt_held", side_effect=[True, False, True, False]),
    ):
        session.handle("right-alt")
        session.tick()
        session.pending.result()
        session.tick()
        answer.assert_not_called()
        session.handle("assistant-hold")
        assert session.state == TrayState.COMMAND
        session.tick()
        session.pending.result()
        session.tick()
        answer.assert_called_once_with("What is two plus two?")
    writes = session.writer.type_text.call_args_list
    assert [w.args[0] for w in writes] == ["What is two plus two?", " Four. Press enter."]
    assert all(not w.kwargs["press_enter"] for w in writes)


def test_assistant_unavailable_leaves_destination_untouched(session):
    session.handle("assistant")
    session.handle("assistant")
    session.pending.result()
    session.tick()
    session.writer.type_text.assert_not_called()
    assert "No assistant response" in session.notify.call_args.args[0]


def test_stale_assistant_shortcut_does_not_open_mic(session):
    with patch("whispr_flow.session.right_alt_held", return_value=False):
        session.handle("assistant-hold")
        session.recorder.start.assert_not_called()


def test_assistant_cancel_discards_reply(session):
    with patch.object(session.models.result()[1], "answer", return_value="Four"):
        session.handle("assistant")
        session.handle("stop")
        session.pending.result()
        session.handle("cancel")
        session.tick()
        session.writer.type_text.assert_not_called()


@pytest.fixture
def personalized(session, tmp_path):
    from whispr_flow.config.settings import Settings
    from whispr_flow.personalization.service import Personalization

    settings = Settings(
        dictionary_path=tmp_path / "manual.yml",
        learned_path=tmp_path / "learned.yml",
        snippets_path=tmp_path / "snippets.yml",
        project_vocabulary=False,
    )
    session.personalization = Personalization(settings)
    return session


def _record(session, text, mode="toggle"):
    session.models.result()[0].transcribe.return_value = TranscriptionResult(text, "en")
    session.handle(mode)
    session.handle("stop")
    session.pending.result(timeout=2)


def test_teaching_needs_assistant_and_successful_delivery(personalized):
    session = personalized
    service = session.personalization
    phrase = "Remember spelling super base as Supabase."
    _record(session, phrase)
    session.tick()
    assert not service.learned.words()
    session.writer.reset_mock()
    _record(session, phrase, "assistant")
    session.handle("cancel")
    session.tick()
    assert not service.learned.words()
    _record(session, phrase, "assistant")
    session.tick()
    session.writer.type_text.assert_not_called()
    assert service.learned.words() == {"super base": "Supabase"}
    _record(session, "Try super base.")
    session.tick()
    assert session.writer.type_text.call_args.args[0] == "Try Supabase."
    service.settings.dictionary_path.write_text("replacements:\n  super base: SuperBase\n")
    _record(session, "Try super base.")
    session.tick()
    assert session.writer.type_text.call_args.args[0] == "Try SuperBase."


def test_selected_spelling_does_not_replace_selection(personalized):
    with patch("whispr_flow.session.get_selected_text", return_value="TextProcessor"):
        _record(personalized, "Remember this spelling for text processor.", "assistant")
        personalized.tick()
    assert personalized.personalization.learned.words() == {"text processor": "TextProcessor"}
    personalized.writer.type_text.assert_not_called()


@pytest.mark.parametrize("phrase", ["Insert clipboard.", "Just a thought."])
def test_changed_field_stops_paste_before_expansion(personalized, phrase):
    session = personalized
    reader = MagicMock()
    reader.snapshot = {"before": "Before", "after": "", "start": 6, "end": 6}
    reader.unchanged.return_value = False
    with (
        patch("whispr_flow.personalization.snippets.clipboard") as clip,
        patch("whispr_flow.session.focused_window", return_value=Window("1", "Editor", pid=7)),
        patch("whispr_flow.personalization.service.Field", return_value=reader),
    ):
        _record(session, phrase)
        session.target.capture.reader.result(timeout=2)
        session.tick()
        clip.assert_not_called()
    session.writer.type_text.assert_not_called()
    if phrase.startswith("Insert"):
        session.writer.remember.assert_not_called()
    else:
        session.writer.remember.assert_called_once_with(phrase)
    assert session.personalization.active is None


def test_clipboard_snippet_read_only_on_delivery(personalized):
    with patch(
        "whispr_flow.personalization.snippets.clipboard", return_value="Hi. Press enter."
    ) as clip:
        _record(personalized, "Insert clipboard.")
        personalized.handle("cancel")
        personalized.tick()
        clip.assert_not_called()
        _record(personalized, "Insert clipboard.")
        clip.assert_not_called()
        personalized.tick()
        clip.assert_called_once()
    personalized.writer.type_text.assert_called_once_with(
        "Hi. Press enter.", press_enter=False, target=Window("1", "Editor")
    )


def test_unset_snippet_skips_paste(personalized):
    personalized.personalization.settings.snippets_path.write_text(
        'snippets:\n  my email: "{{email}}"\n'
    )
    _record(personalized, "My email.")
    personalized.tick()
    personalized.writer.type_text.assert_not_called()
    assert "unavailable" in personalized.notify.call_args.args[0]
    assert personalized.personalization.active is None
