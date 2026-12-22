"""Tests for text processor."""

from unittest.mock import MagicMock, patch

from whispr_flow.llm.processor import (
    _CASUAL_TONE,
    _FORMAL_TONE,
    _NEUTRAL_TONE,
    ProcessedText,
    TextProcessor,
    _basic_capitalize,
    _detect_tone,
    _llm_over_reduced,
)

# ── Tone detection ─────────────────────────────────────────────


def test_detect_tone_formal_thunderbird():
    assert _detect_tone("Inbox - Mozilla Thunderbird") == _FORMAL_TONE


def test_detect_tone_formal_gmail():
    assert _detect_tone("Gmail - Google Chrome") == _FORMAL_TONE


def test_detect_tone_casual_slack():
    assert _detect_tone("#general - Slack") == _CASUAL_TONE


def test_detect_tone_casual_discord():
    assert _detect_tone("Discord") == _CASUAL_TONE


def test_detect_tone_neutral_terminal():
    assert _detect_tone("zsh - Alacritty") == _NEUTRAL_TONE


def test_detect_tone_neutral_unknown():
    assert _detect_tone("unknown") == _NEUTRAL_TONE


# ── Snippet matching ──────────────────────────────────────────


def _make_processor(**kwargs) -> TextProcessor:
    """Create a processor with a mock Ollama client."""
    proc = TextProcessor.__new__(TextProcessor)
    proc._client = MagicMock()
    proc._model = "test"
    proc._assistant_model = kwargs.get("assistant_model", "")
    proc._replacements = kwargs.get("replacements", {})
    proc._snippets = kwargs.get("snippets", {})
    proc._skip_llm_threshold = kwargs.get("skip_llm_threshold", 4)
    proc._auto_format = proc._format_terminals = False
    proc._keep_alive = "24h"
    return proc


def test_snippet_exact_match():
    proc = _make_processor(snippets={"insert my email": "user@example.com"})
    assert proc._match_snippet("insert my email") == "user@example.com"


def test_snippet_case_insensitive():
    proc = _make_processor(snippets={"insert my email": "user@example.com"})
    assert proc._match_snippet("Insert My Email") == "user@example.com"


def test_snippet_strips_trailing_punctuation():
    proc = _make_processor(snippets={"insert my email": "user@example.com"})
    assert proc._match_snippet("Insert my email.") == "user@example.com"


def test_snippet_no_match():
    proc = _make_processor(snippets={"insert my email": "user@example.com"})
    assert proc._match_snippet("something else entirely") is None


# ── Dictionary replacements ───────────────────────────────────


def test_apply_replacements():
    proc = _make_processor(replacements={"k8s": "Kubernetes", "postgres": "PostgreSQL"})
    result = proc._apply_replacements("deploy to k8s and connect to postgres")
    assert "Kubernetes" in result
    assert "PostgreSQL" in result


def test_apply_replacements_case_insensitive():
    proc = _make_processor(replacements={"api": "API"})
    result = proc._apply_replacements("the api is down")
    assert "API" in result


def test_apply_replacements_empty():
    proc = _make_processor(replacements={})
    assert proc._apply_replacements("hello world") == "hello world"


# ── Press enter detection ─────────────────────────────────────


def test_enter_suffix_pattern():
    from whispr_flow.llm.formatting import _ENTER_SUFFIX

    assert _ENTER_SUFFIX.search("Send this message press enter")
    assert _ENTER_SUFFIX.search("Done press enter.")
    assert not _ENTER_SUFFIX.search("press enter and then continue")


# ── Full process pipeline ─────────────────────────────────────


@patch("whispr_flow.llm.processor.get_active_window_name", return_value="Alacritty")
def test_process_snippet_bypasses_llm(mock_window):
    proc = _make_processor(snippets={"insert my email": "user@example.com"})
    result = proc.process("insert my email")
    assert result == ProcessedText(
        text="user@example.com", press_enter=False, window_name="Alacritty"
    )
    # Ollama should NOT have been called
    proc._client.chat.assert_not_called()


@patch("whispr_flow.llm.processor.get_active_window_name", return_value="Alacritty")
def test_process_with_press_enter(mock_window):
    proc = _make_processor()
    # Parse the explicit key before evaluating the short-phrase threshold.
    result = proc.process("Hello world press enter")
    proc._client.chat.assert_not_called()
    assert result.text == "Hello world"
    assert result.press_enter is True


@patch("whispr_flow.llm.processor.get_active_window_name", return_value="Alacritty")
def test_process_with_replacements(mock_window):
    proc = _make_processor(replacements={"k8s": "Kubernetes"})
    mock_response = MagicMock()
    mock_response.message.content = "Deploy to k8s."
    proc._client.chat.return_value = mock_response

    result = proc.process("deploy to k8s")
    assert "Kubernetes" in result.text
    assert result.press_enter is False


@patch("whispr_flow.llm.processor.get_active_window_name", return_value="Discord")
def test_process_captures_window_name(mock_window):
    proc = _make_processor()
    mock_response = MagicMock()
    mock_response.message.content = "Hey what's up"
    proc._client.chat.return_value = mock_response

    result = proc.process("hey what's up")
    assert result.window_name == "Discord"


# ── Transform (command mode) ──────────────────────────────────


def test_transform_calls_ollama():
    proc = _make_processor()
    mock_response = MagicMock()
    mock_response.message.content = "Concise version."
    proc._client.chat.return_value = mock_response

    result = proc.transform("This is a long verbose sentence.", "make this concise")
    assert result == "Concise version."
    proc._client.chat.assert_called_once()

    # Verify the user message contains both text and instruction
    call_args = proc._client.chat.call_args
    user_msg = call_args[1]["messages"][1]["content"]
    assert "This is a long verbose sentence." in user_msg
    assert "make this concise" in user_msg


def test_transform_returns_original_on_empty_response():
    proc = _make_processor()
    mock_response = MagicMock()
    mock_response.message.content = ""
    proc._client.chat.return_value = mock_response

    result = proc.transform("original text", "rewrite")
    assert result == "original text"


def test_transform_returns_original_on_ollama_error():
    import ollama as ollama_mod

    proc = _make_processor()
    proc._client.chat.side_effect = ollama_mod.ResponseError("model not found")

    result = proc.transform("original text", "rewrite")
    assert result == "original text"


# ── Skip LLM threshold ────────────────────────────────────────


@patch("whispr_flow.llm.processor.get_active_window_name", return_value="Alacritty")
def test_short_phrase_skips_llm(mock_window):
    proc = _make_processor(skip_llm_threshold=4)
    result = proc.process("yes thanks")
    proc._client.chat.assert_not_called()
    assert result.text == "yes thanks"


@patch("whispr_flow.llm.processor.get_active_window_name", return_value="Alacritty")
def test_long_phrase_uses_llm(mock_window):
    proc = _make_processor(skip_llm_threshold=4)
    mock_response = MagicMock()
    mock_response.message.content = "Hello, I love Claude Code."
    proc._client.chat.return_value = mock_response

    result = proc.process("hello I love Claude code")
    proc._client.chat.assert_called_once()
    assert result.text == "Hello, I love Claude Code."


@patch("whispr_flow.llm.processor.get_active_window_name", return_value="Alacritty")
def test_exact_threshold_skips_llm(mock_window):
    proc = _make_processor(skip_llm_threshold=4)
    proc.process("one two three")  # 3 words < 4
    proc._client.chat.assert_not_called()


@patch("whispr_flow.llm.processor.get_active_window_name", return_value="Alacritty")
def test_threshold_zero_always_uses_llm(mock_window):
    proc = _make_processor(skip_llm_threshold=0)
    mock_response = MagicMock()
    mock_response.message.content = "Hi."
    proc._client.chat.return_value = mock_response

    proc.process("hi")
    proc._client.chat.assert_called_once()


@patch("whispr_flow.llm.processor.get_active_window_name", return_value="Alacritty")
def test_short_phrase_still_applies_replacements(mock_window):
    proc = _make_processor(skip_llm_threshold=4, replacements={"k8s": "Kubernetes"})
    result = proc.process("deploy k8s")
    proc._client.chat.assert_not_called()
    assert "Kubernetes" in result.text


# ── LLM over-reduction guard ──────────────────────────────────


def test_over_reduced_true():
    assert _llm_over_reduced("hello hello hello hello Claude", "Claude") is True


def test_over_reduced_false_minor_cleanup():
    assert _llm_over_reduced("um hello there how are you", "Hello there, how are you?") is False


def test_over_reduced_false_equal():
    assert _llm_over_reduced("hello world", "Hello world.") is False


def test_over_reduced_empty_input():
    assert _llm_over_reduced("", "anything") is False


def test_over_reduced_exact_boundary():
    # 4 words input, 2 words output = 50%, should NOT trigger (< 50% required)
    assert _llm_over_reduced("one two three four", "one two") is False
    # 4 words input, 1 word output = 25%, should trigger
    assert _llm_over_reduced("one two three four", "one") is True


# ── Basic capitalize fallback ─────────────────────────────────


def test_basic_capitalize_simple():
    assert _basic_capitalize("hello world") == "Hello world."


def test_basic_capitalize_already_punctuated():
    assert _basic_capitalize("hello world!") == "Hello world!"


def test_basic_capitalize_question():
    assert _basic_capitalize("is this working?") == "Is this working?"


def test_basic_capitalize_empty():
    assert _basic_capitalize("") == ""


def test_basic_capitalize_preserves_rest():
    assert _basic_capitalize("hELLO wORLD") == "HELLO wORLD."


# ── Full pipeline with over-reduction guard ───────────────────


@patch("whispr_flow.llm.processor.get_active_window_name", return_value="Alacritty")
def test_process_rejects_summarized_output(mock_window):
    proc = _make_processor(skip_llm_threshold=0)
    mock_response = MagicMock()
    mock_response.message.content = "Claude"
    proc._client.chat.return_value = mock_response

    result = proc.process("hello hello hello hello Claude")
    # Should have rejected the LLM output and used basic capitalization
    assert "hello" in result.text.lower()
    assert len(result.text.split()) > 1


def test_assistant_and_selection_use_dedicated_local_weights():
    processor = _make_processor(assistant_model="qwen3.5:4b", skip_llm_threshold=2)
    processor._client.chat.return_value.message.content = "Paris"
    assert processor.answer("Capital of France?") == "Paris"
    assert processor.transform("Rome", "Change to Paris") == "Paris"
    processor._client.chat.return_value.message.content = "Where are we?"
    processor.process("Where are we?", window_name="")
    assert [call.kwargs["model"] for call in processor._client.chat.call_args_list] == [
        "qwen3.5:4b",
        "qwen3.5:4b",
        "test",
    ]
    processor._client.show.return_value.modelinfo = {}
    assert processor.answer("Should stay local") == ""
    assert processor._client.chat.call_count == 3


def test_text_edit_template_keeps_dictation_separate_from_instructions():
    processor = _make_processor(skip_llm_threshold=0)
    processor._model = "openwhispr-text-edit:2b"
    processor._client.chat.return_value.message.content = "What is your name?"
    assert processor.process("What is your name?", window_name="").text == "What is your name?"
    messages = processor._client.chat.call_args.kwargs["messages"]
    assert "Never answer" in messages[0]["content"]
    assert messages[1]["content"] == "<transcript>\nWhat is your name?\n</transcript>"
    assert processor.transform("original", "shorten") == "original"
