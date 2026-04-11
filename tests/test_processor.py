"""Tests for text processor."""

from unittest.mock import MagicMock, patch

from whispr_flow.llm.processor import (
    _CASUAL_TONE,
    _FORMAL_TONE,
    _NEUTRAL_TONE,
    ProcessedText,
    TextProcessor,
    _detect_tone,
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
    proc._replacements = kwargs.get("replacements", {})
    proc._snippets = kwargs.get("snippets", {})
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
    from whispr_flow.llm.processor import _ENTER_SUFFIX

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
    # Mock Ollama to return text with "press enter"
    mock_response = MagicMock()
    mock_response.message.content = "Hello world press enter"
    proc._client.chat.return_value = mock_response

    result = proc.process("hello world press enter")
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
