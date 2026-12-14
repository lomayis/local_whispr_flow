"""Tests for output writer."""

from unittest.mock import call, patch

from whispr_flow.output.writer import OutputWriter

# ── State ──────────────────────────────────────────────────────


def test_initial_last_output_is_none():
    writer = OutputWriter()
    assert writer.last_output is None


def test_last_output_updated_after_type():
    writer = OutputWriter()
    with patch("whispr_flow.output.writer.subprocess.run"):
        writer.type_text("hello world")
    assert writer.last_output == "hello world"


def test_empty_text_does_nothing():
    writer = OutputWriter()
    with patch("whispr_flow.output.writer.subprocess.run") as mock_run:
        writer.type_text("")
    mock_run.assert_not_called()
    assert writer.last_output is None


# ── xdotool typing ────────────────────────────────────────────


@patch("whispr_flow.output.writer.subprocess.run")
def test_xdotool_type_simple(mock_run):
    writer = OutputWriter(method="xdotool", typing_delay_ms=12)
    writer.type_text("hello")

    mock_run.assert_called_once_with(
        ["xdotool", "type", "--clearmodifiers", "--delay", "12", "--", "hello"],
        check=True,
        timeout=30,
    )


@patch("whispr_flow.output.writer.subprocess.run")
def test_xdotool_type_with_newlines(mock_run):
    writer = OutputWriter(method="xdotool", typing_delay_ms=10)
    writer.type_text("line one\nline two")

    assert mock_run.call_count == 3  # type, Return, type
    # First line typed
    assert mock_run.call_args_list[0] == call(
        ["xdotool", "type", "--clearmodifiers", "--delay", "10", "--", "line one"],
        check=True,
        timeout=30,
    )
    # Return key sent
    assert mock_run.call_args_list[1] == call(
        ["xdotool", "key", "--clearmodifiers", "Return"],
        check=True,
        timeout=5,
    )
    # Second line typed
    assert mock_run.call_args_list[2] == call(
        ["xdotool", "type", "--clearmodifiers", "--delay", "10", "--", "line two"],
        check=True,
        timeout=30,
    )


@patch("whispr_flow.output.writer.subprocess.run")
def test_xdotool_press_enter(mock_run):
    writer = OutputWriter(method="xdotool")
    writer.type_text("done", press_enter=True)

    # Should be: type "done", then key Return
    assert mock_run.call_count == 2
    assert mock_run.call_args_list[1] == call(
        ["xdotool", "key", "--clearmodifiers", "Return"],
        check=True,
        timeout=5,
    )


@patch("whispr_flow.output.writer.subprocess.run")
def test_xdotool_unicode(mock_run):
    writer = OutputWriter(method="xdotool")
    writer.type_text("héllo wörld")

    mock_run.assert_called_once_with(
        ["xdotool", "type", "--clearmodifiers", "--delay", "12", "--", "héllo wörld"],
        check=True,
        timeout=30,
    )


@patch("whispr_flow.output.writer.subprocess.run")
def test_xdotool_quotes(mock_run):
    writer = OutputWriter(method="xdotool")
    writer.type_text('He said "hello"')

    mock_run.assert_called_once_with(
        ["xdotool", "type", "--clearmodifiers", "--delay", "12", "--", 'He said "hello"'],
        check=True,
        timeout=30,
    )


# ── ydotool typing ────────────────────────────────────────────


@patch("whispr_flow.output.writer.subprocess.run")
def test_ydotool_type_simple(mock_run):
    writer = OutputWriter(method="ydotool", typing_delay_ms=12)
    writer.type_text("hello")

    mock_run.assert_called_once_with(
        ["ydotool", "type", "--escape", "0", "--key-delay", "12", "--", "hello"],
        check=True,
        timeout=30,
    )


@patch("whispr_flow.output.writer.subprocess.run")
def test_ydotool_type_with_newlines(mock_run):
    writer = OutputWriter(method="ydotool", typing_delay_ms=10)
    writer.type_text("line one\nline two")

    assert mock_run.call_count == 3  # type, Enter, type
    assert mock_run.call_args_list[0] == call(
        ["ydotool", "type", "--escape", "0", "--key-delay", "10", "--", "line one"],
        check=True,
        timeout=30,
    )
    assert mock_run.call_args_list[1] == call(
        ["ydotool", "key", "28:1", "28:0"],
        check=True,
        timeout=5,
    )
    assert mock_run.call_args_list[2] == call(
        ["ydotool", "type", "--escape", "0", "--key-delay", "10", "--", "line two"],
        check=True,
        timeout=30,
    )


@patch("whispr_flow.output.writer.subprocess.run")
def test_ydotool_press_enter(mock_run):
    writer = OutputWriter(method="ydotool")
    writer.type_text("done", press_enter=True)

    assert mock_run.call_count == 2
    assert mock_run.call_args_list[1] == call(
        ["ydotool", "key", "28:1", "28:0"],
        check=True,
        timeout=5,
    )


# ── xclip pasting ─────────────────────────────────────────────


@patch("whispr_flow.output.writer.time.sleep")
@patch("whispr_flow.output.writer.subprocess.run")
def test_xclip_paste(mock_run, mock_sleep):
    # Mock get_clipboard to return old content
    mock_run.return_value.returncode = 0
    mock_run.return_value.stdout = b"old clipboard"

    writer = OutputWriter(method="xclip")
    writer.type_text("new text")

    calls = mock_run.call_args_list
    # 1. Read old clipboard (xclip -o)
    assert calls[0] == call(
        ["xclip", "-selection", "clipboard", "-o"],
        capture_output=True,
        timeout=5,
    )
    # 2. Set new clipboard
    assert calls[1] == call(
        ["xclip", "-selection", "clipboard"],
        input=b"new text",
        check=True,
        timeout=5,
    )
    # 3. Ctrl+V
    assert calls[2] == call(
        ["xdotool", "key", "--clearmodifiers", "ctrl+v"],
        check=True,
        timeout=5,
    )
    # 4. Restore old clipboard
    assert calls[3] == call(
        ["xclip", "-selection", "clipboard"],
        input=b"old clipboard",
        check=True,
        timeout=5,
    )


@patch("whispr_flow.output.writer.time.sleep")
@patch("whispr_flow.output.writer.subprocess.run")
def test_xclip_paste_no_previous_clipboard(mock_run, mock_sleep):
    # xclip -o fails (empty clipboard)
    mock_run.return_value.returncode = 1
    mock_run.return_value.stdout = b""

    writer = OutputWriter(method="xclip")
    writer.type_text("text")

    calls = mock_run.call_args_list
    # Should NOT try to restore clipboard (only 3 calls: read, set, paste)
    assert len(calls) == 3


# ── paste_last ─────────────────────────────────────────────────


@patch("whispr_flow.output.writer.subprocess.run")
def test_paste_last_with_content(mock_run):
    writer = OutputWriter(method="xdotool")
    writer.type_text("first output")
    mock_run.reset_mock()

    writer.paste_last()
    # Should re-type "first output"
    mock_run.assert_called_once_with(
        ["xdotool", "type", "--clearmodifiers", "--delay", "12", "--", "first output"],
        check=True,
        timeout=30,
    )


@patch("whispr_flow.output.writer.subprocess.run")
def test_paste_last_no_content(mock_run):
    writer = OutputWriter(method="xdotool")
    writer.paste_last()
    mock_run.assert_not_called()
