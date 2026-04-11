"""Tests for active window detection."""

from unittest.mock import patch

from whispr_flow.output.window import get_active_window_name


@patch("whispr_flow.output.window.subprocess.run")
def test_returns_window_name(mock_run):
    mock_run.return_value.returncode = 0
    mock_run.return_value.stdout = "Alacritty\n"
    assert get_active_window_name() == "Alacritty"


@patch("whispr_flow.output.window.subprocess.run", side_effect=FileNotFoundError)
def test_returns_unknown_when_xdotool_missing(mock_run):
    assert get_active_window_name() == "unknown"


@patch("whispr_flow.output.window.subprocess.run")
def test_returns_unknown_on_failure(mock_run):
    mock_run.return_value.returncode = 1
    mock_run.return_value.stdout = ""
    assert get_active_window_name() == "unknown"
