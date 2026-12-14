"""Tests for active window detection and X11 selection utilities."""

from unittest.mock import patch

import pytest

from whispr_flow.output.window import get_active_window_name, get_selected_text


@pytest.fixture(autouse=True)
def desktop(monkeypatch):
    monkeypatch.delenv("NIRI_SOCKET", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setenv("XDG_SESSION_TYPE", "x11")


# ── get_active_window_name ─────────────────────────────────────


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


# ── get_selected_text ──────────────────────────────────────────


@patch("whispr_flow.output.window.subprocess.run")
def test_selected_text_returns_content(mock_run):
    mock_run.return_value.returncode = 0
    mock_run.return_value.stdout = "highlighted text"
    assert get_selected_text() == "highlighted text"


@patch("whispr_flow.output.window.subprocess.run", side_effect=FileNotFoundError)
def test_selected_text_returns_empty_when_xclip_missing(mock_run):
    assert get_selected_text() == ""


@patch("whispr_flow.output.window.subprocess.run")
def test_selected_text_returns_empty_on_failure(mock_run):
    mock_run.return_value.returncode = 1
    mock_run.return_value.stdout = ""
    assert get_selected_text() == ""
