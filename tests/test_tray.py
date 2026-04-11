"""Tests for system tray icon."""

from unittest.mock import MagicMock

from PIL import Image

from whispr_flow.tray.icon import TrayIcon, TrayState, _create_icon_image

# ── Icon image generation ──────────────────────────────────────


def test_create_icon_image_returns_rgba():
    img = _create_icon_image(TrayState.IDLE)
    assert isinstance(img, Image.Image)
    assert img.mode == "RGBA"
    assert img.size == (64, 64)


def test_create_icon_image_custom_size():
    img = _create_icon_image(TrayState.RECORDING, size=32)
    assert img.size == (32, 32)


def test_all_states_produce_valid_images():
    for state in TrayState:
        img = _create_icon_image(state)
        assert isinstance(img, Image.Image)
        assert img.size == (64, 64)


def test_different_states_produce_different_images():
    idle = _create_icon_image(TrayState.IDLE)
    recording = _create_icon_image(TrayState.RECORDING)
    # Compare pixel data — different fill colors should produce different images
    assert idle.tobytes() != recording.tobytes()


# ── TrayIcon state management ─────────────────────────────────


def test_initial_state_is_idle():
    tray = TrayIcon()
    assert tray.state == TrayState.IDLE


def test_set_state_updates_state():
    tray = TrayIcon()
    tray.set_state(TrayState.RECORDING)
    assert tray.state == TrayState.RECORDING


def test_set_state_updates_icon_when_running():
    tray = TrayIcon()
    tray._icon = MagicMock()
    tray.set_state(TrayState.HANDS_FREE)
    assert tray.state == TrayState.HANDS_FREE
    assert tray._icon.title == "Whispr Flow — Hands-free"


def test_set_state_safe_when_not_running():
    tray = TrayIcon()
    # Should not crash when _icon is None
    tray.set_state(TrayState.PROCESSING)
    assert tray.state == TrayState.PROCESSING


# ── Output method toggle ──────────────────────────────────────


def test_toggle_output_calls_callback():
    callback = MagicMock()
    tray = TrayIcon(output_method="xdotool", on_toggle_output=callback)

    mock_icon = MagicMock()
    mock_item = MagicMock()
    tray._toggle_output(mock_icon, mock_item)

    callback.assert_called_once_with("xclip")


def test_toggle_output_switches_back():
    callback = MagicMock()
    tray = TrayIcon(output_method="xclip", on_toggle_output=callback)

    mock_icon = MagicMock()
    mock_item = MagicMock()
    tray._toggle_output(mock_icon, mock_item)

    callback.assert_called_once_with("xdotool")


def test_toggle_output_no_callback():
    tray = TrayIcon(output_method="xdotool")

    mock_icon = MagicMock()
    mock_item = MagicMock()
    # Should not crash without callback
    tray._toggle_output(mock_icon, mock_item)
    assert tray._output_method == "xclip"


# ── Quit ───────────────────────────────────────────────────────


def test_quit_calls_callback():
    callback = MagicMock()
    tray = TrayIcon(on_quit=callback)

    tray._quit(MagicMock(), MagicMock())
    callback.assert_called_once()


def test_quit_no_callback():
    tray = TrayIcon()
    # Should not crash without callback
    tray._quit(MagicMock(), MagicMock())


# ── set_output_method ──────────────────────────────────────────


def test_set_output_method_updates_value():
    tray = TrayIcon(output_method="xdotool")
    tray.set_output_method("xclip")
    assert tray._output_method == "xclip"


def test_set_output_method_updates_menu_when_running():
    tray = TrayIcon(output_method="xdotool")
    tray._icon = MagicMock()
    tray.set_output_method("xclip")
    tray._icon.update_menu.assert_called_once()


# ── Start / stop ───────────────────────────────────────────────


def test_stop_safe_when_not_started():
    tray = TrayIcon()
    tray.stop()  # Should not crash


def test_stop_calls_icon_stop():
    tray = TrayIcon()
    mock_icon = MagicMock()
    tray._icon = mock_icon
    tray.stop()
    mock_icon.stop.assert_called_once()
    assert tray._icon is None
