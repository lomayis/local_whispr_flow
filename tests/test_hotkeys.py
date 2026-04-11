"""Tests for hotkey manager."""

from whispr_flow.hotkeys.manager import HotkeyManager


def test_register_and_stop_without_start():
    mgr = HotkeyManager()
    mgr.register("<ctrl>+a", lambda: None)
    mgr.stop()  # Should not crash


def test_start_without_registrations():
    mgr = HotkeyManager()
    mgr.start()  # Should be a no-op
    assert mgr._listener is None
