"""Tests for hotkey manager."""

import time
from unittest.mock import MagicMock

from pynput import keyboard

from whispr_flow.hotkeys.manager import (
    HotkeyManager,
    _HoldBinding,
    _HotkeyBinding,
    _normalize_key,
    parse_hotkey,
    parse_raw_key,
)

# ── parse_hotkey ───────────────────────────────────────────────


def test_parse_ctrl_alt_space():
    keys = parse_hotkey("<ctrl>+<alt>+space")
    assert keyboard.Key.ctrl in keys
    assert keyboard.Key.alt in keys
    assert keyboard.Key.space in keys
    assert len(keys) == 3


def test_parse_single_char():
    keys = parse_hotkey("<ctrl>+c")
    assert keyboard.Key.ctrl in keys
    assert keyboard.KeyCode.from_char("c") in keys


def test_parse_case_insensitive():
    keys = parse_hotkey("<Ctrl>+<Alt>+<Space>")
    assert keyboard.Key.ctrl in keys
    assert keyboard.Key.alt in keys
    assert keyboard.Key.space in keys


# ── _normalize_key ─────────────────────────────────────────────


def test_normalize_ctrl_l():
    assert _normalize_key(keyboard.Key.ctrl_l) == keyboard.Key.ctrl


def test_normalize_ctrl_r():
    assert _normalize_key(keyboard.Key.ctrl_r) == keyboard.Key.ctrl


def test_normalize_alt_l():
    assert _normalize_key(keyboard.Key.alt_l) == keyboard.Key.alt


def test_normalize_regular_key():
    key = keyboard.KeyCode.from_char("a")
    assert _normalize_key(key) == key


def test_normalize_non_modifier_special_key():
    assert _normalize_key(keyboard.Key.space) == keyboard.Key.space


# ── _HotkeyBinding ────────────────────────────────────────────


def test_binding_single_press_no_double_tap():
    cb = MagicMock()
    binding = _HotkeyBinding(
        keys=frozenset([keyboard.Key.space]),
        on_press=cb,
        on_double_tap=None,
    )
    binding.trigger()
    # No double-tap registered — fires immediately
    cb.assert_called_once()


def test_binding_double_tap_detected():
    single_cb = MagicMock()
    double_cb = MagicMock()
    binding = _HotkeyBinding(
        keys=frozenset([keyboard.Key.space]),
        on_press=single_cb,
        on_double_tap=double_cb,
        double_tap_interval=0.5,
    )
    binding.trigger()  # First tap — starts timer
    binding.trigger()  # Second tap within interval — double tap

    double_cb.assert_called_once()
    single_cb.assert_not_called()


def test_binding_single_press_after_interval():
    single_cb = MagicMock()
    double_cb = MagicMock()
    binding = _HotkeyBinding(
        keys=frozenset([keyboard.Key.space]),
        on_press=single_cb,
        on_double_tap=double_cb,
        double_tap_interval=0.05,
    )
    binding.trigger()
    # Wait past the double-tap interval for single-press timer to fire
    time.sleep(0.1)

    single_cb.assert_called_once()
    double_cb.assert_not_called()


# ── HotkeyManager ─────────────────────────────────────────────


def test_register_and_stop_without_start():
    mgr = HotkeyManager()
    mgr.register("<ctrl>+a", lambda: None)
    mgr.stop()  # Should not crash


def test_start_without_registrations():
    mgr = HotkeyManager()
    mgr.start()
    assert mgr._listener is None


def test_register_with_double_tap():
    single_cb = MagicMock()
    double_cb = MagicMock()
    mgr = HotkeyManager(double_tap_interval=0.3)
    mgr.register("<ctrl>+<alt>+space", single_cb, on_double_tap=double_cb)
    assert len(mgr._bindings) == 1
    assert mgr._bindings[0].on_double_tap is double_cb


def test_on_press_tracks_keys():
    mgr = HotkeyManager()
    mgr.register("<ctrl>+a", lambda: None)
    mgr._on_press(keyboard.Key.ctrl_l)
    assert keyboard.Key.ctrl in mgr._pressed_keys


def test_on_release_removes_keys():
    mgr = HotkeyManager()
    mgr.register("<ctrl>+a", lambda: None)
    mgr._on_press(keyboard.Key.ctrl_l)
    mgr._on_release(keyboard.Key.ctrl_l)
    assert keyboard.Key.ctrl not in mgr._pressed_keys


def test_combo_triggers_callback():
    cb = MagicMock()
    mgr = HotkeyManager()
    mgr.register("<ctrl>+a", cb)

    mgr._on_press(keyboard.Key.ctrl_l)
    mgr._on_press(keyboard.KeyCode.from_char("a"))

    cb.assert_called_once()


def test_combo_does_not_retrigger_while_held():
    cb = MagicMock()
    mgr = HotkeyManager()
    mgr.register("<ctrl>+a", cb)

    mgr._on_press(keyboard.Key.ctrl_l)
    mgr._on_press(keyboard.KeyCode.from_char("a"))
    # Simulate key repeat (press again without release)
    mgr._on_press(keyboard.KeyCode.from_char("a"))

    cb.assert_called_once()


def test_combo_retriggers_after_release():
    cb = MagicMock()
    mgr = HotkeyManager()
    mgr.register("<ctrl>+a", cb)

    mgr._on_press(keyboard.Key.ctrl_l)
    mgr._on_press(keyboard.KeyCode.from_char("a"))
    mgr._on_release(keyboard.KeyCode.from_char("a"))
    mgr._on_press(keyboard.KeyCode.from_char("a"))

    assert cb.call_count == 2


def test_none_key_ignored():
    mgr = HotkeyManager()
    mgr.register("<ctrl>+a", lambda: None)
    mgr._on_press(None)  # Should not crash
    mgr._on_release(None)


# ── parse_raw_key ──────────────────────────────────────────────


def test_parse_raw_key_alt_r():
    assert parse_raw_key("alt_r") == keyboard.Key.alt_r


def test_parse_raw_key_alt_l():
    assert parse_raw_key("alt_l") == keyboard.Key.alt_l


def test_parse_raw_key_regular():
    assert parse_raw_key("space") == keyboard.Key.space


# ── _HoldBinding ──────────────────────────────────────────────


def test_hold_binding_press_and_release():
    on_press = MagicMock()
    on_release = MagicMock()
    hold = _HoldBinding(keyboard.Key.alt_r, on_press, on_release)

    hold.handle_press(keyboard.Key.alt_r)
    on_press.assert_called_once()

    hold.handle_release(keyboard.Key.alt_r)
    on_release.assert_called_once()


def test_hold_binding_ignores_wrong_key():
    on_press = MagicMock()
    on_release = MagicMock()
    hold = _HoldBinding(keyboard.Key.alt_r, on_press, on_release)

    hold.handle_press(keyboard.Key.alt_l)
    on_press.assert_not_called()

    hold.handle_release(keyboard.Key.alt_l)
    on_release.assert_not_called()


def test_hold_binding_no_repeat():
    on_press = MagicMock()
    on_release = MagicMock()
    hold = _HoldBinding(keyboard.Key.alt_r, on_press, on_release)

    hold.handle_press(keyboard.Key.alt_r)
    hold.handle_press(keyboard.Key.alt_r)  # Key repeat
    on_press.assert_called_once()


def test_hold_binding_release_without_press():
    on_press = MagicMock()
    on_release = MagicMock()
    hold = _HoldBinding(keyboard.Key.alt_r, on_press, on_release)

    hold.handle_release(keyboard.Key.alt_r)
    on_release.assert_not_called()


# ── HotkeyManager hold registration ───────────────────────────


def test_register_hold_and_fire():
    on_press = MagicMock()
    on_release = MagicMock()
    mgr = HotkeyManager()
    mgr.register_hold("alt_r", on_press, on_release)

    mgr._on_press(keyboard.Key.alt_r)
    on_press.assert_called_once()

    mgr._on_release(keyboard.Key.alt_r)
    on_release.assert_called_once()


def test_hold_does_not_interfere_with_combos():
    combo_cb = MagicMock()
    hold_press = MagicMock()
    hold_release = MagicMock()
    mgr = HotkeyManager()
    mgr.register("<ctrl>+a", combo_cb)
    mgr.register_hold("alt_r", hold_press, hold_release)

    # Hold alt_r
    mgr._on_press(keyboard.Key.alt_r)
    hold_press.assert_called_once()
    combo_cb.assert_not_called()

    mgr._on_release(keyboard.Key.alt_r)
    hold_release.assert_called_once()

    # Now press combo
    mgr._on_press(keyboard.Key.ctrl_l)
    mgr._on_press(keyboard.KeyCode.from_char("a"))
    combo_cb.assert_called_once()


def test_start_with_only_hold_bindings():
    mgr = HotkeyManager()
    mgr.register_hold("alt_r", lambda: None, lambda: None)
    mgr.start()
    assert mgr._listener is not None
    mgr.stop()
