"""Application entry point."""

import signal
import subprocess
import sys
import threading

import numpy as np

from whispr_flow.audio.recorder import AudioRecorder
from whispr_flow.config.dictionary import (
    load_dictionary_replacements,
    load_dictionary_terms,
    load_snippets,
)
from whispr_flow.config.settings import load_settings
from whispr_flow.hotkeys.manager import HotkeyManager
from whispr_flow.llm.processor import TextProcessor
from whispr_flow.output.window import get_selected_text
from whispr_flow.output.writer import OutputWriter
from whispr_flow.transcription.whisper import Transcriber
from whispr_flow.tray.icon import TrayIcon, TrayState


def main() -> None:
    """Start Whispr Flow."""
    settings = load_settings()

    # Load personal dictionary and snippets
    dictionary_terms = load_dictionary_terms(settings.dictionary_path)
    replacements = load_dictionary_replacements(settings.dictionary_path)
    snippets = load_snippets(settings.snippets_path)
    if dictionary_terms:
        print(f"Loaded {len(dictionary_terms)} dictionary terms")
    if snippets:
        print(f"Loaded {len(snippets)} voice snippets")

    # Initialize components
    recorder = AudioRecorder(
        sample_rate=settings.sample_rate,
        device_index=settings.device_index,
        silence_threshold=settings.silence_threshold,
        silence_duration=settings.silence_duration,
    )
    transcriber = Transcriber(
        model_size=settings.model_size,
        device=settings.device,
        compute_type=settings.compute_type,
        language=settings.language,
        dictionary_terms=dictionary_terms or None,
    )
    processor = TextProcessor(
        ollama_url=settings.ollama_url,
        ollama_model=settings.ollama_model,
        replacements=replacements or None,
        snippets=snippets or None,
        skip_llm_threshold=settings.skip_llm_threshold,
    )
    writer = OutputWriter(
        method=settings.output_method,
        typing_delay_ms=settings.output_typing_delay,
    )

    # Shutdown event — shared between signal handler and tray quit
    shutdown = threading.Event()

    def _on_toggle_output(method: str) -> None:
        writer.output_method = method
        _status(f"Output method switched to {method}")

    tray = TrayIcon(
        output_method=settings.output_method,
        on_toggle_output=_on_toggle_output,
        on_quit=shutdown.set,
    )

    # ── Hands-free state ───────────────────────────────────────
    hands_free_active = threading.Event()
    hands_free_thread: threading.Thread | None = None

    def _status(msg: str) -> None:
        print(f"  {msg}", flush=True)

    # ── Pipeline helpers ───────────────────────────────────────

    def _process_and_output(audio: np.ndarray) -> None:
        """Transcribe, process, and type audio into the active window."""
        tray.set_state(TrayState.PROCESSING)
        result = transcriber.transcribe(audio)
        if not result:
            _status("(no speech detected)")
            return

        _status(f"raw: [{result.language}] {result.text}")

        processed = processor.process(result.text)
        _status(f"out: {processed.text}")
        if processed.press_enter:
            _status("[enter]")
        _status(f"window: {processed.window_name}")

        writer.type_text(processed.text, press_enter=processed.press_enter)

    # ── Push-to-talk (toggle) ─────────────────────────────────

    def _on_push_to_talk() -> None:
        if hands_free_active.is_set():
            return  # Ignore single-press while hands-free is active

        if recorder.is_recording:
            audio = recorder.stop()
            if audio is not None:
                _status("Processing...")
                threading.Thread(target=_ptt_pipeline, args=(audio,), daemon=True).start()
            else:
                _status("(no audio captured)")
                tray.set_state(TrayState.IDLE)
                print("Ready — Ctrl+Alt+Space to record", flush=True)
        else:
            print("\n Recording...", flush=True)
            tray.set_state(TrayState.RECORDING)
            recorder.start()

    def _ptt_pipeline(audio: np.ndarray) -> None:
        _process_and_output(audio)
        tray.set_state(TrayState.IDLE)
        print("Ready — Ctrl+Alt+Space to record", flush=True)

    # ── Hold-to-talk ──────────────────────────────────────────

    hold_recording = threading.Event()

    def _on_hold_press() -> None:
        if hands_free_active.is_set() or recorder.is_recording:
            return
        hold_recording.set()
        print("\n Hold recording...", flush=True)
        tray.set_state(TrayState.RECORDING)
        recorder.start()

    def _on_hold_release() -> None:
        if not hold_recording.is_set():
            return
        hold_recording.clear()
        audio = recorder.stop()
        if audio is not None:
            _status("Processing...")
            threading.Thread(target=_ptt_pipeline, args=(audio,), daemon=True).start()
        else:
            _status("(no audio captured)")
            tray.set_state(TrayState.IDLE)
            print("Ready", flush=True)

    # ── Hands-free mode ────────────────────────────────────────

    def _on_toggle_hands_free() -> None:
        nonlocal hands_free_thread
        if hands_free_active.is_set():
            # Deactivate
            print("\n Hands-free OFF", flush=True)
            hands_free_active.clear()
            if recorder.is_recording:
                recorder.cancel()
            tray.set_state(TrayState.IDLE)
            print("Ready — Ctrl+Alt+Space to record", flush=True)
        else:
            # Activate — stop any PTT recording first
            if recorder.is_recording:
                recorder.stop()
            print("\n Hands-free ON — speak naturally, silence stops each segment", flush=True)
            hands_free_active.set()
            tray.set_state(TrayState.HANDS_FREE)
            hands_free_thread = threading.Thread(target=_hands_free_loop, daemon=True)
            hands_free_thread.start()

    def _hands_free_loop() -> None:
        while hands_free_active.is_set():
            _status("Listening...")
            tray.set_state(TrayState.HANDS_FREE)
            audio = recorder.record_until_silence()
            if audio is not None and hands_free_active.is_set():
                _status("Processing...")
                _process_and_output(audio)

        tray.set_state(TrayState.IDLE)
        _status("Hands-free loop ended.")

    # ── Command mode ───────────────────────────────────────────

    command_active = threading.Event()
    command_selected_text: list[str] = []

    def _on_command_mode() -> None:
        if command_active.is_set():
            # Stop recording instruction
            audio = recorder.stop()
            command_active.clear()
            if audio is not None:
                threading.Thread(target=_command_pipeline, args=(audio,), daemon=True).start()
            else:
                _status("(no audio captured)")
                tray.set_state(TrayState.IDLE)
                print("Ready — Ctrl+Alt+Space to record", flush=True)
        else:
            # Grab selected text, then start recording instruction
            selected = get_selected_text()
            if not selected.strip():
                _status("No text selected — falling back to normal dictation")
                print("\n Recording...", flush=True)
                tray.set_state(TrayState.RECORDING)
                recorder.start()
                return

            _status(f"Selected: {selected[:80]}{'...' if len(selected) > 80 else ''}")
            print(" Speak your instruction... (press Ctrl+Alt+C again to stop)", flush=True)
            command_selected_text.clear()
            command_selected_text.append(selected)
            command_active.set()
            tray.set_state(TrayState.COMMAND)
            recorder.start()

    def _command_pipeline(audio: np.ndarray) -> None:
        selected = command_selected_text[0] if command_selected_text else ""
        command_selected_text.clear()
        tray.set_state(TrayState.PROCESSING)
        result = transcriber.transcribe(audio)
        if not result:
            _status("(no instruction detected)")
            tray.set_state(TrayState.IDLE)
            print("Ready — Ctrl+Alt+Space to record", flush=True)
            return

        _status(f"instruction: {result.text}")
        _status("Transforming...")

        transformed = processor.transform(selected, result.text)
        _status(f"result: {transformed}")

        _select_all_highlighted()
        writer.type_text(transformed)

        tray.set_state(TrayState.IDLE)
        print("Ready — Ctrl+Alt+Space to record", flush=True)

    # ── Paste last ─────────────────────────────────────────────

    def _on_paste_last() -> None:
        if writer.last_output:
            _status(f"Pasting last: {writer.last_output[:60]}")
            threading.Thread(target=writer.paste_last, daemon=True).start()
        else:
            _status("(no previous output to paste)")

    # ── Set up hotkeys ─────────────────────────────────────────

    hotkey_mgr = HotkeyManager(double_tap_interval=settings.hotkey_double_tap_interval)
    hotkey_mgr.register(
        settings.hotkey_push_to_talk,
        callback=_on_push_to_talk,
        on_double_tap=_on_toggle_hands_free,
    )
    hotkey_mgr.register(settings.hotkey_command_mode, callback=_on_command_mode)
    hotkey_mgr.register(settings.hotkey_paste_last, callback=_on_paste_last)
    hotkey_mgr.register_hold(
        settings.hotkey_hold_to_talk,
        on_press=_on_hold_press,
        on_release=_on_hold_release,
    )
    hotkey_mgr.start()

    # ── Start tray ─────────────────────────────────────────────
    tray.start()

    print(f"\nWhispr Flow — model: {settings.model_size}, device: {settings.device}")
    print(f"Output method: {settings.output_method}")
    print("Hotkeys:")
    print("  Right Alt (hold)     — hold-to-talk (release to transcribe)")
    print("  Ctrl+Alt+Space       — push-to-talk (press to start/stop)")
    print("  Ctrl+Alt+Space (2x)  — toggle hands-free mode")
    print("  Ctrl+Alt+C           — command mode (select text first)")
    print("  Ctrl+Alt+V           — paste last transcript")
    print("Ready — press Ctrl+C to exit\n", flush=True)

    # Block until signal or tray quit
    signal.signal(signal.SIGINT, lambda *_: shutdown.set())
    signal.signal(signal.SIGTERM, lambda *_: shutdown.set())
    shutdown.wait()

    # Cleanup
    tray.stop()
    hotkey_mgr.stop()
    hands_free_active.clear()
    if recorder.is_recording:
        recorder.cancel()
        recorder.stop()
    print("\nShutting down.")
    sys.exit(0)


def _select_all_highlighted() -> None:
    """Re-select the highlighted text so typing replaces it.

    After grabbing the selection, focus may have shifted. We type over by
    doing nothing extra — the selection should still be active in most apps.
    If needed, this could send Ctrl+Shift+Left/Right to re-select, but in
    practice the primary selection stays highlighted.
    """
    subprocess.run(
        ["xdotool", "key", "--clearmodifiers", "--delay", "0", ""],
        check=False,
        capture_output=True,
        timeout=2,
    )


if __name__ == "__main__":
    main()
