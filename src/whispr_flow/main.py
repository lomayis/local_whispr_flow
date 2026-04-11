"""Application entry point."""

import signal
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
from whispr_flow.output.writer import OutputWriter
from whispr_flow.transcription.whisper import Transcriber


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
    )
    writer = OutputWriter(
        method=settings.output_method,
        typing_delay_ms=settings.output_typing_delay,
    )

    def _process_audio(audio: np.ndarray) -> None:
        result = transcriber.transcribe(audio)
        if not result:
            print("\n(no speech detected)")
            print("Ready — press Ctrl+Alt+Space to record", flush=True)
            return

        print(f"  raw: [{result.language}] {result.text}")

        processed = processor.process(result.text)
        print(f"  out: {processed.text}")
        if processed.press_enter:
            print("  [enter]")
        print(f"  window: {processed.window_name}")

        # Type into active window
        writer.type_text(processed.text, press_enter=processed.press_enter)

        # Audio array goes out of scope here — memory freed
        print("Ready — press Ctrl+Alt+Space to record", flush=True)

    def _on_push_to_talk() -> None:
        if recorder.is_recording:
            audio = recorder.stop()
            if audio is not None:
                print("Processing...")
                threading.Thread(target=_process_audio, args=(audio,), daemon=True).start()
            else:
                print("(no audio captured)")
                print("Ready — press Ctrl+Alt+Space to record", flush=True)
        else:
            print("\nRecording... (press again to stop)", flush=True)
            recorder.start()

    def _on_paste_last() -> None:
        if writer.last_output:
            print(f"Pasting last: {writer.last_output}")
            threading.Thread(target=writer.paste_last, daemon=True).start()
        else:
            print("(no previous output to paste)")

    # Set up hotkeys
    hotkey_mgr = HotkeyManager()
    hotkey_mgr.register(settings.hotkey_push_to_talk, _on_push_to_talk)
    hotkey_mgr.register(settings.hotkey_paste_last, _on_paste_last)
    hotkey_mgr.start()

    print(f"\nWhispr Flow — model: {settings.model_size}, device: {settings.device}")
    print(f"Output method: {settings.output_method}")
    print("Ready — press Ctrl+Alt+Space to record")
    print("Press Ctrl+Alt+V to paste last transcript")
    print("Press Ctrl+C to exit\n", flush=True)

    # Block until signal
    shutdown = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: shutdown.set())
    signal.signal(signal.SIGTERM, lambda *_: shutdown.set())
    shutdown.wait()

    # Cleanup
    hotkey_mgr.stop()
    if recorder.is_recording:
        recorder.stop()
    print("\nShutting down.")
    sys.exit(0)


if __name__ == "__main__":
    main()
