"""Application entry point."""

import signal
import sys
import threading

import numpy as np

from whispr_flow.audio.recorder import AudioRecorder
from whispr_flow.config.dictionary import load_dictionary_terms
from whispr_flow.config.settings import load_settings
from whispr_flow.hotkeys.manager import HotkeyManager
from whispr_flow.transcription.whisper import Transcriber


def main() -> None:
    """Start Whispr Flow."""
    settings = load_settings()

    # Load personal dictionary
    dictionary_terms = load_dictionary_terms(settings.dictionary_path)
    if dictionary_terms:
        print(f"Loaded {len(dictionary_terms)} dictionary terms")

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

    def _transcribe(audio: np.ndarray) -> None:
        result = transcriber.transcribe(audio)
        if result:
            print(f"\n[{result.language}] {result.text}")
        else:
            print("\n(no speech detected)")
        # Audio array goes out of scope here — memory freed
        print("Ready — press Ctrl+Alt+Space to record", flush=True)

    def _on_push_to_talk() -> None:
        if recorder.is_recording:
            audio = recorder.stop()
            if audio is not None:
                print("Transcribing...")
                # Run transcription in a thread to avoid blocking the hotkey listener
                threading.Thread(target=_transcribe, args=(audio,), daemon=True).start()
            else:
                print("(no audio captured)")
                print("Ready — press Ctrl+Alt+Space to record", flush=True)
        else:
            print("\nRecording... (press again to stop)", flush=True)
            recorder.start()

    # Set up hotkeys
    hotkey_mgr = HotkeyManager()
    hotkey_mgr.register(settings.hotkey_push_to_talk, _on_push_to_talk)
    hotkey_mgr.start()

    print(f"\nWhispr Flow — model: {settings.model_size}, device: {settings.device}")
    print("Ready — press Ctrl+Alt+Space to record")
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
