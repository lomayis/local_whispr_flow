"""Application entry point."""

import contextlib
import signal
import sys

from whispr_flow.config.settings import load_settings


def main() -> None:
    """Start Whispr Flow."""
    signal.signal(signal.SIGINT, lambda *_: sys.exit(0))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))

    settings = load_settings()

    # TODO: Initialize pipeline components
    # - AudioRecorder
    # - Transcriber (faster-whisper)
    # - TextProcessor (Ollama)
    # - OutputWriter (xdotool)
    # - HotkeyManager
    # - TrayIcon

    print(f"Whispr Flow v{settings.model_size} — ready")
    print("Press Ctrl+C to exit")

    with contextlib.suppress(KeyboardInterrupt):
        signal.pause()


if __name__ == "__main__":
    main()
