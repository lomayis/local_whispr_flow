# Whispr Flow — Development Guide

## What is this?

A privacy-first local clone of Wispr Flow. Voice-to-text dictation that runs entirely on localhost — no cloud, no telemetry. Speak into your mic, get clean text typed wherever your cursor is.

## Architecture

```
Hotkey Event (pynput)
    │
    ├── Push-to-talk: hold to record
    ├── Hands-free: double-tap to toggle
    └── Command mode: highlight text + hotkey + speak instruction
         │
         ▼
  Audio Capture (sounddevice)
    │ PCM float32 @ 16kHz
    ▼
  Transcription (faster-whisper, CUDA)
    │ raw text + detected language
    ▼
  Text Processing (Ollama)
    │ ├── Filler removal ("um", "uh", "like")
    │ ├── Punctuation & capitalization
    │ ├── Course correction ("tomorrow no wait Friday" → "Friday")
    │ ├── Voice commands ("press enter" → \n)
    │ ├── Snippet expansion ("insert my email" → configured string)
    │ ├── Personal dictionary lookup
    │ └── Context-aware formatting (formal for email, casual for chat)
    ▼
  Output (xdotool type / xclip paste)
    │ types into the active window
    ▼
  System Tray (pystray)
    └── status icon, mode indicator, settings access
```

## Project layout

```
src/whispr_flow/
├── main.py              # Entry point, wires up all components
├── config/
│   └── settings.py      # Dataclass settings from .env
├── audio/
│   └── recorder.py      # Mic capture via sounddevice
├── transcription/
│   └── whisper.py       # faster-whisper STT with CUDA
├── llm/
│   └── processor.py     # Ollama text cleanup & transformation
├── output/
│   └── writer.py        # xdotool/xclip text output
├── hotkeys/
│   └── manager.py       # pynput hotkey handling
└── tray/
    └── icon.py          # pystray system tray icon
```

## Tech stack

| Component      | Library           | Purpose                          |
|----------------|-------------------|----------------------------------|
| Audio capture  | `sounddevice`     | Mic recording, PCM float32      |
| Transcription  | `faster-whisper`  | Local Whisper with CUDA/cuDNN   |
| Text cleanup   | `ollama`          | LLM-based grammar/formatting    |
| Hotkeys        | `pynput`          | Global hotkey listener           |
| Output         | `xdotool`         | Type text into active window     |
| System tray    | `pystray`         | Tray icon for i3bar              |
| Config         | `python-dotenv`   | Settings from .env               |

## Conventions

- **Python 3.12+** — use modern syntax (`X | Y` unions, etc.)
- **Formatting**: ruff with 100 char line length
- **Imports**: sorted by ruff (isort rules), first-party under `whispr_flow`
- **Settings**: all config via `.env` → `Settings` dataclass, no hardcoded values
- **No cloud calls** — everything runs on localhost. faster-whisper is local, Ollama is local.
- **Type hints** on all public function signatures
- **Frozen dataclasses** for immutable config/data objects
- **No classes where a function will do** — prefer simple functions unless state management requires a class

## Commands

```bash
# Install in dev mode
pip install -e ".[dev]"

# Run
whispr-flow

# Lint + format
ruff check --fix src/ tests/
ruff format src/ tests/

# Test
pytest

# Pre-commit (runs ruff + detect-secrets)
pre-commit run --all-files
```

## Environment

The app supports Linux with Niri on Wayland or X11. Whisper runs on CPU or CUDA.
The optional Cohere engine requires a compatible NVIDIA GPU. See [README.md](README.md)
for desktop dependencies and local model setup. Keep machine settings and dictated text
out of version control.
