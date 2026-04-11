# Whispr Flow

Privacy-first local voice-to-text dictation for Linux. A local clone of [Wispr Flow](https://wisprflow.com/) — no cloud, no telemetry, everything on localhost.

Hit a hotkey, speak, and clean text gets typed wherever your cursor is.

## Architecture

```mermaid
graph TD
    A["Hotkey (pynput)"] --> B{Mode?}
    B -->|Push-to-talk| C["Hold to record"]
    B -->|Hands-free| D["Double-tap toggle"]
    B -->|Command| E["Highlight + speak instruction"]

    C --> F["Mic Capture (sounddevice)"]
    D --> F
    E --> F

    F -->|"PCM float32 @ 16kHz"| G["Transcription (faster-whisper + CUDA)"]
    G -->|"raw text + language"| H["Text Processing (Ollama)"]

    H --> H1["Filler removal"]
    H --> H2["Punctuation & grammar"]
    H --> H3["Course correction"]
    H --> H4["Voice commands"]
    H --> H5["Snippet expansion"]
    H --> H6["Context-aware formatting"]

    H --> I["Output (xdotool)"]
    I --> J["Active Window"]

    K["System Tray (pystray)"] -.->|"status"| A

    style G fill:#4a9,stroke:#333
    style H fill:#49a,stroke:#333
```

## Features

- **Push-to-talk** — hold hotkey to record, release to transcribe
- **Hands-free mode** — double-tap to toggle continuous dictation
- **Command mode** — highlight text, speak an instruction ("make this concise"), text is transformed
- **Context-aware formatting** — detects active window, writes formal for email vs casual for chat
- **Personal dictionary** — custom vocab and jargon replacements
- **Voice snippets** — "insert my email" pastes a configured string
- **Voice commands** — "press enter", "new paragraph", etc.
- **Multi-language** — auto-detection or specify a language
- **System tray** — pystray icon works with i3bar
- **Paste last transcript** — hotkey to re-paste the last output
- **Works anywhere** — xdotool types into any X11 application

## Requirements

- Linux with X11 (tested on Pop!_OS 24.04 + i3wm)
- Python 3.12+
- NVIDIA GPU with CUDA (for faster-whisper acceleration)
- [Ollama](https://ollama.com/) running locally
- `xdotool` installed (`sudo apt install xdotool`)

## Setup

```bash
# 1. Clone
git clone https://github.com/lomayis/local_whispr_flow.git
cd local_whispr_flow

# 2. Create venv
python3.12 -m venv venv
source venv/bin/activate

# 3. Install
pip install -e ".[dev]"

# 4. Configure
cp .env.example .env
# Edit .env — set your preferred model size, hotkeys, etc.

# 5. Install pre-commit hooks
pre-commit install

# 6. Pull an Ollama model for text cleanup
ollama pull llama3.2:3b

# 7. Run
whispr-flow
```

## Configuration

All settings live in `.env`. See [`.env.example`](.env.example) for all options.

Key settings:

| Variable | Default | Description |
|----------|---------|-------------|
| `WHISPR_MODEL_SIZE` | `base` | Whisper model: tiny, base, small, medium, large-v3 |
| `WHISPR_DEVICE` | `auto` | Device: cuda, cpu, auto |
| `OLLAMA_MODEL` | `llama3.2:3b` | Ollama model for text cleanup |
| `HOTKEY_PUSH_TO_TALK` | `Ctrl+Alt+Space` | Push-to-talk hotkey |
| `HOTKEY_COMMAND_MODE` | `Ctrl+Alt+C` | Command mode hotkey |
| `OUTPUT_METHOD` | `xdotool` | Output method: xdotool or xclip |

### Personal Dictionary

Create `~/.config/whispr-flow/dictionary.yml`:

```yaml
replacements:
  kubernetes: Kubernetes
  k8s: Kubernetes
  postgres: PostgreSQL

acronyms:
  - API
  - CLI
  - GPU
  - CUDA
```

### Voice Snippets

Create `~/.config/whispr-flow/snippets.yml`:

```yaml
snippets:
  my email: user@example.com
  my address: 123 Main St, City, State 12345
  signature: "Best regards,\nYour Name"
```

## Default Hotkeys

| Hotkey | Action |
|--------|--------|
| `Ctrl+Alt+Space` | Push-to-talk (hold to record) |
| `Ctrl+Alt+Space` (double-tap) | Toggle hands-free mode |
| `Ctrl+Alt+C` | Command mode (highlight text first) |
| `Ctrl+Alt+V` | Paste last transcript |

## Development

```bash
# Lint
ruff check --fix src/ tests/

# Format
ruff format src/ tests/

# Test
pytest

# Pre-commit
pre-commit run --all-files
```

## License

MIT
