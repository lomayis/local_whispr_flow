"""Application settings loaded from environment and .env file."""

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


@dataclass(frozen=True)
class Settings:
    # Speech recognition
    asr: str = "whisper"
    model_size: str = "base"
    device: str = "auto"
    compute_type: str = "float16"
    language: str = "auto"

    # Ollama
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "gemma4:e4b-it-q4_K_M"
    assistant_model: str = ""
    skip_llm_threshold: int = 2

    # Audio
    sample_rate: int = 16000
    device_index: int | None = None
    silence_threshold: float = 0.03
    silence_duration: float = 1.5

    # Hotkeys
    hotkey_push_to_talk: str = "<ctrl>+<alt>+space"
    hotkey_double_tap_interval: float = 0.3
    hotkey_command_mode: str = "<ctrl>+<alt>+c"
    hotkey_assistant: str = "<ctrl>+<alt>+a"
    hotkey_paste_last: str = "<ctrl>+<alt>+v"
    hotkey_fix_last: str = "<ctrl>+<alt>+f"
    hotkey_hold_to_talk: str = "alt_r"

    # Output
    show_indicator: bool = True
    live_preview: bool = True
    output_method: str = "auto"
    output_typing_delay: int = 12

    # Local personalization
    field_context: bool = True
    auto_learn: bool = True
    project_vocabulary: bool = True
    project_roots: tuple[Path, ...] = field(
        default_factory=lambda: (Path.home() / "Projects", Path.home() / "Code")
    )
    project_dir: Path | None = None
    learned_path: Path = field(
        default_factory=lambda: Path("~/.config/whispr-flow/learned.yml").expanduser()
    )
    # Layout and question marks
    auto_format: bool = True
    format_terminals: bool = False
    question_tone: bool = True
    tone_path: Path = field(
        default_factory=lambda: Path("~/.config/whispr-flow/tone.yml").expanduser()
    )
    tone_recordings_path: Path = field(
        default_factory=lambda: Path("~/.local/share/whispr-flow/tone").expanduser()
    )
    # Recordings reach the disk only when this is on and the user fixes a dictation.
    save_corrections: bool = False
    corrections_path: Path = field(
        default_factory=lambda: Path("~/.local/share/whispr-flow/corrections").expanduser()
    )

    # Paths
    dictionary_path: Path = field(
        default_factory=lambda: Path("~/.config/whispr-flow/dictionary.yml").expanduser()
    )
    snippets_path: Path = field(
        default_factory=lambda: Path("~/.config/whispr-flow/snippets.yml").expanduser()
    )


def load_settings() -> Settings:
    """Load settings from .env file and environment variables."""
    load_dotenv()

    def _env(key: str, default: str | None = None) -> str | None:
        return os.getenv(key, default)

    device_index_raw = _env("AUDIO_DEVICE_INDEX", "")

    return Settings(
        asr=_env("WHISPR_ASR", "whisper"),
        model_size=_env("WHISPR_MODEL_SIZE", "base"),
        device=_env("WHISPR_DEVICE", "auto"),
        compute_type=_env("WHISPR_COMPUTE_TYPE", "float16"),
        language=_env("WHISPR_LANGUAGE", "auto"),
        ollama_url=_env("OLLAMA_URL", "http://localhost:11434"),
        ollama_model=_env("OLLAMA_MODEL", "gemma4:e4b-it-q4_K_M"),
        assistant_model=_env("OLLAMA_ASSISTANT_MODEL", ""),
        skip_llm_threshold=int(_env("WHISPR_SKIP_LLM_THRESHOLD", "2")),
        sample_rate=int(_env("AUDIO_SAMPLE_RATE", "16000")),
        device_index=int(device_index_raw) if device_index_raw else None,
        silence_threshold=float(_env("AUDIO_SILENCE_THRESHOLD", "0.03")),
        silence_duration=float(_env("AUDIO_SILENCE_DURATION", "1.5")),
        hotkey_push_to_talk=_env("HOTKEY_PUSH_TO_TALK", "<ctrl>+<alt>+space"),
        hotkey_double_tap_interval=float(_env("HOTKEY_DOUBLE_TAP_INTERVAL", "0.3")),
        hotkey_command_mode=_env("HOTKEY_COMMAND_MODE", "<ctrl>+<alt>+c"),
        hotkey_assistant=_env("HOTKEY_ASSISTANT", "<ctrl>+<alt>+a"),
        hotkey_paste_last=_env("HOTKEY_PASTE_LAST", "<ctrl>+<alt>+v"),
        hotkey_fix_last=_env("HOTKEY_FIX_LAST", "<ctrl>+<alt>+f"),
        hotkey_hold_to_talk=_env("HOTKEY_HOLD_TO_TALK", "alt_r"),
        show_indicator=_env("WHISPR_INDICATOR", "1").lower() not in {"0", "false", "off"},
        live_preview=_env("WHISPR_LIVE_PREVIEW", "1").lower() not in {"0", "false", "off"},
        output_method=_env("OUTPUT_METHOD", "auto"),
        output_typing_delay=int(_env("OUTPUT_TYPING_DELAY", "12")),
        field_context=_env("WHISPR_FIELD_CONTEXT", "1").lower() not in {"0", "off", "false"},
        auto_learn=_env("WHISPR_AUTO_LEARN", "1").lower() not in {"0", "off", "false"},
        project_vocabulary=_env("WHISPR_PROJECT_VOCABULARY", "1").lower()
        not in {"0", "off", "false"},
        project_roots=tuple(
            Path(d).expanduser()
            for d in _env("WHISPR_PROJECT_ROOTS", "~/Projects:~/Code").split(os.pathsep)
            if d
        ),
        project_dir=Path(os.environ["WHISPR_PROJECT_DIR"]).expanduser()
        if os.getenv("WHISPR_PROJECT_DIR")
        else None,
        learned_path=Path(
            _env("WHISPR_LEARNED_PATH", "~/.config/whispr-flow/learned.yml")
        ).expanduser(),
        auto_format=_env("WHISPR_AUTO_FORMAT", "1").lower() not in {"0", "off", "false"},
        format_terminals=_env("WHISPR_AUTO_FORMAT_TERMINALS", "0").lower() in {"1", "on", "true"},
        question_tone=_env("WHISPR_QUESTION_TONE", "1").lower() not in {"0", "off", "false"},
        save_corrections=_env("WHISPR_SAVE_CORRECTIONS", "0").lower() in {"1", "on", "true"},
        corrections_path=Path(
            _env("WHISPR_CORRECTIONS_PATH", "~/.local/share/whispr-flow/corrections")
        ).expanduser(),
        dictionary_path=Path(
            _env("DICTIONARY_PATH", "~/.config/whispr-flow/dictionary.yml")
        ).expanduser(),
        snippets_path=Path(
            _env("SNIPPETS_PATH", "~/.config/whispr-flow/snippets.yml")
        ).expanduser(),
    )
