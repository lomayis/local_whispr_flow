"""Start the dictation session, send a shortcut, or test the pipeline without typing."""

import argparse
import contextlib
import os
import queue
import shutil
import signal
import socket
import subprocess
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING

from whispr_flow import control
from whispr_flow.config.dictionary import (
    load_dictionary_replacements,
    load_dictionary_terms,
    load_snippets,
)
from whispr_flow.config.settings import Settings, load_settings
from whispr_flow.output.window import is_wayland
from whispr_flow.output.writer import OutputWriter, resolve_method
from whispr_flow.tray.indicator import Indicator

if TYPE_CHECKING:
    from whispr_flow.hotkeys.manager import HotkeyManager
    from whispr_flow.llm.processor import TextProcessor
    from whispr_flow.transcription.whisper import Transcriber
    from whispr_flow.tray.icon import TrayIcon


class Status:
    """Show only mode changes on the desktop. Never log dictated or selected text."""

    def __init__(self) -> None:
        self.notification_id = "0"
        self.indicator: Indicator | None = None

    def update(self, mode: str, level: float, caption: str = "") -> None:
        if self.indicator:
            try:
                self.indicator.update(mode, level, caption)
            except OSError:
                self.indicator.close()
                self.indicator = None
                self(f"Dictation {mode}")

    def __call__(self, message: str) -> None:
        print(message, flush=True)
        if not is_wayland() or not shutil.which("notify-send"):
            return
        recording = message in {"Recording", "Hands-free listening", "Speak your edit"}
        if self.indicator and (
            recording or message in {"Processing", "Done", "Cancelled", "Stopped"}
        ):
            return
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            result = subprocess.run(
                [
                    "notify-send",
                    "-p",
                    "-r",
                    self.notification_id,
                    "-t",
                    "0" if recording else "1800",
                    "Whispr Flow",
                    message,
                ],
                capture_output=True,
                text=True,
                timeout=1,
            )
            if result.stdout.strip().isdigit():
                self.notification_id = result.stdout.strip()


def _models(settings: Settings, *, warm: bool = False) -> "tuple[Transcriber, TextProcessor]":
    from whispr_flow.llm.processor import TextProcessor
    from whispr_flow.transcription.whisper import Transcriber

    processor = TextProcessor(
        ollama_url=settings.ollama_url,
        ollama_model=settings.ollama_model,
        assistant_model=settings.assistant_model,
        replacements=load_dictionary_replacements(settings.dictionary_path),
        snippets=load_snippets(settings.snippets_path),
        skip_llm_threshold=settings.skip_llm_threshold,
        auto_format=settings.auto_format,
        format_terminals=settings.format_terminals,
    )
    if warm:
        threading.Thread(target=processor.warmup, daemon=True).start()
    transcriber = Transcriber(
        asr=settings.asr,
        model_size=settings.model_size,
        device=settings.device,
        compute_type=settings.compute_type,
        language=settings.language,
        dictionary_terms=load_dictionary_terms(settings.dictionary_path),
    )
    return transcriber, processor


def _doctor(settings: Settings) -> int:
    """Preflight without recording, reading clipboard contents or sending any keys."""
    import sounddevice as sd

    from whispr_flow.output.window import focused_window

    method = resolve_method(settings.output_method)
    checks = {
        "wayland": ["wl-copy", "wl-paste"],
        "ydotool": ["ydotool"],
        "xdotool": ["xdotool"],
        "xclip": ["xclip", "xdotool"],
    }
    missing = [cmd for cmd in checks[method] if not shutil.which(cmd)]
    print("Desktop", os.getenv("XDG_CURRENT_DESKTOP", "unknown"), " / output", method)
    if missing:
        print("Missing", ", ".join(missing))
    elif method == "wayland":
        from whispr_flow.output.keyboard import shortcut

        shortcut("check")
    elif method == "ydotool":
        path = os.getenv("YDOTOOL_SOCKET") or f"{os.getenv('XDG_RUNTIME_DIR')}/.ydotool_socket"
        if not Path(path).is_socket():
            missing.append("ydotoold")
            print("Missing ydotoold socket")
    if os.getenv("NIRI_SOCKET"):
        print("Niri focused window", "detected" if focused_window().id else "unavailable")
    try:
        sd.check_input_settings(
            device=settings.device_index,
            channels=1,
            dtype="float32",
            samplerate=settings.sample_rate,
        )
    except sd.PortAudioError as exc:
        raise RuntimeError(f"Microphone unavailable. Check AUDIO_DEVICE_INDEX. {exc}") from exc
    print(
        "Microphone",
        sd.query_devices(settings.device_index, "input")["name"],
        f"({settings.sample_rate} Hz mono)",
    )
    transcriber, processor = _models(settings)
    print(transcriber.engine, "on", transcriber.device)
    transcriber.close()
    if settings.asr != "whisper" and transcriber.engine != settings.asr:
        print("Running with the fallback. Check WHISPR_ASR and the local TensorRT bundle.")
        missing.append(settings.asr)
    if settings.assistant_model:
        if not processor.answer("What is two plus two? Answer with a single digit."):
            print("Assistant unavailable. Check OLLAMA_ASSISTANT_MODEL.")
            return 1
        print("Assistant", settings.assistant_model, "answered locally")
    if settings.ollama_model:
        sample = "She don't like the way this looks."
        check = processor.process(sample, window_name="")
        if check.cleanup_failed:
            print("Ollama", settings.ollama_model, "cleanup failed. Basic formatting only.")
            return 1
        edited = check.text.lower().replace("\u2019", "'")
        if "doesn't" not in edited and "does not" not in edited:
            print("Grammar check failed. Check WHISPR_SKIP_LLM_THRESHOLD and OLLAMA_MODEL.")
            return 1
        print("Ollama", settings.ollama_model, "corrected the test sentence")
    else:
        print("Ollama disabled")
    return int(bool(missing))


def _tune_questions(settings: Settings) -> int:
    from whispr_flow.audio.recorder import AudioRecorder
    from whispr_flow.personalization.tuning import record_sentence, tune

    recorder = AudioRecorder(settings.sample_rate, settings.device_index)
    try:
        tuned = tune(
            settings.tone_recordings_path,
            settings.tone_path,
            lambda: record_sentence(recorder, settings.sample_rate),
            settings.sample_rate,
        )
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. Nothing was saved.")
        return 1
    return 0 if tuned else 1


def _x11(
    settings: Settings, writer: OutputWriter, actions: queue.SimpleQueue[str]
) -> "tuple[HotkeyManager, TrayIcon]":
    from whispr_flow.hotkeys.manager import HotkeyManager
    from whispr_flow.tray.icon import TrayIcon

    hotkeys = HotkeyManager(double_tap_interval=settings.hotkey_double_tap_interval)
    hotkeys.register(
        settings.hotkey_push_to_talk,
        lambda: actions.put("toggle"),
        on_double_tap=lambda: actions.put("hands-free"),
    )
    hotkeys.register(settings.hotkey_command_mode, lambda: actions.put("command"))
    if settings.assistant_model and settings.hotkey_assistant:
        hotkeys.register(settings.hotkey_assistant, lambda: actions.put("assistant"))
    hotkeys.register(settings.hotkey_paste_last, lambda: actions.put("paste"))
    if settings.hotkey_fix_last:
        hotkeys.register(settings.hotkey_fix_last, lambda: actions.put("fix"))
    if settings.hotkey_hold_to_talk:
        hotkeys.register_hold(
            settings.hotkey_hold_to_talk,
            lambda: actions.put("hold"),
            lambda: actions.put("release"),
        )
    hotkeys.start()
    tray = TrayIcon(
        output_method=writer.output_method,
        on_toggle_output=lambda method: setattr(writer, "output_method", method),
        on_quit=lambda: actions.put("quit"),
    )
    with contextlib.suppress(ImportError, OSError):
        tray.start()
    return hotkeys, tray


def _serve(settings: Settings, server: socket.socket, initial: str | None, status: Status) -> None:
    from whispr_flow.audio.recorder import AudioRecorder
    from whispr_flow.personalization.service import Personalization
    from whispr_flow.session import Session

    def load_models() -> "tuple[Transcriber, TextProcessor]":
        transcriber, processor = _models(settings, warm=True)
        print(f"Ready ({transcriber.engine}, {transcriber.device})", flush=True)
        return transcriber, processor

    writer = OutputWriter(settings.output_method, settings.output_typing_delay)
    recorder = AudioRecorder(
        settings.sample_rate,
        settings.device_index,
        settings.silence_threshold,
        settings.silence_duration,
    )
    session = Session(
        recorder,
        load_models,
        writer,
        settings.sample_rate,
        status,
        personalization=Personalization(settings),
    )
    actions: queue.SimpleQueue[str] = queue.SimpleQueue()
    if initial:
        actions.put(initial)
    hotkeys, tray = (None, None) if is_wayland() else _x11(settings, writer, actions)
    if is_wayland() and settings.show_indicator:
        with contextlib.suppress(OSError):
            status.indicator = Indicator()
    session.live_preview = settings.live_preview and status.indicator is not None
    signal.signal(signal.SIGINT, lambda *_: actions.put("quit"))
    signal.signal(signal.SIGTERM, lambda *_: actions.put("quit"))
    if is_wayland():
        print("Use compositor bindings or run.sh toggle to start and stop.", flush=True)
    else:
        print(
            f"Toggle {settings.hotkey_push_to_talk}, hold {settings.hotkey_hold_to_talk}",
            flush=True,
        )
    try:
        while True:
            if session.models.done() and session.models.exception():
                session.models.result()  # Report initialization errors and close the mic.
            if actions.empty():
                action = control.receive(server, session.state.value)
            else:
                action = actions.get()
            if action == "quit":
                break
            try:
                if action:
                    session.handle(action)
                session.tick()
            except Exception as exc:
                session.cancel()
                status(f"Dictation failed ({type(exc).__name__}). Run ./run.sh --doctor")
            status.update(session.state.value, recorder.level, session.caption)
            if tray and tray.state != session.state:
                tray.set_state(session.state)
    finally:
        session.close()
        if hotkeys:
            hotkeys.stop()
        if tray:
            tray.stop()
        status("Stopped")
        if status.indicator:
            status.indicator.close()


def main() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    parser = argparse.ArgumentParser(prog="whispr-flow", description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "action", nargs="?", choices=control.ACTIONS, help="control the desktop session"
    )
    group.add_argument("--doctor", action="store_true", help="check local dependencies and models")
    group.add_argument(
        "--transcribe", type=Path, metavar="FILE", help="print a file transcript without typing"
    )
    group.add_argument(
        "--learn",
        nargs=2,
        metavar=("SPOKEN", "WRITTEN"),
        help="remember a local word or short phrase",
    )
    group.add_argument(
        "--tune-questions",
        action="store_true",
        help="record short sentences to fit the question tone to your voice",
    )
    group.add_argument("--forget", metavar="SPOKEN", help="remove a saved local spelling")
    args = parser.parse_args()
    status = Status()
    try:
        if args.action:
            response = control.request(args.action)
            if response is not None:
                print(response)
                return
            if args.action not in {
                "toggle",
                "command",
                "assistant",
                "assistant-hold",
                "hands-free",
                "hold",
                "right-alt",
            }:
                print("Whispr Flow is not running")
                raise SystemExit(1)
            if args.action not in {"right-alt", "assistant-hold"}:
                status("Starting Whispr Flow")
        settings = load_settings()
        if args.learn or args.forget:
            import yaml

            from whispr_flow.personalization.learning import LearnedWords

            learned = LearnedWords(settings.learned_path)
            try:
                changed = (
                    learned.save(*args.learn) if args.learn else learned.save(args.forget, None)
                )
            except yaml.YAMLError as exc:
                raise ValueError("Invalid learned vocabulary file") from exc
            print("Local dictionary updated" if changed else "No matching learned entry")
            return
        if args.tune_questions:
            raise SystemExit(_tune_questions(settings))
        if args.doctor:
            raise SystemExit(_doctor(settings))
        if args.transcribe:
            from faster_whisper.audio import decode_audio

            transcriber, processor = _models(settings)
            with contextlib.closing(transcriber), args.transcribe.open("rb") as audio:
                samples = decode_audio(audio)
                result = transcriber.transcribe(samples)
            if result:
                from dataclasses import replace

                from whispr_flow.personalization.service import question_mark, vocabulary

                context = vocabulary(settings)
                output = processor.process(
                    result.text, language=result.language, window_name="", context=context
                )
                if any("clipboard" in value.lower() for value in output.slots.values()):
                    raise ValueError("Clipboard snippets require interactive dictation")
                if result.language == "en" and not (output.literal or output.press_enter):
                    text = question_mark(settings, output.text, result.text, samples, 16000)
                    output = replace(output, text=text)
                print(output.expanded(context.variables))
            return
        with control.listen() as server:
            _serve(settings, server, args.action, status)
    except (ImportError, ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        print(f"Whispr Flow failed to start. {exc}", file=sys.stderr)
        if args.action:
            status("Could not start. Run ./run.sh --doctor")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
