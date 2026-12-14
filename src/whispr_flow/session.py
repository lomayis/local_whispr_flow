"""One microphone owner, one ordered inference worker, and cancellable output."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from whispr_flow.audio.recorder import AudioRecorder
from whispr_flow.hotkeys.niri import right_alt_held
from whispr_flow.output.wayland import FocusChangedError
from whispr_flow.output.window import Window, focused_window, get_selected_text
from whispr_flow.output.writer import OutputWriter
from whispr_flow.tray.icon import TrayState

if TYPE_CHECKING:
    from whispr_flow.llm.processor import ProcessedText, TextProcessor
    from whispr_flow.transcription.live import LiveTranscript
    from whispr_flow.transcription.whisper import Transcriber, TranscriptionResult


@dataclass(frozen=True)
class Target:
    window: Window
    selection: str = ""
    right_alt: bool = False
    assistant: bool = False


@dataclass(frozen=True)
class PreparedEdit:
    source: TranscriptionResult
    future: Future[ProcessedText]


class Session:
    """Only the event loop changes session state or writes to the desktop."""

    def __init__(
        self,
        recorder: AudioRecorder,
        load_models: Callable[[], tuple[Transcriber, TextProcessor]],
        writer: OutputWriter,
        sample_rate: int,
        notify: Callable[[str], None],
        *,
        live_preview: bool = False,
    ) -> None:
        self.recorder = recorder
        self.writer = writer
        self.sample_rate = sample_rate
        self.notify = notify
        self.mode = ""
        self.live_preview = live_preview
        self.caption = ""
        self._live: LiveTranscript | None = None
        self._draft: Future[str] | None = None
        self._editor = ThreadPoolExecutor(max_workers=1)
        self._prepared: PreparedEdit | None = None
        self._next_preview = 0.0
        self._last_warmup = time.monotonic()
        self._last_assistant_warmup = float("-inf")
        self._warned_about_cleanup = False
        self._space_before = False
        self._previous_window = ""
        self._continue_until = 0.0
        self.target = Target(Window())
        self._closed = False
        self.worker = ThreadPoolExecutor(max_workers=1)
        # Keep the mic responsive on a cold launch. The worker loads weights before decoding.
        self.models = self.worker.submit(load_models)
        self.pending: Future[ProcessedText | None] | None = None
        self.tail: np.ndarray | None = None

    @property
    def state(self) -> TrayState:
        if self.mode == "hands-free":
            return TrayState.HANDS_FREE
        if self.mode in {"command", "assistant", "assistant-hold"}:
            return TrayState.COMMAND
        if self.mode:
            return TrayState.RECORDING
        return TrayState.PROCESSING if self.pending else TrayState.IDLE

    def cancel(self) -> None:
        self._clear_preview()
        self._continue_until = 0.0
        if self.pending:
            self.pending.cancel()
            self.pending = None
        self.tail = None
        self.mode = ""
        self.target = Target(Window())
        if self.recorder.is_recording:
            self.recorder.cancel()
            self.recorder.stop()

    def close(self) -> None:
        self.cancel()
        # Queue teardown on the same worker so it can't race a final decode.
        if not self._closed:
            self.worker.submit(self._close_transcriber)
            self.worker.shutdown(wait=False)
            self._closed = True
        self._editor.shutdown(wait=False, cancel_futures=True)

    def _close_transcriber(self) -> None:
        if not self.models.exception():
            self.models.result()[0].close()

    def handle(self, action: str) -> None:
        if action == "cancel":
            self.cancel()
            self.notify("Cancelled")
        elif action == "stop":
            if self.mode:
                self._stop()
        elif action == "release":
            if self.mode == "hold":
                self._stop()
        elif action == "paste":
            if self.state != TrayState.IDLE:
                self.notify("Finish dictating before pasting")
            elif self.writer.last_output:
                self.writer.paste_last()
            else:
                self.notify("No previous transcript")
        elif action in {
            "toggle",
            "hands-free",
            "command",
            "hold",
            "right-alt",
            "assistant",
            "assistant-hold",
        }:
            if self.mode:
                if action not in {"hold", "right-alt", "assistant-hold"} and (
                    action == self.mode or action == "toggle"
                ):
                    self._stop()
            elif self.pending:
                self.notify("Still processing")
            else:
                self._start(action)

    def _start(self, mode: str) -> None:
        if mode in {"right-alt", "assistant-hold"} and not right_alt_held():
            return
        window = focused_window()
        if os.getenv("NIRI_SOCKET") and not window.id:
            self.notify("Focus a text field before dictating")
            return
        selection = get_selected_text() if mode == "command" else ""
        if mode == "command" and not selection.strip():
            self.notify("Select some text first")
            return
        self.recorder.start(hands_free=mode == "hands-free")
        self._clear_preview()
        self._next_preview = time.monotonic() + 0.48
        # Ollama unloads idle weights after ten minutes. Reload during speech.
        if mode in {"assistant", "assistant-hold", "command"}:
            if time.monotonic() - self._last_assistant_warmup > 540:
                self._editor.submit(self._warm_assistant)
                self._last_assistant_warmup = time.monotonic()
        elif self.models.done() and time.monotonic() - self._last_warmup > 540:
            self._editor.submit(self.models.result()[1].warmup)
            self._last_warmup = time.monotonic()
        # Separate consecutive holds in the same window without changing the first paste.
        held = mode in {"right-alt", "assistant-hold"}
        self._space_before = (
            held and window.id == self._previous_window and time.monotonic() < self._continue_until
        )
        self._continue_until = 0.0
        self.target = Target(
            window,
            selection,
            right_alt=held,
            assistant=mode in {"assistant", "assistant-hold"},
        )
        self.mode = mode
        self.notify(
            {"command": "Speak your edit", "hands-free": "Hands-free listening"}.get(
                mode, "Recording"
            )
        )

    def _warm_assistant(self) -> None:
        self.models.result()[1].warmup(assistant=True)

    def _stop(self) -> None:
        live = self._live if self.mode != "hands-free" else None
        prepared, self._prepared = self._prepared, None
        self._clear_preview(keep_caption=True)
        self.mode = ""
        audio = self.recorder.stop()
        if self.pending:
            self.tail = audio
        elif audio is not None:
            self._submit(audio, live, prepared)
        else:
            self.caption = ""
            self.target = Target(Window())
            self.notify("No audio captured")
            return
        self.notify("Processing")

    def _clear_preview(self, *, keep_caption: bool = False) -> None:
        if self._draft:
            self._draft.cancel()
        if self._prepared:
            self._prepared.future.cancel()
            self._prepared = None
        self._draft = None
        self._live = None
        if not keep_caption:
            self.caption = ""

    def _preview(self) -> None:
        if self._draft:
            if not self._draft.done():
                return  # Skip intermediate frames instead of building up a queue.
            try:
                self.caption = self._draft.result()
            except Exception:
                # Preview errors must never consume the recording or prevent a final pass.
                self._clear_preview()
                self._next_preview = float("inf")
                return
            self._draft = None
            # Start editing a complete phrase during a pause. This worker cannot paste.
            paused = self._live.paused if self._live else None
            if (
                paused
                and not self.target.assistant
                and self.mode not in {"hands-free", "command"}
                and (not self._prepared or paused != self._prepared.source)
            ):
                if self._prepared:
                    self._prepared.future.cancel()
                _, processor = self.models.result()
                edit = self._editor.submit(
                    processor.process,
                    paused.text,
                    window_name=self.target.window.name,
                    language=paused.language,
                )
                self._prepared = PreparedEdit(paused, edit)
        now = time.monotonic()
        if now < self._next_preview or not self.models.done():
            return
        from whispr_flow.transcription.live import LiveTranscript

        transcriber, _ = self.models.result()
        self._next_preview = now + transcriber.preview_interval
        audio = self.recorder.snapshot()
        if audio is None:
            return
        if self._live is None:
            self._live = LiveTranscript(transcriber, self.sample_rate)
        self._draft = self.worker.submit(self._live.update, audio)

    def _submit(
        self,
        audio: np.ndarray,
        live: LiveTranscript | None = None,
        prepared: PreparedEdit | None = None,
    ) -> None:
        self.pending = self.worker.submit(self._process, audio, self.target, live, prepared)

    def _process(
        self,
        audio: np.ndarray,
        target: Target,
        live: LiveTranscript | None,
        prepared: PreparedEdit | None,
    ) -> ProcessedText | None:
        from whispr_flow.llm.processor import ProcessedText

        transcriber, processor = self.models.result()
        result = live.finish(audio) if live else transcriber.transcribe(audio, self.sample_rate)
        if not result:
            return None
        if target.assistant:
            return ProcessedText(processor.answer(result.text), False, target.window.name)
        if target.selection:
            text = processor.transform(target.selection, result.text)
            return ProcessedText(text, False, target.window.name)
        if prepared and result == prepared.source and not prepared.future.exception():
            return prepared.future.result()
        return processor.process(
            result.text, window_name=target.window.name, language=result.language
        )

    def tick(self) -> None:
        if self.mode in {"right-alt", "assistant-hold"} and not right_alt_held():
            self._stop()
        if self.pending and self.pending.done():
            future, self.pending = self.pending, None
            self._deliver(future.result())
            if self.tail is not None:
                self._submit(self.tail)
                self.tail = None
            elif not self.mode:
                self.target = Target(Window())
                self.caption = ""
        if self.mode == "hands-free" and not self.pending:
            segment = self.recorder.next_segment()
            if segment is not None:
                self._clear_preview()
                self._submit(segment)
        if self.live_preview and self.mode and not self.pending:
            self._preview()

    def _deliver(self, result: ProcessedText | None) -> None:
        if self.target.assistant and result is not None and not result.text:
            self.notify(
                "No assistant response. Check OLLAMA_ASSISTANT_MODEL with ./run.sh --doctor"
            )
            return
        if result is None or (not result.text and not result.press_enter):
            if not self.mode:
                self.notify("No speech detected")
            return
        selection = self.target.selection
        if selection and selection == result.text:
            self.notify("No edit applied. Check the instruction or Ollama.")
            return
        window_id = self.target.window.id
        if (window_id and focused_window().id != window_id) or (
            selection and get_selected_text() != selection
        ):
            self.writer.remember(result.text)
            self.cancel()
            self.notify("Focus or selection changed. Use paste last to recover the text.")
            return
        text = result.text
        if self._space_before and text and not text.startswith(("\n", " ", ",", ".", "!", "?")):
            text = " " + text
        try:
            self.writer.type_text(text, press_enter=result.press_enter, target=self.target.window)
        except FocusChangedError:
            self.cancel()
            self.notify("Focus changed. Use paste last to recover the text.")
            return
        self._space_before = bool(text and not result.press_enter and not text[-1].isspace())
        if self.target.right_alt and self._space_before:
            self._previous_window = window_id
            self._continue_until = time.monotonic() + 5
        if result.cleanup_failed and not self._warned_about_cleanup:
            self.notify(
                "Local correction unavailable. Used basic formatting. Run ./run.sh --doctor"
            )
        elif not self.mode and self.tail is None:
            self.notify("Done")
        self._warned_about_cleanup = result.cleanup_failed
