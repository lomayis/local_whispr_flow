"""Load vocabulary and field hints during speech. Retire them when the recording ends."""

import contextlib
import re
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from threading import Event

import yaml

from whispr_flow.audio.tone import final_rise
from whispr_flow.config.dictionary import (
    load_dictionary_replacements,
    load_snippets,
    load_variables,
)
from whispr_flow.config.settings import Settings
from whispr_flow.llm.formatting import as_question, could_be_question, ends_with_spoken_mark
from whispr_flow.output.wayland import FocusChangedError
from whispr_flow.output.window import Window
from whispr_flow.personalization import names
from whispr_flow.personalization.context import Context, at_cursor
from whispr_flow.personalization.corrections import Dictation, save_example
from whispr_flow.personalization.field import Field
from whispr_flow.personalization.learning import LearnedWords
from whispr_flow.personalization.projects import Projects
from whispr_flow.personalization.snippets import BUILTINS
from whispr_flow.personalization.tuning import load_rise

# Starter entries apply to the complete product names only.
STARTER = {
    "claude code": "Claude Code",
    "alacritty": "Alacritty",
    "niri": "Niri",
    "whisper flow": "Wispr Flow",
    "whispr flow": "Wispr Flow",
    "wispr flow": "Wispr Flow",
    "open whisper": "OpenWhispr",
    "open whispr": "OpenWhispr",
    "openwhispr": "OpenWhispr",
    "openwhisper": "OpenWhispr",
    "whisperflow": "Wispr Flow",
}
_PRIVATE = re.compile(
    r"password|passwort|keepass|bitwarden|1password|lastpass|"
    r"private browsing|incognito|authenticator",
    re.I,
)


def is_private(window: Window) -> bool:
    return bool(_PRIVATE.search(window.name))


def vocabulary(settings: Settings) -> Context:
    store = LearnedWords(settings.learned_path)
    learned = store.words()
    manual = load_dictionary_replacements(settings.dictionary_path)
    snippets = load_snippets(settings.snippets_path)
    return Context(
        words={**STARTER, **learned, **{k.lower(): v for k, v in manual.items()}},
        snippets={**BUILTINS, **snippets},
        variables=load_variables(settings.snippets_path),
        names=names.collect([*manual.items(), *store.names(), *learned.items(), *STARTER.items()]),
    )


def question_mark(settings: Settings, text: str, heard: str, audio, sample_rate: int) -> str:
    """End with a question mark if the voice rose and the wording allows it."""
    if not settings.question_tone or not could_be_question(text) or ends_with_spoken_mark(heard):
        return text
    limit = load_rise(settings.tone_path)
    if limit is None:
        return text
    rise = final_rise(audio, sample_rate)
    return as_question(text) if rise is not None and rise >= limit else text


class Capture:
    def __init__(self, window: Window):
        self.window = window
        self.field: Field | None = None
        self.reader: Future[None] | None = None
        self.context: Future[Context]
        self.project: Future[dict[str, str]] | None = None

    def hints(self) -> Context:
        base = self.context.result()
        project = {}
        if self.project and self.project.done() and not self.project.cancelled():
            with contextlib.suppress(OSError, ValueError):
                project = self.project.result()
        nearby = base.nearby
        reader = self.field
        if reader:
            nearby += " " + reader.snapshot["before"] + " " + reader.snapshot["after"]
        return replace(base, project=project, nearby=nearby)


class Personalization:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.learned = LearnedWords(settings.learned_path)
        self.projects = Projects(settings.project_roots, settings.project_dir)
        self._background = ThreadPoolExecutor(max_workers=2)
        self._index = ThreadPoolExecutor(max_workers=1)
        self.active: Capture | None = None
        self._watch_stop: Event | None = None

    def begin(self, window: Window, *, hands_free: bool = False) -> Capture:
        self.cancel()
        job = Capture(window)
        self.active = job
        private = is_private(window)
        if self.settings.project_vocabulary and not private:
            job.project = self._index.submit(self.projects.lookup, window)
        job.context = self._background.submit(self._prepare, window)
        if (
            not hands_free
            and not private
            and window.pid
            and (self.settings.field_context or self.settings.auto_learn)
        ):
            job.reader = self._background.submit(self._open_field, job)
        return job

    def _prepare(self, window: Window) -> Context:
        base = vocabulary(self.settings)
        if self.settings.field_context and not is_private(window):
            return replace(base, nearby=window.name[:200])
        return base

    def _open_field(self, job: Capture):
        with contextlib.suppress(OSError, ValueError):
            job.field = Field(job.window, self.settings.field_context)

    def check_field(self) -> Field | None:
        job = self.active
        reader = job.field if job else None
        if reader and not reader.unchanged():
            raise FocusChangedError
        return reader

    def before_paste(self, text: str, *, literal: bool) -> str | None:
        reader = self.check_field()
        if not reader or not self.settings.field_context:
            return None
        snapshot = reader.snapshot
        return at_cursor(text, snapshot["before"], snapshot["after"], literal=literal)

    def pasted(self, text: str, *, learn: bool):
        job = self.active
        if not job or not job.field:
            return
        reader, job.field = job.field, None
        if (
            self.settings.auto_learn
            and learn
            and reader.snapshot["start"] == reader.snapshot["end"]
        ):
            self._watch_stop = Event()
            self._background.submit(self._watch, reader, text, self._watch_stop)
        else:
            self._background.submit(reader.close)

    def _watch(self, reader: Field, text: str, stop: Event):
        try:
            edited = reader.watch(text, stop)
            if edited and not stop.is_set():
                self.learned.observe(text, edited)
        except (OSError, ValueError, yaml.YAMLError):
            pass
        finally:
            reader.close()

    def keep(self, window: Window, heard: str, inserted: str, audio) -> Dictation | None:
        """Hold the latest dictation in memory for a fix, with audio only if saving is on."""
        if is_private(window):
            return None
        return Dictation(heard, inserted, audio if self.settings.save_corrections else None)

    def fix(self, dictation: Dictation, sample_rate: int, details: dict[str, str]) -> int:
        """Save a corrected dictation and learn its names. Return how many are new."""
        if dictation.audio is not None:
            save_example(self.settings.corrections_path, dictation, sample_rate, details)
        known = vocabulary(self.settings).names
        found = names.fixed_names(dictation.inserted, dictation.corrected, known)
        return self.learned.add_names(found)

    def cancel(self):
        if self._watch_stop:
            self._watch_stop.set()
            self._watch_stop = None
        self.finish()

    def finish(self):
        """Release unused field readers, leaving a successful insertion's watcher running."""
        job, self.active = self.active, None
        if not job:
            return
        if job.project:
            job.project.cancel()

        def cleanup(_):
            if job.field:
                job.field.close()
                job.field = None

        if job.reader:
            if job.reader.done():
                self._background.submit(cleanup, job.reader)
            else:
                job.reader.add_done_callback(cleanup)

    def close(self):
        self.cancel()
        self._background.shutdown(wait=False)
        self._index.shutdown(wait=False, cancel_futures=True)
