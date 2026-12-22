"""Fit the question tone to one person's voice from a short, local recording session."""

import time
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import yaml

from whispr_flow.audio.tone import SPEECH, final_rise
from whispr_flow.personalization.corrections import write_private, write_wav

# Until the user tunes it, only a strong rise counts.
DEFAULT_RISE = 4.0
SENTENCES = (
    "You're coming tomorrow",
    "It works now",
    "The build passed",
    "He said no",
    "We can ship it on Friday",
    "That's the final version",
    "They moved the meeting",
    "You already sent the email",
    "This is the right folder",
    "The blue one",
)


def load_rise(path: Path) -> float | None:
    """Return the semitones that count as a question, or None if tuning turned it off."""
    try:
        data = yaml.safe_load(path.read_text())
    except (OSError, UnicodeError, yaml.YAMLError):
        return DEFAULT_RISE
    rise = data.get("rise", DEFAULT_RISE) if isinstance(data, dict) else DEFAULT_RISE
    if rise is False or rise is None:
        return None
    return float(rise) if isinstance(rise, int | float) and rise > 0 else DEFAULT_RISE


def choose_rise(
    questions: Sequence[float | None], statements: Sequence[float | None]
) -> tuple[float | None, int, int]:
    """Pick a limit, counting a wrong question mark as twice as bad as a missing one.

    Return the limit with the questions caught and the statements mistaken. The limit
    is None if this voice does not separate the two well enough.
    """
    asked = np.array([-np.inf if x is None else x for x in questions])
    said = np.array([-np.inf if x is None else x for x in statements])
    values = np.unique(np.concatenate([asked, said, [1.5]]))
    values = values[np.isfinite(values) & (values >= 1.5)]
    # Try halfway between neighbors, so the limit sits in the middle of a gap.
    limits = np.append((values[:-1] + values[1:]) / 2, values[0])
    gaps = np.append(np.diff(values), 0)
    scores = [
        (sum(asked >= x) - 2 * sum(said >= x), gap) for x, gap in zip(limits, gaps, strict=True)
    ]
    limit = float(limits[max(range(len(limits)), key=lambda i: scores[i])])
    caught, mistaken = int(sum(asked >= limit)), int(sum(said >= limit))
    useful = caught >= 0.6 * len(asked) and mistaken <= 0.1 * len(said)
    return (round(limit, 2) if useful else None), caught, mistaken


def save_rise(path: Path, rise: float | None) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    text = yaml.safe_dump({"rise": False if rise is None else rise})
    write_private(path, lambda f: f.write(text.encode()))


def record_sentence(recorder, sample_rate: int, timeout: float = 8) -> np.ndarray | None:
    """Record until the speaker has been quiet for a moment."""
    from faster_whisper.vad import get_speech_timestamps

    from whispr_flow.transcription.whisper import resample

    recorder.start()
    try:
        until = time.monotonic() + timeout
        while time.monotonic() < until:
            time.sleep(0.1)
            audio = recorder.snapshot()
            if audio is None:
                continue
            heard = resample(audio, sample_rate)
            speech = get_speech_timestamps(heard, SPEECH)
            if speech and heard.size - speech[-1]["end"] > 0.7 * 16000:
                break
    finally:
        audio = recorder.stop()
    if audio is None or not get_speech_timestamps(resample(audio, sample_rate)):
        return None
    return audio


def tune(
    folder: Path,
    path: Path,
    record: Callable[[], np.ndarray | None],
    sample_rate: int,
    ask: Callable[[str], str] = input,
    say: Callable[[str], None] = print,
) -> bool:
    """Walk through each sentence twice. Nothing changes if the user stops early."""
    steps = [(i, text, kind) for i, text in enumerate(SENTENCES, 1) for kind in (".", "?")]
    say(
        "Read each sentence out loud the way you normally talk. The ones ending in ? are\n"
        "questions, so let your voice rise. Recording stops by itself when you finish.\n"
        "Press Enter to record, r to redo the last one, or q to quit.\n"
    )
    clips: list[np.ndarray] = []
    while len(clips) < len(steps):
        _, text, kind = steps[len(clips)]
        answer = ask(f"{len(clips) + 1:2}/{len(steps)}  {text}{kind}  ").strip().lower()
        if answer == "q":
            say("Stopped. Nothing was saved.")
            return False
        if answer == "r":
            if clips:
                clips.pop()
            continue
        audio = record()
        if audio is None:
            say("       I didn't hear anything. Try that one again.")
            continue
        clips.append(audio)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    rises: dict[str, list[float | None]] = {".": [], "?": []}
    for (i, _, kind), audio in zip(steps, clips, strict=True):
        write_wav(
            folder / f"{i:02}-{'question' if kind == '?' else 'statement'}.wav", audio, sample_rate
        )
        rises[kind].append(final_rise(audio, sample_rate))
    limit, caught, mistaken = choose_rise(rises["?"], rises["."])
    save_rise(path, limit)
    count = len(SENTENCES)
    say(
        f"\nQuestions recognized {caught}/{count}. "
        f"Statements mistaken for questions {mistaken}/{count}."
    )
    if limit is None:
        say("That isn't reliable enough, so question tone is off. Say “question mark” instead.")
    else:
        say(f"Question tone is tuned to your voice ({limit} semitones). It applies right away.")
    return limit is not None
