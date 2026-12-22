"""Measure how far the voice rises at the end of a recording."""

from itertools import pairwise

import numpy as np
from faster_whisper.vad import VadOptions, get_speech_timestamps

from whispr_flow.transcription.whisper import resample

_RATE = 16000
_FRAME = 800
_STEP = 160  # 10 ms
_SHORTEST, _LONGEST = _RATE // 420, _RATE // 65  # Pitch between 65 and 420 Hz.
SPEECH = VadOptions(min_silence_duration_ms=280, speech_pad_ms=100)


def _candidates(audio: np.ndarray) -> tuple[list[tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """List possible pitches in semitones for each frame, with a strength for each one."""
    window = np.hanning(_FRAME)
    padded = np.pad(audio, (0, _FRAME))
    starts = np.arange(0, padded.size - _FRAME, _STEP)
    frames = padded[starts[:, None] + np.arange(_FRAME)]
    frames = frames - frames.mean(1, keepdims=True)
    loudness = np.sqrt((frames**2).mean(1))

    def correlate(x: np.ndarray) -> np.ndarray:
        return np.fft.irfft(np.abs(np.fft.rfft(x, 2048)) ** 2)[..., :_FRAME]

    taper = correlate(window)
    match = correlate(frames * window)
    match = match / (match[:, :1] + 1e-9) / np.maximum(taper / taper[0], 0.05)
    found = []
    for row in match[:, _SHORTEST:_LONGEST]:
        middle = row[1:-1]
        peaks = np.flatnonzero((middle > row[:-2]) & (middle >= row[2:]) & (middle > 0.45)) + 1
        peaks = peaks[np.argsort(-row[peaks])[:6]]
        lags = peaks + _SHORTEST
        # Prefer the higher of two equally good octaves.
        strength = row[peaks] - 0.01 * np.log2(lags / _SHORTEST)
        found.append((12 * np.log2(_RATE / lags), strength))
    return found, loudness


def _pitch(audio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Follow the smoothest strong pitch through the voiced frames."""
    found, loudness = _candidates(audio)
    voiced = [
        len(p) > 0 and loud > 0.1 * loudness.max()
        for (p, _), loud in zip(found, loudness, strict=True)
    ]
    frames: list[int] = []
    run: list[int] = []
    for i, active in enumerate([*voiced, False]):
        if active:
            run.append(i)
        else:
            frames += run if len(run) >= 6 else []
            run = []
    if not frames:
        return np.array([]), np.array([])
    score = found[frames[0]][1]
    links = []
    for before, now in pairwise(frames):
        jump = np.abs(found[now][0][:, None] - found[before][0][None, :])
        total = score[None, :] - 0.06 * jump / (now - before)
        links.append(total.argmax(1))
        score = found[now][1] + total.max(1)
    k = int(score.argmax())
    path = [found[frames[-1]][0][k]]
    for i in range(len(links) - 1, -1, -1):
        k = links[i][k]
        path.append(found[frames[i]][0][k])
    pitch, times = np.array(path[::-1]), np.array(frames)
    steady = np.abs(pitch - np.median(pitch)) < 9  # Drop octave errors.
    return pitch[steady], times[steady]


def final_rise(audio: np.ndarray, sample_rate: int = _RATE) -> float | None:
    """Return semitones from the recent low point to the end, or None without a clear voice."""
    audio = resample(audio.astype("f4", copy=False), sample_rate)[-8 * _RATE :]
    speech = get_speech_timestamps(audio, SPEECH) if audio.size else []
    if not speech:
        return None
    end = speech[-1]["end"]
    pitch, times = _pitch(audio[max(0, end - int(1.8 * _RATE)) : end])
    if len(pitch) < 12:
        return None
    recent = pitch[times >= times[-1] - 45]
    return float(np.median(pitch[-6:]) - np.percentile(recent, 10))
