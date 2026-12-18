"""Deterministic synthetic audio for the analysis tests.

WHY synthetic rather than a fixture mp3: these tests assert *numbers* — that a 120.000 BPM
click comes back as 120.000 BPM and its downbeat within a few milliseconds of where it was
placed. There is no ground truth for a real record, and a test that only asserts "returns
something" would not have caught the 2.1% tempo error the first implementation shipped
with.

Every generator seeds its own RNG, so the same call always produces the same samples and a
failure is reproducible.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "SR",
    "drum_pattern",
    "click_track",
    "ramping_click_track",
    "structured_track",
    "silence",
]

SR = 22050
"""Sample rate for every generator here — the analyser's own working rate, so tests never
exercise a resample path they do not mean to test."""


def _kick(sr: int, level: float = 0.9) -> np.ndarray:
    """A 55 Hz decaying sine — enough low-frequency energy to drive downbeat detection."""
    n = int(0.25 * sr)
    t = np.arange(n) / sr
    return (np.sin(2 * np.pi * 55 * t) * np.exp(-t / 0.06) * level).astype(np.float32)


def _snare(sr: int, rng: np.random.Generator, level: float = 0.5) -> np.ndarray:
    """Noise burst plus a 200 Hz body — the backbeat."""
    n = int(0.15 * sr)
    t = np.arange(n) / sr
    noise = rng.standard_normal(n) * np.exp(-t / 0.03) * level
    body = np.sin(2 * np.pi * 200 * t) * np.exp(-t / 0.03) * level * 0.6
    return (noise + body).astype(np.float32)


def _hat(sr: int, rng: np.random.Generator, level: float = 0.12) -> np.ndarray:
    """Short bright noise tick on every beat, so beat tracking has something to lock to."""
    n = int(0.03 * sr)
    return (rng.standard_normal(n) * np.exp(-np.arange(n) / (0.004 * sr)) * level).astype(np.float32)


def drum_pattern(
    beat_times: np.ndarray, *, sr: int = SR, tail_sec: float = 2.0, seed: int = 0
) -> np.ndarray:
    """Render a kick/snare/hat pattern at ``beat_times`` — kick on 1, snare on 3, hat on all.

    Args:
        beat_times: Beat onsets in seconds, ascending. Beat ``i`` is bar position ``i % 4``.
        sr: Sample rate.
        tail_sec: Silence appended after the last beat so the analyser sees a clean end.
        seed: RNG seed for the noise components.

    Returns:
        Mono float32 audio.
    """
    rng = np.random.default_rng(seed)
    beats = np.asarray(beat_times, dtype=np.float64)
    if beats.size == 0:
        return np.zeros(int(tail_sec * sr), dtype=np.float32)
    out = np.zeros(int((float(beats[-1]) + tail_sec) * sr), dtype=np.float32)
    for i, t in enumerate(beats):
        start = int(t * sr)
        for sample in (_hat(sr, rng),) + ((_kick(sr),) if i % 4 == 0 else ()) + (
            (_snare(sr, rng),) if i % 4 == 2 else ()
        ):
            end = min(out.size, start + sample.size)
            if end > start:
                out[start:end] += sample[: end - start]
    return np.clip(out, -1.0, 1.0)


def click_track(
    bpm: float = 120.0, bars: int = 32, *, downbeat_sec: float = 0.37, sr: int = SR, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """A metronomic 4/4 drum pattern.

    Returns:
        ``(audio, beat_times)`` where ``beat_times[0]`` is the first downbeat.
    """
    period = 60.0 / bpm
    beats = downbeat_sec + np.arange(bars * 4) * period
    return drum_pattern(beats, sr=sr, seed=seed), beats


def ramping_click_track(
    bpm_start: float = 120.0,
    bpm_end: float = 126.0,
    bars: int = 40,
    *,
    downbeat_sec: float = 0.25,
    sr: int = SR,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """A drum pattern whose tempo ramps linearly — a stand-in for live-played drums.

    Returns:
        ``(audio, beat_times)``.
    """
    total = bars * 4
    times = []
    t = float(downbeat_sec)
    for i in range(total):
        times.append(t)
        t += 60.0 / (bpm_start + (bpm_end - bpm_start) * (i / total))
    beats = np.asarray(times)
    return drum_pattern(beats, sr=sr, seed=seed), beats


def structured_track(
    bpm: float = 120.0,
    *,
    section_bars: int = 8,
    order: str = "ABABCB",
    downbeat_sec: float = 0.2,
    sr: int = SR,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """A drum bed plus a distinct sustained chord per section letter.

    Each letter gets its own chord and its own energy level, which is what the structural
    segmenter keys on: ``A`` is a quiet low triad, ``B`` a loud bright triad (the "chorus"),
    ``C`` a mid one-off (the "bridge").

    Returns:
        ``(audio, beat_times)``.
    """
    period = 60.0 / bpm
    n_bars = section_bars * len(order)
    audio, beats = click_track(bpm, n_bars, downbeat_sec=downbeat_sec, sr=sr, seed=seed)

    voices: dict[str, tuple[tuple[float, ...], float]] = {
        "A": ((196.0, 233.1, 293.7), 0.18),
        "B": ((329.6, 415.3, 493.9), 0.42),
        "C": ((261.6, 311.1, 392.0), 0.28),
    }
    bar_sec = period * 4
    for index, letter in enumerate(order):
        freqs, level = voices.get(letter, voices["A"])
        start = downbeat_sec + index * section_bars * bar_sec
        end = start + section_bars * bar_sec
        a, b = int(start * sr), min(audio.size, int(end * sr))
        if b <= a:
            continue
        t = np.arange(b - a) / sr
        chord = np.zeros(b - a, dtype=np.float32)
        for f in freqs:
            chord += (np.sin(2 * np.pi * f * t) * level / len(freqs)).astype(np.float32)
        audio[a:b] += chord
    return np.clip(audio, -1.0, 1.0), beats


def silence(seconds: float = 5.0, *, sr: int = SR) -> np.ndarray:
    """Digital silence — the degenerate input every analysis path must survive."""
    return np.zeros(int(seconds * sr), dtype=np.float32)
