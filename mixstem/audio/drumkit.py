"""Synthesized drum kits for the re-drum step sequencer.

Kits are synthesized (not sampled) so MixStem stays self-contained and license-free: an 808
is a pitch-dropping sine with soft saturation, a snare is a body tone plus a noise burst, a
hat is high-passed noise. Each kit is a dict of one-shot mono float32 buffers at a given
sample rate; the sequencer places them on MixStem's exact bar grid.

The 808 can be tuned to a musical note so it sits in key with the track (the "boom" follows
the record's root), which is the whole point of an 808 under an edit.
"""
from __future__ import annotations

import numpy as np

__all__ = ["KITS", "INSTRUMENTS", "synth_kit", "note_to_hz"]

#: The instrument rows a pattern can address, in display order (top → bottom of the grid).
INSTRUMENTS = ("kick", "snare", "clap", "hat", "openhat", "tom", "eight08")

#: Bundled kit names.
KITS = ("808", "909", "acoustic")

_A4 = 440.0
#: Semitone offsets from A within an octave, for note_to_hz.
_NOTE_OFFS = {"C": -9, "C#": -8, "Db": -8, "D": -7, "D#": -6, "Eb": -6, "E": -5,
              "F": -4, "F#": -3, "Gb": -3, "G": -2, "G#": -1, "Ab": -1, "A": 0,
              "A#": 1, "Bb": 1, "B": 2}


def note_to_hz(note: str, octave: int = 1) -> float:
    """Frequency of a note name (e.g. ``"C"`` at octave 1 ≈ 32.70 Hz — a classic 808 root)."""
    semis = _NOTE_OFFS.get(note, 0) + (octave - 4) * 12
    return _A4 * (2.0 ** (semis / 12.0))


def _env(n: int, attack: float, decay: float, sr: int) -> np.ndarray:
    """Percussive amplitude envelope: near-instant attack, exponential decay."""
    t = np.arange(n) / sr
    a = int(max(1, attack * sr))
    env = np.exp(-t / max(1e-4, decay))
    if a > 1:
        env[:a] *= np.linspace(0.0, 1.0, a)
    return env.astype(np.float32)


def _sine_drop(n: int, f0: float, f1: float, drop: float, sr: int) -> np.ndarray:
    """Sine whose frequency glides f0 → f1 over ``drop`` seconds (the kick/808 'pitch drop')."""
    t = np.arange(n) / sr
    k = np.clip(t / max(1e-4, drop), 0.0, 1.0)
    freq = f0 + (f1 - f0) * k
    phase = 2 * np.pi * np.cumsum(freq) / sr
    return np.sin(phase).astype(np.float32)


def _noise(n: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(n).astype(np.float32)


def _hp(x: np.ndarray, cutoff: float, sr: int) -> np.ndarray:
    """One-pole high-pass — enough to shape noise into a hat/snare top."""
    rc = 1.0 / (2 * np.pi * cutoff)
    a = rc / (rc + 1.0 / sr)
    y = np.empty_like(x)
    prev_x = prev_y = 0.0
    for i in range(x.size):
        y[i] = a * (prev_y + x[i] - prev_x)
        prev_x, prev_y = x[i], y[i]
    return y


def _lp(x: np.ndarray, cutoff: float, sr: int) -> np.ndarray:
    """One-pole low-pass."""
    a = (2 * np.pi * cutoff / sr) / (2 * np.pi * cutoff / sr + 1.0)
    y = np.empty_like(x)
    prev = 0.0
    for i in range(x.size):
        prev = prev + a * (x[i] - prev)
        y[i] = prev
    return y


def _sat(x: np.ndarray, drive: float) -> np.ndarray:
    """Soft saturation (tanh) — warmth + glue for the 808 and kick."""
    return np.tanh(x * drive).astype(np.float32)


def _norm(x: np.ndarray, peak: float = 0.9) -> np.ndarray:
    m = float(np.max(np.abs(x))) or 1.0
    return (x / m * peak).astype(np.float32)


# ── one-shot synths ───────────────────────────────────────────────────────────
def _kick(sr: int, *, punchy: bool) -> np.ndarray:
    dur = 0.28 if punchy else 0.40
    n = int(dur * sr)
    body = _sine_drop(n, 150.0 if punchy else 120.0, 48.0, 0.06 if punchy else 0.10, sr)
    body *= _env(n, 0.001, 0.09 if punchy else 0.16, sr)
    click = _noise(n, 1)[: int(0.004 * sr)]
    out = body.copy()
    out[: click.size] += click * 0.5
    return _norm(_sat(out, 1.6 if punchy else 1.2))


def _eight08(sr: int, *, root_hz: float) -> np.ndarray:
    dur = 0.9
    n = int(dur * sr)
    body = _sine_drop(n, root_hz * 2.2, root_hz, 0.05, sr)   # quick drop into the tuned root
    body *= _env(n, 0.002, 0.42, sr)
    return _norm(_sat(body, 1.5), 0.95)


def _snare(sr: int, *, punchy: bool) -> np.ndarray:
    dur = 0.20 if punchy else 0.26
    n = int(dur * sr)
    tone = np.sin(2 * np.pi * (190.0 if punchy else 175.0) * np.arange(n) / sr).astype(np.float32)
    tone *= _env(n, 0.001, 0.06, sr)
    noise = _hp(_noise(n, 2), 1200.0, sr) * _env(n, 0.001, 0.10 if punchy else 0.14, sr)
    return _norm(tone * 0.5 + noise * 0.9)


def _clap(sr: int) -> np.ndarray:
    n = int(0.22 * sr)
    base = _hp(_noise(n, 3), 900.0, sr)
    out = np.zeros(n, np.float32)
    for k, off in enumerate((0.0, 0.009, 0.018, 0.03)):   # 3 quick pre-claps + the body
        s = int(off * sr)
        seg = base[: n - s] * _env(n - s, 0.001, 0.02 if k < 3 else 0.11, sr)
        out[s:] += seg * (0.6 if k < 3 else 1.0)
    return _norm(out)


def _hat(sr: int, *, open_: bool) -> np.ndarray:
    dur = 0.30 if open_ else 0.06
    n = int(dur * sr)
    top = _hp(_noise(n, 4 if open_ else 5), 6500.0, sr)
    top *= _env(n, 0.001, 0.18 if open_ else 0.03, sr)
    return _norm(top, 0.8)


def _tom(sr: int) -> np.ndarray:
    n = int(0.30 * sr)
    body = _sine_drop(n, 180.0, 90.0, 0.12, sr) * _env(n, 0.001, 0.16, sr)
    return _norm(body)


def synth_kit(name: str = "808", *, sr: int = 44100, root_hz: float | None = None) -> dict[str, np.ndarray]:
    """Synthesize a full kit as ``{instrument: mono float32 one-shot}``.

    Args:
        name: One of :data:`KITS` (``"808"`` / ``"909"`` / ``"acoustic"``).
        sr: Sample rate.
        root_hz: Tuning for the 808 boom (default ``C1``). Pass the record's root so the sub
            sits in key. Use :func:`note_to_hz` to convert a key to Hz.

    Returns:
        A dict keyed by :data:`INSTRUMENTS` (missing instruments simply absent for a kit that
        doesn't have them).
    """
    if name not in KITS:
        raise ValueError(f"unknown kit {name!r}; expected one of {KITS}")
    root = float(root_hz) if root_hz else note_to_hz("C", 1)
    punchy = name == "909"
    kit: dict[str, np.ndarray] = {
        "kick": _kick(sr, punchy=punchy),
        "snare": _snare(sr, punchy=punchy),
        "clap": _clap(sr),
        "hat": _hat(sr, open_=False),
        "openhat": _hat(sr, open_=True),
        "tom": _tom(sr),
        "eight08": _eight08(sr, root_hz=root),
    }
    if name == "acoustic":   # rounder: soften the noisy tops a touch
        kit["hat"] = _lp(kit["hat"], 9000.0, sr)
        kit["openhat"] = _lp(kit["openhat"], 9000.0, sr)
    return kit
