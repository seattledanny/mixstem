"""Step-sequencer render — turn a pattern + kit into a bar-locked drum audio buffer.

A pattern is ``{instrument: [step, step, ...]}`` where each step is a velocity 0–127 (0 = no
hit). The grid is ``steps_per_bar`` wide (16 = sixteenth notes). Hits are placed at exact
sample positions derived from ``seconds_per_bar`` — the same integer-sample bar math the
renderer uses — so the drums lock to MixStem's grid and never drift.

This is the render primitive; the arrangement layer decides WHERE it applies (which sections,
layer-vs-replace) in a later step.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from .drumkit import INSTRUMENTS, synth_kit

__all__ = ["StepPattern", "render_pattern", "DEFAULT_PATTERNS"]

StepPattern = Mapping[str, Sequence[int]]


def _db_to_lin(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def render_pattern(
    pattern: StepPattern,
    *,
    bars: int,
    seconds_per_bar: float,
    sr: int = 44100,
    kit: str | dict = "808",
    steps_per_bar: int = 16,
    level_db: float = 0.0,
    root_hz: float | None = None,
    per_instrument_db: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Render ``pattern`` over ``bars`` bars into a mono float32 buffer.

    Args:
        pattern: ``{instrument: [velocity per step]}``. Steps beyond ``steps_per_bar`` wrap
            to later bars, so a 32-long list at 16 steps/bar fills two bars with distinct
            patterns; a 16-long list repeats every bar.
        bars: How many bars to fill.
        seconds_per_bar: From the track's beatgrid — the exact bar length.
        sr: Sample rate.
        kit: Kit name (synthesized) or a pre-built ``{instrument: buffer}`` dict.
        steps_per_bar: Grid resolution (16 = sixteenths, 8 = eighths).
        level_db: Overall gain on the drum bus.
        root_hz: 808 tuning (passed to the kit if a name is given).
        per_instrument_db: Optional per-row gain trims.

    Returns:
        Mono float32, length ``round(bars * seconds_per_bar * sr)``, soft-clipped to ≤1.0.
    """
    kit_buffers = synth_kit(kit, sr=sr, root_hz=root_hz) if isinstance(kit, str) else kit
    total = int(round(max(0, bars) * seconds_per_bar * sr))
    out = np.zeros(total, dtype=np.float32)
    if total == 0 or steps_per_bar <= 0:
        return out

    step_sec = seconds_per_bar / steps_per_bar
    trims = {k: _db_to_lin(v) for k, v in (per_instrument_db or {}).items()}
    bus = _db_to_lin(level_db)

    for inst, steps in pattern.items():
        one = kit_buffers.get(inst)
        if one is None or one.size == 0:
            continue
        gain = trims.get(inst, 1.0)
        for idx, vel in enumerate(steps):
            v = int(vel or 0)
            if v <= 0:
                continue
            start = int(round(idx * step_sec * sr))
            if start >= total:
                break
            seg = one
            end = start + seg.size
            if end > total:
                seg = seg[: total - start]
                end = total
            out[start:end] += seg * (v / 127.0) * gain

    out *= bus
    # Soft-clip the summed bus so stacked hits never hard-clip on the way into the mix.
    return np.tanh(out).astype(np.float32)


#: A few starter patterns (16 steps/bar) so the sequencer opens on something musical.
DEFAULT_PATTERNS: dict[str, dict[str, list[int]]] = {
    "four_on_floor": {
        "kick":    [110, 0, 0, 0, 110, 0, 0, 0, 110, 0, 0, 0, 110, 0, 0, 0],
        "hat":     [0, 0, 90, 0, 0, 0, 90, 0, 0, 0, 90, 0, 0, 0, 90, 0],
        "clap":    [0, 0, 0, 0, 120, 0, 0, 0, 0, 0, 0, 0, 120, 0, 0, 0],
    },
    "boom_bap": {
        "kick":    [120, 0, 0, 0, 0, 0, 100, 0, 0, 0, 120, 0, 0, 0, 0, 0],
        "snare":   [0, 0, 0, 0, 120, 0, 0, 0, 0, 0, 0, 0, 120, 0, 0, 0],
        "hat":     [90, 0, 90, 0, 90, 0, 90, 0, 90, 0, 90, 0, 90, 0, 90, 0],
    },
    "trap": {
        "kick":    [120, 0, 0, 0, 0, 0, 0, 100, 0, 0, 120, 0, 0, 0, 0, 0],
        "eight08": [120, 0, 0, 0, 0, 0, 0, 100, 0, 0, 120, 0, 0, 0, 0, 0],
        "snare":   [0, 0, 0, 0, 0, 0, 0, 0, 120, 0, 0, 0, 0, 0, 0, 0],
        "hat":     [100, 100, 100, 100, 100, 100, 80, 80, 100, 100, 100, 100, 100, 100, 100, 100],
    },
}
