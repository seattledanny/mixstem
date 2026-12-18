"""Re-drum engine — kit synthesis + step-sequencer render."""
from __future__ import annotations

import numpy as np
import pytest

from mixstem.audio import drumkit, sequencer


def test_note_to_hz_landmarks():
    assert drumkit.note_to_hz("A", 4) == pytest.approx(440.0)
    assert drumkit.note_to_hz("C", 1) == pytest.approx(32.703, abs=0.01)


def test_synth_kit_has_all_instruments_and_makes_sound():
    kit = drumkit.synth_kit("808", sr=44100)
    for inst in drumkit.INSTRUMENTS:
        assert inst in kit
        buf = kit[inst]
        assert buf.dtype == np.float32 and buf.size > 0
        assert float(np.max(np.abs(buf))) > 0.1   # actually audible


def test_808_tuning_follows_root():
    """A lower root → the 808's dominant frequency is lower."""
    lo = drumkit.synth_kit("808", sr=44100, root_hz=drumkit.note_to_hz("C", 1))["eight08"]
    hi = drumkit.synth_kit("808", sr=44100, root_hz=drumkit.note_to_hz("C", 2))["eight08"]

    def dom_freq(x):
        spec = np.abs(np.fft.rfft(x))
        return np.fft.rfftfreq(x.size, 1 / 44100)[int(np.argmax(spec))]

    assert dom_freq(lo) < dom_freq(hi)


def test_unknown_kit_raises():
    with pytest.raises(ValueError):
        drumkit.synth_kit("nope")


def test_render_pattern_length_matches_bars():
    spb = 2.0
    buf = sequencer.render_pattern({"kick": [120] * 16}, bars=4, seconds_per_bar=spb, sr=1000)
    assert buf.size == int(round(4 * spb * 1000))
    assert buf.dtype == np.float32


def test_render_places_hits_on_the_grid():
    # one kick on step 0 and step 8 (beat 3) of a single bar → energy near those positions.
    spb = 2.0; sr = 8000
    buf = sequencer.render_pattern({"kick": [120, 0,0,0,0,0,0,0, 120, 0,0,0,0,0,0,0]},
                                   bars=1, seconds_per_bar=spb, sr=sr, kit="808")
    step = spb / 16
    at0 = np.max(np.abs(buf[: int(0.05 * sr)]))
    at_beat3 = np.max(np.abs(buf[int(8 * step * sr): int(8 * step * sr) + int(0.05 * sr)]))
    quiet = np.max(np.abs(buf[int(4 * step * sr): int(4 * step * sr) + int(0.02 * sr)]))
    assert at0 > 0.2 and at_beat3 > 0.2
    assert quiet < at0   # the off-grid gap is quieter than a hit


def test_render_never_hard_clips():
    # stack every instrument on every step → still soft-clipped ≤ 1.0
    dense = {inst: [127] * 16 for inst in drumkit.INSTRUMENTS}
    buf = sequencer.render_pattern(dense, bars=2, seconds_per_bar=2.0, sr=8000)
    assert float(np.max(np.abs(buf))) <= 1.0


def test_default_patterns_render():
    for name, pat in sequencer.DEFAULT_PATTERNS.items():
        buf = sequencer.render_pattern(pat, bars=2, seconds_per_bar=2.0, sr=8000)
        assert buf.size > 0 and float(np.max(np.abs(buf))) > 0.1, name


def test_empty_bars_returns_empty():
    assert sequencer.render_pattern({"kick": [120]}, bars=0, seconds_per_bar=2.0, sr=1000).size == 0
