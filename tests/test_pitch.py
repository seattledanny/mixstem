"""Tests for the time-preserving pitch shifter and the custom-section render entry point.

Three properties matter most and are asserted hardest, because they are exactly what the
Custom Section Builder relies on:

1. **Length is invariant.** A pitch shift must return the same number of frames it was given
   — the renderer writes a fixed-size slot per block and any drift there tears every later
   seam off the grid.
2. **Pitch actually moves.** A +12 shift lifts a tone one octave (doubles its frequency),
   −12 drops it one octave (halves it). This is the difference between the feature working
   and silently doing nothing.
3. **Zero is a true no-op.** ``0`` semitones returns the input bit-for-bit, so a stem with no
   offset pays no quality or CPU cost.

The final test exercises :func:`render_custom_section` end to end against synthesised 6-stem
audio on disk, confirming the engine mixes six stems and applies a per-stem shift.
"""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from mixstem.audio.pitch import pitch_shift, semitone_ratio
from mixstem.audio.render import output_bar_span, render_custom_section
from mixstem.contracts import (
    Beatgrid,
    CustomSectionSpec,
    StemLayer,
    StemSet,
)

SR = 44100


def _sine(freq: float, seconds: float, sr: int = SR, *, stereo: bool = False) -> np.ndarray:
    """A steady float32 sine — a clean single-fundamental signal for frequency assertions."""
    t = np.arange(int(seconds * sr), dtype=np.float64) / sr
    mono = (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    if not stereo:
        return mono
    return np.stack([mono, mono], axis=1)


def _dominant_freq(x: np.ndarray, sr: int = SR) -> float:
    """Frequency of the strongest spectral bin of a mono signal, in Hz."""
    mono = x if x.ndim == 1 else x.mean(axis=1)
    # A window tames spectral leakage so argmax lands on the true fundamental.
    win = np.hanning(mono.shape[0])
    spectrum = np.abs(np.fft.rfft(mono * win))
    freqs = np.fft.rfftfreq(mono.shape[0], d=1.0 / sr)
    return float(freqs[int(np.argmax(spectrum))])


# ─────────────────────────────────────────────────────────────────────────────
# 1. Length is invariant
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("semitones", [-12.0, -5.0, -0.5, 0.5, 3.0, 7.0, 12.0])
def test_length_preserved_mono(semitones: float) -> None:
    x = _sine(220.0, 1.0)
    out = pitch_shift(x, SR, semitones)
    assert out.shape == x.shape


@pytest.mark.parametrize("semitones", [-12.0, -7.0, 4.0, 12.0])
def test_length_preserved_stereo(semitones: float) -> None:
    x = _sine(220.0, 1.0, stereo=True)
    out = pitch_shift(x, SR, semitones)
    assert out.shape == x.shape
    assert out.shape[1] == 2


def test_length_preserved_odd_lengths() -> None:
    # Non-power-of-two, non-round buffers are the common case (a bar is rarely a tidy count
    # of samples); the length guarantee must hold for them too.
    for n in (12345, 44101, 88201):
        x = np.asarray(0.3 * np.sin(np.linspace(0, 500, n)), dtype=np.float32)
        assert pitch_shift(x, SR, 4.0).shape[0] == n


# ─────────────────────────────────────────────────────────────────────────────
# 2. Pitch actually moves the fundamental
# ─────────────────────────────────────────────────────────────────────────────


def test_up_one_octave_doubles_frequency() -> None:
    x = _sine(220.0, 1.5)
    up = pitch_shift(x, SR, 12.0)
    assert _dominant_freq(up) == pytest.approx(440.0, rel=0.03)


def test_down_one_octave_halves_frequency() -> None:
    x = _sine(440.0, 1.5)
    down = pitch_shift(x, SR, -12.0)
    assert _dominant_freq(down) == pytest.approx(220.0, rel=0.03)


def test_screwed_vocal_shift_lowers_pitch() -> None:
    # The −5 st chopped-and-screwed move: 330 Hz should land near 330 / 2**(5/12).
    x = _sine(330.0, 1.5)
    shifted = pitch_shift(x, SR, -5.0)
    expected = 330.0 / semitone_ratio(5.0)
    assert _dominant_freq(shifted) == pytest.approx(expected, rel=0.04)


def test_semitone_ratio_octave() -> None:
    assert semitone_ratio(12.0) == pytest.approx(2.0)
    assert semitone_ratio(-12.0) == pytest.approx(0.5)
    assert semitone_ratio(0.0) == pytest.approx(1.0)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Zero shift is a bit-identical passthrough
# ─────────────────────────────────────────────────────────────────────────────


def test_zero_semitones_is_bit_identical_mono() -> None:
    x = _sine(261.63, 0.5)
    out = pitch_shift(x, SR, 0.0)
    assert np.array_equal(out, x)


def test_zero_semitones_is_bit_identical_stereo() -> None:
    x = _sine(261.63, 0.5, stereo=True)
    out = pitch_shift(x, SR, 0.0)
    assert np.array_equal(out, x)


def test_sub_cent_shift_is_passthrough() -> None:
    # Under a thousandth of a semitone reads as zero — no phase-vocoder smear for nothing.
    x = _sine(261.63, 0.5)
    assert np.array_equal(pitch_shift(x, SR, 0.0005), x)


def test_non_finite_shift_is_passthrough() -> None:
    x = _sine(261.63, 0.5)
    assert np.array_equal(pitch_shift(x, SR, float("nan")), x)
    assert np.array_equal(pitch_shift(x, SR, float("inf")), x)


def test_tiny_buffer_returns_length_correct() -> None:
    # Too short to shift meaningfully — must still hand back the same length, never raise.
    x = np.asarray([0.1, -0.1, 0.2], dtype=np.float32)
    out = pitch_shift(x, SR, 5.0)
    assert out.shape == x.shape


# ─────────────────────────────────────────────────────────────────────────────
# 4. render_custom_section — six-stem mix + per-stem pitch, end to end
# ─────────────────────────────────────────────────────────────────────────────


def _write_six_stems(tmp_path, sr: int = SR) -> StemSet:
    """Write six distinct-frequency stereo sine stems to disk and return a StemSet.

    Distinct frequencies per stem let a test tell which layers actually made it into the
    mix — a muted stem's frequency must be absent from the output spectrum.
    """
    freqs = {
        "drums": 110.0,
        "bass": 82.0,
        "other": 300.0,
        "vocals": 330.0,
        "guitar": 500.0,
        "piano": 660.0,
    }
    paths: dict[str, object] = {}
    for name, f in freqs.items():
        p = tmp_path / f"{name}.wav"
        sf.write(str(p), _sine(f, 4.0, sr, stereo=True), sr)
        paths[name] = p
    source = tmp_path / "source.wav"
    sf.write(str(source), _sine(220.0, 4.0, sr, stereo=True), sr)
    return StemSet(
        source_path=source,
        drums=paths["drums"],
        bass=paths["bass"],
        other=paths["other"],
        vocals=paths["vocals"],
        guitar=paths["guitar"],
        piano=paths["piano"],
        sample_rate=sr,
    )


def test_render_custom_section_length_and_six_stems(tmp_path) -> None:
    stems = _write_six_stems(tmp_path)
    assert stems.has_six_stems

    grid = Beatgrid(bpm=120.0, downbeat_sec=0.0)  # 2.0 s per 4/4 bar
    spec = CustomSectionSpec(
        name="Chorus (screwed)",
        length_bars=1,
        src_start_bar=0,
        source_label="chorus",
        layers={
            # Keep guitar + piano to prove the two new lanes reach the mix bus.
            "guitar": StemLayer(on=True, level_db=0.0),
            "piano": StemLayer(on=True, level_db=0.0),
            "vocals": StemLayer(on=True, level_db=-3.0, pitch_st=-5.0),
        },
    )

    buf = render_custom_section(spec, stems, grid, sample_rate=SR)

    expected_len = output_bar_span(0, 1, grid.seconds_per_bar, SR)
    assert buf.shape[0] == expected_len
    assert buf.shape[1] == 2
    assert np.max(np.abs(buf)) > 0.0  # not silent — kept stems contributed

    # guitar (500) and piano (660) are kept and un-pitched, so their fundamentals survive.
    mono = buf.mean(axis=1)
    spectrum = np.abs(np.fft.rfft(mono * np.hanning(mono.shape[0])))
    freqs = np.fft.rfftfreq(mono.shape[0], d=1.0 / SR)

    def energy_near(target: float, width: float = 8.0) -> float:
        band = (freqs >= target - width) & (freqs <= target + width)
        return float(spectrum[band].max()) if band.any() else 0.0

    floor = float(np.median(spectrum)) + 1e-6
    assert energy_near(500.0) > floor * 20  # guitar present
    assert energy_near(660.0) > floor * 20  # piano present
    # bass (82) was left off — its fundamental must be essentially absent.
    assert energy_near(82.0) < energy_near(500.0)


def test_render_custom_section_vocals_pitched_down(tmp_path) -> None:
    stems = _write_six_stems(tmp_path)
    grid = Beatgrid(bpm=120.0, downbeat_sec=0.0)

    # Vocals only, shifted −12 st: the 330 Hz stem should reappear near 165 Hz, not 330.
    spec = CustomSectionSpec(
        name="Vocals octave down",
        length_bars=1,
        src_start_bar=0,
        layers={"vocals": StemLayer(on=True, level_db=0.0, pitch_st=-12.0)},
    )
    buf = render_custom_section(spec, stems, grid, sample_rate=SR)
    assert _dominant_freq(buf, SR) == pytest.approx(165.0, rel=0.05)


def test_render_custom_section_four_stem_degrades(tmp_path) -> None:
    # A 4-stem track (no guitar/piano on disk) must still render: the builder degrades to the
    # available layers rather than failing.
    full = _write_six_stems(tmp_path)
    four = StemSet(
        source_path=full.source_path,
        drums=full.drums,
        bass=full.bass,
        other=full.other,
        vocals=full.vocals,
        sample_rate=SR,
    )
    assert four.is_four_stem_complete and not four.has_six_stems

    grid = Beatgrid(bpm=120.0, downbeat_sec=0.0)
    spec = CustomSectionSpec(
        name="Drums + vocals",
        length_bars=1,
        src_start_bar=0,
        layers={
            "drums": StemLayer(on=True),
            "vocals": StemLayer(on=True),
            # guitar kept on but absent from disk — must simply contribute nothing.
            "guitar": StemLayer(on=True),
        },
    )
    buf = render_custom_section(spec, stems=four, beatgrid=grid, sample_rate=SR)
    assert buf.shape[0] == output_bar_span(0, 1, grid.seconds_per_bar, SR)
    assert np.max(np.abs(buf)) > 0.0
