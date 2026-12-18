"""Unit tests for the loop-scoring maths in :mod:`mixstem.audio.loops`.

Everything here runs on synthetic numpy arrays: no Demucs, no audio files, no model
weights. That is deliberate — the scoring functions are the part of MixStem that decides
what a DJ actually hears, so they need to be testable in milliseconds and independently of
whether a gigabyte of model weights happens to be on the machine.

The integration-shaped tests at the bottom build a tiny synthetic "record" (a click-track
drums stem plus a sine-wave bass stem) on disk and run the whole finder over it, which
covers the frame/bar bookkeeping that pure-function tests cannot reach.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from mixstem.audio.loops import (
    ANALYSIS_SR,
    DEFAULT_CLEANLINESS_FLOOR,
    DrumLoopFinder,
    GAP_GATE_BEATS,
    GAP_GATE_SECONDS,
    GAP_OK_BEATS,
    GAP_OK_SECONDS,
    GAP_ZERO_BEATS,
    GAP_ZERO_SECONDS,
    LEAD_GATE_BEATS,
    LoopScorecard,
    PREFERRED_LENGTH_BARS,
    _bar_frame_boundaries,
    band_energy,
    cleanliness_score,
    combined_score,
    context_fit,
    detect_fill_bars,
    energy_fit,
    envelope_correlation,
    gap_free_score,
    hf_wash_penalty,
    leading_silent_run,
    loopability_score,
    longest_silent_run,
    no_clean_loop_warning,
    robust_z,
    spectral_cosine,
    spectral_discontinuity,
    sub_bleed_penalty,
    sustain_score,
)
from mixstem.contracts import Beatgrid, LoopCandidate, Section, SectionMap, StemSet


# ─────────────────────────────────────────────────────────────────────────────
# band_energy
# ─────────────────────────────────────────────────────────────────────────────


def test_band_energy_selects_only_the_requested_bins():
    freqs = np.array([0.0, 100.0, 200.0, 300.0])
    mag = np.array(
        [
            [1.0, 1.0],  # 0 Hz
            [2.0, 2.0],  # 100 Hz
            [4.0, 4.0],  # 200 Hz
            [8.0, 8.0],  # 300 Hz
        ]
    )
    # [100, 300) selects the 100 Hz and 200 Hz rows: mean of 4 and 16.
    assert band_energy(mag, freqs, 100.0, 300.0) == pytest.approx([10.0, 10.0])


def test_band_energy_returns_zeros_for_an_empty_band():
    """A band above Nyquist must be silent, not an exception — callers cannot know the SR."""
    freqs = np.array([0.0, 100.0])
    mag = np.ones((2, 5))
    assert np.all(band_energy(mag, freqs, 8000.0, 20000.0) == 0.0)


def test_band_energy_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        band_energy(np.ones((3, 4)), np.array([0.0, 100.0]), 0.0, 50.0)


def test_band_energy_does_not_upcast_a_float32_spectrogram():
    """Guards the memory optimisation: an 85 MB float32 STFT must not become 170 MB."""
    mag = np.ones((4, 3), dtype=np.float32)
    freqs = np.array([0.0, 100.0, 200.0, 300.0])
    out = band_energy(mag, freqs, 0.0, 400.0)
    assert out.dtype == np.float64  # the result accumulates in float64
    assert mag.dtype == np.float32  # ...but the input is untouched


# ─────────────────────────────────────────────────────────────────────────────
# sustain_score — the cymbal-wash detector
# ─────────────────────────────────────────────────────────────────────────────


def test_sustain_score_is_low_for_articulated_hits():
    """A hi-hat pattern: loud spikes, near silence between them."""
    env = np.zeros(64)
    env[::8] = 1.0
    assert sustain_score(env) < 0.05


def test_sustain_score_is_high_for_continuous_wash():
    """A ride cymbal ringing through the whole window never drops."""
    env = np.full(64, 0.8)
    assert sustain_score(env) > 0.9


def test_sustain_score_ranks_wash_above_hits():
    hits = np.zeros(64)
    hits[::8] = 1.0
    wash = hits + 0.5  # same hits, now sitting on a sustained bed
    assert sustain_score(wash) > sustain_score(hits)


def test_sustain_score_handles_silence_and_emptiness():
    assert sustain_score(np.zeros(32)) == 0.0
    assert sustain_score(np.array([])) == 0.0


def test_sustain_score_is_measured_in_decibels_not_linear_energy():
    """Regression guard for the calibration bug that made this detector dead code.

    A ride cymbal 20 dB under the snare peaks is plainly audible, but its *energy* ratio
    is 0.01 — so a linear ratio scored it as silence and no real record ever tripped the
    cymbal-wash penalty. In dB it must land in the middle of the range.
    """
    env = np.full(64, 1.0)
    env[::8] = 100.0  # peaks 20 dB above the bed, in energy terms
    score = sustain_score(env)
    assert 0.25 < score < 0.5
    # 20 dB of the 30 dB range consumed -> 1 - 20/30.
    assert score == pytest.approx(1.0 - 20.0 / 30.0, abs=0.02)


# ─────────────────────────────────────────────────────────────────────────────
# envelope_correlation — the bleed detector
# ─────────────────────────────────────────────────────────────────────────────


def test_envelope_correlation_is_one_for_identical_envelopes():
    a = np.array([0.0, 1.0, 0.2, 0.8, 0.1])
    assert envelope_correlation(a, a) == pytest.approx(1.0)


def test_envelope_correlation_clamps_anticorrelation_to_zero():
    """Anti-correlation is not bleed; a negative r must not read as 'extra clean'."""
    a = np.array([0.0, 1.0, 0.0, 1.0, 0.0])
    assert envelope_correlation(a, -a) == 0.0


def test_envelope_correlation_is_zero_for_degenerate_input():
    assert envelope_correlation(np.zeros(8), np.ones(8)) == 0.0
    assert envelope_correlation([], []) == 0.0
    assert envelope_correlation([1.0], [1.0]) == 0.0


def test_envelope_correlation_truncates_to_the_shorter_input():
    a = np.array([0.0, 1.0, 0.0, 1.0])
    assert envelope_correlation(a, a[:3]) == pytest.approx(envelope_correlation(a[:3], a[:3]))


# ─────────────────────────────────────────────────────────────────────────────
# spectral_cosine / spectral_discontinuity
# ─────────────────────────────────────────────────────────────────────────────


def test_spectral_cosine_bounds():
    a = np.array([1.0, 2.0, 3.0])
    assert spectral_cosine(a, a) == pytest.approx(1.0)
    assert spectral_cosine(a, a * 7.0) == pytest.approx(1.0)  # scale invariant
    assert spectral_cosine(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(0.0)
    assert spectral_cosine(np.zeros(3), a) == 0.0


def test_spectral_discontinuity_is_zero_for_identical_spectra():
    spec = np.array([0.1, 0.5, 0.2])
    assert spectral_discontinuity(spec, spec) == 0.0


def test_spectral_discontinuity_grows_with_level_difference():
    """A loud tail landing on a quiet head is a click even at identical spectral shape."""
    spec = np.array([0.5, 0.5, 0.5])
    small = spectral_discontinuity(spec, spec * 0.5)  # -6 dB
    large = spectral_discontinuity(spec, spec * 0.05)  # -26 dB
    assert 0.0 < small < large
    assert large == pytest.approx(1.0)  # clipped at the reference span


def test_spectral_discontinuity_of_empty_input_is_maximal():
    """No evidence of continuity is not evidence of continuity."""
    assert spectral_discontinuity([], []) == 1.0


# ─────────────────────────────────────────────────────────────────────────────
# The two artefact penalties
# ─────────────────────────────────────────────────────────────────────────────


def test_hf_wash_penalty_is_free_below_the_threshold():
    assert hf_wash_penalty(0.0) == 0.0
    assert hf_wash_penalty(0.25) == 0.0
    assert hf_wash_penalty(1.0) == pytest.approx(1.0)
    assert 0.0 < hf_wash_penalty(0.6) < 1.0


def test_hf_wash_penalty_is_monotonic():
    values = [hf_wash_penalty(s) for s in np.linspace(0.0, 1.0, 21)]
    assert all(b >= a for a, b in zip(values, values[1:]))


def test_sub_bleed_needs_both_ratio_and_sustain():
    """A kick has sub energy but it decays; a bass line's sub energy never stops."""
    kick_only = sub_bleed_penalty(sub_ratio=0.9, sub_sustain=0.05)
    bass_bleed = sub_bleed_penalty(sub_ratio=0.9, sub_sustain=0.95)
    assert kick_only < 0.1
    assert bass_bleed > 0.5
    assert sub_bleed_penalty(sub_ratio=0.1, sub_sustain=1.0) == 0.0


def test_sub_bleed_penalty_tolerates_garbage():
    assert sub_bleed_penalty(float("nan"), 1.0) == 0.0
    assert sub_bleed_penalty(-5.0, 1.0) == 0.0


# ─────────────────────────────────────────────────────────────────────────────
# cleanliness_score
# ─────────────────────────────────────────────────────────────────────────────


def test_cleanliness_is_one_for_a_perfectly_isolated_window():
    assert cleanliness_score(0.0, 0.0, 0.0, 0.0, 0.0) == pytest.approx(1.0)


def test_cleanliness_is_zero_when_the_drums_stem_mirrors_the_record():
    assert cleanliness_score(1.0, 1.0, 1.0, 1.0, 1.0) == pytest.approx(0.0)


def test_cleanliness_falls_as_bleed_rises():
    scores = [cleanliness_score(c, c, 0.0, 0.0, 0.0) for c in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert all(b < a for a, b in zip(scores, scores[1:]))


def test_cymbal_wash_and_bass_bleed_are_independent_penalties():
    """Both failure modes present must score worse than either alone."""
    clean = cleanliness_score(0.1, 0.1, 0.0, 0.0, 0.0)
    wash = cleanliness_score(0.1, 0.1, 1.0, 0.0, 0.0)
    sub = cleanliness_score(0.1, 0.1, 0.0, 1.0, 1.0)
    both = cleanliness_score(0.1, 0.1, 1.0, 1.0, 1.0)
    assert both < wash < clean
    assert both < sub < clean


def test_cleanliness_always_lands_in_the_unit_interval():
    rng = np.random.default_rng(20260723)
    for _ in range(500):
        args = rng.uniform(-0.5, 1.5, size=5)
        assert 0.0 <= cleanliness_score(*args) <= 1.0


# ─────────────────────────────────────────────────────────────────────────────
# loopability / energy / context / combined
# ─────────────────────────────────────────────────────────────────────────────


def test_loopability_rewards_similarity_and_punishes_discontinuity():
    assert loopability_score(1.0, 0.0) == pytest.approx(1.0)
    assert loopability_score(0.0, 1.0) == pytest.approx(0.0)
    assert loopability_score(1.0, 1.0) < loopability_score(1.0, 0.0)


def test_energy_fit_peaks_at_the_reference_level():
    assert energy_fit(0.2, 0.2) == pytest.approx(1.0)
    assert energy_fit(0.1, 0.2) == pytest.approx(energy_fit(0.4, 0.2), rel=1e-9)
    assert energy_fit(0.0, 0.2) == 0.0
    assert energy_fit(0.2, 0.0) == 0.0


def test_energy_fit_rejects_a_near_silent_window():
    """A silent bar is trivially 'clean' and would otherwise win every search."""
    assert energy_fit(0.01, 1.0) == 0.0


def test_context_fit_prefers_a_confident_section_interior():
    sections = SectionMap(
        [
            Section("verse", 0, 16, 0.0, 32.0, confidence=0.9),
            Section("chorus", 16, 32, 32.0, 64.0, confidence=0.9),
        ]
    )
    inside = context_fit(4, 4, sections)
    straddling = context_fit(14, 4, sections)
    outside = context_fit(40, 4, sections)
    assert inside > straddling > outside


def test_context_fit_prefers_phrase_aligned_starts():
    sections = SectionMap([Section("verse", 0, 32, 0.0, 64.0, confidence=0.8)])
    assert context_fit(8, 4, sections) > context_fit(9, 4, sections)


def test_context_fit_is_neutral_without_a_section_map():
    """An unsegmented record must still rank its candidates by audio, not score them 0."""
    assert 0.4 < context_fit(0, 4, None) < 0.8
    assert 0.4 < context_fit(0, 4, SectionMap([])) < 0.8


def test_context_fit_rejects_a_zero_length_window():
    with pytest.raises(ValueError):
        context_fit(0, 0, None)


def test_combined_score_prefers_a_clean_short_loop_over_a_dirty_long_one():
    """The length bonus must stay gentle: an 8-bar cycle full of horn bleed is worse."""
    clean_four = combined_score(0.95, 0.8, 1.0, 0.9, 4)
    dirty_eight = combined_score(0.40, 0.8, 1.0, 0.9, 8)
    assert clean_four > dirty_eight


def test_combined_score_prefers_length_when_everything_else_is_equal():
    assert combined_score(0.8, 0.8, 0.8, 0.8, 8) > combined_score(0.8, 0.8, 0.8, 0.8, 4)


def test_combined_score_rejects_a_zero_length_window():
    with pytest.raises(ValueError):
        combined_score(1.0, 1.0, 1.0, 1.0, 0)


# ─────────────────────────────────────────────────────────────────────────────
# robust_z + fill detection
# ─────────────────────────────────────────────────────────────────────────────


def test_robust_z_flags_an_outlier_without_being_inflated_by_it():
    values = np.array([4.0, 4.0, 4.0, 4.0, 12.0, 4.0, 4.0, 4.0, 4.0])
    assert robust_z(values, 4, neighbourhood=4) > 3.0
    assert robust_z(values, 0, neighbourhood=4) == pytest.approx(0.0, abs=1.0)


def test_robust_z_is_zero_when_neighbours_are_identical():
    """A perfectly programmed loop has no fills, and that is the right answer."""
    assert robust_z(np.full(9, 4.0), 4) == 0.0


def test_robust_z_handles_out_of_range_and_empty_input():
    assert robust_z(np.array([1.0, 2.0]), 9) == 0.0
    assert robust_z(np.array([]), 0) == 0.0


def test_detect_fill_bars_finds_a_busy_bar():
    onsets = np.array([4, 4, 4, 4, 4, 4, 4, 11, 4, 4, 4, 4], dtype=float)
    hf = np.full(12, 1.0)
    fills = detect_fill_bars(onsets, hf)
    assert fills[7]
    assert fills.sum() == 1


def test_detect_fill_bars_finds_a_crash_only_bar():
    """A crash on the downbeat is a fill even with no extra hits."""
    onsets = np.full(12, 4.0)
    hf = np.full(12, 1.0)
    hf[8] = 9.0
    fills = detect_fill_bars(onsets, hf)
    assert fills[8]
    assert fills.sum() == 1


def test_detect_fill_bars_finds_nothing_in_a_machine_loop():
    assert not detect_fill_bars(np.full(16, 4.0), np.full(16, 1.0)).any()


def test_detect_fill_bars_requires_matching_lengths():
    with pytest.raises(ValueError):
        detect_fill_bars(np.zeros(4), np.zeros(5))


# ─────────────────────────────────────────────────────────────────────────────
# Warning construction — mockup §7
# ─────────────────────────────────────────────────────────────────────────────


def test_two_bar_fallback_is_a_warning_not_a_blocker():
    w = no_clean_loop_warning(2)
    assert w.code == "no_clean_loop"
    assert w.severity == "warn"
    assert not w.is_blocking
    assert "2-bar" in w.message
    assert w.suggested_fallback  # the contract requires a concrete fallback


def test_no_loop_at_any_length_blocks_the_render():
    w = no_clean_loop_warning(None)
    assert w.severity == "error"
    assert w.is_blocking
    assert w.suggested_fallback


# ─────────────────────────────────────────────────────────────────────────────
# Bar/frame bookkeeping
# ─────────────────────────────────────────────────────────────────────────────


def test_bar_frame_boundaries_are_ascending_and_bar_aligned():
    grid = Beatgrid(bpm=120.0, downbeat_sec=0.0)  # 2.0 s per bar
    bounds = _bar_frame_boundaries(grid, n_frames=1000, sr=44100, hop=512)
    assert bounds.size >= 2
    assert np.all(np.diff(bounds) > 0)
    assert bounds[0] == 0
    # bar 1 starts at 2.0 s -> 2.0 * 44100 / 512
    assert bounds[1] == round(2.0 * 44100 / 512)
    assert bounds[-1] <= 1000


def test_bar_frame_boundaries_index_matches_the_beatgrid_bar_number():
    """result[n] must be beatgrid bar n, or every candidate's start_bar is off by one."""
    grid = Beatgrid(bpm=120.0, downbeat_sec=1.0)
    bounds = _bar_frame_boundaries(grid, n_frames=2000, sr=44100, hop=512)
    for bar in range(min(5, bounds.size)):
        assert bounds[bar] == round(grid.bar_time(bar) * 44100 / 512)


def test_bar_frame_boundaries_degrade_on_a_dead_grid():
    assert _bar_frame_boundaries(Beatgrid(bpm=0.0, downbeat_sec=0.0), 1000, 44100, 512).size == 0
    assert _bar_frame_boundaries(Beatgrid(bpm=120.0, downbeat_sec=0.0), 0, 44100, 512).size == 0


def test_bar_frame_boundaries_stop_before_a_partial_final_bar():
    """A bar that runs past the end of the file cannot be looped and must not be scored."""
    grid = Beatgrid(bpm=120.0, downbeat_sec=0.0)
    n_frames = 200  # ~2.3 s at hop 512 / 44.1 kHz -> one complete bar plus a bit
    bounds = _bar_frame_boundaries(grid, n_frames, 44100, 512)
    assert bounds[-1] <= n_frames


# ─────────────────────────────────────────────────────────────────────────────
# Scorecard plumbing
# ─────────────────────────────────────────────────────────────────────────────


def test_scorecard_converts_to_a_contract_candidate():
    card = LoopScorecard(
        start_bar=40,
        length_bars=4,
        cleanliness=0.82,
        loopability=0.7,
        energy=0.9,
        context=0.8,
        total=0.79,
        has_fill=True,
        rms=0.31,
    )
    candidate = card.to_candidate()
    assert isinstance(candidate, LoopCandidate)
    assert (candidate.start_bar, candidate.length_bars) == (40, 4)
    assert candidate.cleanliness == pytest.approx(0.82)
    assert candidate.has_fill is True
    assert candidate.end_bar == 44
    # And it must survive serialisation for the API layer.
    assert set(card.to_dict()) >= {"start_bar", "length_bars", "cleanliness", "total"}


# ─────────────────────────────────────────────────────────────────────────────
# End-to-end over a synthetic "record"
# ─────────────────────────────────────────────────────────────────────────────


def _write_synthetic_stems(tmp_path: Path, *, bpm: float, bars: int) -> StemSet:
    """Write a four-stem set: a clean click-track kit plus a sustained sine 'bass'.

    Not music, but it exercises exactly the bookkeeping the pure-function tests cannot:
    STFT framing, bar boundaries, per-bar aggregation and candidate enumeration.
    """
    sf = pytest.importorskip("soundfile")
    sr = ANALYSIS_SR
    spb = (60.0 / bpm) * 4
    total = int(sr * spb * bars)
    t = np.arange(total, dtype=np.float64) / sr

    # Drums: a low thump on every beat plus a short noise burst on 2 and 4, over a steady
    # sixteenth-note hi-hat. The hat matters for more than realism: a real Demucs drums
    # stem never falls to digital silence between kicks — hats, room and cymbal decay keep
    # it ticking over — so the loop finder's gap test (which rejects an internal silent run
    # longer than ~0.3 s at −45 dBFS) would gate a kit-only-on-the-beat pattern as one long
    # hole. The hat fills the ~0.45 s between beats the way a real kit does, so these
    # fixtures exercise the finder the way real separations do.
    drums = np.zeros(total, dtype=np.float32)
    beat = spb / 4.0
    rng = np.random.default_rng(7)
    eighth = beat / 2.0  # hat on every 8th note: a real groove, and off the 16th fill grid
    hat_len = 900
    hat_env = np.exp(-np.arange(hat_len) / 90.0)  # short, articulated: no HF wash penalty
    for n in range(int(bars * 8)):
        i = int(n * eighth * sr)
        hit = (0.06 * rng.standard_normal(hat_len) * hat_env).astype(np.float32)
        m = max(0, min(hat_len, total - i))
        if m > 0:
            drums[i : i + m] += hit[:m]
    for n in range(int(bars * 4)):
        i = int(n * beat * sr)
        env = np.exp(-np.arange(2048) / 300.0)
        drums[i : i + 2048] += (
            0.8 * np.sin(2 * np.pi * 60 * np.arange(2048) / sr) * env
        ).astype(np.float32)[: max(0, min(2048, total - i))]
        if n % 4 in (1, 3):
            burst = (0.35 * rng.standard_normal(1024) * np.exp(-np.arange(1024) / 120.0))
            drums[i : i + 1024] += burst.astype(np.float32)[: max(0, min(1024, total - i))]

    bass = (0.4 * np.sin(2 * np.pi * 55.0 * t)).astype(np.float32)
    silence = np.zeros(total, dtype=np.float32)

    paths = {}
    for name, sig in (
        ("drums", drums),
        ("bass", bass),
        ("other", silence),
        ("vocals", silence),
    ):
        p = tmp_path / f"{name}.wav"
        sf.write(str(p), sig, sr, subtype="FLOAT")
        paths[name] = p
    return StemSet(source_path=tmp_path / "source.mp3", **paths, sample_rate=sr)


def test_finder_returns_clean_candidates_for_a_synthetic_loop(tmp_path):
    pytest.importorskip("librosa")
    bpm = 120.0
    stems = _write_synthetic_stems(tmp_path, bpm=bpm, bars=24)
    grid = Beatgrid(bpm=bpm, downbeat_sec=0.0, confidence=0.9)

    finder = DrumLoopFinder()
    candidates = finder.find_loops(stems, grid, length_bars=4)

    assert candidates, "a perfectly periodic drum pattern must yield 4-bar candidates"
    for c in candidates:
        assert c.length_bars == 4
        assert 0.0 <= c.cleanliness <= 1.0
        assert c.cleanliness >= DEFAULT_CLEANLINESS_FLOOR
        assert c.rms > 0.0
        assert c.end_bar <= 24
    # Overlap suppression: no two candidates may sit on top of each other.
    starts = sorted(c.start_bar for c in candidates)
    assert all(b - a >= 2 for a, b in zip(starts, starts[1:]))


def test_finder_search_reports_every_length_and_the_best(tmp_path):
    pytest.importorskip("librosa")
    stems = _write_synthetic_stems(tmp_path, bpm=120.0, bars=24)
    grid = Beatgrid(bpm=120.0, downbeat_sec=0.0, confidence=0.9)

    result = DrumLoopFinder().search(stems, grid)

    assert result.bar_count > 0
    assert set(result.by_length) == {8, 4, 2}
    assert result.best is not None
    assert result.best_length is not None
    assert result.best_length >= PREFERRED_LENGTH_BARS  # a clean loop needs no banner
    assert not result.is_blocked
    assert not [w for w in result.warnings if w.code == "no_clean_loop"]
    # Every scorecard list is parallel to its candidate list.
    for length, cands in result.by_length.items():
        assert len(result.scorecards[length]) == len(cands)
    # And the whole thing serialises for the API layer.
    payload = result.to_dict()
    assert set(payload) >= {"by_length", "best", "best_length", "warnings", "fill_bars"}


def test_finder_degrades_when_the_drums_stem_is_missing(tmp_path):
    """A missing stem is an expected condition per the contract, not an exception."""
    stems = StemSet(source_path=tmp_path / "nope.mp3", drums=None)
    grid = Beatgrid(bpm=120.0, downbeat_sec=0.0)
    finder = DrumLoopFinder()

    assert finder.find_loops(stems, grid, length_bars=4) == []
    result = finder.search(stems, grid)
    assert result.is_blocked
    assert result.warnings[0].code == "no_clean_loop"
    assert result.best is None


def test_finder_degrades_on_a_dead_beatgrid(tmp_path):
    pytest.importorskip("librosa")
    stems = _write_synthetic_stems(tmp_path, bpm=120.0, bars=8)
    assert DrumLoopFinder().find_loops(stems, Beatgrid(bpm=0.0, downbeat_sec=0.0)) == []


def test_finder_rejects_a_non_positive_length(tmp_path):
    stems = StemSet(source_path=tmp_path / "x.mp3")
    with pytest.raises(ValueError):
        DrumLoopFinder().find_loops(stems, Beatgrid(bpm=120.0, downbeat_sec=0.0), length_bars=0)


def test_finder_returns_nothing_when_the_track_is_shorter_than_the_loop(tmp_path):
    pytest.importorskip("librosa")
    stems = _write_synthetic_stems(tmp_path, bpm=120.0, bars=3)
    grid = Beatgrid(bpm=120.0, downbeat_sec=0.0)
    assert DrumLoopFinder().find_loops(stems, grid, length_bars=8) == []


def test_finder_scores_a_bleeding_drums_stem_below_a_clean_one(tmp_path):
    """The core promise: a drums stem with the bass mixed into it must score worse."""
    pytest.importorskip("librosa")
    sf = pytest.importorskip("soundfile")

    clean_dir = tmp_path / "clean"
    dirty_dir = tmp_path / "dirty"
    clean_dir.mkdir()
    dirty_dir.mkdir()
    clean = _write_synthetic_stems(clean_dir, bpm=120.0, bars=24)
    dirty = _write_synthetic_stems(dirty_dir, bpm=120.0, bars=24)

    # Fold a sustained tonal signal into the "dirty" drums stem — exactly the artefact
    # Demucs leaves behind when a horn line sits on the kit.
    drums, sr = sf.read(str(dirty.drums), dtype="float32")
    t = np.arange(drums.size, dtype=np.float64) / sr
    horn = 0.5 * np.sin(2 * np.pi * 880.0 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.5 * t))
    sf.write(str(dirty.drums), (drums + horn).astype(np.float32), sr, subtype="FLOAT")
    # ...and into the "other" stem, so the correlation has something to find.
    sf.write(str(dirty.other), horn.astype(np.float32), sr, subtype="FLOAT")

    grid = Beatgrid(bpm=120.0, downbeat_sec=0.0, confidence=0.9)
    clean_best = DrumLoopFinder().find_loops(clean, grid, length_bars=4)
    dirty_best = DrumLoopFinder().find_loops(dirty, grid, length_bars=4)

    assert clean_best, "the clean stem must still produce candidates"
    best_clean = max(c.cleanliness for c in clean_best)
    best_dirty = max((c.cleanliness for c in dirty_best), default=0.0)
    assert best_dirty < best_clean


def test_finder_memoises_features_across_lengths(tmp_path):
    """Three lengths must cost one analysis, not three — this is the batch-speed budget."""
    pytest.importorskip("librosa")
    stems = _write_synthetic_stems(tmp_path, bpm=120.0, bars=16)
    grid = Beatgrid(bpm=120.0, downbeat_sec=0.0)
    finder = DrumLoopFinder()

    calls = {"n": 0}
    original = DrumLoopFinder._extract

    def counting(self, *args, **kwargs):
        calls["n"] += 1
        return original(self, *args, **kwargs)

    DrumLoopFinder._extract = counting  # type: ignore[method-assign]
    try:
        finder.find_loops(stems, grid, length_bars=8)
        finder.find_loops(stems, grid, length_bars=4)
        finder.find_loops(stems, grid, length_bars=2)
    finally:
        DrumLoopFinder._extract = original  # type: ignore[method-assign]

    assert calls["n"] == 1


def test_fills_are_tagged_not_filtered(tmp_path):
    """Fills are the variation pool; a search must surface them rather than drop them."""
    pytest.importorskip("librosa")
    sf = pytest.importorskip("soundfile")
    stems = _write_synthetic_stems(tmp_path, bpm=120.0, bars=24)

    # Overwrite bar 9 with a dense sixteenth-note tom run: a fill by any definition.
    drums, sr = sf.read(str(stems.drums), dtype="float32")
    spb = (60.0 / 120.0) * 4
    start = int(9 * spb * sr)
    step = int(spb * sr / 16)
    for k in range(16):
        i = start + k * step
        env = np.exp(-np.arange(1500) / 200.0)
        hit = (0.7 * np.sin(2 * np.pi * 140 * np.arange(1500) / sr) * env).astype(np.float32)
        n = min(hit.size, drums.size - i)
        if n > 0:
            drums[i : i + n] += hit[:n]
    sf.write(str(stems.drums), drums, sr, subtype="FLOAT")

    result = DrumLoopFinder().search(stems, Beatgrid(bpm=120.0, downbeat_sec=0.0))
    assert 9 in result.fill_bars
    # And the flag rides along on any candidate that spans it.
    spanning = [c for c in result.candidates(4) if c.start_bar <= 9 < c.end_bar]
    assert all(c.has_fill for c in spanning)


def test_no_clean_loop_warning_fires_when_nothing_clears_the_floor(tmp_path):
    """Raise the floor above what any real window can reach and the banner must appear.

    But — a record with audible drums must ALWAYS render: even when nothing clears the
    cleanliness floor, the finder falls back to the least-bad cycle rather than returning
    nothing (which leaves the runway with no material and raises RenderError downstream, the
    P.I.M.P. regression). So the banner is a non-blocking ``warn`` and ``best`` is present.
    """
    pytest.importorskip("librosa")
    stems = _write_synthetic_stems(tmp_path, bpm=120.0, bars=16)
    grid = Beatgrid(bpm=120.0, downbeat_sec=0.0)

    result = DrumLoopFinder(cleanliness_floor=1.01).search(stems, grid)

    # Least-bad fallback: a candidate is still offered so the track can render.
    assert result.best is not None
    assert not result.is_blocked
    codes = [w.code for w in result.warnings]
    assert codes == ["no_clean_loop"]
    # The banner is advisory, not blocking — the DJ auditions an imperfect loop.
    assert all(w.severity == "warn" for w in result.warnings if w.code == "no_clean_loop")


def test_math_helpers_never_return_nan():
    """A NaN reaching LoopCandidate.cleanliness serialises to null and blanks the UI."""
    weird = [float("nan"), float("inf"), -float("inf"), 0.0, 1.0]
    for a in weird:
        assert not math.isnan(cleanliness_score(a, a, a, a, a))
        assert not math.isnan(loopability_score(a, a))
        assert not math.isnan(energy_fit(a, 1.0))
        assert not math.isnan(hf_wash_penalty(a))
        assert not math.isnan(sub_bleed_penalty(a, a))


# ─────────────────────────────────────────────────────────────────────────────
# Undrummed records (regression: the silent-loop bug)
# ─────────────────────────────────────────────────────────────────────────────


def _attenuate_drums(stems: StemSet, gain: float) -> None:
    """Rewrite the drums stem in place at ``gain``, leaving the other stems alone."""
    sf = pytest.importorskip("soundfile")
    y, sr = sf.read(str(stems.drums), dtype="float32", always_2d=False)
    sf.write(str(stems.drums), (y * gain).astype("float32"), sr, subtype="FLOAT")


def test_undrummed_record_is_refused_rather_than_looped_from_silence(tmp_path):
    """A record with no drum kit must be refused, not looped from its quietest silence.

    Regression for a real defect found on an acoustic record whose Demucs drums stem sat
    50 dB under the mix: every window was trivially "clean" because every window was
    silent, so the finder returned a confident 8-bar candidate and the renderer built a
    16-bar intro measuring -74 dBFS. Silence sold as a DJ runway is the one failure the
    product must never ship, so the gate is absolute, not relative.
    """
    pytest.importorskip("librosa")
    stems = _write_synthetic_stems(tmp_path, bpm=120.0, bars=16)
    _attenuate_drums(stems, 10 ** (-55.0 / 20.0))  # 55 dB down: no kit
    grid = Beatgrid(bpm=120.0, downbeat_sec=0.0)

    result = DrumLoopFinder().search(stems, grid)

    assert result.best is None, "a silent drums stem must not yield a loop candidate"
    assert not any(result.by_length.values())
    blocking = [w for w in result.warnings if w.is_blocking]
    assert [w.code for w in blocking] == ["no_clean_loop"]
    # The reason must name the real cause. "Every candidate has bleed" would be a lie:
    # nothing bled, there were simply no drums.
    assert "no drum kit" in blocking[0].message.lower()


def test_audible_drums_survive_the_silence_gate(tmp_path):
    """The gate must not fire on a record that merely mixes its drums quietly.

    Calibration evidence from real separations: drum-led records measured between
    +1.6 dB (Beyoncé) and -13.5 dB (Belafonte) drums-to-mix, while the undrummed acoustic
    record measured -50.2 dB. This pins the gate inside that gap so quiet-but-real drums
    keep working.
    """
    pytest.importorskip("librosa")
    stems = _write_synthetic_stems(tmp_path, bpm=120.0, bars=16)
    _attenuate_drums(stems, 10 ** (-20.0 / 20.0))  # quiet, but plainly there
    grid = Beatgrid(bpm=120.0, downbeat_sec=0.0)

    finder = DrumLoopFinder()
    features = finder._get_features(stems, grid)

    assert features is not None
    assert features.has_audible_drums, (
        f"drums {features.drums_to_mix_db:.1f} dB under the mix were wrongly "
        "classified as absent"
    )
    assert finder.search(stems, grid).best is not None


def test_gap_free_score_is_measured_in_seconds():
    """The gap-free score ramps from 1.0 at GAP_OK_SECONDS to 0.0 at GAP_ZERO_SECONDS.

    Seconds, not beats: audible dead air is a duration a listener hears regardless of
    tempo, and the render-side guard and the acceptance test measure the same seconds.
    """
    assert gap_free_score(0.0) == pytest.approx(1.0)
    assert gap_free_score(GAP_OK_SECONDS) == pytest.approx(1.0)
    assert gap_free_score(GAP_ZERO_SECONDS) == pytest.approx(0.0)
    # A 0.30 s downbeat hole — well under a beat, but plainly audible — is heavily penalised.
    assert gap_free_score(0.30) < 0.5
    # Monotonic non-increasing between the anchors.
    assert gap_free_score(0.18) > gap_free_score(0.24) > gap_free_score(0.30)


def test_longest_silent_run_counts_a_leading_hole_at_an_absolute_floor():
    """The gap primitive must see a real sub-floor run, including one at the very start."""
    env = np.array([0.0, 0.0, 0.0, 0.5, 0.5, 0.5], dtype=np.float64)
    assert longest_silent_run(env, floor=0.1) == 3
    # Nothing below the floor -> no run, even for a quiet-but-present envelope.
    assert longest_silent_run(np.full(6, 0.2), floor=0.1) == 0


def test_leading_silent_run_isolates_a_dead_downbeat():
    """``leading_silent_run`` counts only the run the window STARTS on — a dead downbeat."""
    # Silence at the head: three frames before the first hit.
    assert leading_silent_run(np.array([0.0, 0.0, 0.0, 0.5, 0.0]), floor=0.1) == 3
    # A gap in the MIDDLE is not a leading run — the window starts on a hit.
    assert leading_silent_run(np.array([0.5, 0.0, 0.0, 0.0, 0.5]), floor=0.1) == 0
    # A window that begins already sounding has no leading run at all.
    assert leading_silent_run(np.full(6, 0.2), floor=0.1) == 0
    # An entirely silent window is all leading run.
    assert leading_silent_run(np.zeros(4), floor=0.1) == 4


def test_gap_free_score_is_beat_relative_not_fixed_seconds():
    """The gate scales to tempo: the SAME gap that reads as groove at a slow tempo reads as
    a hole at a fast one. This is the P.I.M.P. regression — a fixed 0.35 s gate rejected the
    legitimate half-time groove space of an ~86 BPM record.
    """
    slow_beat = 60.0 / 86.0  # ~0.698 s — P.I.M.P.'s half-time feel
    fast_beat = 60.0 / 160.0  # 0.375 s
    gap = 0.40  # ~0.57 of a slow beat, but ~1.07 of a fast beat

    # At the slow tempo the 0.40 s inter-hit gap is well inside groove space: positive score.
    assert gap_free_score(gap, slow_beat) > 0.5
    # At the fast tempo the same absolute gap is over a whole beat: fully gapped.
    assert gap_free_score(gap, fast_beat) == pytest.approx(0.0)
    # Anchors: full score at GAP_OK_BEATS of a beat, zero at GAP_ZERO_BEATS of a beat.
    assert gap_free_score(GAP_OK_BEATS * slow_beat, slow_beat) == pytest.approx(1.0)
    assert gap_free_score(GAP_ZERO_BEATS * slow_beat, slow_beat) == pytest.approx(0.0)
    # With no tempo it falls back to the fixed-seconds anchors (well defined without a beat).
    assert gap_free_score(0.0, 0.0) == pytest.approx(1.0)
    assert gap_free_score(GAP_ZERO_SECONDS, 0.0) == pytest.approx(0.0)


def test_a_half_time_groove_loop_is_offered_not_rejected(tmp_path):
    """Regression for the P.I.M.P. unrenderable bug: a slow (half-time) record whose
    inter-hit groove gap is ~0.4 s must still yield offerable loops. A fixed 0.35 s gate
    rejected every window and left the runway with no material; the beat-relative gate keeps
    that groove space under one beat, so the finder offers loops and the track renders.
    """
    pytest.importorskip("librosa")
    bpm = 86.0  # half-time feel: one beat is ~0.70 s
    stems = _write_synthetic_stems(tmp_path, bpm=bpm, bars=16)
    grid = Beatgrid(bpm=bpm, downbeat_sec=0.0, confidence=0.9)

    finder = DrumLoopFinder()
    result = finder.search(stems, grid)

    assert result.best is not None, "a half-time drummed record must yield a loop"
    assert not result.is_blocked
    # The synthetic kit is clean, so this is a normal find, not the least-bad fallback.
    assert not any(w.code == "no_clean_loop" for w in result.warnings)


def _carve_silence(stems: StemSet, start_sec: float, dur_sec: float) -> None:
    """Zero a span of the drums stem in place — a silent downbeat/internal hole."""
    sf = pytest.importorskip("soundfile")
    y, sr = sf.read(str(stems.drums), dtype="float32", always_2d=False)
    a = int(start_sec * sr)
    b = min(y.size, int((start_sec + dur_sec) * sr))
    y[a:b] = 0.0
    sf.write(str(stems.drums), y, sr, subtype="FLOAT")


def test_a_silent_downbeat_loop_is_rejected_and_a_gap_free_region_wins(tmp_path):
    """Regression for the Unwritten dropout: a loop with an internal silent run must lose.

    The finder used to feed its gap test the STFT-magnitude envelope (``env_drums``) with a
    floor scaled off the waveform-RMS ``reference_rms`` — two quantities ~45x apart, so the
    floor sat below every silent frame and ``longest_silent_run`` returned 0 for *every*
    window. Every candidate scored ``gapfree=1.0``; a region beginning with ~1.6 s of dead
    air (Natasha Bedingfield "Unwritten", src bar 78 / bars 70-77) out-cleaned the gap-free
    regions and was tiled into the intro and outro as audible silence.

    With the gap test on the correctly-scaled ``rms_env`` at a −45 dBFS floor and a
    BEAT-RELATIVE gate, a window carrying a hole longer than ~one beat scores ``gapfree=0``
    and is kept out of the clean pool, so as long as a genuinely gap-free window exists it
    wins and the holed window is never offered. (The window is still *scored* rather than
    dropped — the finder must never return nothing for a drummed record — it simply sinks.)
    """
    pytest.importorskip("librosa")
    bpm = 120.0  # beat = 0.5 s, so the beat-relative gate sits at ~0.5 s
    beat = 60.0 / bpm
    gate_sec = GAP_GATE_BEATS * beat
    stems = _write_synthetic_stems(tmp_path, bpm=bpm, bars=24)
    spb = (60.0 / bpm) * 4  # 2.0 s per bar
    # Carve a 1.3 s hole across the downbeat of bar 12 — far over the ~1-beat gate.
    _carve_silence(stems, start_sec=12 * spb, dur_sec=1.3)
    grid = Beatgrid(bpm=bpm, downbeat_sec=0.0, confidence=0.9)

    finder = DrumLoopFinder()
    feats = finder._get_features(stems, grid)
    ref = feats.reference_rms

    # The window sitting on the silent downbeat is scored but sinks: its leading hole zeroes
    # gapfree and it is not offerable in the clean pool.
    holed = finder._score_window(feats, 12, 4, None, ref)
    assert holed is not None
    assert holed.gapfree == pytest.approx(0.0)
    assert holed.lead_seconds > gate_sec
    assert not finder._is_offerable(holed, feats.seconds_per_beat)

    # A window away from the hole keeps its gap under the gate and is offered — where the
    # holed window's gap is over a full second, this one's is a fraction of the groove.
    clean = finder._score_window(feats, 0, 4, None, ref)
    assert clean is not None
    assert clean.gap_seconds <= gate_sec
    assert clean.gapfree > 0.5
    assert finder._is_offerable(clean, feats.seconds_per_beat)

    # End to end: a best loop exists, it never starts on (or tiles across) the hole, and
    # every offered candidate is under the beat-relative gate.
    result = finder.search(stems, grid)
    assert result.best is not None
    for length, cands in result.by_length.items():
        for c in cands:
            card = next(s for s in result.scorecards[length] if s.start_bar == c.start_bar)
            assert card.gap_seconds <= gate_sec
            assert card.lead_seconds <= LEAD_GATE_BEATS * beat
            # No offered loop may cover bar 12's silent downbeat.
            assert not (c.start_bar <= 12 < c.start_bar + length)


def test_silence_gate_is_inert_without_other_stems(tmp_path):
    """With no bass/other/vocals there is nothing to be quiet relative to, so never gate.

    A drums-only StemSet is a legitimate input; refusing it for lack of a comparison would
    turn a missing measurement into a false accusation.
    """
    pytest.importorskip("librosa")
    stems = _write_synthetic_stems(tmp_path, bpm=120.0, bars=16)
    drums_only = StemSet(
        source_path=stems.source_path, drums=stems.drums, sample_rate=stems.sample_rate
    )
    grid = Beatgrid(bpm=120.0, downbeat_sec=0.0)

    features = DrumLoopFinder()._get_features(drums_only, grid)

    assert features is not None
    assert features.drums_to_mix_db == 0.0
    assert features.has_audible_drums
