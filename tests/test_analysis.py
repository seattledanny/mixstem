"""Tests for :mod:`mixstem.audio.analysis`.

The load-bearing assertions here are numeric. A one-bar error in a section boundary, or a
2% error in the tempo, is the exact defect that ruins an edit — so every test that can
state a tolerance states one, and the tolerances are tight enough to fail on a regression
that a human would hear.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from mixstem.audio import analysis as A
from mixstem.audio import io as aio
from mixstem.contracts import AnalysisResult, Beatgrid, Section, SectionMap

from . import synth

SR = synth.SR

#: Grid tolerances, justified rather than guessed.
#: 0.5 BPM over a 32-bar loop at 120 BPM is ~0.3 s of accumulated slip — already audible,
#: so anything looser would not be protecting anything.
BPM_TOLERANCE = 0.5
#: 25 ms is about 1/20 of a beat at 120 BPM: below the flam threshold the contract cites
#: for splice drift, and comfortably inside what the renderer's transient alignment fixes.
PHASE_TOLERANCE_SEC = 0.025


# ─────────────────────────────────────────────────────────────────────────────
# Beatgrid
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "bpm,downbeat",
    [(90.0, 1.10), (120.0, 0.37), (128.0, 0.05), (174.0, 0.21)],
)
def test_click_track_tempo_is_recovered(bpm: float, downbeat: float) -> None:
    """A metronomic click must come back at the tempo it was generated at."""
    audio, _ = synth.click_track(bpm, bars=32, downbeat_sec=downbeat)
    grid = A.estimate_beatgrid(audio, SR)
    assert grid.bpm == pytest.approx(bpm, abs=BPM_TOLERANCE)


@pytest.mark.parametrize(
    "bpm,downbeat",
    [(90.0, 1.10), (120.0, 0.37), (128.0, 0.05), (174.0, 0.21)],
)
def test_click_track_downbeat_is_recovered(bpm: float, downbeat: float) -> None:
    """The first bar line must land on the beat the pattern's kick was placed on.

    The comparison is modulo one bar: any of the generated downbeats is a correct answer,
    since the analyser has no way to know the track "started" at the first one.
    """
    audio, _ = synth.click_track(bpm, bars=32, downbeat_sec=downbeat)
    grid = A.estimate_beatgrid(audio, SR)
    bar_sec = 4 * 60.0 / bpm
    error = (grid.downbeat_sec - downbeat) % bar_sec
    error = min(error, bar_sec - error)
    assert error < PHASE_TOLERANCE_SEC, f"downbeat off by {error * 1000:.1f} ms"


def test_bar_lines_are_uniform_and_match_seconds_per_bar() -> None:
    """``bars`` must be evenly spaced at exactly ``seconds_per_bar``.

    The whole arrangement pipeline extrapolates bar positions with
    ``downbeat + n * seconds_per_bar``; if the emitted bars disagree with that, every
    splice past the last detected bar lands in the wrong place.
    """
    audio, _ = synth.click_track(120.0, bars=32)
    grid = A.estimate_beatgrid(audio, SR)
    bars = np.asarray(grid.bars)
    assert bars.size > 8
    spacing = np.diff(bars)
    assert np.allclose(spacing, grid.seconds_per_bar, atol=1e-6)
    assert grid.bar_time(0) == pytest.approx(grid.downbeat_sec)
    # Extrapolation past the end stays on the same grid.
    beyond = grid.bar_count + 5
    assert grid.bar_time(beyond) == pytest.approx(bars[-1] + 6 * grid.seconds_per_bar)


def test_beat_times_contain_the_bars() -> None:
    """``bars`` must be a subsequence of ``beat_times`` at a 4-beat stride."""
    audio, _ = synth.click_track(120.0, bars=24)
    grid = A.estimate_beatgrid(audio, SR)
    beats = np.asarray(grid.beat_times)
    bars = np.asarray(grid.bars)
    start = int(np.argmin(np.abs(beats - bars[0])))
    assert np.allclose(beats[start :: grid.beats_per_bar][: bars.size], bars, atol=1e-9)


def test_steady_click_reports_no_drift() -> None:
    """A programmed record must sit well under the drift threshold."""
    audio, _ = synth.click_track(120.0, bars=48)
    grid = A.estimate_beatgrid(audio, SR)
    assert grid.drift_bpm < Beatgrid.TEMPO_DRIFT_THRESHOLD_BPM
    assert not grid.is_drifting


def test_ramping_click_is_detected_as_drifting() -> None:
    """A tempo ramp must trip ``is_drifting`` — this is the live-drums banner."""
    audio, _ = synth.ramping_click_track(120.0, 128.0, bars=48)
    grid = A.estimate_beatgrid(audio, SR)
    assert grid.drift_bpm > Beatgrid.TEMPO_DRIFT_THRESHOLD_BPM, grid.drift_bpm
    assert grid.is_drifting


def test_confidence_is_high_for_a_click_and_zero_for_silence() -> None:
    audio, _ = synth.click_track(120.0, bars=32)
    assert A.estimate_beatgrid(audio, SR).confidence > 0.6
    assert A.estimate_beatgrid(synth.silence(8.0), SR).confidence == 0.0


def test_silence_and_fragments_degrade_instead_of_raising() -> None:
    """Unusable audio returns an empty grid, never an exception."""
    for audio in (synth.silence(6.0), np.zeros(100, dtype=np.float32)):
        grid = A.estimate_beatgrid(audio, SR)
        assert grid.bpm == 0.0
        assert grid.bars == []
        assert grid.bar_count == 0
        assert grid.seconds_per_bar == 0.0


def test_tempo_is_folded_into_the_dj_octave() -> None:
    """A 200 BPM pattern must be reported inside ``[MIN_BPM, MAX_BPM)``."""
    audio, _ = synth.click_track(200.0, bars=48)
    grid = A.estimate_beatgrid(audio, SR)
    assert A.MIN_BPM <= grid.bpm < A.MAX_BPM
    assert grid.bpm == pytest.approx(100.0, abs=BPM_TOLERANCE)


def test_progress_callback_failures_do_not_break_analysis() -> None:
    """A raising progress callback must not take the stage down with it."""

    def explode(fraction: float, message: str) -> None:
        raise RuntimeError("frontend went away")

    audio, _ = synth.click_track(120.0, bars=16)
    grid = A.estimate_beatgrid(audio, SR, progress=explode)
    assert grid.bpm == pytest.approx(120.0, abs=BPM_TOLERANCE)


def test_beat_confidence_bounds() -> None:
    assert A.beat_confidence(np.zeros(0), 43.0, 120.0) == 0.0
    assert A.beat_confidence(np.ones(1000), 43.0, 0.0) == 0.0
    audio, _ = synth.click_track(120.0, bars=24)
    envelope, _ = A._onset_envelopes(audio, SR, A.HOP_LENGTH)
    value = A.beat_confidence(envelope, SR / A.HOP_LENGTH, 120.0)
    assert 0.0 <= value <= 1.0


def test_local_tempo_series_is_empty_for_short_input() -> None:
    times, series = A.local_tempo_series(np.zeros(50), 43.0, 120.0, 0.0)
    assert times.size == 0 and series.size == 0


# ─────────────────────────────────────────────────────────────────────────────
# Bar snapping
# ─────────────────────────────────────────────────────────────────────────────


def _grid(bpm: float = 120.0, bars: int = 64, downbeat: float = 0.0) -> Beatgrid:
    """A synthetic, exact Beatgrid — no audio, no detection, just geometry."""
    spb = 4 * 60.0 / bpm
    bar_times = downbeat + np.arange(bars) * spb
    beat_times = downbeat + np.arange(bars * 4) * (60.0 / bpm)
    return Beatgrid(
        bpm=bpm,
        downbeat_sec=downbeat,
        beat_times=[float(t) for t in beat_times],
        bars=[float(t) for t in bar_times],
        confidence=1.0,
    )


def test_snap_puts_every_boundary_on_a_bar_line() -> None:
    grid = _grid()
    spb = grid.seconds_per_bar
    # Boundaries deliberately placed off-grid by up to a third of a bar.
    raw = [0.0, 8 * spb + 0.3 * spb, 16 * spb - 0.25 * spb, 24 * spb + 0.1 * spb]
    bars, errors = A.snap_times_to_bars(raw, grid, phrase_pull=False)
    assert bars == [0, 8, 16, 24]
    assert all(e < 0.5 for e in errors)


def test_phrase_pull_moves_a_one_bar_stray_onto_the_phrase() -> None:
    """A boundary one bar off a 4-bar phrase gets pulled onto it; two bars off does not."""
    grid = _grid()
    spb = grid.seconds_per_bar
    raw = [0.0, 8 * spb, 17 * spb, 24 * spb]
    pulled, _ = A.snap_times_to_bars(raw, grid, phrase_pull=True)
    assert pulled == [0, 8, 16, 24]
    unpulled, _ = A.snap_times_to_bars(raw, grid, phrase_pull=False)
    assert unpulled == [0, 8, 17, 24]


def test_phrase_pull_respects_a_pickup_offset_phrase_grid() -> None:
    """When sections consistently start at bar%4 == 2, the pull must not force them to 0."""
    grid = _grid()
    spb = grid.seconds_per_bar
    raw = [0.0, 6 * spb, 14 * spb, 22 * spb, 30 * spb]
    bars, _ = A.snap_times_to_bars(raw, grid, phrase_pull=True)
    assert bars == [0, 6, 14, 22, 30]


def test_snap_clamps_and_dedupes() -> None:
    grid = _grid(bars=16)
    spb = grid.seconds_per_bar
    bars, _ = A.snap_times_to_bars([-5.0, 0.01, 0.02, 1000.0], grid, phrase_pull=False)
    assert bars[0] == 0
    assert bars[-1] == 16
    assert bars == sorted(set(bars))


def test_snap_on_an_empty_grid_returns_nothing() -> None:
    empty = Beatgrid(bpm=0.0, downbeat_sec=0.0)
    assert A.snap_times_to_bars([1.0, 2.0], empty) == ([], [])


# ─────────────────────────────────────────────────────────────────────────────
# Section labelling
# ─────────────────────────────────────────────────────────────────────────────


def test_labels_follow_the_documented_heuristic() -> None:
    """intro / verse / chorus / verse / chorus / bridge / chorus / outro."""
    #        0    1    2    3    4    5    6    7
    types = [9, 0, 1, 0, 1, 2, 1, 8]
    energy = [0.2, 0.4, 0.9, 0.4, 0.9, 0.3, 0.9, 0.2]
    labels = A._label_segments(types, energy)
    assert labels == [
        "intro",
        "verse",
        "chorus",
        "verse",
        "chorus",
        "bridge",
        "chorus",
        "outro",
    ]


def test_a_short_repeating_hook_still_wins_chorus() -> None:
    """Hip-hop case: the hook repeats often and is short. Nothing may assume 8 bars."""
    types = [5, 0, 1, 0, 1, 0, 1, 6]
    energy = [0.1, 0.5, 0.8, 0.5, 0.8, 0.5, 0.8, 0.1]
    labels = A._label_segments(types, energy)
    assert labels.count("chorus") == 3
    assert labels.count("verse") == 3


def test_low_energy_one_off_reads_as_a_breakdown_not_a_bridge() -> None:
    types = [7, 0, 1, 0, 3, 1, 8]
    energy = [0.2, 0.6, 0.9, 0.6, 0.05, 0.9, 0.2]
    labels = A._label_segments(types, energy)
    assert labels[4] == "breakdown"


def test_degenerate_segment_counts() -> None:
    assert A._label_segments([], []) == []
    assert A._label_segments([0], [0.5]) == ["verse"]
    assert A._label_segments([0, 1], [0.5, 0.5]) == ["intro", "outro"]


# ─────────────────────────────────────────────────────────────────────────────
# Section detection
# ─────────────────────────────────────────────────────────────────────────────


def test_sections_are_bar_aligned_and_contiguous() -> None:
    """Every boundary sits on a bar line and no bar is claimed twice or skipped."""
    audio, _ = synth.structured_track(120.0, section_bars=8, order="ABABCB")
    grid = A.estimate_beatgrid(audio, SR)
    sections = A.detect_sections(audio, SR, grid)

    assert len(sections) >= 3
    for section in sections:
        assert isinstance(section.start_bar, int) and isinstance(section.end_bar, int)
        assert section.end_bar > section.start_bar
        assert section.start_sec == pytest.approx(grid.bar_time(section.start_bar))
        assert section.end_sec == pytest.approx(grid.bar_time(section.end_bar))
    for previous, current in zip(sections.sections, sections.sections[1:]):
        assert current.start_bar == previous.end_bar
    assert sections.sections[0].start_bar == 0


def test_sections_do_not_run_past_the_end_of_the_audio() -> None:
    """The last section must end inside the file, not on an extrapolated bar."""
    audio, _ = synth.structured_track(120.0, section_bars=8, order="ABAB")
    grid = A.estimate_beatgrid(audio, SR)
    sections = A.detect_sections(audio, SR, grid)
    assert sections.sections[-1].end_sec <= audio.size / SR + 1e-6


def test_first_and_last_sections_are_intro_and_outro() -> None:
    audio, _ = synth.structured_track(120.0, section_bars=8, order="ABABCB")
    grid = A.estimate_beatgrid(audio, SR)
    sections = A.detect_sections(audio, SR, grid)
    assert sections.sections[0].label == "intro"
    assert sections.sections[-1].label == "outro"


def test_detect_sections_degrades_on_an_empty_grid() -> None:
    audio, _ = synth.click_track(120.0, bars=8)
    assert len(A.detect_sections(audio, SR, Beatgrid(bpm=0.0, downbeat_sec=0.0))) == 0


def test_detect_sections_degrades_on_a_featureless_track() -> None:
    """A short, structureless click still returns a usable single-section map."""
    audio, _ = synth.click_track(120.0, bars=8)
    grid = A.estimate_beatgrid(audio, SR)
    sections = A.detect_sections(audio, SR, grid)
    assert len(sections) >= 1
    assert sections.total_bars > 0


def test_no_section_is_shorter_than_the_minimum() -> None:
    audio, _ = synth.structured_track(120.0, section_bars=8, order="ABABCB")
    grid = A.estimate_beatgrid(audio, SR)
    sections = A.detect_sections(audio, SR, grid, min_section_bars=4)
    assert all(s.length_bars >= 4 for s in sections)


# ─────────────────────────────────────────────────────────────────────────────
# Warnings
# ─────────────────────────────────────────────────────────────────────────────


def _sections(*spans: tuple[str, int, int]) -> SectionMap:
    return SectionMap(
        sections=[
            Section(label=label, start_bar=a, end_bar=b, start_sec=float(a), end_sec=float(b))
            for label, a, b in spans
        ]
    )


def test_tempo_drift_warning_fires_above_the_threshold() -> None:
    grid = Beatgrid(bpm=120.0, downbeat_sec=0.0, bars=[0.0, 2.0], drift_bpm=4.1, confidence=0.9)
    warnings = A.build_warnings(grid, _sections(("verse", 0, 8)))
    drift = [w for w in warnings if w.code == "tempo_drift"]
    assert len(drift) == 1
    assert drift[0].severity == "error"
    assert "4.1" in drift[0].message
    assert drift[0].suggested_fallback


def test_moderate_drift_warns_but_does_not_block() -> None:
    grid = Beatgrid(bpm=120.0, downbeat_sec=0.0, bars=[0.0, 2.0], drift_bpm=2.0, confidence=0.9)
    warnings = A.build_warnings(grid, _sections(("verse", 0, 8)))
    drift = [w for w in warnings if w.code == "tempo_drift"]
    assert drift and drift[0].severity == "warn"
    assert not drift[0].is_blocking


def test_no_drift_warning_below_the_threshold() -> None:
    grid = Beatgrid(bpm=120.0, downbeat_sec=0.0, bars=[0.0, 2.0], drift_bpm=0.4, confidence=0.9)
    assert not [w for w in A.build_warnings(grid, _sections(("verse", 0, 8))) if w.code == "tempo_drift"]


def test_short_section_warning_is_aggregated_and_names_the_worst() -> None:
    grid = Beatgrid(bpm=120.0, downbeat_sec=0.0, bars=[0.0, 2.0], confidence=0.9)
    sections = _sections(("intro", 0, 8), ("bridge", 8, 14), ("chorus", 14, 25), ("outro", 25, 33))
    warnings = [w for w in A.build_warnings(grid, sections) if w.code == "short_section"]
    assert len(warnings) == 1, "one banner per record, not one per section"
    assert "Bridge" in warnings[0].message
    assert "6 bars" in warnings[0].message
    assert warnings[0].severity == "warn"


def test_no_short_section_warning_when_everything_is_phrase_aligned() -> None:
    grid = Beatgrid(bpm=120.0, downbeat_sec=0.0, bars=[0.0, 2.0], confidence=0.9)
    sections = _sections(("intro", 0, 8), ("chorus", 8, 24), ("outro", 24, 32))
    assert not [w for w in A.build_warnings(grid, sections) if w.code == "short_section"]


def test_an_odd_intro_or_outro_does_not_warn() -> None:
    """Intro/outro length is not actionable — MixStem replaces both with generated blocks.

    Measured on a 97-track library, warning on *any* odd section fires on 96% of records,
    which makes the banner meaningless. Only material the templates repeat is reported.
    """
    grid = Beatgrid(bpm=120.0, downbeat_sec=0.0, bars=[0.0, 2.0], confidence=0.9)
    sections = _sections(("intro", 0, 7), ("chorus", 7, 23), ("outro", 23, 30))
    assert not [w for w in A.build_warnings(grid, sections) if w.code == "short_section"]


def test_low_confidence_warns_and_a_dead_grid_blocks() -> None:
    soft = Beatgrid(bpm=120.0, downbeat_sec=0.0, bars=[0.0, 2.0, 4.0], confidence=0.2)
    warnings = [w for w in A.build_warnings(soft, _sections(("verse", 0, 8))) if w.code == "low_confidence"]
    assert warnings and warnings[0].severity == "warn"

    dead = Beatgrid(bpm=0.0, downbeat_sec=0.0, bars=[], confidence=0.0)
    blocking = [w for w in A.build_warnings(dead, SectionMap()) if w.code == "low_confidence"]
    assert blocking and blocking[0].severity == "error"


def test_every_warning_offers_a_fallback() -> None:
    """The product rule: MixStem never reports a problem without naming what it will do."""
    grid = Beatgrid(bpm=120.0, downbeat_sec=0.0, bars=[0.0, 2.0], drift_bpm=5.0, confidence=0.1)
    sections = _sections(("intro", 0, 8), ("bridge", 8, 14))
    for warning in A.build_warnings(grid, sections):
        assert warning.suggested_fallback.strip(), warning.code


# ─────────────────────────────────────────────────────────────────────────────
# End-to-end
# ─────────────────────────────────────────────────────────────────────────────


@pytest.fixture()
def structured_wav(tmp_path):
    """A structured synthetic track written to disk as a 44.1 kHz stereo AIFF."""
    audio, _ = synth.structured_track(120.0, section_bars=8, order="ABABCB")
    stereo = np.stack([audio, audio])
    resampled = aio.resample(stereo, SR, 44100)
    path = tmp_path / "Synthetic Artist - Structured Test.aiff"
    aio.write_audio(path, resampled, 44100)
    return path


def test_analyze_end_to_end(structured_wav) -> None:
    result = A.LibrosaAnalyzer().analyze(structured_wav)
    assert isinstance(result, AnalysisResult)
    assert result.track.path == structured_wav
    assert result.track.duration_sec > 60.0
    assert result.beatgrid.bpm == pytest.approx(120.0, abs=BPM_TOLERANCE)
    assert len(result.sections) >= 3
    assert result.sections.total_bars > 0
    assert not result.is_blocked


def test_analysis_result_is_json_serialisable(structured_wav) -> None:
    """The Flask layer serialises ``to_dict()`` verbatim; NaN/inf would break JSON.parse."""
    payload = A.analyze(structured_wav).to_dict()
    text = json.dumps(payload)
    assert "NaN" not in text and "Infinity" not in text
    round_tripped = json.loads(text)
    assert set(round_tripped) == {"track", "beatgrid", "sections", "warnings", "is_blocked"}
    assert round_tripped["beatgrid"]["beats_per_bar"] == 4


def test_analyze_reports_monotonic_progress(structured_wav) -> None:
    seen: list[float] = []
    A.analyze(structured_wav, progress=lambda f, m: seen.append(f))
    assert seen
    assert seen == sorted(seen), "progress must never go backwards"
    assert 0.0 <= seen[0] <= seen[-1] <= 1.0
    assert seen[-1] == pytest.approx(1.0)


def test_analyze_uses_the_decoded_duration_not_the_header(structured_wav) -> None:
    result = A.analyze(structured_wav)
    decoded = aio.load_audio(structured_wav, sample_rate=44100, mono=True)
    assert result.track.duration_sec == pytest.approx(decoded.duration_sec, abs=0.01)


def test_analyze_raises_only_for_real_io_failures(tmp_path) -> None:
    with pytest.raises(aio.DecodeError):
        A.analyze(tmp_path / "does-not-exist.mp3")

    broken = tmp_path / "broken.mp3"
    broken.write_bytes(b"\x00" * 8192)
    with pytest.raises(aio.AudioIOError):
        A.analyze(broken)


def test_analyze_survives_a_silent_file(tmp_path) -> None:
    """A silent file must produce a blocking warning, not a traceback."""
    path = tmp_path / "silence.wav"
    aio.write_audio(path, np.zeros((2, 44100 * 6), dtype=np.float32), 44100)
    result = A.analyze(path)
    assert result.beatgrid.bpm == 0.0
    assert result.is_blocked
    assert [w for w in result.warnings if w.code == "low_confidence"]


def test_readyset_cache_is_absent_and_says_so() -> None:
    """ReadySet has not shipped; the reuse path must return None, never a fake analysis."""
    assert A.readyset_cached_analysis(__file__) is None


def test_default_analyzer_is_a_singleton_and_satisfies_the_protocol() -> None:
    from mixstem.contracts import Analyzer

    analyzer = A.default_analyzer()
    assert analyzer is A.default_analyzer()
    assert isinstance(analyzer, Analyzer)


def test_analyzer_rejects_nonsense_configuration() -> None:
    with pytest.raises(ValueError):
        A.LibrosaAnalyzer(sample_rate=0)
    with pytest.raises(ValueError):
        A.LibrosaAnalyzer(hop_length=-1)


# ─────────────────────────────────────────────────────────────────────────────
# Section merge (#1) + vocal-gap boundary refinement (#2)
# ─────────────────────────────────────────────────────────────────────────────


def _seclist(*spans: tuple[str, int, int]) -> list[Section]:
    return [
        Section(label=label, start_bar=a, end_bar=b, start_sec=float(a), end_sec=float(b))
        for label, a, b in spans
    ]


def test_merge_adjacent_same_label_fuses_a_split_hook() -> None:
    # Disco Inferno case: one ~14-bar chorus was detected as a 6-bar + 8-bar pair.
    secs = _seclist(
        ("intro", 0, 15), ("bridge", 15, 21), ("chorus", 21, 27), ("chorus", 27, 35), ("verse", 35, 45)
    )
    merged = A._merge_adjacent_same_label(secs)
    chor = [s for s in merged if s.label == "chorus"]
    assert len(chor) == 1
    assert (chor[0].start_bar, chor[0].end_bar) == (21, 35)
    assert chor[0].length_bars == 14


def test_merge_leaves_alternating_labels_alone() -> None:
    secs = _seclist(("chorus", 0, 8), ("verse", 8, 16), ("chorus", 16, 24))
    assert len(A._merge_adjacent_same_label(secs)) == 3


def test_merge_requires_contiguity() -> None:
    # Same label but a one-bar gap between them (not touching) → not merged.
    secs = _seclist(("chorus", 0, 8), ("chorus", 10, 18))
    assert len(A._merge_adjacent_same_label(secs)) == 2


def test_merge_confidence_takes_the_max() -> None:
    secs = [
        Section("chorus", 0, 6, 0.0, 6.0, confidence=0.3),
        Section("chorus", 6, 14, 6.0, 14.0, confidence=0.8),
    ]
    merged = A._merge_adjacent_same_label(secs)
    assert len(merged) == 1 and merged[0].confidence == 0.8


def test_vocal_bar_energy_reads_silence_low_and_peak_normalizes() -> None:
    sr = 100
    grid = Beatgrid(bpm=240.0, downbeat_sec=0.0, bars=[0.0, 1.0, 2.0, 3.0])  # 1s bars
    y = np.concatenate([
        np.full(sr, 0.8, np.float32),   # bar 0 loud
        np.zeros(sr, np.float32),       # bar 1 silent (a vocal gap)
        np.full(sr, 0.4, np.float32),   # bar 2 medium
    ])
    e = A.vocal_bar_energy(y, sr, grid, 3)
    assert e.shape == (3,)
    assert e[1] < 0.05                        # the silent bar reads ~0
    assert abs(float(e.max()) - 1.0) < 1e-6   # peak-normalised
    assert e[0] > e[2]                        # louder bar reads higher


def test_vocal_gap_extends_a_hook_cut_short() -> None:
    # Chorus [4,10) then verse [10,16). The sung hook actually runs loud through bar 11, with
    # the real gap at bar 12 — so the structural boundary at 10 cut it. Snap it to the gap.
    secs = _seclist(("chorus", 4, 10), ("verse", 10, 16))
    e = np.array([0.9] * 12 + [0.05] + [0.9] * 3)  # gap at bar 12
    out = A.refine_boundaries_by_vocal_gaps(
        secs, e, lambda b: float(b), window=3, min_section_bars=2, drop=0.35
    )
    assert out[0].end_bar == 12 and out[1].start_bar == 12   # contiguous, moved to the gap
    assert out[0].label == "chorus" and out[0].length_bars == 8


def test_vocal_gap_no_move_without_a_clear_gap() -> None:
    # Constant vocals (rap straight through the boundary) → trust structure, do not move.
    secs = _seclist(("chorus", 4, 10), ("verse", 10, 16))
    out = A.refine_boundaries_by_vocal_gaps(secs, np.full(16, 0.8), lambda b: float(b))
    assert out[0].end_bar == 10 and out[1].start_bar == 10


def test_vocal_gap_ignores_boundaries_not_touching_a_chorus() -> None:
    secs = _seclist(("verse", 0, 8), ("bridge", 8, 16))
    e = np.array([0.9] * 7 + [0.02] + [0.9] * 8)  # a gap at bar 7, but neither side is a chorus
    assert A.refine_boundaries_by_vocal_gaps(secs, e, lambda b: float(b))[0].end_bar == 8


def test_vocal_gap_respects_min_section_bars() -> None:
    # The only gap sits at bar 1, which would leave a 1-bar chorus — the min clamp forbids it.
    secs = _seclist(("chorus", 0, 4), ("verse", 4, 16))
    e = np.array([0.9, 0.02] + [0.9] * 14)
    out = A.refine_boundaries_by_vocal_gaps(
        secs, e, lambda b: float(b), window=3, min_section_bars=2
    )
    assert out[0].end_bar == 4 and out[0].length_bars >= 2   # unchanged, gap was too close


# ─────────────────────────────────────────────────────────────────────────────
# Manual beatgrid via tap-tempo (Phase 1) — the DJ's taps ARE the grid; no folding,
# no downbeat guessing. See `Groovix MixStem - Spec - Manual Beatgrid.md`.
# ─────────────────────────────────────────────────────────────────────────────


def _taps(bpm: float, n: int, *, start: float = 5.0, jitter: float = 0.0, seed: int = 0):
    """n evenly-spaced taps at `bpm`, optionally with ±jitter seconds of tap sloppiness."""
    period = 60.0 / bpm
    rng = np.random.default_rng(seed)
    return [start + i * period + (rng.uniform(-jitter, jitter) if jitter else 0.0)
            for i in range(n)]


def test_beatgrid_from_taps_recovers_tempo_and_phase():
    """Eight clean taps at 120 BPM give an exact grid, marked manual/locked."""
    g = A.beatgrid_from_taps(_taps(120.0, 8, start=5.0), duration_sec=60.0)
    assert abs(g.bpm - 120.0) < BPM_TOLERANCE
    assert abs(g.seconds_per_bar - 2.0) < 1e-6
    assert abs(g.downbeat_sec - 5.0) < PHASE_TOLERANCE_SEC
    assert g.source == "manual" and g.locked is True
    assert g.confidence == 1.0 and g.drift_bpm == 0.0
    assert g.tap_times and len(g.tap_times) == 8


def test_beatgrid_from_taps_does_not_fold_half_time():
    """Tapping 76 BPM must stay 76 — never folded to 152. This is the whole feature:
    the DJ's half-time tap is the authoritative fix for a double-time misdetect."""
    g = A.beatgrid_from_taps(_taps(76.0, 6), duration_sec=60.0)
    assert abs(g.bpm - 76.0) < BPM_TOLERANCE  # NOT ~152


def test_beatgrid_from_taps_rejects_a_double_tap():
    """A fumbled double-tap (an interval ~0 then ~2× median) doesn't corrupt the tempo."""
    clean = _taps(120.0, 7, start=0.0)
    fumbled = clean[:2] + [clean[2] - 0.24] + clean[2:]  # extra tap just before beat 3
    g = A.beatgrid_from_taps(fumbled, duration_sec=20.0)
    assert abs(g.bpm - 120.0) < 3.0


def test_beatgrid_from_taps_downbeat_index_sets_bar_phase():
    """The DJ's flagged tap fixes bar 1 — index 2 puts the downbeat on the third tap."""
    taps = _taps(120.0, 5, start=0.0)  # 0.0, 0.5, 1.0, 1.5, 2.0
    g0 = A.beatgrid_from_taps(taps, duration_sec=10.0, downbeat_index=0)
    g2 = A.beatgrid_from_taps(taps, duration_sec=10.0, downbeat_index=2)
    assert abs(g0.downbeat_sec - 0.0) < PHASE_TOLERANCE_SEC
    assert abs(g2.downbeat_sec - 1.0) < PHASE_TOLERANCE_SEC  # third tap = beat 1


def test_beatgrid_from_taps_two_taps_lower_confidence():
    """2–3 taps set tempo+phase but carry no outlier headroom → confidence 0.9, still locked."""
    g = A.beatgrid_from_taps([0.0, 0.5], duration_sec=10.0)
    assert abs(g.bpm - 120.0) < BPM_TOLERANCE
    assert g.confidence == 0.9 and g.locked is True


def test_beatgrid_from_taps_needs_two_taps():
    with pytest.raises(ValueError):
        A.beatgrid_from_taps([1.0], duration_sec=10.0)


def test_beatgrid_from_taps_sloppy_taps_still_close():
    """±30 ms of human sloppiness across 8 taps still lands the BPM within tolerance."""
    g = A.beatgrid_from_taps(_taps(128.0, 8, jitter=0.030, seed=3), duration_sec=60.0)
    assert abs(g.bpm - 128.0) < 1.5


def test_beatgrid_roundtrips_through_dict():
    """A manual grid survives to_dict → from_dict with its provenance intact."""
    g = A.beatgrid_from_taps(_taps(90.0, 6), duration_sec=60.0)
    d = g.to_dict()
    assert d["source"] == "manual" and d["locked"] is True and len(d["tap_times"]) == 6
    g2 = Beatgrid.from_dict(d)
    assert g2.source == "manual" and g2.locked is True
    assert abs(g2.bpm - g.bpm) < 1e-6 and abs(g2.downbeat_sec - g.downbeat_sec) < 1e-6


def test_detected_grid_dict_carries_default_provenance():
    """A plain detected grid gains the new keys with detected/[]/False defaults."""
    d = Beatgrid(bpm=120.0, downbeat_sec=0.0).to_dict()
    assert d["source"] == "detected" and d["tap_times"] == [] and d["locked"] is False
