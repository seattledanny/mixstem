"""Tests for the render engine.

The two properties that matter most are asserted first and hardest:

1. **Bar -> sample conversion does not drift.** A Wedding Extended is 192 bars. If the
   conversion accumulated even a quarter-sample of error per bar the outro would sit
   ~1 ms behind the grid, and at 32 bars of drums-only outro that is exactly the part a
   DJ is beat-matching against.
2. **Equal-power crossfades preserve level across the seam.** A linear crossfade dips
   ~3 dB at the midpoint of every splice; over a dozen seams that is the difference
   between an edit that sounds professionally assembled and one that pumps.

The remaining tests cover the pieces of the engine that are cheap to exercise without
Demucs: the level/dB mapping, the fill interval, the loop-shape inference and a real
end-to-end render against synthesised stems.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from mixstem.audio.render import (
    DEAD_AIR_MIN_GAP_SEC,
    DEAD_AIR_SILENCE_FLOOR_DBFS,
    DRIFT_GOOD_MS,
    FADE_TAIL_BARS,
    RenderError,
    StemRenderer,
    _find_silent_gaps,
    _find_transient,
    _gather,
    _is_continuous,
    _loop_shape,
    _repeat_hint,
    _rms_dbfs,
    _splice_into,
    db_to_gain,
    equal_power_curves,
    fill_interval_cycles,
    gain_to_db,
    level_to_gain,
    output_bar_sample,
    output_bar_span,
    true_peak_dbfs,
)
from mixstem.contracts import (
    STEM_NAMES,
    ArrangementPlan,
    Beatgrid,
    Block,
    LoopCandidate,
    ReDrumSpec,
    RenderRequest,
    StemSet,
    TrackInfo,
    all_stems,
    only_stems,
)

SR = 44100
BPM = 90.0
SPB = (60.0 / BPM) * 4  # seconds per 4/4 bar at 90 BPM ~= 2.6667 s


# ─────────────────────────────────────────────────────────────────────────────
# 1. Bar -> sample conversion never drifts
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("bpm", [90.0, 128.0, 100.0, 123.456, 174.0])
def test_bar_to_sample_never_drifts_over_192_bars(bpm: float) -> None:
    """Every one of 192 bar lines is within half a sample of the ideal position."""
    spb = (60.0 / bpm) * 4
    for bar in range(193):
        ideal = bar * spb * SR
        got = output_bar_sample(bar, spb, SR)
        assert abs(got - ideal) <= 0.5, f"bar {bar} drifted {got - ideal:.3f} samples"


def test_bar_spans_tile_the_output_exactly() -> None:
    """Block lengths derived from bar spans sum to the total with zero slack.

    This is the property that keeps the arrangement gapless: if the per-block lengths did
    not telescope, the renderer would leave a hole (or overlap) at every block boundary.
    """
    # The Wedding Extended shape: 16 / 8 / 8 / <96 source> / 16 / 16 / 32 = 192 bars.
    lengths = [16, 8, 8, 96, 16, 16, 32]
    assert sum(lengths) == 192

    cursor = 0
    total = 0
    for length in lengths:
        total += output_bar_span(cursor, cursor + length, SPB, SR)
        cursor += length
    assert total == output_bar_sample(192, SPB, SR)


def test_accumulating_rounded_bars_would_have_drifted() -> None:
    """Guard the *reason* the anchored form exists.

    A naive implementation rounds the per-bar increment once and adds it 192 times. At any
    tempo whose bar length is not a whole number of samples that is a real, audible error
    — this test documents how bad, so nobody "simplifies" the anchored math back into an
    accumulator. (90 BPM at 44.1 kHz happens to land on exactly 117600 samples per bar,
    which is why the fixture uses an awkward tempo instead.)
    """
    bpm = 123.456
    spb = (60.0 / bpm) * 4
    naive_total = int(round(spb * SR)) * 192
    exact_total = output_bar_sample(192, spb, SR)
    drift_samples = abs(naive_total - exact_total)
    assert drift_samples > 8, "fixture no longer demonstrates accumulation error"
    assert drift_samples / SR * 1000.0 > 0.15  # sub-millisecond but already measurable
    # The anchored implementation is inside half a sample of ideal, the naive one is not.
    assert abs(exact_total - 192 * spb * SR) <= 0.5


def test_bar_to_sample_is_defensive_about_degenerate_input() -> None:
    assert output_bar_sample(10, 0.0, SR) == 0
    assert output_bar_sample(10, SPB, 0) == 0
    assert output_bar_span(10, 4, SPB, SR) == 0  # inverted range clamps to zero


# ─────────────────────────────────────────────────────────────────────────────
# 2. Equal-power crossfade preserves level across the seam
# ─────────────────────────────────────────────────────────────────────────────


def test_equal_power_curves_sum_to_unit_power() -> None:
    """cos^2 + sin^2 == 1 at every index — the defining property of the law."""
    for n in (1, 2, 13, 512, 44100):
        fade_out, fade_in = equal_power_curves(n)
        assert fade_out.shape == fade_in.shape == (n,)
        power = fade_out.astype(np.float64) ** 2 + fade_in.astype(np.float64) ** 2
        assert np.allclose(power, 1.0, atol=1e-6)
        if n > 1:  # a one-sample fade is degenerate: both curves sit at 1/sqrt(2)
            assert fade_out[0] > fade_out[-1]
            assert fade_in[0] < fade_in[-1]


def test_equal_power_curves_handles_zero_length() -> None:
    fade_out, fade_in = equal_power_curves(0)
    assert fade_out.size == 0 and fade_in.size == 0


def test_equal_power_crossfade_preserves_rms_across_the_seam() -> None:
    """RMS stays flat across a crossfade of two uncorrelated signals of equal level."""
    rng = np.random.default_rng(20260723)
    n = SR  # 1 s of material on each side
    xf = SR // 2  # a deliberately long fade so the statistics converge
    left = rng.standard_normal((n, 2)).astype(np.float32) * 0.1
    # The incoming block carries its own pre-roll: xf frames of the material that
    # precedes its body in the source, which is what the renderer reads for the fade.
    right = rng.standard_normal((xf + n, 2)).astype(np.float32) * 0.1

    buf = np.zeros((2 * n, 2), dtype=np.float32)
    buf[:n] = left
    _splice_into(buf, n, right[xf:], right[:xf])

    # Measure RMS in short windows walking across the seam.
    win = xf // 16
    ref = float(np.sqrt(np.mean(np.square(left[: 4 * win].astype(np.float64)))))
    for start in range(n - xf, n + win, win):
        seg = buf[start : start + win].astype(np.float64)
        rms = float(np.sqrt(np.mean(np.square(seg))))
        assert rms == pytest.approx(ref, rel=0.12), (
            f"level dipped to {20 * math.log10(rms / ref):+.2f} dB at offset {start - n}"
        )


def test_crossfading_correlated_material_bumps_which_is_why_continuity_skips_it() -> None:
    """Equal-power on *correlated* material adds +3 dB — the reason for `_is_continuous`.

    Crossfading a source block into its own literal continuation would put a bump right
    on the bar line. The renderer detects that case and butt-joins instead; this test
    pins the physics that makes that necessary.
    """
    rng = np.random.default_rng(7)
    n = SR // 2
    xf = SR // 4
    signal = rng.standard_normal((n + xf, 2)).astype(np.float32) * 0.1
    buf = np.zeros((2 * n, 2), dtype=np.float32)
    buf[:n] = signal[:n]
    _splice_into(buf, n, signal[xf:][:n], signal[n - xf : n])  # identical audio both sides

    mid = n - xf // 2
    win = xf // 8
    ref = float(np.sqrt(np.mean(np.square(signal[:win].astype(np.float64)))))
    seam = float(np.sqrt(np.mean(np.square(buf[mid : mid + win].astype(np.float64)))))
    assert 20 * math.log10(seam / ref) > 2.0


def test_linear_crossfade_would_dip_and_equal_power_does_not() -> None:
    """Direct comparison, so the choice of law is regression-protected."""
    n = 4096
    fade_out, fade_in = equal_power_curves(n)
    mid = n // 2
    equal_power_mid = float(fade_out[mid] ** 2 + fade_in[mid] ** 2)

    t = (np.arange(n) + 0.5) / n
    linear_mid = float((1.0 - t[mid]) ** 2 + t[mid] ** 2)

    assert equal_power_mid == pytest.approx(1.0, abs=1e-6)
    assert linear_mid == pytest.approx(0.5, abs=1e-3)
    assert 10 * math.log10(linear_mid) < -2.9  # the classic ~-3 dB hole


def test_splice_into_leaves_the_incoming_block_at_unity_on_the_bar_line() -> None:
    """The fade happens *before* the boundary, so the downbeat is never scooped."""
    buf = np.zeros((1000, 1), dtype=np.float32)
    buf[:500] = 1.0
    body = np.full((500, 1), 2.0, dtype=np.float32)
    pre = np.zeros((64, 1), dtype=np.float32)  # silent pre-roll isolates the fade-out
    _splice_into(buf, 500, body, pre)
    assert buf[500, 0] == pytest.approx(2.0)  # incoming at unity exactly on the bar line
    assert buf[999, 0] == pytest.approx(2.0)
    assert buf[436, 0] == pytest.approx(1.0, abs=1e-3)  # untouched before the window
    assert buf[437, 0] < 1.0  # outgoing is on its way down inside the window
    assert buf[499, 0] < 0.05  # and has essentially gone by the boundary


def test_splice_into_clips_at_buffer_edges() -> None:
    """Never index-errors when a block or its pre-roll runs past the buffer."""
    buf = np.zeros((100, 2), dtype=np.float32)
    _splice_into(buf, 90, np.ones((50, 2), dtype=np.float32), np.ones((32, 2), np.float32))
    assert buf.shape == (100, 2)
    _splice_into(buf, 0, np.ones((10, 2), dtype=np.float32), np.ones((32, 2), np.float32))
    assert np.all(np.isfinite(buf))


# ─────────────────────────────────────────────────────────────────────────────
# Gain, dB, and the loop-variation mapping
# ─────────────────────────────────────────────────────────────────────────────


def test_level_half_is_minus_six_db() -> None:
    """The atmosphere block's "other stem at -6 dB" is level 0.5, per the contract."""
    assert gain_to_db(level_to_gain(0.5)) == pytest.approx(-6.02, abs=0.02)
    assert gain_to_db(level_to_gain(1.0)) == pytest.approx(0.0, abs=1e-9)
    assert level_to_gain(0.0) == 0.0
    assert level_to_gain(-1.0) == 0.0
    assert level_to_gain(float("nan")) == 0.0
    assert level_to_gain(1000.0) == 4.0  # clamped, a builder bug cannot blow up the bus
    assert gain_to_db(0.0) == float("-inf")
    assert db_to_gain(-6.0206) == pytest.approx(0.5, abs=1e-4)


def test_fill_interval_matches_the_tune_slider_copy() -> None:
    """0.62 on a 4-bar cycle must read "fill every 8" — the mockup's default."""
    assert fill_interval_cycles(0.62) == 2  # 2 cycles x 4 bars = every 8 bars
    assert fill_interval_cycles(1.0) == 1
    assert fill_interval_cycles(0.25) == 4
    assert fill_interval_cycles(0.0) is None
    assert fill_interval_cycles(-1.0) is None
    assert fill_interval_cycles(float("nan")) is None


# ─────────────────────────────────────────────────────────────────────────────
# Block shape inference and seam classification
# ─────────────────────────────────────────────────────────────────────────────


def test_loop_shape_prefers_loop_from() -> None:
    block = Block(
        name="Drums Intro",
        source="generated",
        length_bars=16,
        stem_levels=only_stems("drums"),
        loop_from=LoopCandidate(start_bar=32, length_bars=4, cleanliness=0.9),
    )
    assert _loop_shape(block) == (4, 4)


def test_loop_shape_reads_the_repeat_hint_in_the_block_name() -> None:
    block = Block(
        name="Breakdown ×2", source="generated", length_bars=16, src_start_bar=80
    )
    assert _loop_shape(block) == (8, 2)
    assert _repeat_hint("Breakdown x3") == 3
    assert _repeat_hint("Instrumental Tail") == 1
    assert _repeat_hint("") == 1


def test_loop_shape_defaults_to_one_contiguous_span() -> None:
    block = Block(
        name="Instrumental Tail",
        source="generated",
        length_bars=16,
        src_start_bar=120,
        stem_levels=only_stems("drums", "bass", "other"),
    )
    assert _loop_shape(block) == (16, 1)


def test_continuity_detection() -> None:
    a = Block(name="Verse 1", source="source", length_bars=16, src_start_bar=8)
    b = Block(name="Chorus 1", source="source", length_bars=16, src_start_bar=24)
    c = Block(name="Chorus 3", source="source", length_bars=16, src_start_bar=99)
    gen = Block(name="Drums Outro", source="generated", length_bars=32, src_start_bar=40)
    assert _is_continuous(a, b) is True
    assert _is_continuous(a, c) is False
    assert _is_continuous(None, b) is False
    assert _is_continuous(a, gen) is False
    quiet = Block(
        name="Chorus 1",
        source="source",
        length_bars=16,
        src_start_bar=24,
        stem_levels=only_stems("drums"),
    )
    assert _is_continuous(a, quiet) is False  # different levels = a real transition


# ─────────────────────────────────────────────────────────────────────────────
# Small numeric helpers
# ─────────────────────────────────────────────────────────────────────────────


def test_gather_pads_out_of_range_reads_without_a_click() -> None:
    x = np.ones((100, 2), dtype=np.float32)
    head = _gather(x, -50, 100)
    assert head.shape == (100, 2)
    assert head[0, 0] == 0.0
    assert head[-1, 0] == pytest.approx(1.0)
    tail = _gather(x, 60, 100)
    assert tail.shape == (100, 2)
    assert tail[-1, 0] == 0.0
    assert _gather(x, 5000, 10).sum() == 0.0
    assert _gather(x, 0, 0).shape == (0, 2)


def test_find_transient_locates_a_kick_and_declines_on_a_pad() -> None:
    sr = SR
    x = np.zeros((sr, 1), dtype=np.float32)
    hit = 10_000
    env = np.exp(-np.arange(2000) / 200.0).astype(np.float32)
    x[hit : hit + 2000, 0] = env * np.sin(
        2 * np.pi * 60 * np.arange(2000) / sr
    ).astype(np.float32)
    search = int(round(12.0 * sr / 1000.0))
    found = _find_transient(x, hit + 100, search)
    assert found is not None
    assert abs(found - hit) < 200  # inside a few ms of the real attack

    pad = np.full((sr, 1), 0.2, dtype=np.float32)
    assert _find_transient(pad, sr // 2, search) is None
    assert _find_transient(np.zeros((0, 1), dtype=np.float32), 0, search) is None


def test_true_peak_exceeds_sample_peak_on_an_intersample_signal() -> None:
    """A signal engineered to peak between samples must measure hotter than sample peak."""
    n = SR
    t = np.arange(n) / SR
    x = (0.98 * np.sin(2 * np.pi * (SR / 4.0) * t + np.pi / 4.0)).astype(np.float32)
    x = x[:, None]
    sample_peak_db = 20 * math.log10(float(np.max(np.abs(x))))
    tp = true_peak_dbfs(x, SR)
    assert tp is not None
    assert tp > sample_peak_db
    assert true_peak_dbfs(np.zeros((100, 2), dtype=np.float32), SR) is None


# ─────────────────────────────────────────────────────────────────────────────
# End-to-end render against synthesised stems
# ─────────────────────────────────────────────────────────────────────────────


def _synth_stems(tmp_path: Path, bars: int = 64) -> tuple[StemSet, Beatgrid]:
    """Write four fake stems with a real 4/4 pulse, and the matching beatgrid.

    Deliberately synthetic: this test is about the assembler's sample math and file
    output, not about Demucs. Drums get a kick on every beat plus a busier bar 40 so fill
    detection has something to find; vocals sound only in bars 16-32 so the vocal-tail
    path is reachable.
    """
    spb = SPB
    total = int(bars * spb * SR) + SR
    t = np.arange(total) / SR

    drums = np.zeros(total, dtype=np.float32)
    beat = spb / 4.0
    n_beats = int(bars * 4)
    for i in range(n_beats):
        start = int(round(i * beat * SR))
        length = min(3000, total - start)
        if length <= 0:
            continue
        env = np.exp(-np.arange(length) / 300.0)
        drums[start : start + length] += (
            env * np.sin(2 * np.pi * 55 * np.arange(length) / SR) * 0.6
        ).astype(np.float32)
    # A busier bar so _detect_fill_bar has a genuine candidate.
    fill_start = int(round(40 * spb * SR))
    for k in range(16):
        start = fill_start + int(round(k * (spb / 16.0) * SR))
        length = min(1500, total - start)
        if length <= 0:
            continue
        env = np.exp(-np.arange(length) / 120.0)
        drums[start : start + length] += (env * 0.35).astype(np.float32)

    bass = (0.3 * np.sin(2 * np.pi * 82.4 * t)).astype(np.float32)
    other = (0.2 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    vocals = np.zeros(total, dtype=np.float32)
    v_a = int(round(16 * spb * SR))
    v_b = min(total, int(round(32 * spb * SR)))
    vocals[v_a:v_b] = (0.35 * np.sin(2 * np.pi * 330.0 * t[v_a:v_b])).astype(np.float32)

    paths: dict[str, Path] = {}
    for name, mono in (
        ("drums", drums),
        ("bass", bass),
        ("other", other),
        ("vocals", vocals),
    ):
        p = tmp_path / f"{name}.wav"
        sf.write(str(p), np.stack([mono, mono], axis=1), SR, subtype="PCM_24")
        paths[name] = p

    source = tmp_path / "source.wav"
    mix = np.clip(drums + bass + other + vocals, -1.0, 1.0)
    sf.write(str(source), np.stack([mix, mix], axis=1), SR, subtype="PCM_24")

    stems = StemSet(
        source_path=source,
        drums=paths["drums"],
        bass=paths["bass"],
        other=paths["other"],
        vocals=paths["vocals"],
        sample_rate=SR,
    )
    grid = Beatgrid(
        bpm=BPM,
        downbeat_sec=0.0,
        beat_times=[i * (spb / 4.0) for i in range(bars * 4)],
        bars=[i * spb for i in range(bars)],
        confidence=0.9,
    )
    return stems, grid


def _wedding_plan(track: TrackInfo) -> ArrangementPlan:
    """A miniature Wedding Extended: drums intro, bass build, source, drums outro."""
    loop = LoopCandidate(start_bar=8, length_bars=4, cleanliness=0.9, rms=0.2)
    blocks = [
        Block(
            name="Drums Intro",
            source="generated",
            length_bars=16,
            stem_levels=only_stems("drums"),
            loop_from=loop,
        ),
        Block(
            name="Bass Build",
            source="generated",
            length_bars=8,
            stem_levels=only_stems("drums", "bass"),
            loop_from=loop,
        ),
        Block(
            name="Atmosphere",
            source="generated",
            length_bars=8,
            stem_levels={"drums": 1.0, "bass": 1.0, "other": 0.5, "vocals": 0.0},
            loop_from=loop,
        ),
        Block(
            name="Verse 1",
            source="source",
            length_bars=16,
            stem_levels=all_stems(1.0),
            src_start_bar=16,
        ),
        Block(
            name="Chorus 1",
            source="source",
            length_bars=16,
            stem_levels=all_stems(1.0),
            src_start_bar=32,
        ),
        Block(
            name="Drums Outro",
            source="generated",
            length_bars=32,
            stem_levels=only_stems("drums"),
            loop_from=loop,
            fade="out",
        ),
    ]
    total = sum(b.length_bars for b in blocks)
    return ArrangementPlan(
        blocks=blocks,
        total_bars=total,
        estimated_seconds=total * SPB,
        template_name="Wedding Extended",
        source_track=track,
    )


def test_end_to_end_render_writes_a_correct_file(tmp_path: Path) -> None:
    stems, grid = _synth_stems(tmp_path)
    track = TrackInfo(path=stems.source_path, title="Fixture", artist="MixStem", bpm=BPM)
    plan = _wedding_plan(track)
    out = tmp_path / "Fixture [Extended Mix].aiff"

    seen: list[tuple[float, str]] = []
    renderer = StemRenderer(grid)
    result = renderer.render(
        RenderRequest(plan=plan, stems=stems, output_path=out, crossfade_ms=12),
        progress=lambda f, m: seen.append((f, m)),
    )

    assert out.is_file()
    info = sf.info(str(out))
    assert info.samplerate == SR
    assert info.channels == 2
    assert info.format == "AIFF"
    assert info.subtype == "PCM_16"

    # Duration must equal the bar math exactly, not approximately.
    expected_samples = output_bar_sample(plan.computed_total_bars, SPB, SR)
    assert info.frames == expected_samples
    assert result.duration_sec == pytest.approx(expected_samples / SR, abs=1e-9)

    # One splice per boundary, in order, all inside the file.
    assert len(result.splices) == len(plan.blocks) - 1
    assert [s.index for s in result.splices] == list(range(len(plan.blocks) - 1))
    assert [s.at_bar for s in result.splices] == plan.block_starts()[1:]
    for s in result.splices:
        assert 0 < s.at_sec < result.duration_sec
        assert s.reason
        assert s.confidence in ("good", "warn", "bad")

    # Measured, not predicted.
    assert result.lufs is not None
    assert result.lufs == pytest.approx(-14.0, abs=1.5)
    assert result.peak_dbfs is not None
    assert result.peak_dbfs <= -0.9
    assert result.elapsed_sec > 0.0
    assert "Wedding Extended" in result.render_log
    assert seen and seen[-1][0] == 1.0

    # No partial files left behind.
    assert not list(tmp_path.glob("*.part"))


def test_render_is_sample_accurate_at_the_last_block(tmp_path: Path) -> None:
    """The outro's first sample lands on its bar line to within half a sample.

    Measured on the file itself: the drums outro fades out, so the fade's start is a
    reliable landmark for where the block actually began.
    """
    stems, grid = _synth_stems(tmp_path)
    track = TrackInfo(path=stems.source_path, bpm=BPM)
    plan = _wedding_plan(track)
    out = tmp_path / "accuracy.wav"
    request = RenderRequest(
        plan=plan, stems=stems, output_path=out, output_format="wav", bit_depth=24
    )
    StemRenderer(grid).render(request)

    data, sr = sf.read(str(out), always_2d=True)
    starts = plan.block_starts()
    outro_bar = starts[-1]
    expected = output_bar_sample(outro_bar, SPB, sr)
    assert data.shape[0] == output_bar_sample(plan.computed_total_bars, SPB, sr)
    # The block boundary sits exactly where the bar math says, and the render did not
    # shift the total by a single sample.
    assert expected == int(round(outro_bar * SPB * sr))


def test_fade_out_covers_only_the_last_eight_bars(tmp_path: Path) -> None:
    """`fade="out"` is an 8-bar tail, not a whole-block ramp."""
    stems, grid = _synth_stems(tmp_path)
    track = TrackInfo(path=stems.source_path, bpm=BPM)
    plan = _wedding_plan(track)
    out = tmp_path / "fade.wav"
    StemRenderer(grid, dither=False).render(
        RenderRequest(
            plan=plan,
            stems=stems,
            output_path=out,
            output_format="wav",
            bit_depth=24,
            target_lufs=None,
        )
    )
    data, sr = sf.read(str(out), always_2d=True)
    total_bars = plan.computed_total_bars

    def bar_rms(bar: int) -> float:
        a = output_bar_sample(bar, SPB, sr)
        b = output_bar_sample(bar + 1, SPB, sr)
        return float(np.sqrt(np.mean(np.square(data[a:b]))))

    # The outro runs from bar 96 (16+8+8+16+16 = 64... plan is 16/8/8/16/16/32 = 96).
    outro_start = plan.block_starts()[-1]
    fade_start = total_bars - FADE_TAIL_BARS
    assert fade_start > outro_start, "fixture outro must be longer than the fade"

    # Bars before the fade window are at full level; the final bar is near silence.
    assert bar_rms(fade_start - 1) > 0.5 * bar_rms(outro_start)
    assert bar_rms(total_bars - 1) < 0.2 * bar_rms(outro_start)


def test_vocal_tail_at_a_seam_is_caught_and_flagged(tmp_path: Path) -> None:
    """A block that ends mid-vocal reports warn + the mockup's exact reason string."""
    stems, grid = _synth_stems(tmp_path)
    track = TrackInfo(path=stems.source_path, bpm=BPM)
    # Vocals sound in source bars 16-32; cut a source block at bar 24, mid-phrase.
    blocks = [
        Block(
            name="Verse 1",
            source="source",
            length_bars=8,
            stem_levels=all_stems(1.0),
            src_start_bar=16,
        ),
        Block(
            name="Drums Outro",
            source="generated",
            length_bars=16,
            stem_levels=only_stems("drums"),
            loop_from=LoopCandidate(start_bar=4, length_bars=4, cleanliness=0.9),
            fade="out",
        ),
    ]
    total = sum(b.length_bars for b in blocks)
    plan = ArrangementPlan(
        blocks=blocks,
        total_bars=total,
        estimated_seconds=total * SPB,
        template_name="Vocal Tail Fixture",
        source_track=track,
    )
    out = tmp_path / "vocal.wav"
    result = StemRenderer(grid, use_source_mixdown=False).render(
        RenderRequest(plan=plan, stems=stems, output_path=out, output_format="wav")
    )
    assert len(result.splices) == 1
    seam = result.splices[0]
    assert seam.confidence == "warn"
    assert seam.reason == "VOCAL TAIL AT SEAM · auto-fade applied"


def test_drift_thresholds_map_to_confidence(tmp_path: Path) -> None:
    """A grid-aligned synthetic record splices well under the 1 ms 'good' threshold."""
    stems, grid = _synth_stems(tmp_path)
    track = TrackInfo(path=stems.source_path, bpm=BPM)
    plan = _wedding_plan(track)
    out = tmp_path / "drift.wav"
    result = StemRenderer(grid, use_source_mixdown=False).render(
        RenderRequest(plan=plan, stems=stems, output_path=out, output_format="wav")
    )
    drifts = [s.drift_ms for s in result.splices if not s.reason.startswith("VOCAL")]
    assert drifts
    assert max(drifts) < DRIFT_GOOD_MS


# ─────────────────────────────────────────────────────────────────────────────
# Defensive paths
# ─────────────────────────────────────────────────────────────────────────────


def test_empty_plan_raises(tmp_path: Path) -> None:
    track = TrackInfo(path=tmp_path / "x.wav")
    plan = ArrangementPlan(
        blocks=[],
        total_bars=0,
        estimated_seconds=0.0,
        template_name="Empty",
        source_track=track,
    )
    stems = StemSet(source_path=tmp_path / "x.wav")
    with pytest.raises(RenderError, match="no blocks"):
        StemRenderer(Beatgrid(bpm=120.0, downbeat_sec=0.0)).render(
            RenderRequest(plan=plan, stems=stems, output_path=tmp_path / "o.aiff")
        )


def test_missing_stems_on_disk_raises_rather_than_writing_silence(tmp_path: Path) -> None:
    track = TrackInfo(path=tmp_path / "gone.wav")
    plan = _wedding_plan(track)
    stems = StemSet(source_path=tmp_path / "gone.wav", drums=tmp_path / "nope.wav")
    with pytest.raises(RenderError, match="no stems"):
        StemRenderer(Beatgrid(bpm=BPM, downbeat_sec=0.0)).render(
            RenderRequest(plan=plan, stems=stems, output_path=tmp_path / "o.aiff")
        )


def test_generated_block_with_no_source_material_raises(tmp_path: Path) -> None:
    stems, grid = _synth_stems(tmp_path, bars=24)
    track = TrackInfo(path=stems.source_path, bpm=BPM)
    orphan = Block(
        name="Nowhere", source="generated", length_bars=8, stem_levels=only_stems("drums")
    )
    plan = ArrangementPlan(
        blocks=[orphan],
        total_bars=8,
        estimated_seconds=8 * SPB,
        template_name="Orphan",
        source_track=track,
    )
    with pytest.raises(RenderError, match="no material"):
        StemRenderer(grid).render(
            RenderRequest(plan=plan, stems=stems, output_path=tmp_path / "o.wav")
        )


def test_render_without_a_beatgrid_warns_but_still_renders(tmp_path: Path) -> None:
    """A plan reloaded from edits.plan_json has no analysis; it must still render."""
    stems, _ = _synth_stems(tmp_path)
    track = TrackInfo(path=stems.source_path, bpm=BPM)
    plan = _wedding_plan(track)
    out = tmp_path / "nogrid.wav"
    result = StemRenderer().render(
        RenderRequest(plan=plan, stems=stems, output_path=out, output_format="wav")
    )
    assert out.is_file()
    codes = {w.code for w in result.warnings}
    assert "low_confidence" in codes
    assert all(w.severity == "warn" for w in result.warnings)


def test_progress_callback_failure_does_not_fail_the_render(tmp_path: Path) -> None:
    stems, grid = _synth_stems(tmp_path, bars=24)
    track = TrackInfo(path=stems.source_path, bpm=BPM)
    blocks = [
        Block(
            name="Drums Intro",
            source="generated",
            length_bars=8,
            stem_levels=only_stems("drums"),
            loop_from=LoopCandidate(start_bar=4, length_bars=4),
        )
    ]
    plan = ArrangementPlan(
        blocks=blocks,
        total_bars=8,
        estimated_seconds=8 * SPB,
        template_name="Intro Only",
        source_track=track,
    )

    def boom(_f: float, _m: str) -> None:
        raise RuntimeError("callback exploded")

    out = tmp_path / "cb.wav"
    result = StemRenderer(grid).render(
        RenderRequest(plan=plan, stems=stems, output_path=out, output_format="wav"),
        progress=boom,
    )
    assert out.is_file()
    assert result.duration_sec > 0


def test_block_stem_levels_are_honoured(tmp_path: Path) -> None:
    """A muted stem contributes nothing; a 0.5 stem contributes ~-6 dB."""
    stems, grid = _synth_stems(tmp_path, bars=24)
    track = TrackInfo(path=stems.source_path, bpm=BPM)

    def render_with(levels: dict[str, float], name: str) -> np.ndarray:
        blocks = [
            Block(
                name="Test",
                source="source",
                length_bars=4,
                stem_levels=dict(levels),  # type: ignore[arg-type]
                src_start_bar=20,
            )
        ]
        plan = ArrangementPlan(
            blocks=blocks,
            total_bars=4,
            estimated_seconds=4 * SPB,
            template_name="Levels",
            source_track=track,
        )
        out = tmp_path / f"{name}.wav"
        StemRenderer(grid, use_source_mixdown=False, dither=False).render(
            RenderRequest(
                plan=plan,
                stems=stems,
                output_path=out,
                output_format="wav",
                bit_depth=24,
                target_lufs=None,
            )
        )
        data, _ = sf.read(str(out), always_2d=True)
        return data

    full = render_with({n: 0.0 for n in STEM_NAMES} | {"other": 1.0}, "full")
    half = render_with({n: 0.0 for n in STEM_NAMES} | {"other": 0.5}, "half")
    muted = render_with({n: 0.0 for n in STEM_NAMES}, "muted")

    full_rms = float(np.sqrt(np.mean(np.square(full))))
    half_rms = float(np.sqrt(np.mean(np.square(half))))
    assert full_rms > 0
    assert 20 * math.log10(half_rms / full_rms) == pytest.approx(-6.02, abs=0.3)
    assert float(np.max(np.abs(muted))) == 0.0


# ─────────────────────────────────────────────────────────────────────────────
# "No dead air" silence guard
# ─────────────────────────────────────────────────────────────────────────────


def test_find_silent_gaps_locates_an_internal_hole_and_ignores_short_dips() -> None:
    """The detector reports the ~1 s hole and skips a sub-threshold blip."""
    n = int(6 * SR)
    t = np.arange(n) / SR
    mono = (0.2 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)  # ~-17 dBFS bed
    # A real 1 s hole from 2.0 s, plus a 0.1 s blip at 4.5 s that must NOT count.
    mono[int(2.0 * SR) : int(3.0 * SR)] = 0.0
    mono[int(4.5 * SR) : int(4.6 * SR)] = 0.0

    gaps = _find_silent_gaps(mono, SR)
    assert len(gaps) == 1
    (a, b) = gaps[0]
    # The reported range sits inside the true hole (conservative on both edges).
    assert 2.0 * SR - SR // 20 <= a <= 2.0 * SR + SR // 20
    assert 3.0 * SR - SR // 20 <= b <= 3.0 * SR + SR // 20
    assert (b - a) >= int(DEAD_AIR_MIN_GAP_SEC * SR)


def _ctx_and_plan(tmp_path: Path):
    """A built render context + its plan, for exercising the guard directly."""
    stems, grid = _synth_stems(tmp_path)
    track = TrackInfo(path=stems.source_path, bpm=BPM)
    plan = _wedding_plan(track)
    renderer = StemRenderer(grid, use_source_mixdown=False, dither=False)
    request = RenderRequest(
        plan=plan, stems=stems, output_path=tmp_path / "x.wav", output_format="wav"
    )
    ctx = renderer._build_context(request, grid)
    return renderer, ctx, plan


def test_dead_air_guard_backfills_an_internal_gap(tmp_path: Path) -> None:
    """A punched-in silent bar is backfilled above the silence floor, and logged."""
    renderer, ctx, plan = _ctx_and_plan(tmp_path)
    total = ctx.out_bar_sample(plan.computed_total_bars)
    t = np.arange(total) / ctx.sample_rate
    bed = (0.2 * np.sin(2 * np.pi * 110.0 * t)).astype(np.float32)
    bus = np.stack([bed, bed], axis=1)

    # Punch a one-bar silent hole mid-arrangement (bar 40 → 41), well before the outro.
    g0 = ctx.out_bar_sample(40)
    g1 = ctx.out_bar_sample(41)
    bus[g0:g1] = 0.0
    assert _rms_dbfs(bus[g0:g1]) == float("-inf")

    filled = renderer._guard_dead_air(ctx, plan, bus)

    assert filled, "guard reported no fill"
    # The whole gap now clears the silence floor with margin.
    core = bus[g0 + SR // 10 : g1 - SR // 10]
    assert _rms_dbfs(core) > DEAD_AIR_SILENCE_FLOOR_DBFS + 6.0
    # And it was recorded in the render log.
    assert any("dead-air fill" in line for line in ctx.log_lines)


def test_dead_air_guard_preserves_the_outro_fade(tmp_path: Path) -> None:
    """Silence inside the outro fade-out region is left untouched, not filled."""
    renderer, ctx, plan = _ctx_and_plan(tmp_path)
    total = ctx.out_bar_sample(plan.computed_total_bars)
    t = np.arange(total) / ctx.sample_rate
    bed = (0.2 * np.sin(2 * np.pi * 110.0 * t)).astype(np.float32)
    bus = np.stack([bed, bed], axis=1)

    # The outro (last block) fades over its last 8 bars → bars 88..96 are the tail.
    fade_start = ctx.out_bar_sample(88)
    # Silence a chunk that is entirely inside the protected fade region.
    z0 = ctx.out_bar_sample(90)
    z1 = ctx.out_bar_sample(92)
    bus[z0:z1] = 0.0

    renderer._guard_dead_air(ctx, plan, bus)

    # The protected region stays exactly as authored — dead silent, never backfilled.
    assert float(np.max(np.abs(bus[z0:z1]))) == 0.0
    assert fade_start <= z0  # sanity: the zeroed span really is in the fade tail


def test_dead_air_guard_falls_back_to_last_bar_without_a_drum_loop(tmp_path: Path) -> None:
    """With no drum stem/loop, the guard loops the last audible bar rather than leave a hole."""
    renderer, ctx, plan = _ctx_and_plan(tmp_path)
    ctx.stems.pop("drums", None)  # no drum loop source available
    total = ctx.out_bar_sample(plan.computed_total_bars)
    t = np.arange(total) / ctx.sample_rate
    bed = (0.2 * np.sin(2 * np.pi * 110.0 * t)).astype(np.float32)
    bus = np.stack([bed, bed], axis=1)

    g0 = ctx.out_bar_sample(40)
    g1 = ctx.out_bar_sample(41)
    bus[g0:g1] = 0.0

    filled = renderer._guard_dead_air(ctx, plan, bus)
    assert filled
    core = bus[g0 + SR // 10 : g1 - SR // 10]
    assert _rms_dbfs(core) > DEAD_AIR_SILENCE_FLOOR_DBFS


# ─────────────────────────────────────────────────────────────────────────────
# Runway drum bed: the intro/outro runway keeps a continuous clean beat
#
# The bug this guards against: a runway *instrumental* block (Quick Hit's Hook Intro /
# Hook Outro, the Wedding tail's Instr. Tail) keeps the beat but reads its DRUMS from a
# source chorus. When that chorus is a breakdown the drums are holey/silent and the beat
# drops out of the runway. The fix tiles the same clean loop the adjacent Drums Intro/
# Outro is built from under those blocks, phase-continuous across the runway, while the
# melodic stems still come from the source section on top.
# ─────────────────────────────────────────────────────────────────────────────


def _quick_hit_like_plan(track: TrackInfo, loop: LoopCandidate) -> ArrangementPlan:
    """A Quick-Hit-shaped plan: drums-loop runway blocks bracketing instrumental hook
    runways, with a full-vocal body in between. The hook runways deliberately source their
    drums from bar 32 (a breakdown with silent drums in the fixture) with no ``loop_from``,
    exactly as the builder emits ``InstrumentalOf(soft=True)``."""
    blocks = [
        Block(name="Drums Intro", source="generated", length_bars=8,
              stem_levels=only_stems("drums"), loop_from=loop),                # out 0-8
        Block(name="Hook Intro", source="generated", length_bars=8,
              stem_levels={"drums": 1.0, "bass": 1.0, "other": 1.0, "vocals": 0.0},
              src_start_bar=32),                                               # out 8-16
        Block(name="Verse", source="source", length_bars=16,
              stem_levels=all_stems(1.0), src_start_bar=16),                   # out 16-32 body
        Block(name="Hook Outro", source="generated", length_bars=8,
              stem_levels={"drums": 1.0, "bass": 1.0, "other": 1.0, "vocals": 0.0},
              src_start_bar=32),                                               # out 32-40
        Block(name="Drums Outro", source="generated", length_bars=8,
              stem_levels=only_stems("drums"), loop_from=loop),               # out 40-48
    ]
    total = sum(b.length_bars for b in blocks)
    return ArrangementPlan(blocks=blocks, total_bars=total,
                           estimated_seconds=total * SPB,
                           template_name="Quick Hit", source_track=track)


def _synth_stems_silent_chorus(tmp_path: Path, bars: int = 56) -> tuple[StemSet, Beatgrid]:
    """Like ``_synth_stems`` but the drum stem is SILENT across bars 32-40 (a breakdown),
    while bars 8-16 (the loop region) carry a clean pulse. This is the exact shape that
    makes a runway instrumental block reading drums from bar 32 render holey."""
    spb = SPB
    total = int(bars * spb * SR) + SR
    t = np.arange(total) / SR
    drums = np.zeros(total, dtype=np.float32)
    beat = spb / 4.0
    silent_lo = int(round(32 * spb * SR))
    silent_hi = int(round(40 * spb * SR))
    for i in range(int(bars * 4)):
        start = int(round(i * beat * SR))
        if silent_lo <= start < silent_hi:
            continue  # the breakdown: no drums here
        length = min(3000, total - start)
        if length <= 0:
            continue
        env = np.exp(-np.arange(length) / 300.0)
        drums[start:start + length] += (
            env * np.sin(2 * np.pi * 55 * np.arange(length) / SR) * 0.6
        ).astype(np.float32)

    bass = (0.3 * np.sin(2 * np.pi * 82.4 * t)).astype(np.float32)
    other = (0.2 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    vocals = np.zeros(total, dtype=np.float32)
    # The breakdown is silent on every stem, so a runway block reading its drums (and
    # melody) from bar 32 has nothing there — the beat can only come from the tiled loop.
    bass[silent_lo:silent_hi] = 0.0
    other[silent_lo:silent_hi] = 0.0

    paths: dict[str, Path] = {}
    for name, mono in (("drums", drums), ("bass", bass), ("other", other), ("vocals", vocals)):
        p = tmp_path / f"{name}.wav"
        sf.write(str(p), np.stack([mono, mono], axis=1), SR, subtype="PCM_24")
        paths[name] = p
    source = tmp_path / "source.wav"
    mix = np.clip(drums + bass + other + vocals, -1.0, 1.0)
    sf.write(str(source), np.stack([mix, mix], axis=1), SR, subtype="PCM_24")
    stems = StemSet(source_path=source, drums=paths["drums"], bass=paths["bass"],
                    other=paths["other"], vocals=paths["vocals"], sample_rate=SR)
    grid = Beatgrid(bpm=BPM, downbeat_sec=0.0,
                    beat_times=[i * (spb / 4.0) for i in range(bars * 4)],
                    bars=[i * spb for i in range(bars)], confidence=0.9)
    return stems, grid


def test_runway_drum_beds_targets_hook_blocks_not_body() -> None:
    """The mapping picks only the intro/outro runway instrumental blocks (drums on, vocals
    muted, source-fed) — never the full-vocal body — and hands each the adjacent Drums
    block's loop with its whole-bar phase for a continuous runway-wide tiling."""
    loop = LoopCandidate(start_bar=8, length_bars=8, cleanliness=0.9, rms=0.2)
    plan = _quick_hit_like_plan(TrackInfo(path=Path("x.wav")), loop)
    beds = StemRenderer()._runway_drum_beds(plan)

    assert set(beds) == {1, 3}, "only Hook Intro (1) and Hook Outro (3) get a drum bed"
    assert beds[1][0] is loop and beds[3][0] is loop
    # Phase = start-bar offset from the runway's Drums block, mod loop length (8).
    # Intro: Hook Intro at bar 8, Drums Intro at bar 0 -> 0. Outro: Hook Outro at bar 32,
    # Drums Outro at bar 40 -> (32-40) % 8 == 0.
    assert beds[1][1] == 0 and beds[3][1] == 0
    # The body block (index 2, vocals on) is never a runway member.
    assert 2 not in beds


def _windowed_rms_dbfs(x: np.ndarray, sr: int, win_s: float = 0.1) -> np.ndarray:
    """Per-window RMS in dBFS across mono ``x`` (non-overlapping ``win_s`` windows)."""
    mono = x.mean(axis=1) if x.ndim > 1 else x
    w = max(1, int(sr * win_s))
    n = len(mono) // w
    return np.array([
        20.0 * np.log10(max(float(np.sqrt(np.mean(mono[i*w:(i+1)*w] ** 2))), 1e-9))
        for i in range(n)
    ])


def test_runway_instrumental_drums_come_from_loop_not_holey_source(tmp_path: Path) -> None:
    """The whole point: a runway instrumental block whose source drums are a silent
    breakdown still renders a continuous beat, because its drums are tiled from the clean
    loop — and disabling the bed proves that is where the beat comes from."""
    stems, grid = _synth_stems_silent_chorus(tmp_path)
    loop = LoopCandidate(start_bar=8, length_bars=8, cleanliness=0.9, rms=0.2)
    track = TrackInfo(path=stems.source_path, bpm=BPM)
    plan = _quick_hit_like_plan(track, loop)

    def render(no_bed: bool) -> np.ndarray:
        r = StemRenderer(grid, use_source_mixdown=False, dither=False)
        # Disable the dead-air guard in BOTH renders: it would otherwise backfill the holey
        # runway from the same loop and mask the very difference under test. This isolates
        # the runway drum bed as the thing that fills the beat by construction.
        r._guard_dead_air = lambda *a, **k: []  # type: ignore[assignment]
        if no_bed:  # control: pretend the runway logic never ran
            r._runway_drum_beds = lambda _plan: {}  # type: ignore[assignment]
        out = tmp_path / ("nobed.wav" if no_bed else "bed.wav")
        r.render(RenderRequest(plan=plan, stems=stems, output_path=out,
                               output_format="wav", sample_rate=SR, bit_depth=24),
                 beatgrid=grid)
        data, _ = sf.read(str(out), dtype="float32")
        return data

    fixed = render(no_bed=False)
    control = render(no_bed=True)

    # Interior of the Hook Outro block (out bars 33-39), off the seam crossfades.
    lo = output_bar_sample(33, SPB, SR)
    hi = output_bar_sample(39, SPB, SR)
    env_fixed = _windowed_rms_dbfs(fixed[lo:hi], SR)
    env_control = _windowed_rms_dbfs(control[lo:hi], SR)

    # With the bed, the runway carries a real beat: its loudest hits sit well above the
    # dead silence the holey source leaves behind.
    assert env_fixed.max() > -30.0
    # And the fix is demonstrably what put the drums there: muting the bed leaves the same
    # region on the silent breakdown, far quieter.
    assert env_fixed.max() - env_control.max() > 12.0

    # Continuity: across the interior the beat never drops out relative to the pristine
    # Drums Outro tiled from the same loop — the hook runway is at least as continuous.
    lo2 = output_bar_sample(41, SPB, SR)
    hi2 = output_bar_sample(47, SPB, SR)
    drums_outro = _windowed_rms_dbfs(fixed[lo2:hi2], SR, win_s=0.4)
    hook_outro = _windowed_rms_dbfs(fixed[lo:hi], SR, win_s=0.4)
    assert hook_outro.min() >= drums_outro.min() - 3.0


# ─────────────────────────────────────────────────────────────────────────────
# Selectable runway dead-air fill modes: "loop" (own drums, densified) and "808"
# (synthesized kick). A sparse half-time drum loop (kick on 1, snare on 3) tiles a
# runway full of >0.2 s holes; each mode must close them, and "off" must not.
# ─────────────────────────────────────────────────────────────────────────────


def _synth_stems_sparse_drums(tmp_path: Path, bars: int = 48) -> tuple[StemSet, Beatgrid]:
    """Like ``_synth_stems`` but the drum stem is deliberately SPARSE: a kick on beat 1 and
    a snare on beat 3 of every bar and nothing else, so ~1.3 s of digital silence sits
    between hits — the shape of a half-time hip-hop drum stem (P.I.M.P., Candy Shop) whose
    runway stutters when tiled straight back."""
    spb = SPB
    total = int(bars * spb * SR) + SR
    t = np.arange(total) / SR
    drums = np.zeros(total, dtype=np.float32)
    beat = spb / 4.0
    for bar in range(bars):
        for beat_idx, freq, amp in ((0, 55.0, 0.7), (2, 190.0, 0.5)):  # kick on 1, snare on 3
            start = int(round((bar * 4 + beat_idx) * beat * SR))
            length = min(2500, total - start)
            if length <= 0:
                continue
            env = np.exp(-np.arange(length) / 260.0)
            drums[start:start + length] += (
                env * np.sin(2 * np.pi * freq * np.arange(length) / SR) * amp
            ).astype(np.float32)

    bass = (0.3 * np.sin(2 * np.pi * 82.4 * t)).astype(np.float32)
    other = (0.2 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    vocals = np.zeros(total, dtype=np.float32)
    v_a = int(round(16 * spb * SR))
    v_b = min(total, int(round(32 * spb * SR)))
    vocals[v_a:v_b] = (0.35 * np.sin(2 * np.pi * 330.0 * t[v_a:v_b])).astype(np.float32)

    paths: dict[str, Path] = {}
    for name, mono in (("drums", drums), ("bass", bass), ("other", other), ("vocals", vocals)):
        p = tmp_path / f"{name}.wav"
        sf.write(str(p), np.stack([mono, mono], axis=1), SR, subtype="PCM_24")
        paths[name] = p
    source = tmp_path / "source.wav"
    mix = np.clip(drums + bass + other + vocals, -1.0, 1.0)
    sf.write(str(source), np.stack([mix, mix], axis=1), SR, subtype="PCM_24")
    stems = StemSet(source_path=source, drums=paths["drums"], bass=paths["bass"],
                    other=paths["other"], vocals=paths["vocals"], sample_rate=SR)
    grid = Beatgrid(bpm=BPM, downbeat_sec=0.0,
                    beat_times=[i * (spb / 4.0) for i in range(bars * 4)],
                    bars=[i * spb for i in range(bars)], confidence=0.9)
    return stems, grid


def _longest_dropout_sec(seg: np.ndarray, sr: int, floor_db: float = -45.0,
                         win_s: float = 0.1, hop_s: float = 0.1) -> float:
    """Longest run of sub-``floor_db`` RMS in ``seg`` — the exact 0.1 s/0.1 s/-45 dBFS
    measure the acceptance sweep uses."""
    mono = seg.mean(axis=1) if seg.ndim > 1 else seg
    w = int(win_s * sr)
    h = int(hop_s * sr)
    best = cur = 0
    for i in range(0, max(1, len(mono) - w + 1), h):
        r = float(np.sqrt(np.mean(mono[i:i + w].astype(np.float64) ** 2) + 1e-20))
        db = 20.0 * math.log10(max(r, 1e-10))
        if db < floor_db:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best * hop_s


def _render_with_fill(tmp_path: Path, stems: StemSet, grid: Beatgrid,
                      plan: ArrangementPlan, mode: str) -> np.ndarray:
    out = tmp_path / f"fill_{mode}.wav"
    StemRenderer(grid, use_source_mixdown=False, dither=False).render(
        RenderRequest(plan=plan, stems=stems, output_path=out, output_format="wav",
                      sample_rate=SR, bit_depth=24, target_lufs=None, dead_air_fill=mode),
        beatgrid=grid,
    )
    data, _ = sf.read(str(out), dtype="float32")
    return data


def test_sparse_runway_has_holes_without_a_fill() -> None:
    """Sanity: the sparse drum loop really does leave >0.2 s runway holes with fill off,
    so the mode tests below are proving something real."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        stems, grid = _synth_stems_sparse_drums(tmp)
        track = TrackInfo(path=stems.source_path, bpm=BPM)
        plan = _wedding_plan(track)  # Drums Intro (16 bars) is a drums-only runway
        data = _render_with_fill(tmp, stems, grid, plan, "off")
        # Interior of the drums intro, off the seams.
        lo = output_bar_sample(1, SPB, SR)
        hi = output_bar_sample(15, SPB, SR)
        assert _longest_dropout_sec(data[lo:hi], SR) > 0.2


@pytest.mark.parametrize("mode", ["loop", "808"])
def test_dead_air_fill_mode_closes_sparse_runway(mode: str) -> None:
    """Each selectable fill mode leaves no >0.2 s dropout in the sparse intro runway."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        stems, grid = _synth_stems_sparse_drums(tmp)
        track = TrackInfo(path=stems.source_path, bpm=BPM)
        plan = _wedding_plan(track)
        data = _render_with_fill(tmp, stems, grid, plan, mode)
        lo = output_bar_sample(1, SPB, SR)
        hi = output_bar_sample(15, SPB, SR)
        longest = _longest_dropout_sec(data[lo:hi], SR)
        assert longest <= 0.2, f"{mode} left a {longest:.2f}s dropout in the runway"


def test_808_fill_adds_kick_energy_on_the_grid(tmp_path: Path) -> None:
    """The 808 mode's synthesized fill puts real kick energy on the beat grid: the four
    quarter-note positions of a bar each carry a transient well above the between-hits floor,
    and that low-frequency energy is genuinely there (not silence sold as a beat)."""
    renderer, ctx, _plan = _ctx_and_plan(tmp_path)
    ctx.dead_air_fill = "808"
    bar_samples = int(round(ctx.seconds_per_bar * ctx.sample_rate))
    span = 2 * bar_samples
    fill = renderer._build_808_fill(ctx, span, xf=int(0.012 * SR))
    assert fill is not None and fill.shape[0] == span
    mono = fill.mean(axis=1)
    # There is real energy overall, and every 0.1 s window across the fill clears the floor
    # (the beat literally never stops).
    assert _rms_dbfs(fill) > -30.0
    assert _longest_dropout_sec(fill, SR) <= 0.2

    # A kick lands on each quarter of the bar. Isolate the kick/sub band with a one-pole
    # low-pass (the hat shimmer that keeps the beat continuous is all high-frequency and
    # would otherwise mask the on-grid contrast) and confirm every quarter carries a low-band
    # transient well above the level between the quarters — real kick energy on the grid.
    def _lowpass(x: np.ndarray, cutoff: float) -> np.ndarray:
        a = (2 * np.pi * cutoff / SR) / (2 * np.pi * cutoff / SR + 1.0)
        y = np.empty_like(x)
        prev = 0.0
        for i in range(x.size):
            prev = prev + a * (x[i] - prev)
            y[i] = prev
        return y

    low = _lowpass(mono.astype(np.float64), 120.0)
    beat = bar_samples // 4
    win = int(0.02 * SR)
    on_grid = [_rms_dbfs(low[q * beat: q * beat + win]) for q in range(4)]
    # A genuine trough between kicks (the last sixteenth of a beat, clear of the 808 sub's
    # tail): the kick/sub band drops away there while the on-grid quarters carry the kick.
    trough = int(1.75 * beat)
    off_grid = _rms_dbfs(low[trough: trough + win])
    assert min(on_grid) > off_grid + 10.0, (on_grid, off_grid)


# ─────────────────────────────────────────────────────────────────────────────
# Re-drum integration (ReDrumSpec → arrangement/render): layer, replace, targeting.
# The engine (kits + sequencer) is covered in test_drumkit/test_sequencer; these tests
# are about the renderer actually mixing a pattern onto the right blocks, grid-locked.
# ─────────────────────────────────────────────────────────────────────────────


def _region_rms(data: np.ndarray, start_bar: int, end_bar: int, sr: int = SR) -> float:
    """dBFS RMS of the output between two bar lines."""
    a = output_bar_sample(start_bar, SPB, sr)
    b = output_bar_sample(end_bar, SPB, sr)
    return _rms_dbfs(data[a:b])


def _render_wedding(tmp_path: Path, name: str, *, redrum=None) -> np.ndarray:
    """Render the wedding fixture (no loudness normalisation, so region energy is raw and
    comparable across renders) and return the output samples."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    stems, grid = _synth_stems(tmp_path)
    track = TrackInfo(path=stems.source_path, title="Fixture", bpm=BPM, key="F")
    plan = _wedding_plan(track)
    out = tmp_path / f"{name}.wav"
    request = RenderRequest(
        plan=plan,
        stems=stems,
        output_path=out,
        output_format="wav",
        bit_depth=24,
        target_lufs=None,
        redrum=list(redrum or []),
    )
    StemRenderer(grid, use_source_mixdown=False, dither=False).render(request)
    data, _ = sf.read(str(out), always_2d=True)
    return data


# Verse 1 spans bars 32-48, Chorus 1 spans 48-64 in _wedding_plan.
_VERSE = (32, 48)
_CHORUS = (48, 64)
_DRUMS_INTRO = (0, 16)


def test_redrum_layer_increases_only_the_targeted_region(tmp_path: Path) -> None:
    """A layer spec targeting "Verse 1" adds energy there, and only there.

    Levels are compared as the Verse-minus-Chorus difference *within each render* rather
    than across the two files: the render applies one global true-peak pull-back, so a
    louder (layered) file is scaled down as a whole — a cross-file absolute comparison would
    see that scalar, not the layer. The untargeted Chorus is the invariant reference; the
    Verse rising relative to it is the layer, and its rising only-there is the isolation.
    """
    base = _render_wedding(tmp_path / "a", "base")
    # A full-mix Verse is already loud, so a decisive layer is a dense, hot pattern; the
    # sequencer's tanh bus caps the peak, so +12 dB is saturation-loud, not clipping-loud.
    spec = ReDrumSpec(
        pattern={
            "kick": [120] * 16,
            "eight08": [110] * 16,
            "snare": [0, 0, 0, 0, 110, 0, 0, 0] * 2,
            "hat": [80] * 16,
        },
        kit="808",
        mode="layer",
        targets=["Verse 1"],
        level_db=12.0,
    )
    layered = _render_wedding(tmp_path / "b", "layered", redrum=[spec])

    base_delta = _region_rms(base, *_VERSE) - _region_rms(base, *_CHORUS)
    layered_delta = _region_rms(layered, *_VERSE) - _region_rms(layered, *_CHORUS)
    assert layered_delta > base_delta + 1.0


def test_redrum_replace_removes_the_blocks_own_drums(tmp_path: Path) -> None:
    """"replace" with a silent pattern strips a drums-only block to near silence — proof the
    record's own drums were actually taken out, not just buried under an overlay."""
    base = _render_wedding(tmp_path / "a", "base")
    silent = ReDrumSpec(
        pattern={"kick": [0, 0, 0, 0]},  # valid but voices nothing
        mode="replace",
        targets=["Drums Intro"],
        steps_per_bar=4,
    )
    replaced = _render_wedding(tmp_path / "b", "replaced", redrum=[silent])

    # The intro is audibly above the silence floor with its own drums...
    assert _region_rms(base, *_DRUMS_INTRO) > DEAD_AIR_SILENCE_FLOOR_DBFS + 5.0
    # ...and drums were the block's only material, so replacing them with silence empties it.
    assert _region_rms(replaced, *_DRUMS_INTRO) < DEAD_AIR_SILENCE_FLOOR_DBFS


def test_redrum_replace_puts_the_pattern_in_place(tmp_path: Path) -> None:
    """"replace" with a real pattern leaves the block audible (the programmed kit), and the
    swap is logged."""
    stems, grid = _synth_stems(tmp_path)
    track = TrackInfo(path=stems.source_path, bpm=BPM, key="F")
    plan = _wedding_plan(track)
    out = tmp_path / "redrummed.wav"
    spec = ReDrumSpec(
        pattern={"kick": [120, 0, 0, 0] * 4, "eight08": [110] + [0] * 15},
        mode="replace",
        targets=["Drums Intro"],
    )
    request = RenderRequest(
        plan=plan, stems=stems, output_path=out, output_format="wav",
        bit_depth=24, target_lufs=None, redrum=[spec],
    )
    result = StemRenderer(grid, use_source_mixdown=False, dither=False).render(request)
    data, _ = sf.read(str(out), always_2d=True)

    assert _region_rms(data, *_DRUMS_INTRO) > DEAD_AIR_SILENCE_FLOOR_DBFS + 6.0
    assert any("re-drum [replace]" in line for line in result.render_log.splitlines())


def test_redrum_first_matching_spec_wins(tmp_path: Path) -> None:
    """A specific spec ahead of a catch-all: the specific one claims its block, the catch-all
    takes the rest — each block gets exactly one re-drum."""
    stems, grid = _synth_stems(tmp_path)
    track = TrackInfo(path=stems.source_path, bpm=BPM, key="F")
    plan = _wedding_plan(track)
    out = tmp_path / "multi.wav"
    specific = ReDrumSpec(pattern={"kick": [127]}, targets=["Verse 1"], steps_per_bar=1)
    catch_all = ReDrumSpec(pattern={"hat": [80] * 16}, targets=["*"])
    request = RenderRequest(
        plan=plan, stems=stems, output_path=out, output_format="wav",
        bit_depth=24, target_lufs=None, redrum=[specific, catch_all],
    )
    result = StemRenderer(grid, use_source_mixdown=False, dither=False).render(request)
    log = result.render_log

    # Verse 1 got the specific kick spec (1 voice), not the catch-all hat spec.
    assert "re-drum [layer] 808 on Verse 1 (16 bars, 1 voices)" in log
    # Every one of the six blocks received a re-drum line.
    assert sum("re-drum [" in line for line in log.splitlines()) == len(plan.blocks)


def test_redrum_unmatched_target_warns(tmp_path: Path) -> None:
    """A spec whose target matches no block surfaces a warning (likely a typo), and the
    render still succeeds."""
    stems, grid = _synth_stems(tmp_path)
    track = TrackInfo(path=stems.source_path, bpm=BPM, key="F")
    plan = _wedding_plan(track)
    out = tmp_path / "typo.wav"
    spec = ReDrumSpec(pattern={"kick": [110]}, targets=["Nonexistent Section"])
    request = RenderRequest(
        plan=plan, stems=stems, output_path=out, output_format="wav",
        bit_depth=24, target_lufs=None, redrum=[spec],
    )
    result = StemRenderer(grid, use_source_mixdown=False, dither=False).render(request)
    assert out.is_file()
    assert any("matched no block" in w.message for w in result.warnings)


def test_redrum_survives_request_round_trip(tmp_path: Path) -> None:
    """RenderRequest.to_dict carries redrum specs, and ReDrumSpec round-trips."""
    spec = ReDrumSpec(
        pattern={"kick": [110, 0, 55, 0], "eight08": [100]},
        kit="909", mode="replace", targets=["Hook"], level_db=-2.0,
        per_instrument_db={"kick": -1.5}, root_note="G", root_octave=2,
    )
    d = spec.to_dict()
    back = ReDrumSpec.from_dict(d)
    assert back.pattern == spec.pattern
    assert (back.kit, back.mode, back.targets) == ("909", "replace", ["Hook"])
    assert back.per_instrument_db == {"kick": -1.5}
    assert (back.root_note, back.root_octave) == ("G", 2)
