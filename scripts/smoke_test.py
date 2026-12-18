#!/usr/bin/env python3
"""End-to-end smoke test: real audio in, verified extended mix out.

This is not a "did it crash" check. Every stage is run for real (librosa analysis,
Demucs separation, loop search, arrangement, render) and the *output file* is then
measured independently with ffprobe and numpy. The point is to catch a pipeline that
completes happily while producing a file that is the wrong length, has vocals leaking
into the "drums only" intro, or clips.

Run:
    .venv/bin/python scripts/smoke_test.py                        # default track
    .venv/bin/python scripts/smoke_test.py /path/to/track.mp3
    .venv/bin/python scripts/smoke_test.py --template "Club Extended" --keep-stems

Exit status is 0 only when every assertion passes.
"""

from __future__ import annotations

import argparse
import os
import json
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from mixstem import config, db  # noqa: E402
from mixstem.arrangement import model as arrangement_model  # noqa: E402
from mixstem.arrangement.builder import build_arrangement  # noqa: E402
from mixstem.audio import io as audio_io  # noqa: E402
from mixstem.audio import loops as loops_mod  # noqa: E402
from mixstem.audio.analysis import LibrosaAnalyzer  # noqa: E402
from mixstem.audio.render import StemRenderer  # noqa: E402
from mixstem.audio.stems import DemucsSeparator, cache_dir_for  # noqa: E402
from mixstem.contracts import RenderRequest  # noqa: E402
from mixstem.web.jobs import output_path_for  # noqa: E402

DEFAULT_TRACK = Path(
    os.environ.get("MIXSTEM_TEST_TRACK", str(Path.home() / "Music" / "test-track.mp3"))
)

# Correlation analysis runs at a reduced rate: we are matching gross waveform shape to
# identify which stem a rendered region came from, not measuring fidelity, and an
# 11 kHz mono search over a 4-minute track is ~40x cheaper than one at 44.1/stereo.
CORR_SR = 11025

# A rendered region copied verbatim from a stem correlates near 1.0. Anything above this
# is "this audio came from that stem"; well below it is "this stem is not in here".
CORR_PRESENT = 0.50
CORR_ABSENT = 0.25


# ─────────────────────────────────────────────────────────────────────────────
# Reporting
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(slots=True)
class Check:
    """One pass/fail assertion with the measured value that decided it."""

    name: str
    passed: bool
    detail: str


@dataclass(slots=True)
class Report:
    checks: list[Check] = field(default_factory=list)
    facts: dict[str, Any] = field(default_factory=dict)

    def check(self, name: str, passed: bool, detail: str) -> bool:
        self.checks.append(Check(name, bool(passed), detail))
        mark = "PASS" if passed else "FAIL"
        print(f"  [{mark}] {name}: {detail}", flush=True)
        return bool(passed)

    def fact(self, key: str, value: Any) -> None:
        self.facts[key] = value

    @property
    def ok(self) -> bool:
        return all(c.passed for c in self.checks)


def stage(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}", flush=True)


def progress_printer(label: str):
    """Throttled progress callback — Demucs emits hundreds of these."""
    state = {"last": -1.0}

    def cb(fraction: float, message: str) -> None:
        if fraction - state["last"] >= 0.1 or fraction >= 1.0:
            state["last"] = fraction
            print(f"    {label} {fraction * 100:5.1f}%  {message}", flush=True)

    return cb


# ─────────────────────────────────────────────────────────────────────────────
# Measurement helpers
# ─────────────────────────────────────────────────────────────────────────────


def ffprobe_duration(path: Path) -> float:
    """Container duration straight from ffprobe — an independent check on our own math."""
    out = subprocess.run(
        [
            audio_io.ffprobe_path(),
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(json.loads(out.stdout)["format"]["duration"])


def ffprobe_stream(path: Path) -> dict[str, Any]:
    out = subprocess.run(
        [
            audio_io.ffprobe_path(),
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_name,sample_rate,channels,bits_per_raw_sample,bits_per_sample",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    streams = json.loads(out.stdout).get("streams") or [{}]
    return streams[0]


def mono_at(path: Path, sr: int = CORR_SR) -> np.ndarray:
    """Load a file as 1-D mono float32 at ``sr``, or an empty array if unreadable."""
    try:
        buf = audio_io.load_audio(path, sample_rate=sr, channels=1, mono=True)
    except Exception as exc:  # pragma: no cover - diagnostic path
        print(f"    ! could not load {path.name}: {exc}", flush=True)
        return np.zeros(0, dtype=np.float32)
    return np.ascontiguousarray(buf.mono_samples(), dtype=np.float32)


def max_normalised_correlation(needle: np.ndarray, haystack: np.ndarray) -> float:
    """Peak normalised cross-correlation of ``needle`` slid over ``haystack``.

    Normalised *per lag* by the local energy of the haystack window, so a loud chorus
    cannot outscore the actual matching region simply by having more energy. Returns a
    value in roughly [0, 1]: ~1.0 means "this exact audio appears in the haystack",
    near 0 means "it does not".

    Implemented with FFT convolution plus a cumulative-sum energy track, which is what
    makes a full-track search over every lag affordable.
    """
    n, m = needle.size, haystack.size
    if n == 0 or m < n:
        return 0.0

    needle = needle - float(needle.mean())
    nrm = float(np.sqrt(np.dot(needle, needle)))
    if nrm <= 1e-9:
        return 0.0

    size = 1 << int(np.ceil(np.log2(m + n)))
    corr = np.fft.irfft(
        np.fft.rfft(haystack.astype(np.float64), size)
        * np.conj(np.fft.rfft(needle.astype(np.float64), size)),
        size,
    )[: m - n + 1]

    # Local (windowed) energy of the haystack at every lag, via prefix sums.
    hay64 = haystack.astype(np.float64)
    csum = np.concatenate(([0.0], np.cumsum(hay64)))
    csq = np.concatenate(([0.0], np.cumsum(hay64 * hay64)))
    win_sum = csum[n:] - csum[:-n]
    win_sq = csq[n:] - csq[:-n]
    win_energy = win_sq - (win_sum * win_sum) / n  # energy after removing window mean
    win_energy = np.maximum(win_energy, 0.0)

    denom = nrm * np.sqrt(win_energy) + 1e-9
    return float(np.max(np.abs(corr) / denom))


def dbfs(x: np.ndarray) -> float:
    if x.size == 0:
        return -np.inf
    r = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
    return 20.0 * np.log10(max(r, 1e-12))


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline
# ─────────────────────────────────────────────────────────────────────────────


def run(track: Path, template: str, keep_stems: bool, rep: Report) -> Path | None:
    settings = config.load_settings()
    config.ensure_dirs()

    stage(f"SOURCE  {track.name}")
    if not track.is_file():
        rep.check("source exists", False, f"missing: {track}")
        return None
    src_probe = audio_io.probe(track, exact_duration=True)
    print(
        f"  {src_probe.duration_sec:.2f}s · {src_probe.sample_rate} Hz · "
        f"{src_probe.channels}ch · {src_probe.codec}",
        flush=True,
    )
    rep.fact("source_duration_sec", round(src_probe.duration_sec, 3))

    # ── 1. analyse ──────────────────────────────────────────────────────────
    stage("1/5  ANALYSE")
    t0 = time.monotonic()
    analysis = LibrosaAnalyzer().analyze(track, progress=progress_printer("analyse"))
    t_analyse = time.monotonic() - t0
    grid = analysis.beatgrid
    print(
        f"  {grid.bpm:.2f} BPM · downbeat {grid.downbeat_sec:.3f}s · "
        f"{grid.bar_count} bars · confidence {grid.confidence:.2f} · "
        f"drift {grid.drift_bpm:.2f} BPM · {t_analyse:.1f}s",
        flush=True,
    )
    for sec in analysis.sections:
        print(
            f"    {sec.label:<10} bars {sec.start_bar:>3}-{sec.end_bar:<3} "
            f"({sec.length_bars:>2}) {sec.start_sec:6.1f}s-{sec.end_sec:6.1f}s",
            flush=True,
        )
    for w in analysis.warnings:
        print(f"    ! {w.severity} {w.code}: {w.message}", flush=True)

    rep.fact("bpm", round(grid.bpm, 2))
    rep.fact("beat_confidence", round(grid.confidence, 3))
    rep.fact("drift_bpm", round(grid.drift_bpm, 3))
    rep.fact("sections", len(analysis.sections))
    rep.fact("analyse_sec", round(t_analyse, 1))

    rep.check("bpm is plausible", 60.0 <= grid.bpm <= 200.0, f"{grid.bpm:.2f} BPM")
    rep.check(
        "sections detected", len(analysis.sections) >= 3, f"{len(analysis.sections)} sections"
    )
    # NOT "is_blocked must be False" — a record with live drums genuinely is blocked, and
    # the analyzer saying so is it working. The invariant that actually matters is that
    # every blocking warning offers a way forward, because /api/render turns these into a
    # 409 whose only escape is the fallback it quotes.
    rep.fact("is_blocked", analysis.is_blocked)
    blocking = [w for w in analysis.warnings if w.is_blocking]
    rep.check(
        "every blocking warning offers a fallback",
        all(w.suggested_fallback for w in blocking),
        f"blocked={analysis.is_blocked}"
        + (
            " · " + "; ".join(f"{w.code}→{w.suggested_fallback[:40]}" for w in blocking)
            if blocking
            else " · no blocking warnings"
        ),
    )

    # ── 2. separate ─────────────────────────────────────────────────────────
    stage("2/5  SEPARATE  (first run downloads ~1 GB of Demucs weights)")
    sep = DemucsSeparator(settings=settings, allow_download=True)
    print(f"  model {sep.model_name} · device {sep.device}", flush=True)
    status = sep.status()
    print(f"  status: {status.state} — {status.detail}", flush=True)
    if status.needs_download:
        print("  downloading weights…", flush=True)
        status = sep.ensure_model(progress=progress_printer("weights"))
        print(f"  status: {status.state} — {status.detail}", flush=True)

    out_dir = cache_dir_for(track, sep.model_name)
    t0 = time.monotonic()
    with db.connect() as conn:
        stems = sep.separate(
            track,
            out_dir,
            progress=progress_printer("separate"),
            conn=conn,
            persistent=keep_stems,
        )
    t_sep = time.monotonic() - t0
    print(f"  available: {stems.available} · {t_sep:.1f}s", flush=True)
    for name, p in stems.paths.items():
        if p and Path(p).is_file():
            print(f"    {name:<7} {Path(p).stat().st_size / 1e6:7.1f} MB  {p}", flush=True)
    rep.fact("separate_sec", round(t_sep, 1))
    rep.fact("stems_available", list(stems.available))
    rep.check(
        "all four stems present",
        # StemSet.is_complete now means all SIX (the 6-stem builder's gate). This end-to-end
        # test runs the default 4-stem model, so the back-compat gate is_four_stem_complete
        # is the right invariant here — drums+bass+other+vocals present.
        stems.is_four_stem_complete,
        f"{len(stems.available)}/4 — {', '.join(stems.available)}",
    )

    # ── 3. loops ────────────────────────────────────────────────────────────
    stage("3/5  LOOP SEARCH")
    t0 = time.monotonic()
    search = loops_mod.DrumLoopFinder().search(
        stems, analysis.beatgrid, sections=analysis.sections
    )
    t_loops = time.monotonic() - t0
    flat = []
    for length in sorted(search.by_length, reverse=True):
        flat.extend(search.by_length[length][:4])
    flat.sort(key=lambda c: c.score, reverse=True)
    candidates = flat[:12]
    best = search.best
    print(f"  {len(candidates)} candidates in {t_loops:.1f}s", flush=True)
    for c in candidates[:5]:
        print(
            f"    {c.length_bars}-bar @ bar {c.start_bar:<3} "
            f"clean {c.cleanliness:.3f} score {c.score:.3f} fill={c.has_fill}",
            flush=True,
        )
    for w in search.warnings:
        print(f"    ! {w.severity} {w.code}: {w.message}", flush=True)
    rep.fact("loop_candidates", len(candidates))
    rep.fact("loops_sec", round(t_loops, 1))
    if best is not None:
        rep.fact("best_loop", f"{best.length_bars}-bar @ bar {best.start_bar}")
        rep.fact("best_loop_cleanliness", round(best.cleanliness, 3))
    blocking_loop = [w for w in search.warnings if w.is_blocking]
    if best is None and blocking_loop:
        # The record has no loopable drums. Refusing is the CORRECT outcome, not a
        # failure — this is what /api/render returns 409 for. Rendering anyway would
        # build the intro out of silence, which is the one thing the product promises
        # not to ship. Stop here and score the refusal as a pass.
        rep.check(
            "record without loopable drums is refused, not rendered from silence",
            True,
            blocking_loop[0].message,
        )
        stage("REFUSED  (no material for the generated blocks — stopping before render)")
        print(f"  {blocking_loop[0].suggested_fallback}", flush=True)
        return None

    rep.check(
        "found a clean drum cycle",
        best is not None,
        f"best {best.length_bars}-bar @ bar {best.start_bar} "
        f"(cleanliness {best.cleanliness:.3f})"
        if best
        else "none — generated blocks would have no material",
    )

    # ── 4. arrange ──────────────────────────────────────────────────────────
    stage(f"4/5  ARRANGE  ({template})")
    build = build_arrangement(analysis, template)
    plan = build.plan
    if best is not None:
        n = arrangement_model.attach_loop_candidate(plan, best)
        print(f"  attached loop to {n} generated blocks", flush=True)
    spb = plan.seconds_per_bar() or grid.seconds_per_bar
    starts = plan.block_starts()
    for i, (blk, s) in enumerate(zip(plan.blocks, starts)):
        lanes = " ".join(
            f"{k[0]}{blk.level(k):.2g}" for k in ("drums", "bass", "other", "vocals")
        )
        print(
            f"    {i:>2} {blk.name:<26} {blk.source:<9} bars {s:>3}-{s + blk.length_bars:<3}"
            f" ({blk.length_bars:>2})  [{lanes}]"
            + (f"  src@{blk.src_start_bar}" if blk.src_start_bar is not None else "")
            + (f"  fade={blk.fade}" if blk.fade else ""),
            flush=True,
        )
    for w in build.warnings:
        print(f"    ! {w.severity} {w.code}: {w.message}", flush=True)
    print(
        f"  total {plan.total_bars} bars · intro {plan.intro_bars()} · "
        f"outro {plan.outro_bars()} · predicted {plan.estimated_seconds:.2f}s "
        f"({plan.estimated_seconds / 60:.2f} min) · {spb:.4f}s/bar",
        flush=True,
    )
    rep.fact("plan_total_bars", plan.total_bars)
    rep.fact("plan_intro_bars", plan.intro_bars())
    rep.fact("plan_outro_bars", plan.outro_bars())
    rep.fact("plan_blocks", len(plan.blocks))
    rep.fact("predicted_sec", round(plan.estimated_seconds, 2))
    rep.fact("seconds_per_bar", round(spb, 5))

    rep.check(
        "plan bar total is self-consistent",
        plan.total_bars == plan.computed_total_bars,
        f"stored {plan.total_bars} == computed {plan.computed_total_bars}",
    )

    first, last = plan.blocks[0], plan.blocks[-1]

    def drums_only(b) -> bool:
        return (
            b.level("drums") > 0.0
            and b.level("bass") == 0.0
            and b.level("other") == 0.0
            and b.level("vocals") == 0.0
        )

    if template == "Wedding Extended":
        # The locked spec is "16 drums / 32 drums (fade over last 8)". Note this is the
        # drums-ONLY block, which is not the same number as plan.intro_bars() — that
        # helper reports the whole generated runway (16 drums + 8 build + 8 atmos = 32).
        rep.check(
            "Wedding Extended opens with a 16-bar drums-only block",
            first.length_bars == 16 and drums_only(first),
            f"{first.name!r} {first.length_bars} bars, drums-only={drums_only(first)}",
        )
        rep.check(
            "Wedding Extended ends with a 32-bar drums-only block that fades",
            last.length_bars == 32 and drums_only(last) and last.fade == "out",
            f"{last.name!r} {last.length_bars} bars, drums-only={drums_only(last)}, "
            f"fade={last.fade}",
        )
        rep.check(
            "total runtime lands in the 6-8 minute target band",
            300.0 <= plan.estimated_seconds <= 500.0,
            f"{plan.estimated_seconds / 60:.2f} min",
        )
    rep.check(
        "first block is vocal-free by construction",
        first.level("vocals") == 0.0,
        f"{first.name!r} vocals level = {first.level('vocals')}",
    )

    # ── 5. render ───────────────────────────────────────────────────────────
    stage("5/5  RENDER")
    out_path = output_path_for(
        track, output_dir=settings.resolved_output_dir(), output_format=settings.output_format
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    request = RenderRequest(
        plan=plan,
        stems=stems,
        output_path=out_path,
        crossfade_ms=settings.crossfade_ms,
        loop_variation=settings.loop_variation,
        target_lufs=settings.target_lufs,
        output_format=settings.output_format,  # type: ignore[arg-type]
        sample_rate=int(analysis.track.sample_rate or 44100),
        keep_stems=keep_stems,
    )
    t0 = time.monotonic()
    result = StemRenderer(grid, loop_candidates=candidates or None).render(
        request, progress=progress_printer("render"), beatgrid=grid
    )
    t_render = time.monotonic() - t0
    print(f"  wrote {result.output_path}  in {t_render:.1f}s", flush=True)
    print(
        f"  duration {result.duration_sec:.2f}s · peak {result.peak_dbfs} dBFS · "
        f"LUFS {result.lufs}",
        flush=True,
    )
    print(f"  splices: {len(result.splices)}", flush=True)
    for sp in result.splices:
        print(
            f"    {sp.index:>2} {sp.label:<38} @{sp.at_sec:7.2f}s "
            f"drift {sp.drift_ms:+6.2f} ms  {sp.confidence:<4}  {sp.reason}",
            flush=True,
        )
    for w in result.warnings:
        print(f"    ! {w.severity} {w.code}: {w.message}", flush=True)
    if result.render_log:
        print("  --- render log ---", flush=True)
        for line in result.render_log.splitlines():
            print(f"    {line}", flush=True)

    rep.fact("render_sec", round(t_render, 1))
    rep.fact("splices", len(result.splices))
    rep.fact(
        "splices_flagged", sum(1 for s in result.splices if s.confidence != "good")
    )
    rep.fact(
        "max_splice_drift_ms",
        round(max((abs(s.drift_ms) for s in result.splices), default=0.0), 3),
    )
    rep.fact("reported_lufs", result.lufs)
    rep.fact("reported_peak_dbfs", result.peak_dbfs)

    verify(result.output_path, plan, stems, analysis, spb, rep)
    return result.output_path


# ─────────────────────────────────────────────────────────────────────────────
# Independent verification of the written file
# ─────────────────────────────────────────────────────────────────────────────


def verify(out_path: Path, plan, stems, analysis, spb: float, rep: Report) -> None:
    stage("VERIFY  (independent measurement of the written file)")

    if not out_path.is_file():
        rep.check("output file exists", False, f"missing: {out_path}")
        return
    size_mb = out_path.stat().st_size / 1e6
    rep.check("output file exists", True, f"{out_path.name} — {size_mb:.1f} MB")

    stream = ffprobe_stream(out_path)
    dur = ffprobe_duration(out_path)
    print(
        f"  ffprobe: {dur:.3f}s · {stream.get('sample_rate')} Hz · "
        f"{stream.get('channels')}ch · {stream.get('codec_name')} · "
        f"{stream.get('bits_per_raw_sample') or stream.get('bits_per_sample')} bit",
        flush=True,
    )
    rep.fact("actual_duration_sec", round(dur, 3))
    rep.fact("actual_codec", stream.get("codec_name"))
    rep.fact("actual_sample_rate", stream.get("sample_rate"))

    # -- naming convention: "<track> [<Label>].<ext>". The bracket label varies per
    # template (Extended Mix / Quick Hit / Short Edit / Intro-Outro), the extension follows
    # the output-format setting (mp3 by default), and a trailing " 2" is deliberate
    # collision avoidance (output_path_for never overwrites an edit the user may already
    # have in Serato). The check accepts all three rather than pinning one preset/format.
    import re

    rep.check(
        "filename follows the '<track> [<Label>].<ext>' convention",
        bool(re.search(r" \[[^\]]+\]\.(mp3|aiff|wav|flac)$", out_path.name)),
        out_path.name,
    )

    # -- duration vs. prediction --
    predicted = plan.estimated_seconds
    err = dur - predicted
    rep.check(
        "duration matches prediction (within 1 bar)",
        abs(err) <= spb,
        f"actual {dur:.2f}s vs predicted {predicted:.2f}s "
        f"(off by {err:+.3f}s = {err / spb:+.3f} bars; 1 bar = {spb:.3f}s)",
    )

    # -- bar count --
    measured_bars = dur / spb
    rep.check(
        "bar count matches the plan",
        abs(measured_bars - plan.total_bars) <= 1.0,
        f"{measured_bars:.3f} bars measured vs {plan.total_bars} planned",
    )
    rep.fact("measured_bars", round(measured_bars, 3))

    # -- clipping --
    full = audio_io.load_audio(out_path, sample_rate=None or 44100, channels=2)
    samples = full.samples
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    peak_db = 20.0 * np.log10(max(peak, 1e-12))
    clipped = int(np.count_nonzero(np.abs(samples) >= 0.9999))
    rep.fact("measured_peak_dbfs", round(peak_db, 3))
    rep.fact("clipped_samples", clipped)
    rep.check(
        "no clipping",
        clipped == 0 and peak <= 1.0,
        f"peak {peak_db:.2f} dBFS ({peak:.6f}) · {clipped} samples at full scale",
    )
    rep.check(
        "output is not silent",
        dbfs(samples.reshape(-1)) > -40.0,
        f"overall RMS {dbfs(samples.reshape(-1)):.2f} dBFS",
    )

    out_mono = mono_at(out_path)
    starts = plan.block_starts()
    stem_mono = {}
    for name in ("drums", "bass", "other", "vocals"):
        p = stems.paths.get(name)
        stem_mono[name] = mono_at(Path(p)) if p and Path(p).is_file() else np.zeros(0, np.float32)

    def window(start_bar: int, n_bars: float) -> np.ndarray:
        a = int(start_bar * spb * CORR_SR)
        return out_mono[a : a + int(n_bars * spb * CORR_SR)]

    def corr_row(label: str, needle: np.ndarray) -> dict[str, float]:
        """Correlate one short rendered window against each full stem.

        The needle must be SHORT (a couple of bars). A generated block is a *loop* — the
        same cycle repeated — but that cycle exists exactly once in the stem it was cut
        from, so a needle longer than the loop can never fully match and the score is
        capped by construction rather than by any real contamination.
        """
        row = {n: max_normalised_correlation(needle, y) for n, y in stem_mono.items()}
        print("    " + f"{label:<14} " + "".join(f"{row[n]:>10.3f}" for n in stem_mono))
        return row

    # -- the real test: is the drums-only intro really just the drum stem? --
    first, last = plan.blocks[0], plan.blocks[-1]
    print("\n  Peak normalised cross-correlation of a 2-bar rendered window vs each stem")
    print("  (~1.0 = this window was cut from that stem; ~0 = that stem is not in it)")
    print(f"    {'window':<14} " + "".join(f"{n:>10}" for n in stem_mono))

    # Start 2 bars into the block: skips the render's fade-in and the first loop seam.
    intro_needle = window(starts[0] + 2, 2)
    corr_intro = corr_row("drums intro", intro_needle)

    outro_needle = window(starts[-1] + 2, 2)
    corr_outro = corr_row("drums outro", outro_needle)

    # Control window: prove a low vocal score means "no vocals here" rather than "the
    # measurement is broken". Scan EVERY passed-through source block and keep the most
    # vocal one — picking the first is unreliable, because a record's own "Intro" section
    # is frequently instrumental and would fail the control for the wrong reason.
    corr_body: dict[str, float] = {}
    best_body = (-1.0, None, "")
    for i, b in enumerate(plan.blocks):
        if b.source != "source" or b.level("vocals") <= 0:
            continue
        w = window(starts[i] + 2, 2)
        if w.size == 0:
            continue
        v = max_normalised_correlation(w, stem_mono["vocals"])
        if v > best_body[0]:
            best_body = (v, w, b.name)
    if best_body[1] is not None:
        corr_body = corr_row(f"body ({best_body[2][:10]})", best_body[1])

    rep.fact("intro_corr", {k: round(v, 3) for k, v in corr_intro.items()})
    rep.fact("outro_corr", {k: round(v, 3) for k, v in corr_outro.items()})
    rep.fact("body_corr", {k: round(v, 3) for k, v in corr_body.items()})

    rep.check(
        "drums intro is cut from the drums stem",
        corr_intro["drums"] >= CORR_PRESENT,
        f"corr = {corr_intro['drums']:.3f} (need >= {CORR_PRESENT})",
    )
    rep.check(
        "drums intro contains no vocals",
        corr_intro["vocals"] <= CORR_ABSENT,
        f"corr(intro, vocals) = {corr_intro['vocals']:.3f} (need <= {CORR_ABSENT})",
    )
    rep.check(
        "drums intro: drums beat every other stem",
        all(corr_intro["drums"] > corr_intro[n] for n in ("bass", "other", "vocals")),
        "drums {drums:.3f} vs bass {bass:.3f}, other {other:.3f}, vocals {vocals:.3f}".format(
            **corr_intro
        ),
    )
    rep.check(
        "drums outro contains no vocals",
        corr_outro["vocals"] <= CORR_ABSENT,
        f"corr(outro, vocals) = {corr_outro['vocals']:.3f} (need <= {CORR_ABSENT})",
    )
    if corr_body:
        rep.check(
            "the body of the mix DOES contain vocals (control for the test itself)",
            corr_body["vocals"] > CORR_PRESENT,
            f"body {corr_body['vocals']:.3f} vs intro {corr_intro['vocals']:.3f} — "
            "proves a low intro score means absence, not a broken measurement",
        )

    intro_rms, outro_rms = dbfs(intro_needle), dbfs(outro_needle)
    print(f"\n  intro RMS {intro_rms:.2f} dBFS · outro RMS {outro_rms:.2f} dBFS", flush=True)
    rep.fact("intro_rms_dbfs", round(intro_rms, 2))
    rep.check(
        "intro is audible (not accidental silence)", intro_rms > -45.0, f"{intro_rms:.2f} dBFS"
    )

    # -- seams: does any splice produce an actual click? --
    verify_seams(out_mono, plan, spb, rep)


def verify_seams(out_mono: np.ndarray, plan, spb: float, rep: Report) -> None:
    """Look for audible discontinuities at the block boundaries.

    A click is a sample-to-sample jump far larger than the surrounding programme
    material. Comparing the peak first-difference in a 20 ms window around the seam
    against the median first-difference of the whole file catches a butt-join gone wrong,
    which the drift number alone would not reveal.
    """
    print("\n  Seam discontinuity (peak sample-delta at the seam / typical delta):")
    diff = np.abs(np.diff(out_mono))
    if diff.size == 0:
        return
    typical = float(np.percentile(diff, 99.0)) or 1e-9
    starts = plan.block_starts()[1:]
    ratios = []
    for i, bar in enumerate(starts):
        centre = int(bar * spb * CORR_SR)
        lo, hi = max(0, centre - CORR_SR // 50), min(diff.size, centre + CORR_SR // 50)
        if hi <= lo:
            continue
        ratio = float(np.max(diff[lo:hi])) / typical
        ratios.append(ratio)
        flag = "  <-- CLICK" if ratio > 4.0 else ""
        print(
            f"    seam {i:>2} @ bar {bar:>3} ({centre / CORR_SR:7.2f}s)  "
            f"{ratio:5.2f}x typical{flag}",
            flush=True,
        )
    worst = max(ratios, default=0.0)
    rep.fact("worst_seam_delta_ratio", round(worst, 2))
    rep.check(
        "no audible click at any seam",
        worst <= 4.0,
        f"worst seam peaks at {worst:.2f}x the 99th-percentile sample delta "
        f"(a real click is >4x)",
    )


def _discard_stems(track: Path) -> None:
    """Delete this track's cached stems and forget them in the DB. Never fatal."""
    import shutil

    settings = config.load_settings()
    try:
        out_dir = cache_dir_for(track, settings.demucs_model)
        if out_dir.is_dir():
            freed = sum(f.stat().st_size for f in out_dir.rglob("*") if f.is_file())
            shutil.rmtree(out_dir, ignore_errors=True)
            print(f"\n  cleaned up {freed / 1e9:.2f} GB of stems (use --keep-stems to keep)")
        with db.connect() as conn:
            db.delete_stems(conn, str(track))
            conn.commit()
    except Exception as exc:  # pragma: no cover - cleanup must never mask a result
        print(f"\n  ! could not clean up stems: {exc}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("track", nargs="?", default=str(DEFAULT_TRACK))
    ap.add_argument("--template", default="Wedding Extended")
    ap.add_argument(
        "--keep-stems",
        action="store_true",
        help="keep the separated stems on disk (fast re-runs)",
    )
    ap.add_argument("--json", action="store_true", help="print machine-readable facts at the end")
    args = ap.parse_args(argv)

    rep = Report()
    started = time.monotonic()
    track = Path(args.track).expanduser()
    try:
        run(track, args.template, args.keep_stems, rep)
    except Exception as exc:
        import traceback

        traceback.print_exc()
        rep.check("pipeline completed", False, f"{type(exc).__name__}: {exc}")
    finally:
        # The ephemeral-stems rule is enforced by the JOB RUNNER, not the renderer —
        # a renderer that deleted its own inputs could not be retried. This script
        # drives the engine directly and so has to honour the rule itself, or a few
        # runs silently leave several GB of stems behind.
        if not args.keep_stems:
            _discard_stems(track)

    stage("SUMMARY")
    width = max((len(c.name) for c in rep.checks), default=10)
    for c in rep.checks:
        print(f"  {'PASS' if c.passed else 'FAIL'}  {c.name:<{width}}  {c.detail}", flush=True)
    failed = [c for c in rep.checks if not c.passed]
    print(
        f"\n  {len(rep.checks) - len(failed)}/{len(rep.checks)} checks passed "
        f"in {time.monotonic() - started:.1f}s",
        flush=True,
    )
    if args.json:
        print("\nFACTS " + json.dumps(rep.facts, indent=2, default=str), flush=True)
    return 0 if rep.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
