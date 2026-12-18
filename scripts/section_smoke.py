#!/usr/bin/env python3
"""End-to-end smoke test for the Custom Section Builder — 6 stems, pitch, tempo-lock.

This is NOT a "did it crash" check. It runs the real pipeline (librosa analysis, a real
``htdemucs_6s`` separation, and ``render_custom_section``) and then MEASURES the output
buffers independently with numpy/FFT. The point is to catch a pipeline that completes
happily while producing the wrong thing:

  * guitar/piano stems that separated to silence,
  * a pitched section whose length quietly drifted (tempo NOT locked),
  * a "vocals −5 st" render whose vocals did not actually move down,
  * clipping.

First run downloads the ``htdemucs_6s`` weights (~1 GB from HuggingFace) and a 6-stem
separation is ~4× slower than 4-stem, so several minutes is expected.

Run:
    .venv/bin/python scripts/section_smoke.py                    # default hip-hop track
    .venv/bin/python scripts/section_smoke.py /path/to/track.mp3

Exit status is 0 only when every assertion passes.
"""

from __future__ import annotations

import argparse
import os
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
from mixstem.audio import io as audio_io  # noqa: E402
from mixstem.audio.analysis import LibrosaAnalyzer  # noqa: E402
from mixstem.audio.pitch import rubberband_available, semitone_ratio  # noqa: E402
from mixstem.audio.render import peak_safe, render_custom_section  # noqa: E402
from mixstem.audio.stems import (  # noqa: E402
    DemucsSeparator,
    clear_session_stems,
    session_cache_dir_for,
)
from mixstem.contracts import STEM_NAMES, CustomSectionSpec, StemLayer  # noqa: E402

DEFAULT_TRACK = Path(
    os.environ.get("MIXSTEM_TEST_TRACK", str(Path.home() / "Music" / "test-track.mp3"))
)

SR = 44100
LENGTH_BARS = 8
VOCAL_SEMITONES = -5.0


# ─────────────────────────────────────────────────────────────────────────────
# Reporting
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(slots=True)
class Check:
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
    state = {"last": -1.0}

    def cb(fraction: float, message: str) -> None:
        if fraction - state["last"] >= 0.1 or fraction >= 1.0:
            state["last"] = fraction
            print(f"    {label} {fraction * 100:5.1f}%  {message}", flush=True)

    return cb


# ─────────────────────────────────────────────────────────────────────────────
# Measurement helpers
# ─────────────────────────────────────────────────────────────────────────────


def dbfs(x: np.ndarray) -> float:
    """RMS level of a buffer in dBFS (−inf for silence)."""
    if x.size == 0:
        return float("-inf")
    r = float(np.sqrt(np.mean(np.square(x.astype(np.float64)))))
    return 20.0 * np.log10(max(r, 1e-12))


def peak(x: np.ndarray) -> float:
    return float(np.max(np.abs(x))) if x.size else 0.0


def to_mono(buf: np.ndarray) -> np.ndarray:
    """Collapse a ``(frames, channels)`` render buffer to 1-D mono float64."""
    arr = np.asarray(buf, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    return np.ascontiguousarray(arr)


def spectral_centroid(x: np.ndarray, sr: int) -> float:
    """Energy-weighted mean frequency (Hz) of a mono signal.

    A pitch shift that scales every partial should scale this by the same factor, so it is
    a robust, backend-agnostic proxy for "did the whole spectrum move" without needing a
    fragile fundamental-frequency tracker on a busy vocal.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.size < 2048:
        return 0.0
    # Single Welch-ish average over the whole clip: window, magnitude, weight by frequency.
    win = np.hanning(x.size)
    mag = np.abs(np.fft.rfft(x * win))
    freqs = np.fft.rfftfreq(x.size, d=1.0 / sr)
    denom = float(mag.sum())
    if denom <= 1e-12:
        return 0.0
    return float((freqs * mag).sum() / denom)


def band_peak_freq(x: np.ndarray, sr: int, lo: float, hi: float) -> float:
    """Frequency (Hz) of the strongest FFT bin within ``[lo, hi]`` — a coarse fundamental."""
    x = np.asarray(x, dtype=np.float64)
    if x.size < 2048:
        return 0.0
    win = np.hanning(x.size)
    mag = np.abs(np.fft.rfft(x * win))
    freqs = np.fft.rfftfreq(x.size, d=1.0 / sr)
    band = (freqs >= lo) & (freqs <= hi)
    if not band.any():
        return 0.0
    idx = np.where(band)[0]
    return float(freqs[idx[int(np.argmax(mag[idx]))]])


# ─────────────────────────────────────────────────────────────────────────────
# Spec builders
# ─────────────────────────────────────────────────────────────────────────────


def _all_on_layers(vocal_pitch: float) -> dict[str, StemLayer]:
    """All six layers on except ``other`` (per the task's example spec)."""
    layers: dict[str, StemLayer] = {}
    for name in STEM_NAMES:
        if name == "other":
            layers[name] = StemLayer(on=False)
        elif name == "vocals":
            layers[name] = StemLayer(on=True, level_db=0.0, pitch_st=vocal_pitch)
        else:
            layers[name] = StemLayer(on=True, level_db=0.0, pitch_st=0.0)
    return layers


def _solo_layer(stem: str, pitch: float = 0.0) -> dict[str, StemLayer]:
    return {
        name: (StemLayer(on=True, level_db=0.0, pitch_st=pitch) if name == stem
               else StemLayer(on=False))
        for name in STEM_NAMES
    }


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline
# ─────────────────────────────────────────────────────────────────────────────


def run(track: Path, rep: Report) -> None:
    config.ensure_dirs()

    stage(f"SOURCE  {track.name}")
    if not track.is_file():
        rep.check("source exists", False, f"missing: {track}")
        return
    probe = audio_io.probe(track, exact_duration=True)
    print(
        f"  {probe.duration_sec:.2f}s · {probe.sample_rate} Hz · {probe.channels}ch",
        flush=True,
    )

    # ── 1. analyse ────────────────────────────────────────────────────────────
    stage("1/4  ANALYSE  (beatgrid + sections)")
    t0 = time.monotonic()
    analysis = LibrosaAnalyzer().analyze(track, progress=progress_printer("analyse"))
    grid = analysis.beatgrid
    spb = grid.seconds_per_bar
    print(
        f"  {grid.bpm:.2f} BPM · {grid.beats_per_bar}/bar · {grid.bar_count} bars · "
        f"{spb:.4f} s/bar · confidence {grid.confidence:.2f} · {time.monotonic()-t0:.1f}s",
        flush=True,
    )
    chorus_bar = None
    for sec in analysis.sections:
        marker = ""
        if chorus_bar is None and "chorus" in str(sec.label).lower():
            chorus_bar = int(sec.start_bar)
            marker = "  <- Chorus 1 (source)"
        print(
            f"    {str(sec.label):<10} bars {sec.start_bar:>3}-{sec.end_bar:<3} "
            f"({sec.length_bars:>2}){marker}",
            flush=True,
        )
    if chorus_bar is None:
        # No labelled chorus: fall back to the longest detected section's start.
        longest = max(analysis.sections, key=lambda s: s.length_bars, default=None)
        chorus_bar = int(longest.start_bar) if longest else 0
        print(f"  (no 'chorus' label; using bar {chorus_bar} as source)", flush=True)
    rep.fact("bpm", round(grid.bpm, 2))
    rep.fact("seconds_per_bar", round(spb, 5))
    rep.fact("src_start_bar", chorus_bar)
    rep.check("beatgrid usable", spb > 0.0, f"{spb:.4f} s/bar @ {grid.bpm:.1f} BPM")

    # ── 2. separate 6 stems (kept for the session) ────────────────────────────
    stage("2/4  SEPARATE 6 STEMS  (first run downloads htdemucs_6s ~1 GB; ~4× slower)")
    sep = DemucsSeparator(six_stem=True, allow_download=True)
    print(
        f"  model {sep.model_name} · device {sep.device} · six_stem={sep.is_six_stem} · "
        f"rubberband={rubberband_available()}",
        flush=True,
    )
    status = sep.status()
    print(f"  status: {status.state} — {status.detail}", flush=True)
    if status.needs_download:
        print("  downloading htdemucs_6s weights…", flush=True)
        status = sep.ensure_model(progress=progress_printer("weights"))
        print(f"  status: {status.state} — {status.detail}", flush=True)

    session_dir = session_cache_dir_for(track, sep.model_name)
    print(f"  session dir: {session_dir}", flush=True)
    t0 = time.monotonic()
    with db.connect() as conn:
        stems = sep.separate_session(
            track, progress=progress_printer("separate"), conn=conn
        )
    t_sep = time.monotonic() - t0
    rep.fact("separate_sec", round(t_sep, 1))
    rep.fact("model", sep.model_name)
    print(
        f"  available: {stems.available} · has_six={stems.has_six_stems} · "
        f"ephemeral={stems.is_ephemeral} · {t_sep:.1f}s",
        flush=True,
    )

    # Every stem file present on disk and non-silent — guitar/piano especially.
    levels: dict[str, float] = {}
    for name in STEM_NAMES:
        p = stems.paths.get(name)
        if not p or not Path(p).is_file():
            levels[name] = float("-inf")
            print(f"    {name:<7} MISSING", flush=True)
            continue
        buf = audio_io.load_audio(Path(p), sample_rate=SR, channels=1, mono=True)
        lvl = dbfs(np.asarray(buf.mono_samples(), dtype=np.float64))
        levels[name] = lvl
        size_mb = Path(p).stat().st_size / 1e6
        print(f"    {name:<7} {size_mb:7.1f} MB   RMS {lvl:7.2f} dBFS", flush=True)
    rep.fact("stem_dbfs", {k: round(v, 2) for k, v in levels.items()})

    rep.check(
        "6-stem separation kept on disk (not ephemeral)",
        stems.has_six_stems and not stems.is_ephemeral,
        f"has_six={stems.has_six_stems}, ephemeral={stems.is_ephemeral}",
    )
    # A silent stem reads as < −60 dBFS. Guitar/piano are the new lanes we most need to
    # prove actually carried audio.
    SILENCE_DBFS = -60.0
    for name in STEM_NAMES:
        rep.check(
            f"stem '{name}' non-silent",
            levels[name] > SILENCE_DBFS,
            f"{levels[name]:.2f} dBFS",
        )

    if not stems.has_six_stems:
        rep.check(
            "cannot measure 6-stem section without 6 stems",
            False,
            "separation degraded to 4 stems — see log above",
        )
        return

    # ── 3. render custom sections ─────────────────────────────────────────────
    stage("3/4  RENDER CUSTOM SECTION  (8-bar chorus; vocals −5 st, other off)")

    def render(spec: CustomSectionSpec, label: str) -> np.ndarray:
        t = time.monotonic()
        buf = render_custom_section(spec, stems, grid, sample_rate=SR)
        buf = np.asarray(buf, dtype=np.float32)
        print(
            f"    {label:<22} {buf.shape[0]} frames "
            f"({buf.shape[0]/SR:.4f}s)  peak {peak(buf):.4f}  "
            f"{dbfs(buf):.2f} dBFS  {time.monotonic()-t:.1f}s",
            flush=True,
        )
        return buf

    spec_main = CustomSectionSpec(
        name="Chorus (screwed)",
        length_bars=LENGTH_BARS,
        src_start_bar=chorus_bar,
        source_label="chorus",
        layers=_all_on_layers(vocal_pitch=VOCAL_SEMITONES),
    )
    spec_flat = CustomSectionSpec(
        name="Chorus (flat)",
        length_bars=LENGTH_BARS,
        src_start_bar=chorus_bar,
        source_label="chorus",
        layers=_all_on_layers(vocal_pitch=0.0),
    )
    print(f"  kept stems (main): {spec_main.kept_stems}", flush=True)

    main = render(spec_main, "main (vocals −5)")
    flat = render(spec_flat, "reference (0 st)")

    # Tempo lock: pitch must NOT change length. The only difference between these two
    # renders is the vocal pitch offset; the frame counts must match within a sample or two.
    delta = abs(main.shape[0] - flat.shape[0])
    rep.fact("main_frames", int(main.shape[0]))
    rep.fact("flat_frames", int(flat.shape[0]))
    rep.fact("frame_delta", int(delta))
    rep.check(
        "TEMPO LOCK: pitched render length == 0-st render length (±2 samples)",
        delta <= 2,
        f"{main.shape[0]} vs {flat.shape[0]} frames (Δ={delta})",
    )

    # Expected bars/duration. render_custom_section resolves the spec verbatim (no phrase
    # snap), so LENGTH_BARS bars at the source tempo is the target.
    expected_sec = LENGTH_BARS * spb
    got_sec = flat.shape[0] / SR
    # Grid math is integer-sample per bar; allow ~1 bar of slack is far too loose — the
    # renderer rounds each bar to whole samples, so a few ms total is the real tolerance.
    tol_sec = 0.05
    rep.fact("expected_sec", round(expected_sec, 4))
    rep.fact("rendered_sec", round(got_sec, 4))
    rep.check(
        f"section is {LENGTH_BARS} bars long (expected {expected_sec:.3f}s)",
        abs(got_sec - expected_sec) <= tol_sec,
        f"{got_sec:.4f}s vs {expected_sec:.4f}s (Δ={abs(got_sec-expected_sec)*1000:.1f} ms)",
    )

    # Clipping. render_custom_section is documented UN-normalised: five kept stems summed
    # at unity legitimately overshoot full scale, so the raw peak is informational, not a
    # failure. What the DJ actually auditions is the peak-safed preview clip (exactly what
    # app._render_section_clip writes to 16-bit); THAT must not clip.
    raw_peak = peak(main)
    safed, trim_db = peak_safe(main, SR)
    safe_peak = peak(safed)
    rep.fact("main_raw_peak", round(raw_peak, 5))
    rep.fact("preview_trim_db", round(trim_db, 3))
    rep.fact("preview_peak", round(safe_peak, 5))
    print(
        f"    raw section peak {raw_peak:.4f} → preview peak {safe_peak:.4f} "
        f"(pulled back {trim_db:+.2f} dB)",
        flush=True,
    )
    rep.check(
        "no clipping in the auditioned preview (peak ≤ 1.0 after peak_safe)",
        safe_peak <= 1.0 + 1e-6,
        f"preview peak {safe_peak:.5f} (raw was {raw_peak:.4f})",
    )

    # ── 4. prove the pitch actually moved (vocals-only, FFT) ───────────────────
    stage("4/4  PITCH PROOF  (vocals-only, 0 st vs −5 st, measured by FFT)")
    vox0 = render(CustomSectionSpec(
        name="vox 0", length_bars=LENGTH_BARS, src_start_bar=chorus_bar,
        source_label="chorus", layers=_solo_layer("vocals", 0.0),
    ), "vocals-only 0 st")
    voxm5 = render(CustomSectionSpec(
        name="vox -5", length_bars=LENGTH_BARS, src_start_bar=chorus_bar,
        source_label="chorus", layers=_solo_layer("vocals", VOCAL_SEMITONES),
    ), "vocals-only −5 st")

    # Length must match here too (same tempo-lock guarantee on an isolated stem).
    vdelta = abs(vox0.shape[0] - voxm5.shape[0])
    rep.check(
        "TEMPO LOCK: vocals-only pitched length == 0-st length (±2 samples)",
        vdelta <= 2,
        f"{vox0.shape[0]} vs {voxm5.shape[0]} frames (Δ={vdelta})",
    )

    m0, mm5 = to_mono(vox0), to_mono(voxm5)
    c0 = spectral_centroid(m0, SR)
    cm5 = spectral_centroid(mm5, SR)
    expected_ratio = semitone_ratio(VOCAL_SEMITONES)  # 2**(-5/12) ≈ 0.749
    got_ratio = (cm5 / c0) if c0 > 0 else 0.0
    rep.fact("centroid_0st_hz", round(c0, 1))
    rep.fact("centroid_m5st_hz", round(cm5, 1))
    rep.fact("centroid_ratio", round(got_ratio, 4))
    rep.fact("expected_ratio", round(expected_ratio, 4))

    # Coarse fundamental in the vocal band, too — a second, independent witness.
    f0_0 = band_peak_freq(m0, SR, 80.0, 500.0)
    f0_m5 = band_peak_freq(mm5, SR, 80.0, 500.0)
    rep.fact("band_peak_0st_hz", round(f0_0, 1))
    rep.fact("band_peak_m5st_hz", round(f0_m5, 1))
    print(
        f"  spectral centroid: {c0:.1f} Hz → {cm5:.1f} Hz  (ratio {got_ratio:.4f}, "
        f"expected {expected_ratio:.4f})",
        flush=True,
    )
    print(
        f"  vocal-band peak:   {f0_0:.1f} Hz → {f0_m5:.1f} Hz",
        flush=True,
    )

    # The centroid must move DOWN and land near the theoretical resample ratio. Phase-vocoder
    # pitch shift is not spectrally perfect, so allow a generous window around 0.749 while
    # still failing a stuck/unshifted render (ratio ≈ 1.0) or a wrong-direction move.
    rep.check(
        "PITCH: −5 st vocal centroid is lower than 0 st",
        cm5 < c0 * 0.97,
        f"{cm5:.1f} < {c0:.1f} Hz",
    )
    rep.check(
        "PITCH: centroid ratio near 2^(−5/12) ≈ 0.749 (0.60–0.90)",
        0.60 <= got_ratio <= 0.90,
        f"ratio {got_ratio:.4f}",
    )

    # ── cleanup: session stems clear on unload ────────────────────────────────
    stage("CLEANUP  clear_session_stems (track unload)")
    with db.connect() as conn:
        freed = clear_session_stems(track, conn=conn)
    gone = not session_dir.exists()
    print(f"  freed {freed/1e6:.1f} MB · session dir removed: {gone}", flush=True)
    rep.check("session stems cleared on unload", gone, f"{freed/1e6:.1f} MB freed")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("track", nargs="?", type=Path, default=DEFAULT_TRACK)
    args = ap.parse_args()

    rep = Report()
    t0 = time.monotonic()
    try:
        run(args.track, rep)
    except Exception as exc:  # pragma: no cover - the whole point is to surface failures
        import traceback

        traceback.print_exc()
        rep.check("pipeline ran without an unhandled exception", False, repr(exc))

    stage("RESULT")
    for c in rep.checks:
        print(f"  [{'PASS' if c.passed else 'FAIL'}] {c.name}", flush=True)
    print(f"\n  facts: {rep.facts}", flush=True)
    passed = sum(c.passed for c in rep.checks)
    print(
        f"\n  {passed}/{len(rep.checks)} checks passed · {time.monotonic()-t0:.1f}s total",
        flush=True,
    )
    if rep.ok:
        print("\n  ✅ ALL CHECKS PASSED", flush=True)
        return 0
    print("\n  ❌ SOME CHECKS FAILED", flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
