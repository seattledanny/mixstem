"""Drum-loop candidate scoring — the :class:`~mixstem.contracts.LoopFinder` implementation.

This module decides which four bars of a record become the sixteen-bar intro a DJ mixes
into. Everything downstream inherits that choice, so it is scored rather than guessed.

What "a good loop" means here
-----------------------------
Three independent questions, scored separately and then combined:

1. **Cleanliness** — how little non-drum material bled through Demucs into the drums
   stem. A horn stab that leaks into the drums stem is inaudible once, and is the most
   obvious thing in the record after it has looped eight times. Measured by correlating
   the drums stem against the summed bass/other/vocals stem over the same window (frame
   envelope correlation plus mid-band spectral overlap), then penalised for two specific
   artefacts that ruin loops regardless of how they got there: sustained energy above
   8 kHz (cymbal wash, which cannot wrap without an audible chop) and sustained energy
   below 40 Hz relative to the kick band (bass bleed sitting under the pattern).

2. **Loopability** — will bar 1 follow the last bar convincingly. Measured as the mel
   similarity between the window's first bar and the bar immediately *after* the window
   (if bar N+1 sounds like bar 1, the wrap is inaudible), plus the spectral discontinuity
   across the actual wrap point.

3. **Context fit** — is the span inside one confident section and on a phrase boundary.
   A candidate straddling a section boundary is where the vocal-ad-lib-in-the-intro
   failure comes from.

Fills are detected and **returned tagged, not filtered out**. A fill is what stops
thirty-two bars of one cycle sounding like a stuck CD, so ``loop_variation`` wants them;
the base loop does not. :attr:`LoopCandidate.has_fill` carries that flag and implies
neither better nor worse.

Testability
-----------
Every scoring function is pure and takes plain numpy arrays or floats, so the maths is
covered by ``tests/test_loops.py`` with synthetic input and no Demucs, no audio files and
no librosa. Only :class:`DrumLoopFinder` touches the filesystem.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..contracts import (
    AnalysisWarning,
    Beatgrid,
    LoopCandidate,
    SectionMap,
    StemSet,
)

log = logging.getLogger(__name__)

__all__ = [
    "DrumLoopFinder",
    "LoopScorecard",
    "LoopSearchResult",
    "DrumFeatures",
    "ANALYSIS_SR",
    "N_FFT",
    "HOP_LENGTH",
    "N_MELS",
    "DEFAULT_CLEANLINESS_FLOOR",
    "DEFAULT_LENGTHS",
    "PREFERRED_LENGTH_BARS",
    "FALLBACK_LENGTH_BARS",
    "band_energy",
    "sustain_score",
    "SUSTAIN_RANGE_DB",
    "envelope_correlation",
    "spectral_cosine",
    "spectral_discontinuity",
    "hf_wash_penalty",
    "sub_bleed_penalty",
    "cleanliness_score",
    "loopability_score",
    "energy_fit",
    "context_fit",
    "longest_silent_run",
    "leading_silent_run",
    "gap_free_score",
    "combined_score",
    "GAP_SILENCE_DB",
    "GAP_ABS_FLOOR",
    "GAP_OK_SECONDS",
    "GAP_GATE_SECONDS",
    "GAP_ZERO_SECONDS",
    "GAP_OK_BEATS",
    "GAP_GATE_BEATS",
    "GAP_ZERO_BEATS",
    "LEAD_GATE_BEATS",
    "robust_z",
    "detect_fill_bars",
    "no_clean_loop_warning",
    "silent_drums_warning",
    "SILENT_DRUMS_DB",
]


# ─────────────────────────────────────────────────────────────────────────────
# Analysis constants
# ─────────────────────────────────────────────────────────────────────────────

#: Analysis sample rate. 44.1 kHz rather than the usual 22.05 kHz because the cymbal-wash
#: test lives entirely above 8 kHz and a 22.05 kHz analysis (11 kHz Nyquist) can barely
#: see it. Demucs emits 44.1 kHz, so this is also a no-op resample.
ANALYSIS_SR = 44100

#: 46 ms window / 11.6 ms hop. Long enough to resolve the kick band, short enough that a
#: snare transient is not smeared across the wrap-point measurement.
N_FFT = 2048
HOP_LENGTH = 512

#: Mel bands used for bar-to-bar similarity. 64 is enough to tell a snare from a tom and
#: cheap enough to hold one vector per bar for a whole record.
N_MELS = 64

#: Frames either side of a wrap point that get compared (≈46 ms).
WRAP_FRAMES = 4

#: Below this cleanliness a candidate is not offered at all. Tuned so a typical programmed
#: hip-hop record yields several 4-bar candidates and a horn-heavy soul record yields none.
DEFAULT_CLEANLINESS_FLOOR = 0.45

#: Lengths tried, longest first. An 8-bar cycle repeated 4 times reads as musical; a 2-bar
#: cycle repeated 16 times reads as a stuck CD, hence the ordering.
DEFAULT_LENGTHS: tuple[int, ...] = (8, 4, 2)

#: The length the product assumes it will find. Falling below it is the banner case.
PREFERRED_LENGTH_BARS = 4

#: How far below the rest of the mix the drums stem may sit before MixStem calls the record
#: undrummed and refuses to loop it, in dB.
#:
#: WHY an ABSOLUTE gate is needed on top of :func:`energy_fit`: every other score in this
#: module is relative to the record's own drums stem, so when Demucs finds no drum kit at
#: all — an acoustic or a cappella arrangement — the quietest, most featureless eight bars
#: of a near-silent stem are trivially the "cleanest" and win by default. Measured on an
#: acoustic record whose drums stem sits 50 dB under the mix, that shipped a 16-bar intro
#: at -74 dBFS: silence, sold as a DJ runway. A real drum-led record keeps its drums within
#: ~20 dB of the mix, so -38 dB separates "quiet drums" from "no drums" with wide margin.
SILENT_DRUMS_DB = -38.0

#: The documented last resort (mockup §7, second banner).
FALLBACK_LENGTH_BARS = 2

#: Band edges, in Hz.
SUB_HZ = 40.0  # below this in the drums stem is usually bass bleed, not kick
KICK_BAND_HZ = (40.0, 200.0)
TONAL_BAND_HZ = (200.0, 6000.0)  # where horn/vocal/guitar bleed actually lives
HF_WASH_HZ = 8000.0  # cymbal wash that will not wrap cleanly

#: Cleanliness weights. The two bleed terms sum to 1.0; the penalties are multiplicative
#: so a window can be scored down for wash *and* sub bleed without going negative.
W_ENVELOPE_CORR = 0.55
W_SPECTRAL_OVERLAP = 0.45
W_HF_WASH = 0.35
W_SUB_BLEED = 0.30

#: Decibel drop from a band's loud percentile to its quiet one at which
#: :func:`sustain_score` reads 0, i.e. "fully articulated, silent between hits".
SUSTAIN_RANGE_DB = 30.0

#: Sustain above this reads as continuous wash rather than articulated hits. 0.25 on the
#: :func:`sustain_score` scale is a 22.5 dB drop between hits: hats and snares clear it
#: comfortably, a ride or a held crash does not.
#:
#: TUNING NOTE: this and :data:`SUB_RATIO_OK` are the two thresholds calibrated against
#: full mixes rather than real Demucs drum stems (no model weights were available when
#: they were set). Re-check them against a handful of separated records before v1 —
#: everything else in this module is threshold-free.
HF_SUSTAIN_OK = 0.25
SUB_RATIO_OK = 0.25  # sub/kick energy ratio a real kick drum alone produces
SUB_RATIO_BAD = 1.00  # at or above this the sub band dominates: that is a bass line

#: Loopability weights.
W_WRAP_SIMILARITY = 0.65
W_CONTINUITY = 0.35

#: Combined-score weights. Cleanliness dominates because it is the failure a listener
#: notices; loopability is second because a bad wrap is a click, which a DJ can mix over.
W_CLEANLINESS = 0.50
W_LOOPABILITY = 0.32
W_ENERGY = 0.10
W_CONTEXT = 0.08

#: Seconds per analysis frame — turns a run of silent frames into a duration.
HOP_SECONDS = HOP_LENGTH / ANALYSIS_SR

#: Within-loop silence — the "gap-free" test. The energy term only sees a window's
#: *average* level, so a sparse loop with a few loud hits and a long hole between them
#: scores as full (Olivia Dean "Man I Need": the bar-40 8-bar loop averages fine yet has
#: a ~1.8 s silent stretch that repeats into audible dead air; Natasha Bedingfield
#: "Unwritten": bars 70–77 hold 2.4–3.1 s of dead air that a broken floor let through at
#: ``gapfree=1.0``). These measure the LONGEST silent run *inside* the window and
#: gate/penalise it on its own axis.
#:
#: MEASURED IN ABSOLUTE dBFS, ON THE WAVEFORM-RMS ENVELOPE. The gap test used to run on
#: :attr:`DrumFeatures.env_drums` — a per-frame *mean of STFT magnitudes* — with a floor of
#: ``GAP_FLOOR_RATIO × reference_rms``, where ``reference_rms`` is a ``librosa.feature.rms``
#: (waveform-RMS) quantity. Those two live on scales ~45× apart (env_drums median ≈ 0.63 vs
#: bar_rms median ≈ 0.07 on Unwritten), so the floor sat far below every silent frame and
#: :func:`longest_silent_run` returned 0 for *everything* — the entire gap machinery was
#: inert. The fix runs the gap test on :attr:`DrumFeatures.rms_env` (the same waveform-RMS
#: scale as ``bar_rms``) against an ABSOLUTE −45 dBFS floor, which is also the level the
#: render-side dead-air guard and the acceptance test measure against, so the finder now
#: sees exactly the holes a listener will.
#:
#: Absolute (a fixed dBFS level) rather than relative-to-this-record on purpose: "is this
#: audible dead air" is a property of the signal, not of how loud the rest of the stem is,
#: and tying the finder to the same fixed floor as the renderer's guard is what keeps the
#: two from disagreeing about whether a loop is clean.
#: dBFS below which a drum frame counts as silent for the gap test.
GAP_SILENCE_DB = -45.0
#: Linear amplitude of :data:`GAP_SILENCE_DB` — the floor handed to :func:`longest_silent_run`.
GAP_ABS_FLOOR = 10.0 ** (GAP_SILENCE_DB / 20.0)
#: Retained for backward compatibility / a relative sanity floor; no longer the gate floor.
GAP_FLOOR_RATIO = 0.15
#: BEAT-RELATIVE gap thresholds — the correct model. The seconds constants below are the
#: degenerate-tempo fallback and the exported-for-compat names; the live gate scales to the
#: track's own beat period.
#:
#: WHY beat-relative and not a fixed number of seconds: "dead air a listener hears" is a
#: musical duration, and how much silence between two hits reads as groove versus as a hole
#: depends entirely on tempo. A fixed 0.35 s gate (an earlier over-correction) is wrong at
#: both ends — it lets a hole slip through on a 160 BPM record and, worse, it rejects the
#: *legitimate* half-time groove space of a slow record: P.I.M.P. at ~86 BPM has ~0.40 s of
#: articulated space between its kick and snare, which is only ~0.57 of a beat (a beat is
#: 0.70 s there) yet exceeds 0.35 s, so a fixed gate called every one of its windows dead
#: and left the whole record unrenderable. The gate must ask "is this gap long *for this
#: tempo*", not "is this gap longer than a constant".
#:
#: A gap up to :data:`GAP_OK_BEATS` of a beat is normal inter-hit groove space — full score.
GAP_OK_BEATS = 0.5
#: A MID-groove gap longer than :data:`GAP_GATE_BEATS` of a beat reads as an audible hole:
#: at one full beat the kit has skipped a beat, which loops into a runway as a stutter. This
#: is the offer gate for mid-loop silence — but note it never makes a track unrenderable:
#: :meth:`DrumLoopFinder.search` always falls back to the least-bad cycle (see there).
GAP_GATE_BEATS = 1.0
#: gap_free_score reaches 0 at this many beats of silence (== the mid gate, so any offered
#: loop still carries a positive gap-free score and the most continuous region wins on it).
GAP_ZERO_BEATS = 1.0
#: LEADING silence (a run that starts on the window's downbeat) is judged far more harshly
#: than a mid-groove gap: a dead downbeat is the Unwritten bar-78 failure (~1.6 s of silence
#: at the loop start, tiled into the intro/outro as audible dead air), and it is more
#: noticeable than a mid-bar rest because it is where every loop cycle *begins*. A leading
#: run beyond this many beats gates the window out of the clean pool, and it is penalised on
#: a stricter ramp than a mid gap of the same length.
LEAD_GATE_BEATS = 0.5
#: Silence up to this (seconds) is normal groove space between hits — no penalty. Retained
#: as the degenerate-tempo fallback for :func:`gap_free_score` (a beatless/zero-BPM grid)
#: and for backward-compatible imports; the live gate is beat-relative (see above). Measured
#: against real separated pop loops: the cleanest 8-bar cycles on Unwritten sit at
#: 0.15–0.17 s of sub-−45 dB space between hits.
GAP_OK_SECONDS = 0.15
#: Degenerate-tempo fallback gate / backward-compat export. The live gate is
#: :data:`GAP_GATE_BEATS` scaled to the beat period; this fixed value is used only when the
#: beat period is unknown (zero/absent tempo).
GAP_GATE_SECONDS = 0.35
#: gap_free_score's degenerate-tempo zero point (== the fallback gate).
GAP_ZERO_SECONDS = 0.35

#: dB span at which two spectra count as maximally discontinuous.
DISCONTINUITY_REF_DB = 24.0

#: Floor for dB conversion, so silence-vs-silence scores as identical rather than noisy.
DB_FLOOR = -80.0

#: Minimum spread, as a fraction of the neighbourhood median, that :func:`robust_z` will
#: divide by. WHY: a programmed record can have a median-absolute-deviation of exactly
#: zero across eight identical bars, and dividing by that would hide the one fill in the
#: passage — the single most valuable bar in the record for loop variation. Scaling the
#: floor to the median keeps it dimensionless, so it binds only on near-constant input.
MAD_RELATIVE_FLOOR = 0.15

#: Cap returned by :func:`robust_z` when the neighbourhood has literally no spread and no
#: magnitude (all zeros) but the bar under test does. Finite so downstream arithmetic and
#: JSON serialisation stay well defined.
MAX_ROBUST_Z = 99.0

_EPS = 1e-12


def _clip01(x: float) -> float:
    """Clamp to [0, 1], mapping NaN to 0.0.

    WHY NaN handling: every score here can receive a degenerate window (all-zero audio at
    the head of a track), and a NaN that reaches ``LoopCandidate.cleanliness`` becomes a
    ``None`` in the JSON and an empty cell in the UI.
    """
    v = float(x)
    if math.isnan(v):
        return 0.0
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


def _to_db(x: np.ndarray | float) -> np.ndarray:
    """Magnitude to dBFS with a fixed floor. Reference is 1.0, not the array peak."""
    arr = np.asarray(x, dtype=np.float64)
    return np.maximum(20.0 * np.log10(np.maximum(arr, 1e-10)), DB_FLOOR)


# ─────────────────────────────────────────────────────────────────────────────
# Pure scoring primitives
# ─────────────────────────────────────────────────────────────────────────────


def band_energy(mag: np.ndarray, freqs: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Per-frame mean squared magnitude inside ``[lo, hi)`` Hz.

    Args:
        mag: Magnitude spectrogram, shape ``(n_freq, n_frames)``.
        freqs: Centre frequency of each row of ``mag``, shape ``(n_freq,)``.
        lo: Inclusive lower edge in Hz.
        hi: Exclusive upper edge in Hz.

    Returns:
        Shape ``(n_frames,)`` energy envelope. All-zero when the band contains no bins,
        which is the correct answer for e.g. an 8 kHz band in an 8 kHz-Nyquist analysis —
        it must not raise, because a caller cannot know the analysis rate.
    """
    mag = np.asarray(mag)
    if mag.dtype.kind != "f":
        # Only cast when we have to. A float32 spectrogram of a four-minute record is
        # ~85 MB; promoting it wholesale would double that for no measurable accuracy.
        mag = mag.astype(np.float64)
    freqs = np.asarray(freqs, dtype=np.float64)
    if mag.ndim != 2:
        raise ValueError(f"mag must be 2-D (n_freq, n_frames), got shape {mag.shape}")
    if freqs.shape[0] != mag.shape[0]:
        raise ValueError(
            f"freqs has {freqs.shape[0]} entries but mag has {mag.shape[0]} rows"
        )
    sel = (freqs >= lo) & (freqs < hi)
    if not sel.any():
        return np.zeros(mag.shape[1], dtype=np.float64)
    # Square in the input dtype, accumulate the mean in float64.
    return np.mean(np.square(mag[sel, :]), axis=0, dtype=np.float64)


def sustain_score(
    envelope: Sequence[float] | np.ndarray, low_pct: float = 20.0, high_pct: float = 95.0
) -> float:
    """How continuously present a band is, on a 0 (spiky) to 1 (unbroken) scale.

    A tight hi-hat pattern is nearly silent between hits, so its quiet percentile sits far
    below its loud one and this returns near 0. A ride cymbal washing under the whole bar
    never drops, so this returns near 1 — and that is exactly the material that cannot be
    wrapped without an audible chop.

    Args:
        envelope: A non-negative **energy** envelope (mean squared magnitude per frame),
            which is what :func:`band_energy` produces.
        low_pct / high_pct: Percentiles standing in for "the quiet part" and "the loud
            part". Percentiles rather than min/max so one dropped sample or one crash does
            not decide the answer.

    Returns:
        ``1 - drop_dB / SUSTAIN_RANGE_DB``, clamped to [0, 1]. Measured in decibels on
        purpose: a *linear* ratio of energies is hopeless here, because a ride cymbal
        sitting a very audible 20 dB under a snare peak has an energy ratio of 0.01 and
        would look like silence. 0.0 for an empty or silent envelope.
    """
    env = np.asarray(envelope, dtype=np.float64).ravel()
    if env.size == 0:
        return 0.0
    env = np.maximum(env, 0.0)
    high = float(np.percentile(env, high_pct))
    if high <= _EPS:
        return 0.0
    low = float(np.percentile(env, low_pct))
    ratio = max(low / high, 1e-12)
    drop_db = -10.0 * math.log10(ratio)  # energy, so 10*log10 not 20*log10
    return _clip01(1.0 - drop_db / SUSTAIN_RANGE_DB)


def envelope_correlation(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> float:
    """Positive Pearson correlation of two energy envelopes, in [0, 1].

    The bleed test: if the drums stem's frame-by-frame energy tracks the vocal/horn stem's,
    Demucs left a copy of that material in the drums. Anti-correlation is not bleed, so
    negative r clamps to 0. Degenerate input (constant or empty) returns 0.0 rather than
    NaN — a silent window is not evidence of bleed.
    """
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    n = min(x.size, y.size)
    if n < 2:
        return 0.0
    x, y = x[:n], y[:n]
    xs, ys = x - x.mean(), y - y.mean()
    denom = float(np.sqrt(np.dot(xs, xs) * np.dot(ys, ys)))
    if denom <= _EPS:
        return 0.0
    return _clip01(float(np.dot(xs, ys)) / denom)


def spectral_cosine(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> float:
    """Cosine similarity of two non-negative spectra, in [0, 1].

    Used two ways: drums-vs-others over the same window (high = tonal bleed) and bar-1
    vs bar-N+1 (high = the loop wraps convincingly). Zero-norm input returns 0.0.
    """
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    n = min(x.size, y.size)
    if n == 0:
        return 0.0
    x, y = np.maximum(x[:n], 0.0), np.maximum(y[:n], 0.0)
    denom = float(np.linalg.norm(x) * np.linalg.norm(y))
    if denom <= _EPS:
        return 0.0
    return _clip01(float(np.dot(x, y)) / denom)


def spectral_discontinuity(
    tail: Sequence[float] | np.ndarray, head: Sequence[float] | np.ndarray
) -> float:
    """Normalised log-spectral distance across a loop wrap point, in [0, 1].

    ``tail`` is the spectrum at the end of the window, ``head`` the spectrum at its start;
    when the loop repeats, those two abut. 0.0 means they are indistinguishable, 1.0 means
    they differ by :data:`DISCONTINUITY_REF_DB` or more on average, which is a click.

    Absolute dB (not peak-normalised) on purpose: a loud tail landing on a quiet head is a
    discontinuity even when the two have identical spectral *shape*.
    """
    t = np.asarray(tail, dtype=np.float64).ravel()
    h = np.asarray(head, dtype=np.float64).ravel()
    n = min(t.size, h.size)
    if n == 0:
        return 1.0
    diff = np.abs(_to_db(t[:n]) - _to_db(h[:n]))
    return _clip01(float(diff.mean()) / DISCONTINUITY_REF_DB)


def hf_wash_penalty(hf_sustain: float) -> float:
    """Penalty in [0, 1] for sustained energy above 8 kHz.

    Below :data:`HF_SUSTAIN_OK` the top end is articulated (hats, snare snap) and wraps
    fine. Above it there is a cymbal ringing through the whole window, and cutting that
    at the loop point is audible no matter how short the crossfade.
    """
    s = _clip01(hf_sustain)
    if s <= HF_SUSTAIN_OK:
        return 0.0
    return _clip01((s - HF_SUSTAIN_OK) / (1.0 - HF_SUSTAIN_OK))


def sub_bleed_penalty(sub_ratio: float, sub_sustain: float) -> float:
    """Penalty in [0, 1] for bass bleed below 40 Hz.

    ``sub_ratio`` is sub-band energy over kick-band energy; ``sub_sustain`` is how
    continuously the sub band is present. Both matter: a kick drum has real sub content
    but it decays between hits, so a high ratio with a low sustain is a kick and a high
    ratio with a high sustain is a bass line that Demucs failed to remove.
    """
    ratio = max(0.0, float(sub_ratio))
    if math.isnan(ratio):
        return 0.0
    span = SUB_RATIO_BAD - SUB_RATIO_OK
    excess = _clip01((ratio - SUB_RATIO_OK) / span) if span > 0 else 0.0
    return _clip01(excess * _clip01(sub_sustain))


def cleanliness_score(
    envelope_corr: float,
    spectral_overlap: float,
    hf_sustain: float,
    sub_ratio: float,
    sub_sustain: float,
) -> float:
    """Combine the bleed measurements into :attr:`LoopCandidate.cleanliness`, in [0, 1].

    The two correlation terms are a weighted sum (they measure the same thing two ways, so
    averaging is right); the two artefact penalties are multiplicative (they are
    independent failure modes, and a window with both should score worse than a window
    with either).

    1.0 means nothing detectable bled through. 0.0 means the drums stem is essentially a
    copy of the record.
    """
    bleed = _clip01(
        W_ENVELOPE_CORR * _clip01(envelope_corr)
        + W_SPECTRAL_OVERLAP * _clip01(spectral_overlap)
    )
    base = 1.0 - bleed
    base *= 1.0 - W_HF_WASH * hf_wash_penalty(hf_sustain)
    base *= 1.0 - W_SUB_BLEED * sub_bleed_penalty(sub_ratio, sub_sustain)
    return _clip01(base)


def loopability_score(wrap_similarity: float, discontinuity: float) -> float:
    """Combine the wrap measurements into a 0..1 loopability score.

    ``wrap_similarity`` is how much the bar after the window resembles the window's first
    bar (the musical test); ``discontinuity`` is the spectral jump at the seam itself (the
    click test). Both are needed: a loop can wrap without a click and still be musically
    wrong, and vice versa.
    """
    return _clip01(
        W_WRAP_SIMILARITY * _clip01(wrap_similarity)
        + W_CONTINUITY * (1.0 - _clip01(discontinuity))
    )


def energy_fit(window_rms: float, reference_rms: float, *, sigma: float = 0.55) -> float:
    """How well a window's level matches the record's typical drum level, in [0, 1].

    A log-normal falloff around 1.0 so a window at half or double the reference scores
    similarly, and a near-silent window (an unplayed intro bar) scores 0. Rejecting those
    matters because a silent window is trivially "clean" and would otherwise win.
    """
    ref = float(reference_rms)
    win = float(window_rms)
    if ref <= _EPS or win <= _EPS or math.isnan(win) or math.isnan(ref):
        return 0.0
    ratio = win / ref
    if ratio < 0.15:
        return 0.0
    return _clip01(math.exp(-(math.log(ratio) ** 2) / (2.0 * sigma * sigma)))


def longest_silent_run(envelope: Sequence[float] | np.ndarray, floor: float) -> int:
    """Length, in frames, of the longest run below ``floor`` in ``envelope``.

    This is the measurement :func:`energy_fit` cannot make: a window's *average* level
    hides a hole, but the longest consecutive sub-floor run is exactly the dead air a DJ
    hears when the loop wraps. 0 for an empty envelope or one that never drops below floor.
    """
    env = np.asarray(envelope, dtype=np.float64).ravel()
    if env.size == 0:
        return 0
    silent = env < float(floor)
    if not silent.any():
        return 0
    # Longest run of True via the gaps between False positions.
    idx = np.flatnonzero(~silent)
    if idx.size == 0:
        return int(env.size)  # entirely silent
    # runs are the stretches before the first False, between Falses, and after the last.
    boundaries = np.concatenate(([-1], idx, [env.size]))
    return int((np.diff(boundaries) - 1).max())


def leading_silent_run(envelope: Sequence[float] | np.ndarray, floor: float) -> int:
    """Length, in frames, of the silent run at the very START of ``envelope``.

    0 when the first frame is already above ``floor``. This is what distinguishes a dead
    downbeat — silence a loop *begins* on, which tiles into the head of every cycle and is
    the Unwritten bar-78 failure — from a mid-groove rest between two hits. It is scored on
    a stricter ramp than :func:`longest_silent_run` because a hole at the loop point is both
    more audible and more damaging to a runway than the same hole mid-bar.
    """
    env = np.asarray(envelope, dtype=np.float64).ravel()
    if env.size == 0 or env[0] >= float(floor):
        return 0
    idx = np.flatnonzero(env >= float(floor))
    return int(idx[0]) if idx.size else int(env.size)


def gap_free_score(
    longest_gap_seconds: float,
    beat_seconds: float = 0.0,
    *,
    ok_beats: float = GAP_OK_BEATS,
    zero_beats: float = GAP_ZERO_BEATS,
) -> float:
    """How gap-free a loop is, in [0, 1], from its longest silence (in seconds).

    1.0 while the silence is within normal groove space, ramping to 0.0 at the zero point.
    Separate from :func:`energy_fit` on purpose: one asks "is it loud enough on average",
    this asks "does it ever fall silent long enough to hear a hole".

    BEAT-RELATIVE: the ok/zero anchors are ``ok_beats``/``zero_beats`` of the track's beat
    period, passed as ``beat_seconds``. This is the correct model — how much silence reads
    as a hole rather than groove space is a function of tempo, not a fixed number of seconds
    (see :data:`GAP_OK_BEATS`). Passing a smaller ``ok_beats``/``zero_beats`` pair is how a
    LEADING silent run is scored on a stricter ramp than a mid-groove gap of the same length.

    When ``beat_seconds`` is unknown (<= 0, a beatless/zero-BPM grid) the ramp falls back to
    the fixed :data:`GAP_OK_SECONDS`/:data:`GAP_ZERO_SECONDS` anchors so the function stays
    well defined without a tempo.
    """
    g = float(longest_gap_seconds)
    bs = float(beat_seconds)
    if bs > 0.0:
        ok = ok_beats * bs
        zero = zero_beats * bs
    else:
        ok, zero = GAP_OK_SECONDS, GAP_ZERO_SECONDS
    if zero <= ok:  # degenerate anchors — treat anything over ok as fully gapped
        return 1.0 if g <= ok else 0.0
    if g <= ok:
        return 1.0
    if g >= zero:
        return 0.0
    return _clip01((zero - g) / (zero - ok))


def context_fit(
    start_bar: int,
    length_bars: int,
    sections: SectionMap | None,
    *,
    phrase_bars: int = 4,
) -> float:
    """How safely a candidate sits in the record's structure, in [0, 1].

    Rewards a span that lies entirely inside one confident section and starts on a phrase
    boundary; penalises one that straddles a section boundary, because that is where an
    ad-lib or a held chord from the next section leaks into the loop.

    With no section map (a record the analyser could not segment) this returns a neutral
    value rather than 0, so an unsegmented record still ranks its candidates by audio.
    """
    if length_bars <= 0:
        raise ValueError(f"length_bars must be > 0, got {length_bars}")
    phrase = 1.0 if phrase_bars > 0 and start_bar % phrase_bars == 0 else 0.82
    if sections is None or len(sections) == 0:
        return _clip01(0.60 * phrase)
    first = sections.at_bar(start_bar)
    last = sections.at_bar(start_bar + length_bars - 1)
    if first is None or last is None:
        base = 0.35  # falls in a gap the segmenter did not label
    elif first is last:
        base = 0.70 + 0.30 * _clip01(first.confidence)
    else:
        base = 0.45  # straddles a boundary
    return _clip01(base * phrase)


def combined_score(
    cleanliness: float,
    loopability: float,
    energy: float,
    context: float,
    length_bars: int,
    *,
    gapfree: float = 1.0,
) -> float:
    """The ranking score. See the module docstring for what each term means.

    The length bonus is gentle (12 % swing) so a clean 4-bar always beats a dirty 8-bar —
    the same relationship :attr:`LoopCandidate.score` encodes, kept consistent on purpose.

    ``gapfree`` (:func:`gap_free_score`, default 1.0 = neutral) multiplies the core so a
    loop with a long internal silence is ranked below an otherwise-equal continuous one.
    It is a multiplier, not a fifth weighted term, because a hole is disqualifying rather
    than merely one more thing slightly wrong — a half-silent loop should not out-rank a
    full one on the strength of a clean wrap.
    """
    if length_bars <= 0:
        raise ValueError(f"length_bars must be > 0, got {length_bars}")
    core = (
        W_CLEANLINESS * _clip01(cleanliness)
        + W_LOOPABILITY * _clip01(loopability)
        + W_ENERGY * _clip01(energy)
        + W_CONTEXT * _clip01(context)
    )
    length_bonus = min(float(length_bars), 8.0) / 8.0
    return _clip01(core * (0.88 + 0.12 * length_bonus) * _clip01(gapfree))


def robust_z(values: Sequence[float] | np.ndarray, index: int, neighbourhood: int = 4) -> float:
    """Deviation of ``values[index]`` from its neighbours, in median-absolute-deviation units.

    Robust rather than a plain z-score because the thing being detected — a fill — is
    itself an outlier, and one fill in a nine-bar window would inflate a standard
    deviation enough to hide itself.

    The scale is floored at :data:`MAD_RELATIVE_FLOOR` of the neighbourhood median. WHY:
    a tightly programmed record can have a median-absolute-deviation of exactly zero
    across eight identical bars, and an unfloored divide would return 0 for the one bar
    that differs — hiding precisely the fill we are looking for.

    Returns 0.0 when there are too few neighbours, or when the bar under test matches its
    neighbours exactly (a loop with literally no variation has no fills, which is the
    right answer).
    """
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0 or not (0 <= index < arr.size):
        return 0.0
    lo = max(0, index - neighbourhood)
    hi = min(arr.size, index + neighbourhood + 1)
    neighbours = np.concatenate([arr[lo:index], arr[index + 1 : hi]])
    if neighbours.size < 2:
        return 0.0
    median = float(np.median(neighbours))
    deviation = float(arr[index]) - median
    scale = max(float(np.median(np.abs(neighbours - median))) * 1.4826,
                abs(median) * MAD_RELATIVE_FLOOR)
    if scale <= _EPS:
        # An all-zero neighbourhood: any energy at all in this bar is the outlier.
        if abs(deviation) <= _EPS:
            return 0.0
        return math.copysign(MAX_ROBUST_Z, deviation)
    return deviation / scale


def detect_fill_bars(
    onset_density: Sequence[float] | np.ndarray,
    hf_energy: Sequence[float] | np.ndarray,
    *,
    neighbourhood: int = 4,
    onset_z: float = 1.8,
    hf_z: float = 2.2,
) -> np.ndarray:
    """Flag bars whose onset density or high-frequency energy deviates from their neighbours.

    That is what a fill is, mechanically: more hits than the bars around it, or a crash
    that the surrounding bars do not have. Either signal alone is enough — a tom fill can
    be busy without being bright, and a single crash-only bar is bright without being busy.

    Fills are **valuable**: they are what the renderer stitches in so a 32-bar outro does
    not sound robotic. This returns them tagged, never filtered.

    Args:
        onset_density: Onsets per bar, indexed by bar.
        hf_energy: High-band energy per bar, indexed by bar. Must be the same length.
        neighbourhood: Bars either side used as the comparison set.
        onset_z / hf_z: Robust-z thresholds.

    Returns:
        Boolean array, one entry per bar.
    """
    onsets = np.asarray(onset_density, dtype=np.float64).ravel()
    hf = np.asarray(hf_energy, dtype=np.float64).ravel()
    if onsets.size != hf.size:
        raise ValueError(
            f"onset_density ({onsets.size}) and hf_energy ({hf.size}) must be the same length"
        )
    out = np.zeros(onsets.size, dtype=bool)
    for i in range(onsets.size):
        if robust_z(onsets, i, neighbourhood) >= onset_z:
            out[i] = True
        elif robust_z(hf, i, neighbourhood) >= hf_z:
            out[i] = True
    return out


def no_clean_loop_warning(best_length_bars: int | None) -> AnalysisWarning:
    """Build the ``no_clean_loop`` warning for mockup §7's second banner.

    Args:
        best_length_bars: The longest length that *did* produce a usable candidate, or
            ``None`` when nothing did at any length.

    Returns:
        A ``"warn"`` warning describing the shorter-cycle fallback, or an ``"error"``
        warning when there is no cycle to fall back to. The severity split matters: a
        2-bar intro is worse but usable, whereas building an intro from nothing would
        fall apart at the venue, which is the one thing the product promises not to do.
    """
    if best_length_bars is None:
        return AnalysisWarning(
            code="no_clean_loop",
            message=(
                "No isolatable drum cycle in this record — every candidate has vocal, "
                "horn or bass bleed at every length tried."
            ),
            severity="error",
            suggested_fallback=(
                "Use the record's own intro bars instead of a built one, or skip this track."
            ),
        )
    return AnalysisWarning(
        code="no_clean_loop",
        message=(
            "Every candidate loop has vocal or horn bleed. The intro will be built from "
            f"the best {best_length_bars}-bar cycle instead — expect it to sound busier "
            "than usual. Audition before you commit."
        ),
        severity="warn",
        suggested_fallback=f"Build the intro from the best {best_length_bars}-bar cycle.",
    )


def silent_drums_warning(drums_to_mix_db: float) -> AnalysisWarning:
    """Build the ``no_clean_loop`` error for a record with no drum kit at all.

    Deliberately a different sentence from :func:`no_clean_loop_warning`: "every candidate
    has bleed" is actively misleading here. Nothing bled — Demucs found no drums, because
    the record has none. Saying so is what tells the user to reach for a different preset
    rather than re-run and hope.
    """
    return AnalysisWarning(
        code="no_clean_loop",
        message=(
            f"No drum kit in this record — the separated drums sit {abs(drums_to_mix_db):.0f} dB "
            "under the rest of the mix, so there is nothing to loop. An intro built from it "
            "would be silence."
        ),
        severity="error",
        suggested_fallback=(
            "Use a preset that keeps the record's own intro, or skip this track."
        ),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Results
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(slots=True)
class LoopScorecard:
    """Every term behind one candidate's ranking, for the UI and the render log.

    Not part of ``contracts.py``: :class:`LoopCandidate` deliberately carries only the
    fields the arrangement and the timeline need. This is the "show your work" companion
    so a DJ asking "why did it pick bar 40" gets an answer instead of a number.
    """

    start_bar: int
    length_bars: int
    cleanliness: float
    loopability: float
    energy: float
    context: float
    total: float
    envelope_corr: float = 0.0
    spectral_overlap: float = 0.0
    hf_sustain: float = 0.0
    sub_ratio: float = 0.0
    sub_sustain: float = 0.0
    wrap_similarity: float = 0.0
    discontinuity: float = 0.0
    has_fill: bool = False
    rms: float = 0.0
    gapfree: float = 1.0
    #: Longest internal silent run in the window, in SECONDS, at the −45 dBFS gap floor.
    gap_seconds: float = 0.0
    #: Silent run at the window's downbeat (a dead-downbeat / leading hole), in SECONDS, at
    #: the same floor. Judged more harshly than a mid-groove gap of the same length.
    lead_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form. Keys are exactly the field names above."""
        return {
            "start_bar": int(self.start_bar),
            "length_bars": int(self.length_bars),
            "cleanliness": float(self.cleanliness),
            "loopability": float(self.loopability),
            "energy": float(self.energy),
            "context": float(self.context),
            "total": float(self.total),
            "envelope_corr": float(self.envelope_corr),
            "spectral_overlap": float(self.spectral_overlap),
            "hf_sustain": float(self.hf_sustain),
            "sub_ratio": float(self.sub_ratio),
            "sub_sustain": float(self.sub_sustain),
            "wrap_similarity": float(self.wrap_similarity),
            "discontinuity": float(self.discontinuity),
            "has_fill": bool(self.has_fill),
            "rms": float(self.rms),
            "gapfree": float(self.gapfree),
            "gap_seconds": float(self.gap_seconds),
            "lead_seconds": float(self.lead_seconds),
        }

    def to_candidate(self) -> LoopCandidate:
        """The contract object this scorecard describes."""
        return LoopCandidate(
            start_bar=int(self.start_bar),
            length_bars=int(self.length_bars),
            cleanliness=float(self.cleanliness),
            has_fill=bool(self.has_fill),
            rms=float(self.rms),
            gapfree=float(self.gapfree),
            rank_score=float(self.total),
        )


@dataclass(slots=True)
class LoopSearchResult:
    """The full loop search across every length, plus whatever went wrong.

    Attributes:
        by_length: Candidates keyed by loop length, each list best-first.
        scorecards: Parallel to ``by_length``, same order, one scorecard per candidate.
        fill_bars: Bar indices carrying a detected fill, ascending. The renderer draws
            from these when ``loop_variation`` is above 0.
        warnings: ``no_clean_loop`` when a fallback or a failure happened; empty otherwise.
        best_length: The longest length that produced a candidate, or ``None``.
        bar_count: Number of complete bars the analyser could measure.
    """

    by_length: dict[int, list[LoopCandidate]] = field(default_factory=dict)
    scorecards: dict[int, list[LoopScorecard]] = field(default_factory=dict)
    fill_bars: list[int] = field(default_factory=list)
    warnings: list[AnalysisWarning] = field(default_factory=list)
    best_length: int | None = None
    bar_count: int = 0

    @property
    def best(self) -> LoopCandidate | None:
        """The single candidate the intro should be built from, or ``None``."""
        if self.best_length is None:
            return None
        candidates = self.by_length.get(self.best_length) or []
        return candidates[0] if candidates else None

    @property
    def is_blocked(self) -> bool:
        """True when nothing loopable was found at any length."""
        return any(w.is_blocking for w in self.warnings)

    def candidates(self, length_bars: int) -> list[LoopCandidate]:
        """Candidates at ``length_bars``, best first. Empty list when there are none."""
        return list(self.by_length.get(length_bars) or [])

    def fills(self, length_bars: int) -> list[LoopCandidate]:
        """Candidates at ``length_bars`` that contain a fill, best first.

        This is the variation pool: the renderer swaps one of these in every few
        repetitions so a long looped block does not read as a stuck CD.
        """
        return [c for c in self.candidates(length_bars) if c.has_fill]

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form. Keys: by_length, scorecards, fill_bars, warnings, best,
        best_length, bar_count, is_blocked."""
        best = self.best
        return {
            "by_length": {
                str(k): [c.to_dict() for c in v] for k, v in sorted(self.by_length.items())
            },
            "scorecards": {
                str(k): [s.to_dict() for s in v] for k, v in sorted(self.scorecards.items())
            },
            "fill_bars": [int(b) for b in self.fill_bars],
            "warnings": [w.to_dict() for w in self.warnings],
            "best": best.to_dict() if best else None,
            "best_length": self.best_length,
            "bar_count": int(self.bar_count),
            "is_blocked": self.is_blocked,
        }


@dataclass(slots=True)
class DrumFeatures:
    """Frame- and bar-level features of one drums stem, measured once per track.

    Windows are scored by slicing these arrays, so a 90-bar record costs one STFT rather
    than one per candidate. Frame arrays are indexed by STFT frame; bar arrays by bar.

    Attributes:
        bar_frames: Frame index of each bar boundary, length ``bar_count + 1``.
        bar_count: Number of complete bars inside the audio.
        env_drums: Per-frame broadband energy of the drums stem (mean of STFT magnitudes;
            used for the bleed-correlation tests, which are scale-free).
        rms_env: Per-frame waveform-scaled RMS of the drums stem (``librosa.feature.rms``,
            the same scale as :attr:`bar_rms`). This is the dBFS-referenced envelope the
            gap test runs on — ``env_drums`` is on a ~45× different scale and must NOT be
            used with an absolute floor. All zeros when unmeasured (a hand-built instance).
        env_others: Per-frame broadband energy of the summed non-drum stems. All zeros
            when no non-drum stem was available.
        hf_env: Per-frame energy above :data:`HF_WASH_HZ`.
        sub_env: Per-frame energy below :data:`SUB_HZ`.
        kick_env: Per-frame energy in :data:`KICK_BAND_HZ`.
        mid_drums / mid_others: Per-frame magnitude spectra restricted to
            :data:`TONAL_BAND_HZ`, shape ``(n_mid_bins, n_frames)``.
        mel: Per-bar mean mel spectrum, shape ``(bar_count, N_MELS)``.
        bar_rms: Per-bar RMS of the drums stem, linear.
        bar_onsets: Per-bar onset count.
        bar_hf: Per-bar mean high-band energy.
        fills: Per-bar fill flag.
        has_other_stems: False when bleed could not be measured (no bass/other/vocals).
    """

    bar_frames: np.ndarray
    bar_count: int
    env_drums: np.ndarray
    env_others: np.ndarray
    hf_env: np.ndarray
    sub_env: np.ndarray
    kick_env: np.ndarray
    mid_drums: np.ndarray
    mid_others: np.ndarray
    mel: np.ndarray
    bar_rms: np.ndarray
    bar_onsets: np.ndarray
    bar_hf: np.ndarray
    fills: np.ndarray
    #: Per-frame waveform-scaled RMS of the drums stem (see the attribute docstring). The
    #: gap test's floor is absolute dBFS, so this MUST be the waveform-RMS scale, not
    #: ``env_drums``. Defaults empty so a hand-built DrumFeatures still constructs; the gap
    #: test then simply reports no gap rather than raising.
    rms_env: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float64))
    has_other_stems: bool = True
    #: Drums level minus the level of the other three stems, in dB. 0.0 means "not
    #: measured" and never gates, so a hand-built DrumFeatures behaves as it always did.
    drums_to_mix_db: float = 0.0
    #: Beat period of the track, in seconds. The gap gate is beat-relative, so this is what
    #: turns a silent-run frame count into "how many beats of silence". 0.0 (a hand-built
    #: DrumFeatures with no tempo) makes :func:`gap_free_score` fall back to fixed seconds.
    seconds_per_beat: float = 0.0

    @property
    def has_audible_drums(self) -> bool:
        """False when this record has no drum kit worth looping.

        Separate from cleanliness on purpose: cleanliness asks "is this window free of
        bleed", and silence is the freest window there is. See :data:`SILENT_DRUMS_DB`.
        """
        return self.drums_to_mix_db > SILENT_DRUMS_DB

    @property
    def reference_rms(self) -> float:
        """Median per-bar RMS — the level a candidate is expected to sit near."""
        if self.bar_rms.size == 0:
            return 0.0
        return float(np.median(self.bar_rms))


# ─────────────────────────────────────────────────────────────────────────────
# The finder
# ─────────────────────────────────────────────────────────────────────────────


class DrumLoopFinder:
    """:class:`~mixstem.contracts.LoopFinder` implementation over Demucs drum stems.

    Features are computed once per (drums stem, beatgrid) and memoised on the instance, so
    calling :meth:`find_loops` at 8, 4 and 2 bars costs one analysis, not three. Reuse one
    finder per track; it is not thread-safe.

    Args:
        cleanliness_floor: Candidates below this are not offered. See
            :data:`DEFAULT_CLEANLINESS_FLOOR`.
        max_candidates: Cap on the returned list per length. The UI shows a handful; the
            renderer needs a base loop plus a few fills.
        overlap_tolerance: Two candidates overlapping by more than this fraction of a loop
            are treated as the same loop, and only the better one is returned. Without
            this the list is twelve one-bar shifts of the same cycle.
        neighbourhood: Bars either side used for fill detection.
    """

    def __init__(
        self,
        *,
        cleanliness_floor: float = DEFAULT_CLEANLINESS_FLOOR,
        max_candidates: int = 12,
        overlap_tolerance: float = 0.5,
        neighbourhood: int = 4,
    ) -> None:
        self.cleanliness_floor = float(cleanliness_floor)
        self.max_candidates = max(1, int(max_candidates))
        self.overlap_tolerance = min(1.0, max(0.0, float(overlap_tolerance)))
        self.neighbourhood = max(1, int(neighbourhood))
        self._cache_key: tuple[Any, ...] | None = None
        self._features: DrumFeatures | None = None

    # ── protocol surface ────────────────────────────────────────────────────

    def find_loops(
        self,
        stems: StemSet,
        beatgrid: Beatgrid,
        *,
        length_bars: int = 4,
        sections: SectionMap | None = None,
    ) -> list[LoopCandidate]:
        """Return candidates of ``length_bars``, best first.

        Ordering is by the *combined* score (cleanliness + loopability + level + context),
        which is what the module docstring describes and what actually makes a good intro.
        See the note in ``find_loops_scored`` about how that relates to
        :attr:`LoopCandidate.score`.

        Returns an empty list when nothing at this length clears
        :attr:`cleanliness_floor` — the caller then retries shorter and, if even 2 bars
        fail, raises :func:`no_clean_loop_warning`. Also returns empty (with a logged
        warning) when the drums stem is missing or unreadable: a missing stem is an
        expected condition, not an exception.
        """
        return [c for c, _ in self.find_loops_scored(
            stems, beatgrid, length_bars=length_bars, sections=sections
        )]

    # ── richer surface ──────────────────────────────────────────────────────

    def find_loops_scored(
        self,
        stems: StemSet,
        beatgrid: Beatgrid,
        *,
        length_bars: int = 4,
        sections: SectionMap | None = None,
    ) -> list[tuple[LoopCandidate, LoopScorecard]]:
        """As :meth:`find_loops`, but each candidate is paired with its scorecard.

        NOTE for consumers: the list is sorted by ``LoopScorecard.total``, not by
        ``LoopCandidate.score``. Within one length those two orderings agree whenever the
        loopability/level/context terms are flat, and differ otherwise — deliberately, as
        ``LoopCandidate.score`` sees only cleanliness. Do not re-sort by ``.score``; use
        the order as given, or sort by ``LoopScorecard.total``.
        """
        if length_bars <= 0:
            raise ValueError(f"length_bars must be > 0, got {length_bars}")
        features = self._get_features(stems, beatgrid)
        if features is None or features.bar_count <= length_bars:
            return []
        return self._score_all(features, length_bars, sections)

    def search(
        self,
        stems: StemSet,
        beatgrid: Beatgrid,
        *,
        sections: SectionMap | None = None,
        lengths: Sequence[int] = DEFAULT_LENGTHS,
    ) -> LoopSearchResult:
        """Run the whole cascade: 8 bars, then 4, then the 2-bar fallback.

        This is the call the arrangement builder should make. It produces every length at
        once (one analysis), records which fills exist, and attaches the ``no_clean_loop``
        warning when the search had to fall back or failed outright.
        """
        result = LoopSearchResult()
        features = self._get_features(stems, beatgrid)
        if features is None:
            result.warnings.append(no_clean_loop_warning(None))
            return result

        result.bar_count = features.bar_count
        result.fill_bars = [int(i) for i in np.flatnonzero(features.fills)]

        # Refuse before scoring. On an undrummed record every window is "clean" because
        # every window is silent, so scoring would confidently return a loop made of
        # nothing. Bail with the honest reason instead.
        if not features.has_audible_drums:
            log.info(
                "no audible drums in %s (%.1f dB under the mix); refusing to loop",
                stems.source_path,
                features.drums_to_mix_db,
            )
            result.warnings.append(silent_drums_warning(features.drums_to_mix_db))
            return result

        ordered = sorted({int(n) for n in lengths if int(n) > 0}, reverse=True)
        for length in ordered:
            scored = self.find_loops_scored(
                stems, beatgrid, length_bars=length, sections=sections
            )
            result.by_length[length] = [c for c, _ in scored]
            result.scorecards[length] = [s for _, s in scored]
            if scored and result.best_length is None:
                result.best_length = length

        if result.best_length is None:
            # Nothing cleared the cleanliness floor + gap gate at any length, but the record
            # DOES have audible drums (checked above), so it must still render — a runway
            # with no loop_from raises RenderError downstream (the P.I.M.P. regression).
            # Fall back to the least-bad cycle: re-score without the filters and offer the
            # best-ranked window at the longest length that yields one. The banner tells the
            # DJ the loop is imperfect and to audition it.
            for length in ordered:
                if features.bar_count <= length:
                    continue
                scored = self._score_all(
                    features, length, sections, best_effort=True
                )
                if not scored:
                    continue
                result.by_length[length] = [c for c, _ in scored]
                result.scorecards[length] = [s for _, s in scored]
                if result.best_length is None:
                    result.best_length = length
            result.warnings.append(no_clean_loop_warning(result.best_length))
        elif (
            result.best_length < PREFERRED_LENGTH_BARS
            and PREFERRED_LENGTH_BARS in ordered
        ):
            # We asked for a 4-bar cycle and had to take something shorter. That is the
            # mockup's second banner, and the user must hear it before committing.
            # An 8-bar miss with a clean 4-bar hit is normal and gets no banner.
            result.warnings.append(no_clean_loop_warning(result.best_length))
        return result

    # ── internals ───────────────────────────────────────────────────────────

    def _score_all(
        self,
        f: DrumFeatures,
        length_bars: int,
        sections: SectionMap | None,
        *,
        best_effort: bool = False,
    ) -> list[tuple[LoopCandidate, LoopScorecard]]:
        """Score every window of ``length_bars``, filter, suppress overlaps, sort.

        Normally (``best_effort=False``) only windows that clear both the cleanliness floor
        and the beat-relative gap gate are returned — the "clean pool". When ``best_effort``
        is set, the filters are dropped and every scored window is a candidate, so the
        least-bad cycle is still returned rather than nothing: this is how
        :meth:`search` guarantees a drummed record is always renderable (see there).
        """
        reference = f.reference_rms
        beat_seconds = f.seconds_per_beat
        scored: list[LoopScorecard] = []
        # Stop one bar short of the end: the wrap test needs the bar *after* the window.
        for start in range(0, f.bar_count - length_bars):
            card = self._score_window(f, start, length_bars, sections, reference)
            if card is None:
                continue  # only a degenerate (zero-frame) window is ever dropped here
            if not best_effort:
                if card.cleanliness < self.cleanliness_floor:
                    continue
                if not self._is_offerable(card, beat_seconds):
                    continue
            scored.append(card)

        scored.sort(key=lambda c: c.total, reverse=True)
        kept = self._suppress_overlaps(scored, length_bars)
        return [(c.to_candidate(), c) for c in kept[: self.max_candidates]]

    def _score_window(
        self,
        f: DrumFeatures,
        start_bar: int,
        length_bars: int,
        sections: SectionMap | None,
        reference_rms: float,
    ) -> LoopScorecard | None:
        """Score one window. Returns ``None`` for a degenerate (zero-frame) window."""
        f0 = int(f.bar_frames[start_bar])
        f1 = int(f.bar_frames[start_bar + length_bars])
        if f1 - f0 < 2:
            return None

        if f.has_other_stems:
            env_corr = envelope_correlation(f.env_drums[f0:f1], f.env_others[f0:f1])
            overlap = spectral_cosine(
                f.mid_drums[:, f0:f1].mean(axis=1), f.mid_others[:, f0:f1].mean(axis=1)
            )
        else:
            # No non-drum stems to compare against. Report zero bleed rather than
            # guessing, and let the artefact penalties carry the score.
            env_corr = 0.0
            overlap = 0.0

        hf_sustain = sustain_score(f.hf_env[f0:f1])
        kick = float(np.mean(f.kick_env[f0:f1]))
        sub = float(np.mean(f.sub_env[f0:f1]))
        sub_ratio = sub / kick if kick > _EPS else 0.0
        sub_sustain = sustain_score(f.sub_env[f0:f1])

        clean = cleanliness_score(env_corr, overlap, hf_sustain, sub_ratio, sub_sustain)

        # Musical wrap test: does the bar after the window sound like the window's first?
        next_bar = start_bar + length_bars
        wrap_sim = (
            spectral_cosine(f.mel[start_bar], f.mel[next_bar])
            if next_bar < f.bar_count
            else 0.5  # unmeasurable at the very end of the record; stay neutral
        )
        w = min(WRAP_FRAMES, max(1, (f1 - f0) // 2))
        discontinuity = spectral_discontinuity(
            self._mid_frames(f, f1 - w, f1), self._mid_frames(f, f0, f0 + w)
        )
        loopability = loopability_score(wrap_sim, discontinuity)

        window_rms = float(np.sqrt(np.mean(np.square(f.bar_rms[start_bar:next_bar]))))
        energy = energy_fit(window_rms, reference_rms)
        context = context_fit(start_bar, length_bars, sections)
        has_fill = bool(f.fills[start_bar:next_bar].any())

        # Gap-free test: the longest silent stretch INSIDE the window, in seconds, measured
        # on the WAVEFORM-RMS envelope. Catches the sparse-loop hole that energy_fit (an
        # average) is blind to, and — unlike the old env_drums + relative-floor formulation,
        # which was ~45× out of scale and never fired — sees exactly the dead air the
        # renderer and the listener do. Falls back to env_drums only for a hand-built
        # DrumFeatures with no rms_env (never in production).
        #
        # Floor = min(absolute −45 dBFS, a relative floor of the record's own drum level).
        # The absolute term makes the finder agree, on a normally-mixed record, with the
        # −45 dBFS acceptance metric the renderer's guard and the tests use. The relative
        # term (the original GAP_FLOOR_RATIO design, now on the correct scale) is what keeps
        # a legitimately quiet drums stem — the whole kit mixed 15–20 dB down — from being
        # read as "silent between hits" just because it never crosses a fixed dBFS line;
        # min() means a frame counts as a hole only if it is below BOTH, i.e. genuinely
        # dead air, not merely quiet drumming.
        gap_env = f.rms_env if f.rms_env.size >= f1 else f.env_drums
        gap_floor = GAP_ABS_FLOOR
        if reference_rms > _EPS:
            gap_floor = min(GAP_ABS_FLOOR, GAP_FLOOR_RATIO * reference_rms)
        window_env = gap_env[f0:f1]
        gap_frames = longest_silent_run(window_env, gap_floor)
        lead_frames = leading_silent_run(window_env, gap_floor)
        gap_seconds = gap_frames * HOP_SECONDS
        lead_seconds = lead_frames * HOP_SECONDS

        # Beat-aware gap-free score. The window is NEVER dropped here — a finder that returns
        # nothing leaves the record unrenderable (P.I.M.P.: a fixed 0.35 s gate rejected
        # every half-time window and the Drums Intro had no material). Offer/reject is a
        # partition done in :meth:`_score_all`, with a least-bad fallback in
        # :meth:`search`; here we only *rank*. A mid-groove gap is scored on the
        # GAP_OK_BEATS→GAP_ZERO_BEATS ramp; a leading (dead-downbeat) run is scored on a
        # stricter ramp (LEAD_GATE_BEATS) and the worse of the two wins, so a loop that
        # starts on silence always sinks below one that merely rests between hits.
        beat_seconds = f.seconds_per_beat
        gapfree = min(
            gap_free_score(gap_seconds, beat_seconds),
            gap_free_score(
                lead_seconds,
                beat_seconds,
                ok_beats=GAP_OK_BEATS * (LEAD_GATE_BEATS / GAP_GATE_BEATS),
                zero_beats=LEAD_GATE_BEATS,
            ),
        )

        return LoopScorecard(
            start_bar=start_bar,
            length_bars=length_bars,
            cleanliness=clean,
            loopability=loopability,
            energy=energy,
            context=context,
            total=combined_score(
                clean, loopability, energy, context, length_bars, gapfree=gapfree
            ),
            envelope_corr=env_corr,
            spectral_overlap=overlap,
            hf_sustain=hf_sustain,
            sub_ratio=sub_ratio,
            sub_sustain=sub_sustain,
            wrap_similarity=wrap_sim,
            discontinuity=discontinuity,
            has_fill=has_fill,
            rms=window_rms,
            gapfree=gapfree,
            gap_seconds=gap_seconds,
            lead_seconds=lead_seconds,
        )

    def _is_offerable(self, card: LoopScorecard, beat_seconds: float) -> bool:
        """True when a window is clean enough to offer in the primary (non-fallback) pool.

        Two beat-relative gates: a mid-groove silent run may reach up to
        :data:`GAP_GATE_BEATS` of a beat, a leading (dead-downbeat) run only
        :data:`LEAD_GATE_BEATS`. With an unknown tempo (``beat_seconds`` <= 0) the fixed
        :data:`GAP_GATE_SECONDS` fallback applies to both, matching the pre-tempo behaviour.
        """
        if beat_seconds > 0.0:
            gap_gate = GAP_GATE_BEATS * beat_seconds
            lead_gate = LEAD_GATE_BEATS * beat_seconds
        else:
            gap_gate = lead_gate = GAP_GATE_SECONDS
        return card.gap_seconds <= gap_gate and card.lead_seconds <= lead_gate

    @staticmethod
    def _mid_frames(f: DrumFeatures, lo: int, hi: int) -> np.ndarray:
        """Mean mid-band magnitude spectrum over a frame range.

        Uses the linear mid-band magnitudes rather than ``DrumFeatures.mel`` because the
        wrap point needs sub-bar resolution and ``mel`` is aggregated per bar.
        """
        lo = max(0, lo)
        hi = min(f.mid_drums.shape[1], hi)
        if hi <= lo:
            return np.zeros(f.mid_drums.shape[0], dtype=np.float64)
        return f.mid_drums[:, lo:hi].mean(axis=1)

    def _suppress_overlaps(
        self, scored: list[LoopScorecard], length_bars: int
    ) -> list[LoopScorecard]:
        """Drop candidates that are near-duplicates of a better one.

        Without this, a 4-bar search on a programmed record returns bars 40, 41, 42, 43 —
        four views of the same cycle — and the UI's "second choice" is not a choice.
        """
        if self.overlap_tolerance >= 1.0:
            return scored
        min_gap = max(1, int(math.ceil(length_bars * (1.0 - self.overlap_tolerance))))
        kept: list[LoopScorecard] = []
        for card in scored:  # already sorted best-first
            if any(abs(card.start_bar - k.start_bar) < min_gap for k in kept):
                continue
            kept.append(card)
        return kept

    # ── feature extraction ──────────────────────────────────────────────────

    def _get_features(self, stems: StemSet, beatgrid: Beatgrid) -> DrumFeatures | None:
        """Compute (or return the memoised) :class:`DrumFeatures` for this stem set."""
        drums = stems.drums
        if drums is None or not Path(drums).is_file():
            log.warning(
                "no drums stem available for %s; cannot find loops", stems.source_path
            )
            return None
        if beatgrid.seconds_per_bar <= 0:
            log.warning(
                "beatgrid for %s has no usable tempo (bpm=%s); cannot find loops",
                stems.source_path,
                beatgrid.bpm,
            )
            return None

        try:
            key: tuple[Any, ...] = (
                str(drums),
                Path(drums).stat().st_mtime_ns,
                round(float(beatgrid.bpm), 4),
                round(float(beatgrid.downbeat_sec), 6),
                len(beatgrid.bars),
            )
        except OSError:
            key = (str(drums), 0, float(beatgrid.bpm), float(beatgrid.downbeat_sec), 0)
        if self._cache_key == key and self._features is not None:
            return self._features

        try:
            features = self._extract(stems, beatgrid)
        except FileNotFoundError:
            log.warning("a stem file vanished while analysing %s", stems.source_path)
            return None
        except Exception:
            # Never take down a job because one record resists analysis; the caller sees
            # an empty candidate list and raises no_clean_loop.
            log.exception("loop feature extraction failed for %s", stems.source_path)
            return None

        self._cache_key = key
        self._features = features
        return features

    def _extract(self, stems: StemSet, beatgrid: Beatgrid) -> DrumFeatures | None:
        """Do the actual DSP. Called once per (stem set, beatgrid)."""
        import librosa  # noqa: PLC0415 - heavy import, deliberately deferred

        drums = _load_mono(Path(stems.drums), ANALYSIS_SR)  # type: ignore[arg-type]
        if drums is None or drums.size < N_FFT:
            log.warning("drums stem for %s is empty or too short", stems.source_path)
            return None

        # Everything below stays float32: a four-minute spectrogram is ~85 MB there and
        # ~170 MB in float64, and none of these measurements needs the extra mantissa.
        # Large intermediates are released as soon as their features are derived — a
        # four-stem 4-minute record otherwise peaks over a gigabyte, and the job runner
        # wants to pipeline this stage against a Demucs pass on the next track.
        n_samples = int(drums.size)
        mag = np.abs(librosa.stft(drums, n_fft=N_FFT, hop_length=HOP_LENGTH))
        del drums
        freqs = librosa.fft_frequencies(sr=ANALYSIS_SR, n_fft=N_FFT)
        n_frames = mag.shape[1]
        mid = (freqs >= TONAL_BAND_HZ[0]) & (freqs < TONAL_BAND_HZ[1])

        others = np.zeros(n_samples, dtype=np.float32)
        found_other = False
        for name in ("bass", "other", "vocals"):
            path = stems[name]  # type: ignore[index]
            if path is None:
                continue
            sig = _load_mono(Path(path), ANALYSIS_SR)
            if sig is None:
                continue
            n = min(sig.size, others.size)
            others[:n] += sig[:n]
            del sig
            found_other = True

        if found_other:
            mag_o = np.abs(librosa.stft(others, n_fft=N_FFT, hop_length=HOP_LENGTH))
            del others
            if mag_o.shape[1] != n_frames:
                m = min(mag_o.shape[1], n_frames)
                # Slices, not copies — this must not double the memory it is saving.
                mag, mag_o, n_frames = mag[:, :m], mag_o[:, :m], m
            mid_others = mag_o[mid, :]
            env_others = np.sqrt(np.mean(np.square(mag_o), axis=0, dtype=np.float64))
            del mag_o
        else:
            del others
            mid_others = np.zeros((int(mid.sum()), n_frames), dtype=mag.dtype)
            env_others = np.zeros(n_frames, dtype=np.float64)

        mid_drums = mag[mid, :]
        env_drums = np.sqrt(np.mean(np.square(mag), axis=0, dtype=np.float64))
        hf_env = band_energy(mag, freqs, HF_WASH_HZ, float(ANALYSIS_SR))
        sub_env = band_energy(mag, freqs, 0.0, SUB_HZ)
        kick_env = band_energy(mag, freqs, *KICK_BAND_HZ)

        mel_basis = librosa.filters.mel(
            sr=ANALYSIS_SR, n_fft=N_FFT, n_mels=N_MELS, fmin=20.0, fmax=ANALYSIS_SR / 2
        ).astype(mag.dtype)
        mel_frames = mel_basis @ mag

        rms_frames = librosa.feature.rms(
            S=mag, frame_length=N_FFT, hop_length=HOP_LENGTH
        )[0].astype(np.float64)

        onset_env = librosa.onset.onset_strength(
            S=librosa.power_to_db(np.square(mag)), sr=ANALYSIS_SR
        )
        del mag  # last use; ~90 MB that the per-bar loop below does not need
        try:
            onset_frames = librosa.onset.onset_detect(
                onset_envelope=onset_env,
                sr=ANALYSIS_SR,
                hop_length=HOP_LENGTH,
                units="frames",
                backtrack=False,
            )
        except Exception:  # pragma: no cover - librosa edge cases on degenerate input
            log.debug("onset detection failed; fills will not be detected", exc_info=True)
            onset_frames = np.array([], dtype=int)

        bar_frames = _bar_frame_boundaries(beatgrid, n_frames, ANALYSIS_SR, HOP_LENGTH)
        bar_count = max(0, bar_frames.size - 1)
        if bar_count < 2:
            log.warning(
                "only %d complete bars in the drums stem for %s", bar_count, stems.source_path
            )
            return None

        bar_rms = np.zeros(bar_count, dtype=np.float64)
        bar_onsets = np.zeros(bar_count, dtype=np.float64)
        bar_hf = np.zeros(bar_count, dtype=np.float64)
        mel_bars = np.zeros((bar_count, N_MELS), dtype=np.float64)
        onset_frames = np.asarray(onset_frames, dtype=np.int64)
        for b in range(bar_count):
            f0, f1 = int(bar_frames[b]), int(bar_frames[b + 1])
            if f1 <= f0:
                continue
            bar_rms[b] = float(np.sqrt(np.mean(np.square(rms_frames[f0:f1]))))
            bar_hf[b] = float(np.mean(hf_env[f0:f1]))
            mel_bars[b] = mel_frames[:, f0:f1].mean(axis=1)
            bar_onsets[b] = float(np.count_nonzero((onset_frames >= f0) & (onset_frames < f1)))

        fills = detect_fill_bars(bar_onsets, bar_hf, neighbourhood=self.neighbourhood)

        # Drums-vs-rest, measured on the spectral envelopes already in hand. Only
        # meaningful when the other stems were actually loaded; without them there is
        # nothing to be quiet *relative to*, so leave it at the never-gates default.
        drums_to_mix_db = 0.0
        if found_other:
            d = float(np.sqrt(np.mean(np.square(env_drums))))
            o = float(np.sqrt(np.mean(np.square(env_others))))
            if o > 0.0:
                drums_to_mix_db = 20.0 * math.log10(max(d, 1e-12) / o)

        return DrumFeatures(
            bar_frames=bar_frames,
            bar_count=bar_count,
            env_drums=env_drums,
            env_others=env_others,
            rms_env=rms_frames,
            hf_env=hf_env,
            sub_env=sub_env,
            kick_env=kick_env,
            mid_drums=mid_drums,
            mid_others=mid_others,
            mel=mel_bars,
            bar_rms=bar_rms,
            bar_onsets=bar_onsets,
            bar_hf=bar_hf,
            fills=fills,
            has_other_stems=found_other,
            drums_to_mix_db=drums_to_mix_db,
            seconds_per_beat=(
                float(beatgrid.seconds_per_bar) / max(1, int(beatgrid.beats_per_bar))
                if beatgrid.seconds_per_bar > 0
                else 0.0
            ),
        )


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────


def _bar_frame_boundaries(
    beatgrid: Beatgrid, n_frames: int, sr: int, hop: int
) -> np.ndarray:
    """Frame index of every bar boundary that lies inside the audio.

    Uses ``Beatgrid.bar_time`` so a grid shorter than the record extrapolates rather than
    index-erroring, and stops at the last boundary that fits — a partial final bar cannot
    be looped and must not be scored.

    **Index alignment is the point.** ``result[n]`` is bar ``n`` of the *beatgrid*, so
    ``LoopCandidate.start_bar`` and ``SectionMap.at_bar`` refer to the same bar. A grid
    whose bar 0 lands before the start of the file is therefore clamped to frame 0 rather
    than dropped — dropping it would silently shift every candidate's bar number.

    Returns:
        Ascending int array of length ``bar_count + 1``; empty when fewer than two
        boundaries fit, i.e. there is not one complete bar to score.
    """
    if beatgrid.seconds_per_bar <= 0 or n_frames <= 0:
        return np.zeros(0, dtype=np.int64)
    boundaries: list[int] = []
    # Hard ceiling so a pathological grid (a near-zero seconds_per_bar) cannot spin:
    # no record has more bars than it has frames.
    for bar in range(n_frames + 2):
        frame = int(round(beatgrid.bar_time(bar) * sr / hop))
        frame = max(0, frame)
        if frame > n_frames:
            break
        if boundaries and frame < boundaries[-1]:
            break  # non-monotonic grid; stop rather than emit negative-length bars
        boundaries.append(frame)
    if len(boundaries) < 2:
        return np.zeros(0, dtype=np.int64)
    return np.asarray(boundaries, dtype=np.int64)


def _load_mono(path: Path, sr: int) -> np.ndarray | None:
    """Load an audio file as mono float32 at ``sr``, or ``None`` on any failure.

    Returns ``None`` rather than raising: a stem that will not decode is an expected
    condition (ephemeral cleanup raced the analysis, a truncated write), and the caller
    already handles a missing stem.
    """
    try:
        import librosa  # noqa: PLC0415
    except Exception as exc:  # pragma: no cover - install health
        log.error("librosa is required for loop analysis: %s", exc)
        return None
    try:
        y, _ = librosa.load(str(path), sr=sr, mono=True)
    except Exception as exc:
        log.warning("could not decode %s: %s", path, exc)
        return None
    y = np.asarray(y, dtype=np.float32)
    if y.size == 0:
        log.warning("%s decoded to zero samples", path)
        return None
    return y
