"""Beatgrid + section detection — the `Analyzer` protocol implementation.

Owned by the analysis agent. Produces `mixstem.contracts.AnalysisResult`: tempo, downbeat
phase, bar lines, tempo drift (the live-drums detector) and a structural section map,
with `AnalysisWarning`s instead of exceptions for musically difficult records. Reuses
ReadySet's `readyset.db` when present, falls back to its own analysis when not.

Why the grid is *uniform*
-------------------------
:func:`estimate_beatgrid` does not return librosa's tracked beat positions. It returns a
perfectly uniform grid: ``t_k = phase + k * 60/bpm``.

WHY: librosa's beat tracker quantises every beat to an STFT hop (23 ms at the default
settings), so its "detected" beats jitter by up to half a hop even on a metronomic record
— and MixStem's whole premise is that a looped 4-bar cycle butt-splices back onto itself
inaudibly. A jittering grid makes that impossible. It also breaks the contract's own math:
:attr:`Beatgrid.seconds_per_bar` and :meth:`Beatgrid.bar_time` both assume uniform
spacing, so a non-uniform ``bars`` list would disagree with every extrapolated bar.

Instead the tracker is used only to get the tempo *octave* right, and the actual tempo and
phase are recovered to sub-hop precision:

1. ``librosa.beat.beat_track`` → a coarse BPM, correct to within a few percent and,
   crucially, in the right octave.
2. A narrow-band Fourier tempogram over the whole onset envelope refines that to ~0.05 BPM
   (validated: a synthetic 120.000 BPM click recovers 120.01).
3. A comb-filter phase sweep locks the grid onto the transients, corrected for the one-hop
   group delay of the onset envelope (validated: phase within ~2 ms of truth).

The honest counterpart to a uniform grid is :attr:`Beatgrid.drift_bpm`, which measures how
badly the record refuses to sit on one. That is the number behind the "Tempo drifts 4.1
BPM across this record" banner, and it is why a live-played record is *reported* rather
than quietly mangled.

Section boundaries
------------------
Boundaries come from a Laplacian embedding of a chroma recurrence matrix (McFee & Ellis
structural segmentation) fed to ``librosa.segment.agglomerative``, which guarantees
contiguous segments. Every boundary is then **snapped to a bar line** — non-negotiable,
because a boundary half a bar out puts a splice half a bar out, and a listener hears that
instantly. A gentle 1-bar phrase pull follows, anchored to whichever 4-bar phase the
majority of boundaries already sit on: pop and hip-hop sections start on phrase
boundaries, and recovering the phrase phase from the boundaries themselves is more robust
than assuming bar 0 is a phrase start.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..contracts import (
    AnalysisResult,
    AnalysisWarning,
    Beatgrid,
    ProgressCallback,
    Section,
    SectionLabel,
    SectionMap,
    TrackInfo,
)
from . import io as aio

__all__ = [
    "ANALYSIS_SR",
    "HOP_LENGTH",
    "MIN_BPM",
    "MAX_BPM",
    "MIN_SECTION_BARS",
    "LibrosaAnalyzer",
    "default_analyzer",
    "analyze",
    "analyzer_for",
    "estimate_beatgrid",
    "beatgrid_from_taps",
    "estimate_tempo_drift",
    "local_tempo_series",
    "estimate_downbeat_phase",
    "beat_confidence",
    "detect_sections",
    "snap_times_to_bars",
    "vocal_bar_energy",
    "refine_boundaries_by_vocal_gaps",
    "refine_sections_with_vocals",
    "build_warnings",
    "readyset_cached_analysis",
]

log = logging.getLogger(__name__)

ANALYSIS_SR = 22050
"""Analysis sample rate. Everything the analyser measures lives below ~8 kHz (kick
placement, chroma, MFCC timbre), so decoding at 22.05 kHz mono halves the decode cost and
quarters the CQT cost with no measurable effect on the grid."""

HOP_LENGTH = 512
"""STFT hop for every feature here. 23.2 ms at :data:`ANALYSIS_SR`.

WHY not smaller: the grid's precision comes from the sub-hop refinement below, not from
the hop, and measurement showed a *larger* hop is actually more accurate once the one-hop
group-delay correction is applied (±2 ms at 512 vs ±6 ms at 128) while costing 4× less."""

MIN_BPM = 70.0
MAX_BPM = 180.0
"""Tempo octave window. A record reported outside this is folded by 2 until it fits.
70–180 is the DJ-useful span: it keeps 174 BPM drum & bass and 76 BPM hip-hop distinct
instead of collapsing everything into a "double/half time" argument."""

MIN_SECTION_BARS = 4
"""Sections shorter than this are merged into a neighbour.

WHY 4 and not 8: hip-hop hooks are routinely 4 bars and the brief was explicit that
8-bar phrases are not universal. 4 is the shortest span a drums-only block can be built
from, so anything below it is not actionable structure — it is a detector artefact."""

#: Frequency ceiling for the "is there a kick here" band used in downbeat scoring.
_KICK_HZ = 140.0

#: Tempo-drift analysis geometry, seconds. The window is what one phase measurement sees,
#: the hop is how often it is taken, and the fit span is the baseline the local tempo is
#: regressed over. A longer fit span is less noisy but smooths a real ramp; 16 s recovers
#: ~55% of a synthetic 6 BPM ramp while keeping programmed records under 0.2 BPM.
_DRIFT_WINDOW_SEC = 12.0
_DRIFT_HOP_SEC = 4.0
_DRIFT_FIT_SPAN_SEC = 16.0

#: Percentile trim applied to the local-tempo series before taking its range. A section
#: change can shift the measured beat phase by a few milliseconds in one window, and an
#: untrimmed max−min turns that single artefact into a "live drums" verdict.
_DRIFT_TRIM_PERCENTILE = 5.0

#: Divisor in the confidence tanh. Larger = stricter. Calibrated so a well-produced
#: programmed record reads ~0.9 and a rubato acoustic one reads ~0.35.
_CONFIDENCE_RATIO_SCALE = 2.5

#: How far the phrase pull may move a boundary, in bars.
_PHRASE_PULL_BARS = 1

_EPS = 1e-12


# ─────────────────────────────────────────────────────────────────────────────
# Small helpers
# ─────────────────────────────────────────────────────────────────────────────


def _emit(progress: ProgressCallback | None, fraction: float, message: str) -> None:
    """Call ``progress`` defensively.

    The contract says a stage must never raise out of a progress callback failure — a
    disconnected websocket must not fail a render — so every call is swallowed.
    """
    if progress is None:
        return
    try:
        progress(float(max(0.0, min(1.0, fraction))), str(message))
    except Exception:  # pragma: no cover - callback owned by the caller
        log.debug("progress callback raised; continuing", exc_info=True)


def _zscore(values: Sequence[float]) -> np.ndarray:
    """Z-score a short sequence, returning zeros when it has no spread.

    Used to put the three downbeat cues on a common scale before they are summed. A flat
    cue contributes nothing rather than dominating through a divide-by-tiny-sigma.
    """
    arr = np.asarray(values, dtype=np.float64)
    sd = float(arr.std())
    if sd <= 1e-9:
        return np.zeros_like(arr)
    return (arr - arr.mean()) / sd


def _fold_tempo(bpm: float) -> float:
    """Fold ``bpm`` into ``[MIN_BPM, MAX_BPM)`` by successive halving/doubling."""
    if not math.isfinite(bpm) or bpm <= 0:
        return 0.0
    out = float(bpm)
    for _ in range(8):
        if out < MIN_BPM:
            out *= 2.0
        elif out >= MAX_BPM:
            out /= 2.0
        else:
            break
    return out


def _onset_envelopes(
    y: np.ndarray, sr: int, hop_length: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(broadband_onset, low_band_onset)`` envelopes for ``y``.

    The low-band envelope is restricted to mel bins below :data:`_KICK_HZ`, because
    downbeat detection is fundamentally "where is the kick" and a broadband envelope is
    dominated by hats, which are deliberately uninformative about bar position.
    """
    import librosa

    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, hop_length=hop_length, n_mels=128, fmax=sr / 2
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    broadband = librosa.onset.onset_strength(
        S=mel_db, sr=sr, hop_length=hop_length, aggregate=np.median
    )
    mel_freqs = librosa.mel_frequencies(n_mels=128, fmin=0.0, fmax=sr / 2)
    n_low = max(2, int(np.searchsorted(mel_freqs, _KICK_HZ)))
    low = librosa.onset.onset_strength(
        S=mel_db[:n_low], sr=sr, hop_length=hop_length, aggregate=np.mean
    )
    return np.asarray(broadband, dtype=np.float64), np.asarray(low, dtype=np.float64)


def _fourier_tempo(
    envelope: np.ndarray, frame_rate: float, bpm_lo: float, bpm_hi: float, resolution: int = 1201
) -> float:
    """Peak of a narrow-band Fourier tempogram over ``envelope``.

    Evaluates a single DFT bin per candidate tempo (a Goertzel sweep) on a linear BPM grid,
    which gives arbitrary tempo resolution instead of librosa's log-spaced tempo bins.
    Those bins are why ``beat_track`` reports 117.45 BPM for a 120.000 BPM click — a 2.1%
    error that would put a 32-bar loop nearly a whole beat out by the end.

    The search band must be narrow (±~14% of a known-good octave) because the strongest
    peak of a full-range tempogram is often the half- or double-time harmonic.

    Returns:
        The best-fitting BPM, or ``0.0`` when the envelope is too short to measure.
    """
    x = np.asarray(envelope, dtype=np.float64)
    if x.size < 16 or frame_rate <= 0 or bpm_hi <= bpm_lo:
        return 0.0
    x = (x - x.mean()) * np.hanning(x.size)
    bpms = np.linspace(bpm_lo, bpm_hi, int(resolution))
    times = np.arange(x.size) / frame_rate
    # exp(-2*pi*i*f*t) per candidate; magnitude of the projection is the tempo salience.
    basis = np.exp(-2j * np.pi * np.outer(bpms / 60.0, times))
    magnitude = np.abs(basis @ x)
    return float(bpms[int(np.argmax(magnitude))])


def _refine_phase(
    envelope: np.ndarray, frame_rate: float, bpm: float, hop_length: int, sr: int, resolution: int = 1024
) -> float:
    """Find the beat phase (seconds into the first beat period) that best fits the onsets.

    Sweeps a comb of impulses spaced ``60/bpm`` apart across one beat period and takes the
    offset whose interpolated onset-envelope sum is largest.

    The result is then advanced by exactly one hop. WHY: ``onset_strength`` reports the
    frame in which spectral energy has *risen*, which is one hop after the transient that
    caused it. Without this correction every bar line in the file sits ~23 ms late, and
    every splice lands after its downbeat.

    Returns:
        Phase in ``[0, 60/bpm)`` seconds.
    """
    if bpm <= 0:
        return 0.0
    sec_per_beat = 60.0 / bpm
    x = np.asarray(envelope, dtype=np.float64)
    if x.size < 8:
        return 0.0
    times = np.arange(x.size) / frame_rate
    span = float(times[-1])
    n_beats = max(1, int(span / sec_per_beat) - 1)
    phases = np.linspace(0.0, sec_per_beat, int(resolution), endpoint=False)
    comb = phases[:, None] + np.arange(n_beats)[None, :] * sec_per_beat
    scores = np.interp(comb, times, x, left=0.0, right=0.0).mean(axis=1)
    best = float(phases[int(np.argmax(scores))])
    return float((best - hop_length / sr) % sec_per_beat)


# ─────────────────────────────────────────────────────────────────────────────
# Beatgrid
# ─────────────────────────────────────────────────────────────────────────────


def estimate_downbeat_phase(
    y: np.ndarray,
    sr: int,
    beat_times: np.ndarray,
    low_onset: np.ndarray,
    broadband_onset: np.ndarray,
    *,
    hop_length: int = HOP_LENGTH,
    window_sec: float = 60.0,
) -> tuple[int, float]:
    """Decide which of the four beat phases is the downbeat, assuming 4/4.

    Scores each candidate phase ``p in {0,1,2,3}`` over the first ``window_sec`` of the
    track with three cues, z-scored across the four phases so no cue can dominate by
    scale alone:

    * **Kick placement** (weight 1.0) — mean low-band onset strength at beats of phase
      ``p``. The primary cue; bar one almost always carries a kick.
    * **Overall accent** (weight 0.4) — mean broadband onset strength. Supports the kick
      cue but is easily fooled by a backbeat snare, hence the lower weight.
    * **Harmonic change** (weight 0.8) — mean beat-to-beat chroma distance. Chords change
      on downbeats, and this is the cue that breaks the 1-vs-3 tie the drum cues cannot
      (a kick on 1 and 3 scores both phases identically).

    Args:
        y: Mono analysis audio.
        sr: Sample rate of ``y``.
        beat_times: Uniform beat grid, seconds.
        low_onset: Low-band onset envelope.
        broadband_onset: Broadband onset envelope.
        hop_length: Hop the envelopes were computed at.
        window_sec: How much of the track to score. The opening 60 s covers intro plus
            first chorus, where the metre is least ambiguous, and keeps a late
            half-time bridge from outvoting the whole record.

    Returns:
        ``(phase, confidence)`` — ``phase`` is the index into ``beat_times`` of the first
        downbeat; ``confidence`` is 0.0–1.0 from the margin between the best and
        second-best phase. Near-zero means genuinely ambiguous, not broken.
    """
    import librosa

    beats = np.asarray(beat_times, dtype=np.float64)
    if beats.size < 8:
        return 0, 0.0

    mask = beats <= beats[0] + float(window_sec)
    scored = beats[mask] if int(mask.sum()) >= 16 else beats

    frame_rate = sr / hop_length
    low_times = np.arange(low_onset.size) / frame_rate
    wide_times = np.arange(broadband_onset.size) / frame_rate
    kick = np.interp(scored, low_times, low_onset, left=0.0, right=0.0)
    accent = np.interp(scored, wide_times, broadband_onset, left=0.0, right=0.0)

    # Harmonic-change cue: distance between consecutive beat-synchronous chroma vectors.
    change = np.zeros(scored.size, dtype=np.float64)
    try:
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop_length)
        chroma = librosa.util.normalize(chroma, axis=0)
        frames = np.clip(np.round(scored * frame_rate).astype(int), 0, chroma.shape[1] - 1)
        if frames.size >= 3:
            per_beat = np.stack(
                [
                    chroma[:, a:b].mean(axis=1) if b > a else chroma[:, a]
                    for a, b in zip(frames[:-1], frames[1:])
                ],
                axis=1,
            )
            per_beat = librosa.util.normalize(per_beat, axis=0)
            cosine = np.sum(per_beat[:, 1:] * per_beat[:, :-1], axis=0)
            distance = 1.0 - cosine
            # A change measured between beats i-1 and i is attributed to beat i.
            change[1 : distance.size + 1] = distance
    except Exception:
        # Chroma is a refinement, not a requirement — a CQT failure on a pathological
        # file should cost accuracy, not the whole analysis.
        log.debug("chroma cue unavailable for downbeat estimation", exc_info=True)

    index = np.arange(scored.size)
    kick_by_phase = [float(kick[index % 4 == p].mean()) if np.any(index % 4 == p) else 0.0 for p in range(4)]
    accent_by_phase = [float(accent[index % 4 == p].mean()) if np.any(index % 4 == p) else 0.0 for p in range(4)]
    change_by_phase = [float(change[index % 4 == p].mean()) if np.any(index % 4 == p) else 0.0 for p in range(4)]

    score = (
        1.0 * _zscore(kick_by_phase)
        + 0.4 * _zscore(accent_by_phase)
        + 0.8 * _zscore(change_by_phase)
    )
    order = np.argsort(score)[::-1]
    margin = float(score[order[0]] - score[order[1]])
    confidence = float(np.clip(np.tanh(margin / 1.2), 0.0, 1.0))
    return int(order[0]), confidence


def beat_confidence(
    envelope: np.ndarray, frame_rate: float, bpm: float
) -> float:
    """Confidence in the tempo, from the sharpness of the onset autocorrelation peak.

    A metronomic record produces a tall, narrow autocorrelation peak at the beat lag; a
    rubato or beatless one produces a smear. The score is the peak's height above the
    local baseline, normalised so a peak twice the surrounding lag energy reads ~1.0.

    Returns:
        0.0–1.0. Below ~0.5 the caller emits a ``low_confidence`` warning.
    """
    import librosa

    x = np.asarray(envelope, dtype=np.float64)
    if x.size < 32 or bpm <= 0 or frame_rate <= 0:
        return 0.0
    lag = (60.0 / bpm) * frame_rate
    max_lag = int(min(x.size - 1, math.ceil(lag * 4)))
    if max_lag < 8:
        return 0.0
    auto = librosa.autocorrelate(x - x.mean(), max_size=max_lag)
    if auto.size < 4 or auto[0] <= _EPS:
        return 0.0
    auto = auto / auto[0]
    lo = max(1, int(lag * 0.85))
    hi = min(auto.size - 1, int(lag * 1.15) + 1)
    if hi <= lo:
        return 0.0
    peak = float(np.max(auto[lo:hi]))
    band_lo = max(1, int(lag * 0.4))
    band_hi = min(auto.size, int(lag * 3.0))
    baseline = float(np.median(np.abs(auto[band_lo:band_hi]))) if band_hi > band_lo else 0.0
    # Peak-to-baseline *ratio*, not difference. WHY: the absolute autocorrelation height
    # scales with how percussive the mix is, so a difference-based score reads a clean
    # acoustic record as "low confidence" purely for being quiet in the transient domain.
    # The ratio asks the question that actually matters — is the beat lag distinguishable
    # from the surrounding lags — and was calibrated on a 38-track mixed-genre corpus so
    # that programmed records land 0.8–1.0 and genuinely ambiguous ones land below 0.5.
    ratio = peak / (baseline + 1e-6)
    return float(np.clip(np.tanh((ratio - 1.0) / _CONFIDENCE_RATIO_SCALE), 0.0, 1.0))


def local_tempo_series(
    envelope: np.ndarray,
    frame_rate: float,
    bpm: float,
    phase: float,
    *,
    window_sec: float = _DRIFT_WINDOW_SEC,
    hop_sec: float = _DRIFT_HOP_SEC,
    fit_span_sec: float = _DRIFT_FIT_SPAN_SEC,
) -> tuple[np.ndarray, np.ndarray]:
    """Local tempo across the track, measured as slip against the global grid.

    This is the machinery behind :func:`estimate_tempo_drift`, exposed separately because
    the same series is what a future "per-section grids" fallback needs.

    Method — and why it is not "estimate the tempo in each window":

    A 12-second window has a tempogram resolution of about 5 BPM, so a per-window tempo
    estimate jitters across that whole range and a max−min over forty windows reports
    30 BPM of drift on a metronomic record. Measured, not theorised: the first
    implementation did exactly that.

    Instead, each window measures only the *phase offset* of the record's onsets against
    the global uniform grid, by sweeping a comb of the global grid points ±half a beat.
    Phase is recoverable to a few milliseconds. The offsets are unwrapped into a
    continuous curve, and the local tempo is the slope of that curve regressed over a
    ``fit_span_sec`` baseline: if the record is running fast, its onsets creep ahead of the
    grid, and how fast they creep *is* the tempo error.

    Args:
        envelope: Broadband onset envelope.
        frame_rate: Envelope frames per second.
        bpm: The global tempo the grid was built at.
        phase: The global grid's first beat time, seconds.
        window_sec: Span of one phase measurement.
        hop_sec: Spacing between phase measurements.
        fit_span_sec: Regression baseline for the local tempo.

    Returns:
        ``(times, local_bpm)`` — both empty when the track is too short to measure.
    """
    empty = (np.zeros(0), np.zeros(0))
    x = np.asarray(envelope, dtype=np.float64)
    if x.size < 32 or frame_rate <= 0 or bpm <= 0:
        return empty
    beat_period = 60.0 / bpm
    times = np.arange(x.size) / frame_rate
    duration = float(times[-1])
    if duration < window_sec * 2.5:
        return empty

    deltas = np.linspace(-beat_period / 2.0, beat_period / 2.0, 401)
    # Windows that are mostly silence give a meaningless comb peak; require a fair share
    # of the track's median onset energy before trusting one.
    energy_floor = float(np.median(x)) * 0.35

    centres: list[float] = []
    offsets: list[float] = []
    start = 0.0
    while start + window_sec <= duration:
        end = start + window_sec
        mask = (times >= start) & (times < end)
        chunk = x[mask]
        chunk_times = times[mask]
        if chunk.size > 8 and float(chunk.mean()) >= energy_floor:
            first = int(math.ceil((start - phase) / beat_period))
            last = int(math.floor((end - phase) / beat_period))
            if last - first >= 4:
                grid_points = phase + np.arange(first, last + 1) * beat_period
                scores = np.interp(
                    grid_points[None, :] + deltas[:, None],
                    chunk_times,
                    chunk,
                    left=0.0,
                    right=0.0,
                ).mean(axis=1)
                offsets.append(float(deltas[int(np.argmax(scores))]))
                centres.append((start + end) / 2.0)
        start += hop_sec

    if len(offsets) < 5:
        return empty

    # Unwrap: each offset is only known modulo one beat, so pick the representative
    # closest to the previous one. Without this a record that slips past half a beat
    # reads as jumping back to the start.
    unwrapped = [offsets[0]]
    for value in offsets[1:]:
        unwrapped.append(value + round((unwrapped[-1] - value) / beat_period) * beat_period)
    phase_curve = np.asarray(unwrapped)
    centre_times = np.asarray(centres)

    half = max(1, int(round(fit_span_sec / max(hop_sec, 1e-3))) // 2)
    out_times: list[float] = []
    out_bpm: list[float] = []
    for i in range(phase_curve.size):
        lo = max(0, i - half)
        hi = min(phase_curve.size, i + half + 1)
        if hi - lo < 3:
            continue
        slope = float(np.polyfit(centre_times[lo:hi], phase_curve[lo:hi], 1)[0])
        # d(offset)/d(time) is the fractional period error, so the local period is
        # P0 * (1 + slope).
        local_period = beat_period * (1.0 + slope)
        if local_period <= 0:
            continue
        out_times.append(float(centre_times[i]))
        out_bpm.append(60.0 / local_period)

    if len(out_bpm) < 3:
        return empty
    return np.asarray(out_times), np.asarray(out_bpm)


def estimate_tempo_drift(
    envelope: np.ndarray,
    frame_rate: float,
    bpm: float,
    phase: float,
    *,
    trim_percentile: float = _DRIFT_TRIM_PERCENTILE,
    **kwargs: Any,
) -> float:
    """Tempo spread across the track, in BPM — the live-drums detector.

    Takes the range of :func:`local_tempo_series`, trimmed at ``trim_percentile`` from each
    end. Trimming rather than a raw max−min because a single window landing on a section
    change can shift the measured phase by a few milliseconds, and one artefact must not
    produce a "live drums, render blocked" verdict on a programmed record.

    Calibrated against a 38-track mixed-genre corpus: programmed records (Beyoncé, Bieber,
    A$AP Rocky) land 0.05–0.2; live-drummer records (Blues Traveler, Belafonte, ABBA) land
    4–6; a synthetic 120→126 BPM ramp reads 3.2. :attr:`Beatgrid.TEMPO_DRIFT_THRESHOLD_BPM`
    (1.5) sits cleanly between the two populations.

    Returns:
        Drift in BPM, or ``0.0`` when the track is too short to measure — which is "no
        evidence of drift", not "no drift", and is why short tracks never fire the banner.
    """
    _, series = local_tempo_series(envelope, frame_rate, bpm, phase, **kwargs)
    if series.size < 3:
        return 0.0
    trim = float(np.clip(trim_percentile, 0.0, 40.0))
    return float(np.percentile(series, 100.0 - trim) - np.percentile(series, trim))


#: Metrical levels tried when correcting a harmonic tracking error. A tracker that locks
#: 3/4 of the true tempo (G6: 93.75 vs 125) or a half/double harmonic is corrected by
#: repicking the level the onset autocorrelation actually supports.
_METRICAL_RATIOS = (1.0 / 3, 1.0 / 2, 2.0 / 3, 3.0 / 4, 1.0, 4.0 / 3, 3.0 / 2, 2.0, 3.0)


def _autocorr_at_bpm(envelope: np.ndarray, frame_rate: float, bpm: float) -> float:
    """Normalised onset autocorrelation at the beat lag for ``bpm``, in ``[-1, 1]``.

    Unlike a Fourier-magnitude tempogram (which favours whatever periodicity has the most
    energy, harmonics included), the autocorrelation VALUE at the beat lag is negative when
    the envelope is anti-periodic there — which is exactly how a wrong metrical level gives
    itself away (G6 at 93.75 BPM autocorrelates to about −0.04; the true 125 to +0.23).
    """
    x = np.asarray(envelope, dtype=np.float64).ravel()
    if x.size < 32 or bpm <= 0 or frame_rate <= 0:
        return 0.0
    x = x - x.mean()
    ac = np.correlate(x, x, "full")[x.size - 1:]
    if ac[0] <= 0:
        return 0.0
    ac = ac / ac[0]
    lag = (60.0 / bpm) * frame_rate
    i = int(math.floor(lag))
    if i < 1 or i + 1 >= ac.size:
        return 0.0
    frac = lag - i
    return float(ac[i] * (1.0 - frac) + ac[i + 1] * frac)


def _correct_metrical_level(
    broadband: np.ndarray, low: np.ndarray, frame_rate: float, bpm: float
) -> float:
    """Repick the metrical level whose beat period the onset autocorrelation best supports.

    Fixes trackers that lock a harmonic of the true tempo. Weights the broadband envelope
    0.6 and the kick-band 0.4 (the kick is the surest beat cue but sparse records have
    little of it). Conservative: only moves off the detected level when another is clearly
    better (margin 0.03 and positive), so a correctly-tracked tempo is never disturbed.
    """
    if bpm <= 0 or not math.isfinite(bpm):
        return bpm
    cands = sorted({round(bpm * r, 4) for r in _METRICAL_RATIOS if MIN_BPM <= bpm * r < MAX_BPM})
    if not cands:
        return bpm

    def score(c: float) -> float:
        return 0.6 * _autocorr_at_bpm(broadband, frame_rate, c) + 0.4 * _autocorr_at_bpm(low, frame_rate, c)

    best_bpm, best = max(((c, score(c)) for c in cands), key=lambda t: t[1])
    if best_bpm != round(bpm, 4) and best > score(bpm) + 0.03 and best > 0.02:
        return best_bpm
    return bpm


def estimate_beatgrid(
    y: np.ndarray,
    sr: int,
    *,
    hop_length: int = HOP_LENGTH,
    progress: ProgressCallback | None = None,
) -> Beatgrid:
    """Estimate tempo, phase, bar lines, drift and confidence for mono audio ``y``.

    See the module docstring for why the returned grid is uniform rather than tracked.

    Args:
        y: Mono float32 audio.
        sr: Sample rate of ``y``.
        hop_length: STFT hop for the onset envelopes.
        progress: Optional stage-local progress callback.

    Returns:
        A :class:`~mixstem.contracts.Beatgrid`. For unusable audio (silence, sub-second
        fragments) it returns a zeroed grid with ``confidence == 0.0`` rather than
        raising — the caller turns that into a ``low_confidence`` warning.
    """
    import librosa

    audio = np.asarray(y, dtype=np.float32).ravel()
    if audio.size < sr // 2:
        log.warning("audio is shorter than 0.5 s; returning an empty beatgrid")
        return Beatgrid(bpm=0.0, downbeat_sec=0.0, beat_times=[], bars=[], confidence=0.0)
    if not np.any(np.abs(audio) > 1e-5):
        log.warning("audio is silent; returning an empty beatgrid")
        return Beatgrid(bpm=0.0, downbeat_sec=0.0, beat_times=[], bars=[], confidence=0.0)

    _emit(progress, 0.05, "Measuring onsets")
    broadband, low = _onset_envelopes(audio, sr, hop_length)
    frame_rate = sr / hop_length

    _emit(progress, 0.30, "Estimating tempo")
    try:
        coarse_raw, _ = librosa.beat.beat_track(
            onset_envelope=broadband, sr=sr, hop_length=hop_length, trim=False
        )
        coarse = float(np.atleast_1d(coarse_raw)[0])
    except Exception:
        log.warning("librosa beat tracking failed; falling back to a full-range tempogram", exc_info=True)
        coarse = 0.0
    coarse = _fold_tempo(coarse)
    if coarse <= 0:
        coarse = _fold_tempo(_fourier_tempo(broadband, frame_rate, MIN_BPM, MAX_BPM, 2201))
    if coarse <= 0:
        log.warning("no tempo could be recovered; returning an empty beatgrid")
        return Beatgrid(bpm=0.0, downbeat_sec=0.0, beat_times=[], bars=[], confidence=0.0)

    bpm = _fourier_tempo(broadband, frame_rate, coarse * 0.87, coarse * 1.15, 1201)
    if bpm <= 0:
        bpm = coarse
    bpm = _fold_tempo(bpm)

    # Metrical-level correction. beat_track + the narrow refine only get the tempo to
    # within an octave/harmonic of the truth; a track can lock 3/4 or 2/3 of the real
    # tempo (G6: 93.75 vs 125). Repick the level the onset autocorrelation supports, then
    # re-refine precisely around it.
    corrected = _correct_metrical_level(broadband, low, frame_rate, bpm)
    if abs(corrected - bpm) > 0.01:
        refined = _fourier_tempo(broadband, frame_rate, corrected * 0.94, corrected * 1.06, 801)
        new_bpm = _fold_tempo(refined if refined > 0 else corrected)
        log.info("metrical-level correction: %.2f -> %.2f BPM", bpm, new_bpm)
        bpm = new_bpm

    _emit(progress, 0.55, "Locking the grid")
    phase = _refine_phase(broadband, frame_rate, bpm, hop_length, sr)
    sec_per_beat = 60.0 / bpm
    duration = audio.size / float(sr)
    n_beats = int(max(0.0, (duration - phase)) / sec_per_beat) + 1
    beat_times = phase + np.arange(n_beats, dtype=np.float64) * sec_per_beat

    _emit(progress, 0.70, "Finding the downbeat")
    downbeat_phase, downbeat_conf = estimate_downbeat_phase(
        audio, sr, beat_times, low, broadband, hop_length=hop_length
    )
    bars = beat_times[downbeat_phase::4]

    _emit(progress, 0.85, "Checking for tempo drift")
    drift = estimate_tempo_drift(broadband, frame_rate, bpm, phase)
    tempo_conf = beat_confidence(broadband, frame_rate, bpm)
    # Tempo dominates: a grid at the wrong tempo is useless whatever its phase, whereas a
    # correct tempo with an ambiguous downbeat still produces a mixable (if
    # phase-shifted) edit.
    confidence = float(np.clip(0.6 * tempo_conf + 0.4 * downbeat_conf, 0.0, 1.0))

    _emit(progress, 1.0, f"{bpm:.1f} BPM · {len(bars)} bars")
    return Beatgrid(
        bpm=float(bpm),
        downbeat_sec=float(bars[0]) if bars.size else float(phase),
        beat_times=[float(t) for t in beat_times],
        bars=[float(t) for t in bars],
        confidence=confidence,
        drift_bpm=float(drift),
    )


def beatgrid_from_taps(
    taps: Sequence[float],
    *,
    duration_sec: float,
    downbeat_index: int = 0,
    beats_per_bar: int = 4,
) -> Beatgrid:
    """Build a uniform, DJ-authoritative :class:`Beatgrid` from tap-tempo timestamps.

    The DJ's taps ARE the answer: we fit the best uniform grid *through* them and never
    fold octaves or re-pick the downbeat (contrast :func:`estimate_beatgrid`, which does
    both). Tapping half-time on a track the detector doubled is precisely the fix this
    exists for, so the returned grid is marked ``source="manual"``, ``locked=True``,
    ``confidence≈1.0`` and ``drift_bpm=0.0`` — structurally identical to a detected grid
    to every downstream consumer, differing only in provenance.

    Args:
        taps: Space-bar timestamps in seconds. Need not be sorted; ``< 2`` raises.
        duration_sec: Track length, so ``beat_times``/``bars`` are generated to the end.
        downbeat_index: Which tap (index into the *sorted* taps) the DJ flagged as beat 1
            of a bar. Its beat number mod ``beats_per_bar`` fixes the bar phase.
        beats_per_bar: Meter; 4 for MixStem's 4/4 world.

    Returns:
        A manual :class:`Beatgrid`. ``confidence`` is 1.0 for ≥4 taps, 0.9 for 2–3 (enough
        for tempo + phase but no outlier-rejection headroom — the UI can nudge for more).

    Raises:
        ValueError: Fewer than two taps, or taps that imply a non-positive period.
    """
    ts = sorted(float(t) for t in taps)
    if len(ts) < 2:
        raise ValueError("need at least two taps to derive a tempo")

    arr = np.asarray(ts, dtype=np.float64)
    intervals = np.diff(arr)
    median = float(np.median(intervals))
    if median <= 0.0:
        raise ValueError("taps do not imply a positive tempo (zero or negative spacing)")

    # Outlier rejection needs headroom: with only 2–3 taps (1–2 intervals) a trim could
    # throw away half the data, so trim only from 3+ intervals; a missed beat (~2·median)
    # or a double tap (~0.5·median) then falls outside the ±25% band and is dropped. The
    # trimmed mean is lower-variance than the median once the outliers are gone.
    if intervals.size >= 3:
        kept = intervals[np.abs(intervals - median) <= 0.25 * median]
        period = float(np.mean(kept)) if kept.size >= 2 else median
    else:
        period = float(np.mean(intervals))
    if period <= 0.0:
        raise ValueError("taps do not imply a positive tempo")

    bpm = 60.0 / period  # deliberately NOT folded into [MIN_BPM, MAX_BPM) — see docstring.

    # Least-squares phase: each tap lands on beat n_k = round((t_k − t0)/period); the phase
    # that best fits all of them is the mean residual. Six taps thus set a tighter phase
    # than any single tap could.
    beat_no = np.round((arr - arr[0]) / period)
    phase = float(np.mean(arr - beat_no * period))

    # The DJ's flagged tap fixes which 4-phase is bar 1; no downbeat *guessing*.
    di = max(0, min(len(ts) - 1, int(downbeat_index)))
    phase_offset = int(beat_no[di]) % beats_per_bar

    n_beats = int(max(0.0, duration_sec - phase) / period) + 1
    beat_times = phase + np.arange(n_beats, dtype=np.float64) * period
    bars = beat_times[phase_offset::beats_per_bar]
    downbeat_sec = float(bars[0]) if bars.size else float(phase)

    confidence = 1.0 if len(ts) >= 4 else 0.9
    return Beatgrid(
        bpm=float(bpm),
        downbeat_sec=downbeat_sec,
        beat_times=[float(t) for t in beat_times],
        bars=[float(t) for t in bars],
        confidence=confidence,
        drift_bpm=0.0,
        source="manual",
        tap_times=[float(t) for t in ts],
        locked=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Structural segmentation
# ─────────────────────────────────────────────────────────────────────────────


def _structural_embedding(
    y: np.ndarray, sr: int, beat_times: np.ndarray, hop_length: int, dim: int = 6
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Beat-synchronous Laplacian embedding of the recurrence structure.

    Builds the standard McFee/Ellis structure graph: a chroma recurrence (self-similarity)
    matrix for "this sounds like that other place in the song", plus a local path graph
    from MFCC continuity for "this sounds like the bar next to it". The normalised
    Laplacian's low eigenvectors then place repeated material close together, which is
    what makes chorus-vs-verse recoverable at all.

    Returns:
        ``(embedding[dim, n_cols], energy[n_cols], column_start_times[n_cols])`` or
        ``None`` when the track is too short (fewer than 16 usable beats) to have
        structure worth detecting. Columns are beat-synchronous but their count is set by
        ``librosa.util.sync``'s framing, not by ``len(beat_times)`` — hence the explicit
        column time axis, which every caller uses instead of re-deriving beat indices.
    """
    import librosa
    import scipy.linalg
    import scipy.ndimage
    import scipy.sparse.csgraph

    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop_length, bins_per_octave=36)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, hop_length=hop_length, n_mfcc=13)
    energy_frames = librosa.feature.rms(y=y, hop_length=hop_length)

    width = min(chroma.shape[1], mfcc.shape[1], energy_frames.shape[1])
    if width < 16:
        return None
    chroma = chroma[:, :width]
    mfcc = mfcc[:, :width]
    energy_frames = energy_frames[:, :width]

    frame_rate = sr / hop_length
    beat_frames = np.unique(
        np.clip(np.round(np.asarray(beat_times) * frame_rate).astype(int), 0, width - 1)
    )
    if beat_frames.size < 16:
        return None

    chroma_sync = librosa.util.sync(chroma, beat_frames, aggregate=np.median)
    mfcc_sync = librosa.util.sync(mfcc, beat_frames, aggregate=np.median)
    energy_sync = librosa.util.sync(energy_frames, beat_frames, aggregate=np.mean)[0]
    n = chroma_sync.shape[1]
    if n < 16:
        return None

    # Recover the exact framing sync used so column index -> time is not guesswork.
    fixed = np.asarray(librosa.util.fix_frames(beat_frames, x_min=0, x_max=width), dtype=int)
    column_times = fixed[: n] * (hop_length / float(sr))
    if column_times.size != n:  # pragma: no cover - librosa framing contract change
        column_times = np.linspace(0.0, width * hop_length / float(sr), n, endpoint=False)

    recurrence = librosa.segment.recurrence_matrix(chroma_sync, width=3, mode="affinity", sym=True)
    # Median-filtering along time-lag suppresses the diagonal speckle that otherwise
    # fragments a repeated chorus into a dozen unrelated segments.
    lag_filter = librosa.segment.timelag_filter(scipy.ndimage.median_filter)
    recurrence = lag_filter(recurrence, size=(1, 7))

    path_distance = np.sum(np.diff(mfcc_sync, axis=1) ** 2, axis=0)
    sigma = float(np.median(path_distance)) + _EPS
    path_similarity = np.exp(-path_distance / sigma)
    path_graph = np.diag(path_similarity, 1) + np.diag(path_similarity, -1)

    deg_path = path_graph.sum(axis=1)
    deg_rec = recurrence.sum(axis=1)
    denom = float(np.sum((deg_path + deg_rec) ** 2)) + _EPS
    mu = float(deg_path.dot(deg_path + deg_rec) / denom)
    mu = float(np.clip(mu, 0.0, 1.0))
    graph = mu * recurrence + (1.0 - mu) * path_graph

    laplacian = scipy.sparse.csgraph.laplacian(graph, normed=True)
    _, evecs = scipy.linalg.eigh(laplacian)
    evecs = scipy.ndimage.median_filter(evecs, size=(9, 1))
    cumulative = np.cumsum(evecs**2, axis=1) ** 0.5
    d = int(min(dim, evecs.shape[1]))
    embedding = evecs[:, :d] / (cumulative[:, d - 1 : d] + _EPS)
    return (
        np.ascontiguousarray(embedding.T),
        np.asarray(energy_sync, dtype=np.float64),
        np.asarray(column_times, dtype=np.float64),
    )


def _group_segment_types(vectors: np.ndarray, threshold: float = 0.30) -> list[int]:
    """Greedy average-linkage clustering of segment embeddings into repetition classes.

    Hand-rolled rather than delegated to sklearn because the input is tiny (≤ ~20
    segments), the result must be deterministic across runs — a plan saved today and
    re-opened tomorrow must label its sections identically — and the merge threshold is a
    tuning knob we want visible in this file rather than buried in a solver.

    Args:
        vectors: ``(dim, n_segments)`` mean embedding per segment.
        threshold: Maximum average cosine distance for two clusters to merge.

    Returns:
        A type id per segment, numbered in order of first appearance.
    """
    n = int(vectors.shape[1])
    if n == 0:
        return []
    if n == 1:
        return [0]
    norms = np.linalg.norm(vectors, axis=0, keepdims=True)
    unit = vectors / (norms + _EPS)
    distance = 1.0 - (unit.T @ unit)
    np.fill_diagonal(distance, 0.0)

    clusters: list[list[int]] = [[i] for i in range(n)]
    while len(clusters) > 1:
        best = None
        pair = (-1, -1)
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                d = float(np.mean([distance[a, b] for a in clusters[i] for b in clusters[j]]))
                if best is None or d < best:
                    best, pair = d, (i, j)
        if best is None or best > threshold:
            break
        i, j = pair
        clusters[i] = clusters[i] + clusters[j]
        clusters.pop(j)

    labels = [0] * n
    for type_id, cluster in enumerate(sorted(clusters, key=min)):
        for i in cluster:
            labels[i] = type_id
    return labels


def snap_times_to_bars(
    times: Sequence[float],
    beatgrid: Beatgrid,
    *,
    phrase_pull: bool = True,
    max_bar: int | None = None,
) -> tuple[list[int], list[float]]:
    """Snap boundary ``times`` to bar indices, with an optional 1-bar phrase pull.

    Snapping is non-negotiable: an unsnapped boundary produces an off-phrase splice, and
    a splice half a bar out is the single most audible defect an edit can have.

    The phrase pull is the second-order correction. Sections in pop and hip-hop start on
    4-bar phrase boundaries, so after snapping, the 4-bar phase that the majority of
    boundaries already agree on is taken as the phrase grid, and any boundary sitting
    exactly one bar off it is pulled onto it. Deriving the phase from the boundaries
    themselves — rather than assuming bar 0 starts a phrase — means a track with a 2-bar
    pickup still gets phrase-aligned sections.

    Args:
        times: Boundary times in seconds, any order.
        beatgrid: The grid to snap against.
        phrase_pull: Disable to keep raw bar snapping (useful for odd-form records).
        max_bar: Clamp bar indices to this maximum. Defaults to ``beatgrid.bar_count``.

    Returns:
        ``(bar_indices, snap_error_bars)`` — ascending, de-duplicated bar indices, and the
        distance each surviving boundary moved, in bars.
    """
    limit = int(max_bar if max_bar is not None else beatgrid.bar_count)
    if limit <= 0 or beatgrid.seconds_per_bar <= 0:
        return [], []
    spb = beatgrid.seconds_per_bar
    origin = beatgrid.bar_time(0)

    raw = sorted(float(t) for t in times)
    snapped: list[int] = []
    errors: dict[int, float] = {}
    for t in raw:
        exact = (t - origin) / spb
        bar = int(np.clip(round(exact), 0, limit))
        err = abs(exact - bar)
        if bar not in errors or err < errors[bar]:
            errors[bar] = err
        snapped.append(bar)

    unique = sorted(set(snapped))
    if phrase_pull and len(unique) >= 3:
        interior = [b for b in unique if b not in (0, limit)]
        if interior:
            counts = [sum(1 for b in interior if b % 4 == p) for p in range(4)]
            best_phase = int(np.argmax(counts))
            pulled: dict[int, float] = {}
            for bar in unique:
                target = bar
                if bar not in (0, limit) and bar % 4 != best_phase:
                    for delta in range(1, _PHRASE_PULL_BARS + 1):
                        for candidate in (bar - delta, bar + delta):
                            if 0 < candidate < limit and candidate % 4 == best_phase:
                                target = candidate
                                break
                        if target != bar:
                            break
                err = errors.get(bar, 0.0) + abs(target - bar)
                if target not in pulled or err < pulled[target]:
                    pulled[target] = err
            unique = sorted(pulled)
            errors = pulled

    return unique, [float(errors.get(b, 0.0)) for b in unique]


def _label_segments(types: Sequence[int], energy: Sequence[float]) -> list[SectionLabel]:
    """Assign :class:`~mixstem.contracts.SectionLabel`s to typed, ordered segments.

    The heuristic, in order:

    1. First segment is ``intro``, last is ``outro``. Positional and unconditional — the
       opening of a record is its intro even when it reuses the hook.
    2. ``chorus`` is the *repeated* middle type with the highest mean energy. Repetition
       is required because the loudest one-off in a record is usually the final ad-lib
       section, not the hook.
    3. ``verse`` is the type that most often immediately precedes a chorus. Alternation is
       a stronger signal than energy for the verse, which in modern pop can be nearly as
       loud as the hook.
    4. A type that occurs exactly once in the middle is a ``bridge``; a second such type,
       or one well below the track's median energy, is a ``breakdown``.
    5. Anything left over falls back to an energy split against the median.

    Hip-hop caveat honoured here: nothing in this function assumes 8-bar phrases or a
    minimum chorus length. A 4-bar hook that repeats six times still wins ``chorus``.
    """
    n = len(types)
    if n == 0:
        return []
    if n == 1:
        return ["verse"]
    if n == 2:
        return ["intro", "outro"]

    labels: list[SectionLabel | None] = [None] * n
    labels[0] = "intro"
    labels[-1] = "outro"
    middle = list(range(1, n - 1))

    counts: dict[int, int] = {}
    for i in middle:
        counts[types[i]] = counts.get(types[i], 0) + 1

    def mean_energy(type_id: int) -> float:
        vals = [energy[i] for i in middle if types[i] == type_id]
        return float(np.mean(vals)) if vals else 0.0

    repeated = [t for t, c in counts.items() if c >= 2]
    if repeated:
        chorus_type: int | None = max(repeated, key=lambda t: (mean_energy(t), counts[t]))
    elif counts:
        chorus_type = max(counts, key=mean_energy)
    else:
        chorus_type = None

    verse_type: int | None = None
    if chorus_type is not None:
        precede: dict[int, int] = {}
        for i in middle:
            if types[i] == chorus_type and i - 1 in middle and types[i - 1] != chorus_type:
                precede[types[i - 1]] = precede.get(types[i - 1], 0) + 1
        if precede:
            verse_type = max(precede, key=lambda t: precede[t])
        else:
            others = [t for t in counts if t != chorus_type]
            if others:
                verse_type = max(others, key=lambda t: counts[t])

    median_energy = float(np.median([energy[i] for i in middle])) if middle else 0.0
    # A breakdown is, by definition, quieter than the verses — not merely quieter than the
    # record's median, which choruses drag upward. Referencing the verse level keeps a
    # normal mid-energy bridge from being mislabelled as a breakdown on a record whose
    # hook is very loud.
    verse_energies = [energy[i] for i in middle if types[i] == verse_type] if verse_type is not None else []
    quiet_reference = float(np.mean(verse_energies)) if verse_energies else median_energy
    quiet_threshold = quiet_reference * 0.7
    bridge_used = False
    for i in middle:
        t = types[i]
        if t == chorus_type:
            labels[i] = "chorus"
        elif t == verse_type:
            labels[i] = "verse"
        elif counts.get(t, 0) == 1:
            # A one-off. Low energy reads as a breakdown; otherwise the first one-off is
            # the bridge and any later one is treated as another breakdown.
            if energy[i] < quiet_threshold or bridge_used:
                labels[i] = "breakdown"
            else:
                labels[i] = "bridge"
                bridge_used = True
        else:
            labels[i] = "chorus" if energy[i] >= median_energy else "verse"

    return [lbl or "verse" for lbl in labels]


def detect_sections(
    y: np.ndarray,
    sr: int,
    beatgrid: Beatgrid,
    *,
    hop_length: int = HOP_LENGTH,
    min_section_bars: int = MIN_SECTION_BARS,
    phrase_pull: bool = True,
    target_section_sec: float = 18.0,
    progress: ProgressCallback | None = None,
) -> SectionMap:
    """Detect the structural sections of ``y`` and return them snapped to ``beatgrid``.

    Args:
        y: Mono analysis audio.
        sr: Sample rate of ``y``.
        beatgrid: The grid every boundary is snapped to. A grid with no bars produces an
            empty map.
        hop_length: STFT hop for the structural features.
        min_section_bars: Segments shorter than this are merged into their predecessor.
        phrase_pull: See :func:`snap_times_to_bars`.
        target_section_sec: Rough desired section length; sets how many segments the
            agglomerative pass is asked for. Lower means finer, and the merge pass cleans
            up the resulting slivers.
        progress: Optional stage-local progress callback.

    Returns:
        A :class:`~mixstem.contracts.SectionMap`. Degrades to a single ``verse`` covering
        the whole grid — never to an exception — when the track is too short or too
        homogeneous to segment.
    """
    import librosa

    total_bars = int(beatgrid.bar_count)
    if total_bars < 2 or beatgrid.seconds_per_bar <= 0:
        log.info("beatgrid has %d bars; no structural segmentation attempted", total_bars)
        return SectionMap(sections=[])

    audio = np.asarray(y, dtype=np.float32).ravel()
    duration = audio.size / float(sr)
    # Trim the structural extent to the last bar that actually finishes inside the file.
    # WHY: the beatgrid deliberately extrapolates past its last detected bar, so an
    # untrimmed final section would claim audio that does not exist and the renderer
    # would splice in a partial bar of silence.
    while total_bars > 1 and beatgrid.bar_time(total_bars) > duration + 1e-6:
        total_bars -= 1

    beat_times = np.asarray(beatgrid.beat_times, dtype=np.float64)
    if beat_times.size < 16:
        return _single_section_map(beatgrid, total_bars)

    _emit(progress, 0.1, "Building the similarity matrix")
    try:
        embedded = _structural_embedding(audio, sr, beat_times, hop_length)
    except Exception:
        log.warning("structural embedding failed; falling back to a single section", exc_info=True)
        embedded = None
    if embedded is None:
        return _single_section_map(beatgrid, total_bars)
    embedding, energy, column_times = embedded
    n_cols = int(embedding.shape[1])

    _emit(progress, 0.5, "Finding section boundaries")
    n_segments = int(np.clip(round(duration / max(target_section_sec, 4.0)), 5, 16))
    n_segments = min(n_segments, max(2, n_cols // 8))
    try:
        col_bounds = librosa.segment.agglomerative(embedding, n_segments)
    except Exception:
        log.warning("agglomerative segmentation failed; falling back to a single section", exc_info=True)
        return _single_section_map(beatgrid, total_bars)
    col_bounds = np.unique(np.concatenate([[0], np.asarray(col_bounds, dtype=int), [n_cols]]))
    col_bounds = col_bounds[(col_bounds >= 0) & (col_bounds <= n_cols)]
    if col_bounds.size < 3:
        return _single_section_map(beatgrid, total_bars)

    # Boundary times, then the non-negotiable snap to bar lines.
    boundary_times = [
        float(column_times[min(int(b), n_cols - 1)]) for b in col_bounds[:-1]
    ]
    boundary_times.append(float(beatgrid.bar_time(total_bars)))
    bar_bounds, snap_errors = snap_times_to_bars(
        boundary_times, beatgrid, phrase_pull=phrase_pull, max_bar=total_bars
    )
    if len(bar_bounds) < 2:
        return _single_section_map(beatgrid, total_bars)
    if bar_bounds[0] != 0:
        bar_bounds.insert(0, 0)
        snap_errors.insert(0, 0.0)
    if bar_bounds[-1] != total_bars:
        bar_bounds.append(total_bars)
        snap_errors.append(0.0)

    # Merge slivers. A 1-bar "section" is a detector artefact, not structure, and it would
    # produce a Block the renderer cannot build a loop from.
    merged_bounds = [bar_bounds[0]]
    merged_errors = [snap_errors[0]]
    for bar, err in zip(bar_bounds[1:], snap_errors[1:]):
        if bar - merged_bounds[-1] < min_section_bars and bar != bar_bounds[-1]:
            continue
        merged_bounds.append(bar)
        merged_errors.append(err)
    if len(merged_bounds) >= 3 and merged_bounds[-1] - merged_bounds[-2] < min_section_bars:
        # The final sliver absorbs backwards instead of forwards — there is nothing after it.
        merged_bounds.pop(-2)
        merged_errors.pop(-2)
    if len(merged_bounds) < 2:
        return _single_section_map(beatgrid, total_bars)

    _emit(progress, 0.8, "Labelling sections")
    # Re-derive per-segment statistics on the merged, bar-aligned segments, mapping bar
    # boundaries back onto feature columns through the column time axis.
    def column_of_bar(bar: int) -> int:
        target = beatgrid.bar_time(int(bar))
        idx = int(np.searchsorted(column_times, target))
        if 0 < idx < n_cols and abs(column_times[idx - 1] - target) <= abs(column_times[idx] - target):
            idx -= 1
        return int(np.clip(idx, 0, n_cols))

    seg_slices: list[tuple[int, int]] = []
    for a_bar, b_bar in zip(merged_bounds[:-1], merged_bounds[1:]):
        a = min(column_of_bar(a_bar), n_cols - 1)
        b = min(max(column_of_bar(b_bar), a + 1), n_cols)
        seg_slices.append((a, b))

    vectors = np.stack([embedding[:, a:b].mean(axis=1) for a, b in seg_slices], axis=1)
    types = _group_segment_types(vectors)
    energies = [float(np.mean(energy[a:b])) for a, b in seg_slices]
    labels = _label_segments(types, energies)

    # Type cohesion feeds section confidence: a chorus that matches its siblings closely
    # is a confident label; a lone segment forced into a class is not.
    cohesion = _type_cohesion(vectors, types)

    sections: list[Section] = []
    for i, (a_bar, b_bar) in enumerate(zip(merged_bounds[:-1], merged_bounds[1:])):
        if b_bar <= a_bar:
            continue
        snap_penalty = float(np.clip(1.0 - 2.0 * merged_errors[i], 0.0, 1.0))
        confidence = float(np.clip(0.5 * snap_penalty + 0.5 * cohesion[i], 0.0, 1.0))
        sections.append(
            Section(
                label=labels[i],
                start_bar=int(a_bar),
                end_bar=int(b_bar),
                start_sec=float(beatgrid.bar_time(int(a_bar))),
                end_sec=float(beatgrid.bar_time(int(b_bar))),
                confidence=confidence,
            )
        )

    sections = _merge_adjacent_same_label(sections)
    _emit(progress, 1.0, f"{len(sections)} sections")
    return SectionMap(sections=sections)


def _merge_adjacent_same_label(sections: list[Section]) -> list[Section]:
    """Fuse consecutive sections that share a label and touch bar-to-bar.

    Self-similarity detection oversplits a continuous section — most visibly on hip-hop,
    where one beat runs under the verse and the hook, so a single ~14-bar chorus lands as a
    6-bar + 8-bar pair. The arrangement then plays "the full chorus" and still only gets the
    6-bar fragment (the Disco Inferno cut-hook). A contiguous run of one label is one musical
    unit, so merge it back into a single Section spanning the whole run. Boundaries are
    half-open, so the join test is ``s.start_bar == prev.end_bar``. Confidence carries the
    max of the parts — the merged span is at least as trustworthy as its most confident piece.
    """
    if len(sections) < 2:
        return sections
    out: list[Section] = [sections[0]]
    for s in sections[1:]:
        prev = out[-1]
        if s.label == prev.label and int(s.start_bar) == int(prev.end_bar):
            out[-1] = Section(
                label=prev.label,
                start_bar=int(prev.start_bar),
                end_bar=int(s.end_bar),
                start_sec=float(prev.start_sec),
                end_sec=float(s.end_sec),
                confidence=max(float(prev.confidence), float(s.confidence)),
            )
        else:
            out.append(s)
    return out


def vocal_bar_energy(
    vocals: np.ndarray, sr: int, beatgrid: Beatgrid, total_bars: int
) -> np.ndarray:
    """Per-bar RMS of the vocal stem, peak-normalised to ``[0, 1]``.

    Bar *i* covers samples ``[bar_time(i), bar_time(i+1))``. A bar in an instrumental gap
    between vocal phrases reads ~0; a bar full of the sung hook reads ~1. This is the signal
    the full-mix segmenter cannot see — under a constant hip-hop beat the mix energy barely
    moves at a section edge, but the *vocal* drops to silence between phrases.
    """
    y = np.asarray(vocals, dtype=np.float32).ravel()
    n = max(0, int(total_bars))
    out = np.zeros(n, dtype=np.float64)
    if y.size == 0 or n == 0 or sr <= 0:
        return out
    for b in range(n):
        a = int(round(beatgrid.bar_time(b) * sr))
        c = int(round(beatgrid.bar_time(b + 1) * sr))
        a = max(0, min(a, y.size))
        c = max(a, min(c, y.size))
        if c > a:
            seg = y[a:c]
            out[b] = float(np.sqrt(np.mean(seg * seg)))
    peak = float(out.max())
    if peak > 0:
        out /= peak
    return out


def refine_boundaries_by_vocal_gaps(
    sections: list[Section],
    bar_energy: np.ndarray,
    bar_time: Any,
    *,
    window: int = 3,
    min_section_bars: int = MIN_SECTION_BARS,
    drop: float = 0.35,
) -> list[Section]:
    """Nudge any section boundary that touches a chorus into a nearby vocal GAP.

    The hook is a continuous sung phrase. Full-mix self-similarity, which is what
    :func:`detect_sections` uses, often puts the chorus boundary a bar or two *inside* that
    phrase and cuts it (the Disco Inferno complaint). The vocal stem shows exactly where the
    phrase stops — a bar of near-silence between phrases. This moves the **shared** boundary
    between two adjacent sections (so the map stays contiguous, no gaps or overlaps) to the
    quietest bar within ``window`` bars, but ONLY when that bar is at least ``drop`` quieter
    than the current boundary bar, and only within limits that keep both sections
    ``>= min_section_bars``.

    Conservative on purpose: with no clear vocal gap nearby it leaves the boundary exactly
    where structure analysis put it, so it can never override a confident boundary or regress
    :func:`_merge_adjacent_same_label`. ``bar_time(bar) -> seconds`` recomputes the mirrored
    second boundaries when a bar boundary moves.
    """
    e = np.asarray(bar_energy, dtype=np.float64)
    if len(sections) < 2 or e.size == 0:
        return list(sections)
    ne = e.size
    secs = list(sections)

    def energy_at(bar: int) -> float:
        return float(e[min(max(bar, 0), ne - 1)])

    for i in range(len(secs) - 1):
        prev, cur = secs[i], secs[i + 1]
        if prev.label != "chorus" and cur.label != "chorus":
            continue
        b = int(prev.end_bar)  # the shared boundary (== cur.start_bar)
        lo = max(int(prev.start_bar) + min_section_bars, b - window)
        hi = min(int(cur.end_bar) - min_section_bars, b + window)
        if hi < lo:
            continue
        cur_e = energy_at(b)
        best_bar, best_e = b, cur_e
        for bar in range(lo, hi + 1):
            ev = energy_at(bar)
            if ev < best_e:
                best_e, best_bar = ev, bar
        if best_bar != b and (cur_e - best_e) >= drop:
            secs[i] = Section(
                prev.label, int(prev.start_bar), int(best_bar),
                float(bar_time(int(prev.start_bar))), float(bar_time(int(best_bar))),
                float(prev.confidence),
            )
            secs[i + 1] = Section(
                cur.label, int(best_bar), int(cur.end_bar),
                float(bar_time(int(best_bar))), float(bar_time(int(cur.end_bar))),
                float(cur.confidence),
            )
    return secs


def refine_sections_with_vocals(
    sections: list[Section],
    vocals_path: Any,
    beatgrid: Beatgrid,
    *,
    sr: int = ANALYSIS_SR,
) -> list[Section]:
    """Sharpen chorus boundaries against the separated vocal stem.

    Loads the vocal stem, measures per-bar vocal energy, and snaps chorus-touching
    boundaries into vocal gaps (:func:`refine_boundaries_by_vocal_gaps`). This is the
    post-separation half of section detection — the full-mix segmenter runs first (before
    stems exist), and this pass tightens the hook once the vocal stem is available.

    Returns the sections **unchanged** on any failure (no stem, decode error, degenerate
    grid): boundary refinement is a bonus, never a gate on the analysis succeeding.
    """
    try:
        if not vocals_path or len(sections) < 2 or int(beatgrid.bar_count) < 2:
            return list(sections)
        from . import io as aio

        buf = aio.load_audio(vocals_path, sample_rate=sr, mono=True)
        energy = vocal_bar_energy(buf.mono_samples(), sr, beatgrid, int(beatgrid.bar_count))
        return refine_boundaries_by_vocal_gaps(sections, energy, beatgrid.bar_time)
    except Exception:  # noqa: BLE001 — refinement must never take the analysis down
        log.warning("vocal-gap refinement failed; keeping structural boundaries", exc_info=True)
        return list(sections)


def _type_cohesion(vectors: np.ndarray, types: Sequence[int]) -> list[float]:
    """Mean cosine similarity of each segment to the others of its type.

    Singletons get 0.5 — neither confirmed nor contradicted by repetition.
    """
    n = int(vectors.shape[1])
    if n == 0:
        return []
    unit = vectors / (np.linalg.norm(vectors, axis=0, keepdims=True) + _EPS)
    sim = unit.T @ unit
    out: list[float] = []
    for i in range(n):
        peers = [j for j in range(n) if j != i and types[j] == types[i]]
        if not peers:
            out.append(0.5)
        else:
            out.append(float(np.clip(np.mean([sim[i, j] for j in peers]), 0.0, 1.0)))
    return out


def _single_section_map(beatgrid: Beatgrid, total_bars: int) -> SectionMap:
    """Fallback map: one ``verse`` covering the whole grid, confidence 0.

    WHY ``verse`` and not ``intro``/``outro``: the arrangement builder treats intro and
    outro as material it may cut, and a single unlabelled block is emphatically not
    disposable. Zero confidence tells the builder to keep its hands off.
    """
    if total_bars < 1:
        return SectionMap(sections=[])
    return SectionMap(
        sections=[
            Section(
                label="verse",
                start_bar=0,
                end_bar=int(total_bars),
                start_sec=float(beatgrid.bar_time(0)),
                end_sec=float(beatgrid.bar_time(int(total_bars))),
                confidence=0.0,
            )
        ]
    )


# ─────────────────────────────────────────────────────────────────────────────
# Warnings
# ─────────────────────────────────────────────────────────────────────────────

#: Above this much drift the render is blocked pending a user decision rather than
#: warned about. Calibrated against mockup §7, whose rose banner shows 4.1 BPM.
_DRIFT_BLOCKING_BPM = 3.5

#: Below this beat-grid confidence, say so.
_LOW_CONFIDENCE = 0.5

#: Section labels the arrangement templates repeat or double, and therefore the only ones
#: whose off-phrase length is actionable.
#:
#: WHY the ``short_section`` warning is scoped to these rather than fired for *every*
#: non-multiple-of-4 section: measured on a 97-track library, "any odd section" fires on
#: 96% of records — because a bar-snapped intro or outro almost never divides by 4 once
#: the file's own start and end truncate it. A banner that appears on every track is not a
#: warning, it is decoration, and mockup §7 treats these as exceptional. Intro and outro
#: length is also the least actionable thing MixStem could report, since those are exactly
#: the sections it replaces with generated blocks. The banner copy ("Doubling it lands the
#: breakdown off-phrase") only makes sense for material that gets doubled, which is this
#: set.
_REPEATED_LABELS: frozenset[str] = frozenset({"bridge", "breakdown", "chorus"})


def build_warnings(beatgrid: Beatgrid, sections: SectionMap) -> list[AnalysisWarning]:
    """Derive the user-facing warnings for one analysis.

    Every message is written in the product voice from mockup §7: plain sentences, present
    tense, naming what MixStem will do instead. See
    :class:`~mixstem.contracts.AnalysisWarning`.

    Emits at most one warning per code. ``short_section`` in particular is aggregated —
    a record can easily have four odd-length sections, and four identical banners is
    noise, not information — and is scoped to :data:`_REPEATED_LABELS`; see that constant
    for why an odd-length intro is not worth telling anyone about.
    """
    warnings: list[AnalysisWarning] = []

    if beatgrid.is_drifting:
        blocking = beatgrid.drift_bpm >= _DRIFT_BLOCKING_BPM
        warnings.append(
            AnalysisWarning(
                code="tempo_drift",
                message=(
                    f"Tempo drifts {beatgrid.drift_bpm:.1f} BPM across this record. "
                    "Live-played drums — a fixed grid will slip about half a beat by the "
                    "last chorus, so looped bars won't line up."
                ),
                severity="error" if blocking else "warn",
                suggested_fallback=(
                    "Render anyway with per-section grids, or skip this one."
                    if blocking
                    else "MixStem will keep the loops short so the slip stays under a beat."
                ),
            )
        )

    if beatgrid.bpm <= 0 or beatgrid.bar_count < 2:
        warnings.append(
            AnalysisWarning(
                code="low_confidence",
                message=(
                    "No usable beat grid was found in this file — it may be silent, "
                    "spoken word, or too short to analyse."
                ),
                severity="error",
                suggested_fallback="Set the tempo and downbeat by hand in TUNE, or skip this track.",
            )
        )
    elif beatgrid.confidence < _LOW_CONFIDENCE:
        warnings.append(
            AnalysisWarning(
                code="low_confidence",
                message=(
                    f"Beat grid confidence is {beatgrid.confidence:.0%} — the tempo reads "
                    f"{beatgrid.bpm:.1f} BPM but the downbeat is ambiguous."
                ),
                severity="warn",
                suggested_fallback=(
                    "Audition the intro before you commit; nudge the downbeat in TUNE if it "
                    "starts on the wrong beat."
                ),
            )
        )

    odd = [s for s in sections if not s.is_phrase_aligned and s.label in _REPEATED_LABELS]
    if odd:
        worst = min(odd, key=lambda s: s.length_bars)
        extra = len(odd) - 1
        tail = f" ({extra} other section{'s' if extra != 1 else ''} too.)" if extra else ""
        warnings.append(
            AnalysisWarning(
                code="short_section",
                message=(
                    f"{worst.label.capitalize()} at bar {worst.start_bar} is "
                    f"{worst.length_bars} bars, not a multiple of 4.{tail} "
                    "Doubling it lands the next section off-phrase."
                ),
                severity="warn",
                suggested_fallback=(
                    "MixStem will shorten the generated block so the following section still "
                    "starts on a phrase boundary."
                ),
            )
        )

    return warnings


# ─────────────────────────────────────────────────────────────────────────────
# ReadySet reuse
# ─────────────────────────────────────────────────────────────────────────────


def readyset_cached_analysis(path: Path) -> AnalysisResult | None:
    """Return a previously computed analysis from ReadySet's database, if there is one.

    Mockup §2 shows analysis steps marked *reused* when ReadySet has already processed the
    track, which saves the most expensive non-Demucs stage in the pipeline.

    Today this always returns ``None``: ``readyset.db`` does not exist on any machine yet
    (``mixstem.config.readyset_db_path()`` returns ``None``), so there is no schema to read
    and nothing to reuse. This function is the single, documented place that changes when
    ReadySet ships — it deliberately does not fabricate an analysis, and callers treat
    ``None`` as "no cache, do the work".
    """
    try:
        from .. import config

        db_path = config.readyset_db_path()
    except Exception:
        log.debug("could not resolve the ReadySet database path", exc_info=True)
        return None
    if db_path is None:
        return None
    log.info(
        "ReadySet database found at %s but MixStem does not read its schema yet; "
        "analysing %s from scratch",
        db_path,
        Path(path).name,
    )
    return None


# ─────────────────────────────────────────────────────────────────────────────
# The Analyzer
# ─────────────────────────────────────────────────────────────────────────────


class LibrosaAnalyzer:
    """Default :class:`~mixstem.contracts.Analyzer` — librosa beat grid + Laplacian sections.

    Stateless and cheap to construct; one instance can serve the whole job queue. The heavy
    imports (librosa, scipy) happen inside the analysis functions, so constructing an
    analyser costs nothing.

    Args:
        sample_rate: Analysis rate. Lower is faster and, above ~16 kHz, indistinguishable.
        hop_length: STFT hop for every feature.
        phrase_pull: Allow the 1-bar phrase correction on section boundaries.
        min_section_bars: Shortest section the detector may emit.
        use_readyset: Consult ReadySet's cache before analysing. See
            :func:`readyset_cached_analysis`.
    """

    def __init__(
        self,
        *,
        sample_rate: int = ANALYSIS_SR,
        hop_length: int = HOP_LENGTH,
        phrase_pull: bool = True,
        min_section_bars: int = MIN_SECTION_BARS,
        use_readyset: bool = True,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
        if hop_length <= 0:
            raise ValueError(f"hop_length must be > 0, got {hop_length}")
        self.sample_rate = int(sample_rate)
        self.hop_length = int(hop_length)
        self.phrase_pull = bool(phrase_pull)
        self.min_section_bars = int(min_section_bars)
        self.use_readyset = bool(use_readyset)

    def __repr__(self) -> str:
        return (
            f"LibrosaAnalyzer(sample_rate={self.sample_rate}, hop_length={self.hop_length}, "
            f"phrase_pull={self.phrase_pull})"
        )

    def analyze(
        self, path: Path, *, progress: ProgressCallback | None = None
    ) -> AnalysisResult:
        """Analyse ``path``: tempo, bar grid, sections and warnings.

        Decodes the file exactly once, mono at ``self.sample_rate``, and passes that array
        to every stage.

        Musically difficult records return a degraded result plus warnings, per the
        ``Analyzer`` protocol. Only genuine I/O and decode failures raise.

        Raises:
            mixstem.audio.io.DecodeError: the file is missing, empty or undecodable.
        """
        source = Path(path)
        _emit(progress, 0.01, f"Reading {source.name}")

        if self.use_readyset:
            cached = readyset_cached_analysis(source)
            if cached is not None:
                _emit(progress, 1.0, "Reused ReadySet analysis")
                return cached

        try:
            probe_result = aio.probe(source)
        except aio.AudioIOError:
            raise
        track: TrackInfo = aio.track_info(source, probe_result=probe_result)

        buffer = aio.load_audio(source, sample_rate=self.sample_rate, mono=True)
        if buffer.is_empty:
            raise aio.DecodeError(f"{source.name} decoded to zero samples")
        mono = buffer.mono_samples()
        # The decoded length is authoritative; a VBR mp3 header can be seconds out and the
        # arrangement math must agree with the samples the renderer will actually read.
        track.duration_sec = float(buffer.duration_sec)

        _emit(progress, 0.10, "Finding the beat grid")
        beatgrid = estimate_beatgrid(
            mono,
            self.sample_rate,
            hop_length=self.hop_length,
            progress=lambda f, m: _emit(progress, 0.10 + 0.45 * f, m),
        )

        _emit(progress, 0.55, "Mapping the arrangement")
        try:
            sections = detect_sections(
                mono,
                self.sample_rate,
                beatgrid,
                hop_length=self.hop_length,
                min_section_bars=self.min_section_bars,
                phrase_pull=self.phrase_pull,
                progress=lambda f, m: _emit(progress, 0.55 + 0.40 * f, m),
            )
        except Exception:
            # Segmentation is the most failure-prone stage and the least essential: an
            # Intro Only render needs a grid, not a section map. Degrade loudly.
            log.warning("section detection failed for %s", source.name, exc_info=True)
            sections = _single_section_map(beatgrid, beatgrid.bar_count)

        warnings = build_warnings(beatgrid, sections)
        _emit(
            progress,
            1.0,
            f"{beatgrid.bpm:.1f} BPM · {len(sections)} sections · {len(warnings)} note(s)",
        )
        return AnalysisResult(
            track=track, beatgrid=beatgrid, sections=sections, warnings=warnings
        )


_DEFAULT: LibrosaAnalyzer | None = None


def default_analyzer() -> LibrosaAnalyzer:
    """The process-wide default analyser instance."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = LibrosaAnalyzer()
    return _DEFAULT


def analyze(path: Path | str, *, progress: ProgressCallback | None = None) -> AnalysisResult:
    """Convenience wrapper over :meth:`LibrosaAnalyzer.analyze` using the default analyser."""
    return default_analyzer().analyze(Path(path), progress=progress)


def analyzer_for(settings: Any, *, defer_allin1: bool = False) -> Any:
    """Return the :class:`~mixstem.contracts.Analyzer` the settings select.

    ``section_detector`` chooses the section source: ``"librosa"`` returns the built-in
    :class:`LibrosaAnalyzer`; ``"allin1"`` / ``"hybrid"`` return an
    :class:`~mixstem.audio.allin1_sections.AllInOneAnalyzer` in that mode (librosa grid +
    allin1 sections, with a graceful librosa fallback when the allin1 sidecar is
    unavailable). The sidecar interpreter/script come from
    :meth:`config.Settings.resolved_allin1_python` /
    :meth:`~config.Settings.resolved_allin1_sidecar_script` (frozen bundle in production,
    dev proto venv otherwise). The allin1 import is deferred so the librosa path never pays
    for it and an environment without the sidecar module still imports this module cleanly.

    Args:
        settings: The active :class:`config.Settings` (or any object with a
            ``section_detector`` attribute; the path-resolution methods are used when
            present, else the analyzer's own defaults apply).
        defer_allin1: When True the analyzer runs the librosa grid only and leaves the
            allin1 section pass to the caller via
            :meth:`~mixstem.audio.allin1_sections.AllInOneAnalyzer.sections_with_stems`, so
            allin1 can reuse MixStem's already-separated stems instead of running Demucs a
            second time. The job pipeline sets this; a one-shot ``analyze`` caller leaves it
            False and allin1 self-separates as before.

    Any unrecognised value degrades to the librosa analyser — a bad setting must not break
    analysis.
    """
    detector = getattr(settings, "section_detector", "librosa")
    if detector in ("allin1", "hybrid"):
        try:
            from .allin1_sections import AllInOneAnalyzer

            kwargs: dict[str, Any] = {"mode": detector, "defer_to_stems": defer_allin1}
            if hasattr(settings, "resolved_allin1_python"):
                kwargs["python"] = settings.resolved_allin1_python()
            if hasattr(settings, "resolved_allin1_sidecar_script"):
                kwargs["script"] = settings.resolved_allin1_sidecar_script()
            return AllInOneAnalyzer(**kwargs)
        except Exception:  # noqa: BLE001 — fall back rather than fail to analyse
            log.warning(
                "could not construct the allin1 analyzer (%r); using librosa",
                detector,
                exc_info=True,
            )
    return default_analyzer()
