"""Splice, crossfade, normalise and write the finished edit — the `Renderer` protocol.

Consumes a :class:`~mixstem.contracts.RenderRequest` (plan + stems + tuning) and returns a
:class:`~mixstem.contracts.RenderResult` with measured duration, peak, LUFS and a
:class:`~mixstem.contracts.SplicePoint` for every seam. Writes atomically: temp file
beside the destination, moved into place on success.

Design notes — the four things that make or break an extended mix
-----------------------------------------------------------------

**1. Integer sample math, anchored to bar zero.** Every block boundary is
``round(bar * seconds_per_bar * sample_rate)`` computed from the *absolute* bar index, not
by accumulating a per-block increment. Anchored rounding bounds the error at half a sample
anywhere in the timeline; accumulating a rounded per-bar step would drift by tens of
milliseconds across the 192 bars of a Wedding Extended and the outro would sit audibly
behind the grid. Because block lengths are computed as the *difference* of two anchored
boundaries, blocks tile the output with no gaps and no overlaps.

**2. Equal-power crossfades, placed before the bar line.** Seams use the ``cos``/``sin``
law rather than a linear ramp: linear fades sum to half the power at the midpoint for
uncorrelated material, an audible -3 dB dip on every seam in the arrangement. The fade
happens in the window *ending* at the bar line, against pre-roll audio read from
immediately before the incoming block's source start. That way the incoming block is at
unity gain exactly on the downbeat and its kick transient is never scooped by a rising
fade.

**3. Transient nudging.** A beatgrid is a model; the record is the truth. Before each seam
the incoming block's source anchor is moved to the nearest drum transient inside a ±12 ms
window, so kicks land on kicks. The size of that correction *is* the honest quality
measure for the seam and is reported as ``SplicePoint.drift_ms``.

**4. One mix bus, per-stem gain applied at read time.** Stems are gained and summed per
block, so peak memory is one output-length buffer plus one block-length buffer rather than
four full-length stem buses. The vocal stem is the exception: it is inspected and faded
independently *before* it is summed into the block, which is how the "vocal tail at seam"
case is caught and fixed.

What this module deliberately does not do
-----------------------------------------
No time-stretching, no pitch-shifting, no tempo mapping. If ``Beatgrid.is_drifting`` the
analysis layer has already raised ``tempo_drift``; the renderer honours the fixed grid it
was given and says so in the render log rather than quietly warping the record.
"""

from __future__ import annotations

import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import soundfile as sf

from mixstem.contracts import (
    STEM_NAMES,
    AnalysisWarning,
    ArrangementPlan,
    Beatgrid,
    Block,
    CustomSectionSpec,
    LoopCandidate,
    ProgressCallback,
    ReDrumSpec,
    RenderRequest,
    RenderResult,
    SpliceConfidence,
    SplicePoint,
    StemName,
    StemSet,
)

from .drumkit import note_to_hz
from .pitch import pitch_shift
from .sequencer import render_pattern

log = logging.getLogger(__name__)

# Optional at import time so a partially-provisioned environment still lets the web layer
# boot and report the problem, instead of failing at `import mixstem.web.app`.
try:  # pragma: no cover - only exercised where scipy is absent
    from scipy.signal import resample_poly as _resample_poly
except Exception:  # noqa: BLE001 - any import failure means "no scipy"
    _resample_poly = None  # type: ignore[assignment]

try:  # pragma: no cover - only exercised where pyloudnorm is absent
    import pyloudnorm as _pyln
except Exception:  # noqa: BLE001
    _pyln = None  # type: ignore[assignment]


__all__ = [
    "RenderError",
    "StemRenderer",
    "render_custom_section",
    "output_bar_sample",
    "output_bar_span",
    "equal_power_curves",
    "level_to_gain",
    "gain_to_db",
    "db_to_gain",
    "fill_interval_cycles",
    "true_peak_dbfs",
    "measure_loudness",
    "peak_safe",
    "TRANSIENT_SEARCH_MS",
    "DRIFT_GOOD_MS",
    "DRIFT_WARN_MS",
    "FADE_TAIL_BARS",
    "TRUE_PEAK_CEILING_DBTP",
    "DEAD_AIR_GUARD_ENABLED",
    "DEAD_AIR_SILENCE_FLOOR_DBFS",
    "DEAD_AIR_MIN_GAP_SEC",
]


# ─────────────────────────────────────────────────────────────────────────────
# Tuning constants
# ─────────────────────────────────────────────────────────────────────────────

#: How far either side of a nominal bar line to hunt for the real drum transient.
#: 12 ms is a little over half a 32nd note at 120 BPM — wide enough to catch a lazily
#: quantised kick, far too narrow to ever lock onto the *neighbouring* beat.
TRANSIENT_SEARCH_MS: float = 12.0

#: Sub-millisecond correction: the grid was already right, nothing to worry about.
DRIFT_GOOD_MS: float = 1.0

#: Up to ~5 ms reads as a very slight flam on a close-mic'd kick. Past it, the seam smears.
DRIFT_WARN_MS: float = 5.0

#: Window inspected on the outgoing side of a seam for a hanging vocal.
VOCAL_TAIL_WINDOW_MS: float = 200.0

#: Level above which a vocal in that window counts as "still singing". Taken from the noise
#: floor of Demucs' vocal stem: separation leakage sits well under -50 dBFS, an actual
#: sustained word sits above -40.
VOCAL_TAIL_FLOOR_DBFS: float = -42.0

#: Length of the vocal-only fade applied when a tail is detected. Long enough to sound like
#: a decision, short enough not to eat the preceding word.
VOCAL_TAIL_FADE_MS: float = 160.0

#: ``fade="out"`` fades over the LAST 8 bars of the block, not the whole block — this is
#: exactly what the "fades over last 8" copy on the preset cards refers to.
FADE_TAIL_BARS: int = 8

#: Output ceiling. -1 dBTP leaves headroom for the inter-sample peaks an MP3 or AAC
#: transcode introduces downstream, and for Serato's own gain staging.
TRUE_PEAK_CEILING_DBTP: float = -1.0

#: Crossfade used at internal seams (loop repeat points, fill substitutions) when the
#: user's splice crossfade is very short. A loop point needs a couple of milliseconds even
#: when the block seams themselves are butt-joined.
MIN_INTERNAL_CROSSFADE_MS: float = 4.0

#: Guard fade applied where a read ran off the end of a stem and had to be zero-padded.
_PAD_FADE_SAMPLES: int = 64

#: Upper bound on the bar scan for drum-fill detection. Keeps a pathological beatgrid
#: (thousands of "bars" out of a confused tracker) from turning fill detection into a hang.
_MAX_FILL_SCAN_BARS: int = 512


# ─────────────────────────────────────────────────────────────────────────────
# "No dead air" silence guard
# ─────────────────────────────────────────────────────────────────────────────
#
# The renderer tiles blocks with no *structural* gaps, but a block can still carry a
# near-silent *region* of content: a vocal-led bar where the band drops out, a breakdown,
# a quiet pickup. Muting the vocal there (an ``InstrumentalOf`` of a chorus, say) leaves an
# audible hole — "Unwritten"'s Hook Outro drops the band under the vocal for a bar, so with
# vocals muted the instrumental there is dead air. The existing ``any_material`` check only
# catches blocks where every stem is at zero *level*; it cannot see silent *audio*. This
# final-stage pass scans the assembled bus for those holes and backfills them with the
# arrangement's own drum loop so no internal dead air ever survives.

#: Master switch for the dead-air guard. A module constant (and a Settings flag can be
#: threaded to it) so a render can opt out for debugging without touching the code path.
DEAD_AIR_GUARD_ENABLED: bool = True

#: RMS below which the mix counts as "silent" for gap detection. -45 dBFS sits well under
#: any real musical content (even a quiet pad or a sparse breakdown clears it) but comfortably
#: above the separation/quantisation noise floor a "vocals muted, band dropped out" bar leaves
#: behind. Matched to the ``silencedetect=noise=-45dB`` we validate the fix with.
DEAD_AIR_SILENCE_FLOOR_DBFS: float = -45.0

#: Minimum continuous silence that counts as a gap worth filling. Shorter dips — a
#: syncopated rest, the micro-duck of a vocal-tail fade, a butt-join between percussive
#: hits — are musical and must be left alone. 0.35 s is roughly a half-note at 90 BPM:
#: long enough that a listener registers "the track stopped", short enough to catch a
#: one-bar hole before it reads as a mistake.
DEAD_AIR_MIN_GAP_SEC: float = 0.35

#: Window for the centred moving-RMS envelope used to detect gaps. Long enough to average
#: over one drum hit's decay (so a gap between two kicks does not read as silence), short
#: enough to resolve the edges of a real ~0.3 s hole.
DEAD_AIR_RMS_WINDOW_MS: float = 30.0

#: Hop between envelope evaluations. The envelope is sampled on this grid rather than per
#: sample so scanning an 8-minute bus is a handful of vectorised array ops, not a loop.
DEAD_AIR_HOP_MS: float = 5.0

#: Crossfade used to blend a backfilled drum loop into the (near-silent) edges of a gap.
#: The gap edges are already below the silence floor, so a short raised-cosine head/tail on
#: the fill is equivalent to an equal-power crossfade against silence and cannot click.
DEAD_AIR_FILL_XFADE_MS: float = 12.0

#: How far the backfilled drum loop may be attenuated to sit under the surrounding mix. The
#: fill is placed at unity (its own recorded level) and only ever pulled *down* toward the
#: energy of the bar preceding the gap — never boosted, so it fills the hole without ever
#: jumping out of the arrangement. Floored here so the fill is always audible: the whole
#: point is that dead air is never acceptable.
DEAD_AIR_FILL_MAX_ATTEN_DB: float = -12.0

# ── selectable runway fill modes ──────────────────────────────────────────────
#
# The general guard above fills any internal hole ≥ ``DEAD_AIR_MIN_GAP_SEC`` (0.35 s)
# anywhere in the edit. The intro/outro RUNWAY is held to a tighter standard because it is
# the part a DJ beat-matches against: a sparse half-time record (P.I.M.P., Candy Shop) whose
# separated drums have real digital silence leaves ~0.7 s holes in its runway that must be
# closed. Two selectable strategies close them (``RenderRequest.dead_air_fill``):
#
#   "loop" — rebuild a continuous groove from the track's OWN drums. The arrangement's drum
#            loop is densified (phase-offset copies of its densest bar overlaid on itself) so
#            its own silent stretches are covered, then tiled into the hole. All original
#            audio, no synthesis. May not fully close a *very* sparse stem — reported honestly.
#   "808"  — fill the hole with a beat-aligned synthesized kick pattern from the re-drum
#            engine (kick on the grid + a fine hat shimmer so the beat literally never stops),
#            levelled under the surrounding mix. Closes any hole regardless of how sparse the
#            record's own drums are.
#   "off"  — no fill at all.

#: Minimum hole (seconds) the runway fill acts on. Tighter than the body's 0.35 s because the
#: acceptance target is "no dropout > 0.2 s in the runway"; 0.18 s leaves margin under 0.2 s
#: while still ignoring a syncopated inter-hit rest.
DEAD_AIR_RUNWAY_MIN_GAP_SEC: float = 0.18

#: 808 mode: the largest inter-onset interval the synthesized fill may leave. Kept below the
#: 0.1 s verification window so every window across a filled hole contains at least one hit —
#: the hat subdivision is chosen per-tempo from this so a slow (half-time) record still gets
#: an unbroken shimmer rather than gaps between quarter-note kicks.
DEAD_AIR_808_MAX_IOI_SEC: float = 0.11


class RenderError(RuntimeError):
    """The render cannot proceed, and no output file was written.

    Raised only for conditions that would otherwise produce a *lying* artefact — a plan
    with no tempo, a block MixStem has no source material for, a stem set with nothing on
    disk. Musical difficulties (no detectable fill, one unavailable stem in a four-stem
    block) degrade with an :class:`~mixstem.contracts.AnalysisWarning` instead.
    """


# ─────────────────────────────────────────────────────────────────────────────
# Pure helpers — public because the tests and the TUNE helper text both use them
# ─────────────────────────────────────────────────────────────────────────────


def output_bar_sample(bar: int, seconds_per_bar: float, sample_rate: int) -> int:
    """Absolute sample offset of the start of output ``bar``.

    Anchored to bar 0 and rounded exactly once, so the error at *any* bar is at most half
    a sample and never accumulates. Callers must derive block lengths as the difference of
    two of these, never by summing a per-bar constant.
    """
    if seconds_per_bar <= 0 or sample_rate <= 0:
        return 0
    return int(round(float(bar) * float(seconds_per_bar) * float(sample_rate)))


def output_bar_span(
    start_bar: int, end_bar: int, seconds_per_bar: float, sample_rate: int
) -> int:
    """Length in samples of output bars ``[start_bar, end_bar)``.

    Always non-negative, and telescoping: the spans of consecutive bar ranges sum exactly
    to the span of their union. That property is what guarantees the blocks tile the
    output with no gap and no overlap.
    """
    a = output_bar_sample(start_bar, seconds_per_bar, sample_rate)
    b = output_bar_sample(end_bar, seconds_per_bar, sample_rate)
    return max(0, b - a)


def equal_power_curves(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(fade_out, fade_in)`` equal-power curves of length ``n``.

    ``fade_out[i]**2 + fade_in[i]**2 == 1`` at every index, so for uncorrelated material
    the summed power — and therefore the perceived loudness — is flat across the seam. A
    linear pair sums to 0.5 of the power at the midpoint: an audible -3 dB dip on every
    single splice in the arrangement.

    Sampled at bin centres (``(i + 0.5) / n``) so the pair is symmetric and neither end of
    the window sits at exactly full or exactly zero gain — a hard 0 at the first sample
    would put a discontinuity precisely where the fade exists to hide one.
    """
    if n <= 0:
        empty = np.zeros(0, dtype=np.float32)
        return empty, empty.copy()
    t = (np.arange(n, dtype=np.float64) + 0.5) / float(n)
    fade_out = np.cos(t * (math.pi / 2.0)).astype(np.float32)
    fade_in = np.sin(t * (math.pi / 2.0)).astype(np.float32)
    return fade_out, fade_in


def level_to_gain(level: float) -> float:
    """Convert a :attr:`Block.stem_levels` entry to a linear amplitude multiplier.

    ``Block.stem_levels`` is an **amplitude ratio**, not a fader position. That is the
    mapping the contract asks for: the atmosphere block's "other stem at -6 dB" is
    ``0.5``, and ``20*log10(0.5) == -6.02 dB``. Routing it through a fader taper (0..1
    mapped across, say, -60..0 dB) would put 0.5 at -30 dB and bury the atmosphere layer
    under the drums.

    This exists as a named function rather than an inline multiply so the interpretation
    is stated in exactly one place and the dB relationship is testable. It also clamps:
    a builder bug must not be able to blow the mix bus apart.
    """
    lvl = float(level)
    if not math.isfinite(lvl) or lvl <= 0.0:
        return 0.0
    return min(lvl, 4.0)


def gain_to_db(gain: float) -> float:
    """Linear amplitude to dB. Returns ``-inf`` for silence."""
    g = float(gain)
    if g <= 0.0:
        return float("-inf")
    return 20.0 * math.log10(g)


def db_to_gain(db: float) -> float:
    """dB to linear amplitude."""
    return float(10.0 ** (float(db) / 20.0))


def fill_interval_cycles(loop_variation: float) -> int | None:
    """How many loop cycles between stitched-in drum fills, or ``None`` for "never".

    The TUNE slider reads "fill every 8" at its default 0.62 position with a 4-bar cycle,
    so the mapping is ``round(1 / variation)`` cycles: 0.62 -> every 2 cycles -> every 8
    bars. 1.0 puts a fill in every cycle; 0.0 disables variation entirely (perfectly
    consistent and robotic — a legitimate choice for a pure tool mix).
    """
    v = float(loop_variation)
    if not math.isfinite(v) or v <= 0.0:
        return None
    v = min(v, 1.0)
    return max(1, int(round(1.0 / v)))


def true_peak_dbfs(x: np.ndarray, sample_rate: int, oversample: int = 4) -> float | None:
    """Approximate ITU-R BS.1770 true peak of ``x`` in dBTP, or ``None`` for silence.

    Sample peak understates reality: a waveform can pass between two samples at 0.9 and
    still reconstruct above full scale in a DAC or an MP3 decoder. 4x polyphase
    oversampling is the standard cheap approximation. Processed in ~10 s chunks so an
    8-minute stereo render never allocates a 700 MB intermediate.

    Falls back to the sample peak when scipy is unavailable — the caller notes that in the
    render log rather than silently passing it off as a true-peak measurement.
    """
    if x.size == 0:
        return None
    peak = 0.0
    if _resample_poly is None or oversample <= 1:
        peak = float(np.max(np.abs(x)))
    else:
        chunk = max(1, int(sample_rate) * 10)
        overlap = 64  # the polyphase filter needs context or chunk edges under-read
        n = x.shape[0]
        pos = 0
        while pos < n:
            a = max(0, pos - overlap)
            b = min(n, pos + chunk + overlap)
            try:
                up = _resample_poly(x[a:b], oversample, 1, axis=0)
            except Exception:  # noqa: BLE001 - degrade to sample peak for this chunk
                up = x[a:b]
            peak = max(peak, float(np.max(np.abs(up))))
            pos += chunk
    if peak <= 0.0:
        return None
    return 20.0 * math.log10(peak)


def measure_loudness(x: np.ndarray, sample_rate: int) -> float | None:
    """Integrated loudness of ``x`` in LUFS, or ``None`` when it cannot be measured.

    ``None`` rather than a plausible-looking number when pyloudnorm is absent, the buffer
    is shorter than the 400 ms gating block, or the material is silent. The queue screen
    reports real numbers and a lying meter is worse than no meter.
    """
    if _pyln is None:
        return None
    if x.size == 0 or sample_rate <= 0:
        return None
    if x.shape[0] < int(0.4 * sample_rate) + 1:
        return None
    if float(np.max(np.abs(x))) <= 0.0:
        return None
    try:
        meter = _pyln.Meter(int(sample_rate))
        value = float(meter.integrated_loudness(np.asarray(x, dtype=np.float64)))
    except Exception as exc:  # noqa: BLE001 - measurement must never fail a render
        log.warning("loudness measurement failed: %s", exc)
        return None
    if not math.isfinite(value):
        return None
    return value


def peak_safe(
    buf: np.ndarray,
    sample_rate: int,
    *,
    ceiling_dbtp: float = TRUE_PEAK_CEILING_DBTP,
) -> tuple[np.ndarray, float]:
    """Pull ``buf`` down by a single scalar so its true peak sits at/under ``ceiling_dbtp``.

    WHY: :func:`render_custom_section` returns an *un-normalised* section buffer — summing
    several kept stems at unity (drums + bass + vocals + guitar + piano, each at 0 dB) can
    peak well above full scale (measured ~+2.8 dBFS on a dense chorus). The final
    arrangement render tames that in its master stage (:meth:`StemRenderer._normalise`),
    but a *preview* clip is written straight to 16-bit PCM, where anything over ±1.0 hard
    clips and the audition sounds distorted — misrepresenting the balance the DJ is dialling
    in. A single-scalar gain (not a per-sample clip) is used deliberately so the relative
    level of every kept stem is preserved: the preview gets quieter, never crunchy.

    Returns ``(buffer, trim_db)`` — ``trim_db`` is ``0.0`` when no pull-back was needed (the
    input array is returned untouched in that case), otherwise the negative dB applied.
    """
    arr = np.asarray(buf)
    if arr.size == 0:
        return buf, 0.0
    peak = true_peak_dbfs(arr, sample_rate)
    if peak is None or peak <= ceiling_dbtp:
        return buf, 0.0
    trim = float(ceiling_dbtp) - float(peak)
    out = np.asarray(arr, dtype=np.float32) * np.float32(db_to_gain(trim))
    return out, trim


# ─────────────────────────────────────────────────────────────────────────────
# Internal buffer primitives
# ─────────────────────────────────────────────────────────────────────────────


def _gather(x: np.ndarray, start: int, length: int) -> np.ndarray:
    """Read exactly ``length`` frames from ``x`` beginning at ``start``.

    Out-of-range reads are zero-padded with a short taper at the boundary: a hard edge
    into silence is a click, and reads that run a sample or two past the end of a stem are
    normal (the last bar of a record rarely ends on an exact sample boundary).
    """
    channels = x.shape[1] if x.ndim > 1 else 1
    out = np.zeros((max(0, length), channels), dtype=np.float32)
    if length <= 0 or x.size == 0:
        return out
    n = x.shape[0]
    src_a = max(0, start)
    src_b = min(n, start + length)
    if src_b <= src_a:
        return out
    dst_a = src_a - start
    dst_b = dst_a + (src_b - src_a)
    out[dst_a:dst_b] = x[src_a:src_b]
    if dst_a > 0:
        k = min(_PAD_FADE_SAMPLES, dst_b - dst_a)
        if k > 0:
            out[dst_a : dst_a + k] *= np.linspace(0.0, 1.0, k, dtype=np.float32)[:, None]
    if dst_b < length:
        k = min(_PAD_FADE_SAMPLES, dst_b - dst_a)
        if k > 0:
            out[dst_b - k : dst_b] *= np.linspace(1.0, 0.0, k, dtype=np.float32)[:, None]
    return out


def _splice_into(
    buf: np.ndarray, at: int, body: np.ndarray, pre: np.ndarray | None
) -> None:
    """Write ``body`` at sample ``at``, equal-power crossfading ``pre`` into the run-up.

    ``pre`` is the incoming material's own pre-roll — the ``len(pre)`` frames that
    immediately precede ``body`` in the source. It is faded up across ``[at-len(pre), at)``
    while whatever is already in the buffer there is faded down, so the incoming block
    reaches unity gain exactly on the bar line at ``at``.

    ``body`` is *assigned*, not accumulated: callers fill strictly left-to-right, so the
    body region is always untouched. The crossfade window is the only place where two
    pieces of audio ever coexist, which is what keeps the seam arithmetic auditable.
    """
    if body.size == 0:
        return
    total = buf.shape[0]
    end = min(total, at + body.shape[0])
    a_body = max(at, 0)
    if end > a_body:
        buf[a_body:end] = body[a_body - at : end - at]

    if pre is None or pre.shape[0] <= 0 or at <= 0:
        return
    xf = pre.shape[0]
    a = max(0, at - xf)
    n = min(at, total) - a
    if n <= 0:
        return
    fade_out, fade_in = equal_power_curves(n)
    buf[a : a + n] = buf[a : a + n] * fade_out[:, None] + pre[xf - n :] * fade_in[:, None]


def _apply_tail_fade(chunk: np.ndarray, length: int) -> None:
    """Cosine-taper the last ``length`` frames of ``chunk`` down to silence, in place.

    Raised cosine rather than linear: a linear fade to zero on a sustained note has an
    audible corner at the top of the ramp, and a DJ outro is one of the very few places in
    this pipeline where the fade itself is meant to be heard as musical.
    """
    n = min(int(length), chunk.shape[0])
    if n <= 0:
        return
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)
    env = (0.5 * (1.0 + np.cos(math.pi * t))).astype(np.float32)
    chunk[-n:] *= env[:, None]


def _apply_head_fade(chunk: np.ndarray, length: int) -> None:
    """Cosine-taper the first ``length`` frames of ``chunk`` up from silence, in place."""
    n = min(int(length), chunk.shape[0])
    if n <= 0:
        return
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)
    env = (0.5 * (1.0 - np.cos(math.pi * t))).astype(np.float32)
    chunk[:n] *= env[:, None]


def _apply_stem_pitch(ctx: "_Ctx", semitones: float, out: np.ndarray) -> np.ndarray:
    """Pitch-shift one assembled stem buffer, time-preserving, or return it untouched.

    Delegates to :func:`mixstem.audio.pitch.pitch_shift`, which keeps the frame count
    exactly (so the block stays sample-locked to the grid) and is a genuine no-op for a
    zero shift. Kept here as a one-line seam so the renderer's mix loop reads cleanly and
    the "0 st costs nothing" guarantee lives in one place.
    """
    if abs(float(semitones)) < 1e-6 or out.size == 0:
        return out
    return pitch_shift(out, ctx.sample_rate, float(semitones))


def _mono(x: np.ndarray) -> np.ndarray:
    """Channel-averaged float32 view for analysis. Never used for output."""
    if x.ndim == 1:
        return x.astype(np.float32, copy=False)
    if x.shape[1] == 1:
        return x[:, 0].astype(np.float32, copy=False)
    return x.mean(axis=1, dtype=np.float32)


def _rms_dbfs(x: np.ndarray) -> float:
    """RMS of ``x`` in dBFS. ``-inf`` for silence."""
    if x.size == 0:
        return float("-inf")
    value = float(np.sqrt(np.mean(np.square(np.asarray(x, dtype=np.float64)))))
    if value <= 0.0:
        return float("-inf")
    return 20.0 * math.log10(value)


def _find_silent_gaps(
    mono: np.ndarray,
    sample_rate: int,
    *,
    floor_dbfs: float = DEAD_AIR_SILENCE_FLOOR_DBFS,
    min_gap_sec: float = DEAD_AIR_MIN_GAP_SEC,
    window_ms: float = DEAD_AIR_RMS_WINDOW_MS,
    hop_ms: float = DEAD_AIR_HOP_MS,
) -> list[tuple[int, int]]:
    """Sample ranges of ``mono`` that sit below ``floor_dbfs`` for at least ``min_gap_sec``.

    A **centred** moving-RMS envelope — centred so a gap's edges are located symmetrically
    rather than smeared late the way a causal window would place them — evaluated on a hop
    grid (so an 8-minute bus is a few array ops, not a per-sample loop) and thresholded.
    Returns ``[(start, end), …]`` in ascending order; ``end`` is exclusive. Ranges are
    conservative: they span the silent hop centres, so the fill never reaches into the
    audible material on either side.

    RMS in dBFS is ``10·log10(mean_square)``, so the mean-square threshold is
    ``10**(floor_dbfs/10)`` — no per-window ``sqrt`` needed.
    """
    n = int(mono.shape[0])
    if n == 0 or sample_rate <= 0:
        return []
    w = max(1, int(round(window_ms * sample_rate / 1000.0)))
    hop = max(1, int(round(hop_ms * sample_rate / 1000.0)))

    sq = np.square(np.asarray(mono, dtype=np.float64))
    cs = np.concatenate(([0.0], np.cumsum(sq)))
    centres = np.arange(0, n, hop, dtype=np.int64)
    lo = np.clip(centres - w // 2, 0, n)
    hi = np.clip(centres + (w - w // 2), 0, n)
    counts = np.maximum(1, hi - lo)
    mean_sq = (cs[hi] - cs[lo]) / counts
    thresh = 10.0 ** (float(floor_dbfs) / 10.0)
    below = mean_sq < thresh
    if not below.any():
        return []

    min_len = int(round(float(min_gap_sec) * sample_rate))
    gaps: list[tuple[int, int]] = []
    i = 0
    m = below.shape[0]
    while i < m:
        if not below[i]:
            i += 1
            continue
        j = i
        while j < m and below[j]:
            j += 1
        start = int(centres[i])
        # End at the last silent centre (exclusive-ish), clamped to the buffer. Using the
        # centre rather than centre+hop keeps the range inside the measured-silent span.
        end = int(centres[j - 1]) if j - 1 < m else n
        end = min(max(end, start), n)
        if end - start >= min_len:
            gaps.append((start, end))
        i = j
    return gaps


_REPEAT_RE = re.compile(r"(?:[x×])\s*(\d+)\s*$", re.IGNORECASE)


def _repeat_hint(name: str) -> int:
    """Number of repeats implied by a block name like ``"Breakdown ×2"``.

    WHY this exists: ``Block`` carries ``loop_from`` for loops built off a
    :class:`LoopCandidate`, but a *doubled section* (the bridge played twice) is a
    generated block with only ``src_start_bar`` — and nothing in the contract states how
    long the repeated span is. The builder's own display name does, and "×2" is the
    convention the mockup uses. Absent a hint the block is treated as one contiguous span,
    which is the right reading for the instrumental tail.
    """
    m = _REPEAT_RE.search(name or "")
    if not m:
        return 1
    try:
        n = int(m.group(1))
    except ValueError:  # pragma: no cover - the regex guarantees digits
        return 1
    return n if 1 <= n <= 16 else 1


def _key_root_note(key: str | None) -> str | None:
    """The root note name in a musical-key string, for tuning the 808 to the track.

    Reads only the pitch class — ``"F"``, ``"F#m"``, ``"Fmin"`` all yield the note the sub
    should sit on; the major/minor mode is irrelevant to a single root. Returns ``None`` for
    anything not spelled as a note (an empty key, or a Camelot code like ``"8A"``), which
    lets the caller fall back to the kit's default root rather than mis-tuning.
    """
    if not key:
        return None
    k = key.strip()
    if not k or k[0].upper() not in "ABCDEFG":
        return None
    note = k[0].upper()
    if len(k) > 1 and k[1] in "#b♯♭":
        note += "#" if k[1] in "#♯" else "b"
    return note


# ─────────────────────────────────────────────────────────────────────────────
# Render state
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(slots=True)
class _Seam:
    """Everything learned about one block boundary, assembled from both sides of it.

    The incoming side contributes the transient drift; the outgoing side contributes the
    vocal-tail verdict. They are recorded on different iterations of the block loop, which
    is why this exists as a mutable staging record rather than a ``SplicePoint``.
    """

    index: int
    from_block: str
    to_block: str
    at_bar: int
    at_sample: int
    drift_ms: float = 0.0
    vocal_tail: bool = False
    continuous: bool = False
    transient_found: bool = True
    crossfade_samples: int = 0


@dataclass(slots=True)
class _Ctx:
    """Per-render state. Built once, in :meth:`StemRenderer.render`."""

    sample_rate: int
    channels: int
    seconds_per_bar: float
    beatgrid: Beatgrid
    stems: dict[StemName, np.ndarray]
    mixdown: np.ndarray | None
    crossfade_samples: int
    internal_crossfade_samples: int
    loop_variation: float
    #: Runway dead-air fill strategy: "loop" (own drums, densified), "808" (synth kick), or
    #: "off". See :class:`~mixstem.contracts.RenderRequest.dead_air_fill`.
    dead_air_fill: str = "off"
    #: Re-drum specs to lay over the edit (empty = none). See :class:`ReDrumSpec`.
    redrum: list[ReDrumSpec] = field(default_factory=list)
    #: The source track's musical key (e.g. "F", "F#m"), used to tune the 808 root when a
    #: re-drum spec does not name its own. ``None`` when analysis found no key.
    track_key: str | None = None
    log_lines: list[str] = field(default_factory=list)
    warnings: list[AnalysisWarning] = field(default_factory=list)
    #: Fill-bar lookup cached by ``(loop_start_bar, loop_length_bars)``.
    fill_cache: dict[tuple[int, int], int | None] = field(default_factory=dict)
    #: Cumulative sums over the drum stem for O(1) windowed-energy queries.
    _drum_flux_cs: np.ndarray | None = None
    _drum_pow_cs: np.ndarray | None = None

    def note(self, line: str) -> None:
        """Append one line to the render log."""
        self.log_lines.append(line)
        log.debug("render: %s", line)

    def warn(self, code: str, message: str, fallback: str) -> None:
        """Record a non-blocking render warning and mirror it into the log."""
        self.warnings.append(
            AnalysisWarning(
                code=code,  # type: ignore[arg-type]
                message=message,
                severity="warn",
                suggested_fallback=fallback,
            )
        )
        self.note(f"WARN [{code}] {message}")

    def source_bar_sample(self, bar: int) -> int:
        """Sample offset in the SOURCE material of the start of ``bar``.

        Uses the real beatgrid — which may be non-uniform — rather than the output's fixed
        ``seconds_per_bar``, because the source is the thing being read.
        """
        return int(round(self.beatgrid.bar_time(bar) * self.sample_rate))

    def out_bar_sample(self, bar: int) -> int:
        """Sample offset in the OUTPUT of the start of ``bar``."""
        return output_bar_sample(bar, self.seconds_per_bar, self.sample_rate)

    def drum_analysis(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Cumulative ``|diff|`` and ``x**2`` sums over the drum stem, built once.

        Cumulative sums turn "energy of an arbitrary window" into two array lookups, which
        is what makes scanning several hundred bars for a drum fill effectively free.
        """
        if self._drum_flux_cs is None:
            drums = self.stems.get("drums")
            if drums is None or drums.size == 0:
                return None, None
            m = _mono(drums).astype(np.float64)
            d = np.abs(np.diff(m, prepend=m[:1]))
            self._drum_flux_cs = np.concatenate(([0.0], np.cumsum(d)))
            self._drum_pow_cs = np.concatenate(([0.0], np.cumsum(np.square(m))))
        return self._drum_flux_cs, self._drum_pow_cs


# ─────────────────────────────────────────────────────────────────────────────
# Runway detection — shared by the drum-bed mapper and the dead-air fill so both agree
# on exactly which blocks form the intro/outro runway.
# ─────────────────────────────────────────────────────────────────────────────


def _is_drum_loop_block(blk: Block) -> bool:
    """Pure Drums Intro/Outro: tiles a clean loop, no source section behind it."""
    return (
        blk.is_generated
        and blk.loop_from is not None
        and blk.src_start_bar is None
        and blk.level("drums") > 0.0
    )


def _is_runway_instrumental(blk: Block) -> bool:
    """Hook Intro/Outro, Instr. Tail: beat + melody, vocals muted, drums lifted from a
    source section. A pitched/oddly-levelled block is a hand-built custom section (the only
    thing that sets pitch) — leave those to the author."""
    if not (
        blk.is_generated
        and blk.src_start_bar is not None
        and blk.level("drums") > 0.0
        and blk.level("vocals") <= 0.0
    ):
        return False
    if abs(float(blk.section_pitch)) > 1e-6:
        return False
    return all(abs(blk.pitch(n)) <= 1e-6 for n in STEM_NAMES)


def _is_runway_member(blk: Block) -> bool:
    return _is_drum_loop_block(blk) or _is_runway_instrumental(blk)


def _runway_bounds(blocks: Sequence[Block]) -> tuple[int, int]:
    """``(lead_end, trail_start)`` block-index bounds of the leading + trailing runway runs.

    Blocks ``[0, lead_end)`` are the intro runway and ``[trail_start, n)`` the outro runway;
    everything between is the body. The run stops at the first non-runway block (a full-vocal
    passthrough or a drums-off breakdown), so nothing mid-edit is ever treated as runway.
    """
    n = len(blocks)
    if n == 0:
        return 0, 0
    lead_end = 0
    while lead_end < n and _is_runway_member(blocks[lead_end]):
        lead_end += 1
    trail_start = n
    while trail_start > lead_end and _is_runway_member(blocks[trail_start - 1]):
        trail_start -= 1
    return lead_end, trail_start


# ─────────────────────────────────────────────────────────────────────────────
# The renderer
# ─────────────────────────────────────────────────────────────────────────────


class StemRenderer:
    """Assembles an :class:`ArrangementPlan` into a finished audio file.

    Implements the :class:`~mixstem.contracts.Renderer` protocol.

    The beatgrid is **constructor-injected** rather than carried on ``RenderRequest``.
    That is a genuine gap in the contract: the request has a plan (expressed in bars) and
    stems (expressed in samples) but nothing mapping one to the other, while every source
    block's ``src_start_bar`` and every ``LoopCandidate.start_bar`` is an index into the
    *source* grid. Rather than unilaterally change ``RenderRequest``, the renderer takes
    the grid at construction::

        renderer = StemRenderer(analysis.beatgrid)
        result = renderer.render(request, progress=cb)

    When no beatgrid is supplied the renderer derives a uniform one from
    ``plan.seconds_per_bar()`` and raises a ``low_confidence`` warning. That is usable for
    a plan reloaded from ``edits.plan_json`` without its analysis, but the source anchors
    will be off by however far the record's first downbeat sits from 0:00.

    Args:
        beatgrid: The SOURCE track's grid. Strongly recommended.
        loop_candidates: Extra candidates from the loop finder. Any flagged
            ``has_fill=True`` are used as drum-fill donors before the renderer falls back
            to detecting fills itself.
        use_source_mixdown: When True (the default) blocks that pass all four stems
            through at unity are read from the original file instead of the stem sum.
            Demucs stems re-sum to *approximately* the original; using the original for
            untouched sections keeps separation artefacts out of the parts of the record
            the DJ never asked MixStem to touch.
        dither: Apply TPDF dither when the output is 16-bit or shallower.
    """

    def __init__(
        self,
        beatgrid: Beatgrid | None = None,
        *,
        loop_candidates: Sequence[LoopCandidate] | None = None,
        use_source_mixdown: bool = True,
        dither: bool = True,
    ) -> None:
        self._beatgrid = beatgrid
        self._loop_candidates: list[LoopCandidate] = list(loop_candidates or [])
        self._use_source_mixdown = bool(use_source_mixdown)
        self._dither = bool(dither)

    # ── public API ──────────────────────────────────────────────────────────

    @property
    def beatgrid(self) -> Beatgrid | None:
        """The source beatgrid this renderer was constructed with, if any."""
        return self._beatgrid

    def render(
        self,
        request: RenderRequest,
        *,
        progress: ProgressCallback | None = None,
        beatgrid: Beatgrid | None = None,
    ) -> RenderResult:
        """Render ``request`` and return measured results.

        Args:
            request: Plan, stems, destination and tuning.
            progress: Optional ``(fraction, message)`` callback, stage-local 0.0-1.0.
            beatgrid: Per-call override for the source grid. Falls back to the one given
                at construction, then to a uniform grid derived from the plan.

        Returns:
            A :class:`RenderResult` carrying the real measured duration, true peak and
            integrated loudness of the file that was written, plus one
            :class:`SplicePoint` per seam.

        Raises:
            RenderError: The plan has no blocks, no usable tempo, no stems on disk, or a
                generated block with no source material to build from.
        """
        started = time.monotonic()
        plan = request.plan
        grid = beatgrid or self._beatgrid

        if not plan.blocks:
            raise RenderError("arrangement plan has no blocks")

        ctx = self._build_context(request, grid)
        self._emit(progress, 0.0, "Preparing stems")

        total_bars = plan.computed_total_bars
        if total_bars != plan.total_bars:
            ctx.warn(
                "low_confidence",
                f"plan declares {plan.total_bars} bars but its blocks sum to {total_bars}",
                "rendering the blocks as given",
            )
        total_samples = ctx.out_bar_sample(total_bars)
        if total_samples <= 0:
            raise RenderError(
                "arrangement resolves to zero samples — check the beatgrid tempo"
            )

        ctx.note(
            f"{plan.template_name} · {len(plan.blocks)} blocks · {total_bars} bars · "
            f"{ctx.seconds_per_bar:.4f} s/bar · {ctx.sample_rate} Hz · "
            f"crossfade {request.crossfade_ms} ms"
        )

        bus = np.zeros((total_samples, ctx.channels), dtype=np.float32)
        seams = self._assemble(ctx, plan, bus, progress)

        self._emit(progress, 0.88, "Measuring loudness")
        peak_db, lufs = self._normalise(ctx, bus, request.target_lufs)

        # No dead air: backfill any internal silent hole (a vocal-led bar with vocals muted,
        # a breakdown that separates to near-silence, a sparse half-time runway) AFTER
        # loudness. The acceptance floor is an ABSOLUTE −45 dBFS on the finished file, and
        # loudness-normalisation shifts the whole mix's absolute level (a boost, or a
        # true-peak pull-back), so a quiet-but-audible spot that cleared −45 before the gain
        # can drop under it after — exactly the runway holes the pre-loudness pass used to
        # miss. Measuring the final-level bus lets the guard fill precisely what the file
        # ships with. Fills sit under the surrounding mix and only where it was silent, so
        # they cannot raise the true peak past the ceiling the pull-back just set.
        self._emit(progress, 0.92, "Checking for dead air")
        self._guard_dead_air(ctx, plan, bus)

        self._emit(progress, 0.95, "Writing file")
        out_path = self._write(ctx, bus, request)

        duration = total_samples / float(ctx.sample_rate)
        splices = self._to_splice_points(ctx, seams)
        ctx.note(
            f"wrote {out_path.name} · {duration:.2f}s · "
            f"peak {'n/a' if peak_db is None else format(peak_db, '+.2f')} dBTP · "
            f"{'n/a' if lufs is None else format(lufs, '.2f')} LUFS"
        )
        self._emit(progress, 1.0, "Done")

        return RenderResult(
            output_path=out_path,
            duration_sec=duration,
            peak_dbfs=peak_db,
            lufs=lufs,
            splices=splices,
            warnings=list(ctx.warnings),
            render_log="\n".join(ctx.log_lines),
            elapsed_sec=time.monotonic() - started,
        )

    def build_section_buffer(
        self,
        block: Block,
        stems: StemSet,
        *,
        sample_rate: int = 44100,
        crossfade_ms: float = 12.0,
        loop_variation: float = 0.62,
        grid: Beatgrid | None = None,
    ) -> np.ndarray:
        """Render ONE block to an in-memory buffer — the Custom Section Builder's preview.

        This is the shared entry point behind both the panel's live preview and the final
        render: the preview endpoint calls it to hear one hand-built section instantly
        without writing a plan, and the final render reaches the very same
        :meth:`_build_block` path when that section's ``Block`` is inserted into the
        arrangement and rendered normally. Keeping preview and final on one code path is
        what stops the auditioned section from drifting away from the rendered one.

        The section is built standalone: it starts at output bar 0, carries no seam pre-roll
        (``lead_in=0``), and is treated as the last block (``is_last=True``) so no vocal-tail
        fade or hand-over drum fill is applied — the DJ hears the section exactly as authored,
        each kept stem at its level and pitch with the whole-section nudge folded in.

        Args:
            block: The block to render — typically ``CustomSectionSpec.to_block()``. Its
                ``src_start_bar`` selects the source region; its ``length_bars`` is the
                output length (the region is read contiguously and, when it carries
                ``loop_from`` or an "×N" name, looped, exactly as the arrangement renderer
                does); ``stem_levels`` / ``stem_pitch`` / ``section_pitch`` drive the mix.
            stems: The loaded track's stems — needs at least the kept layers on disk. On a
                4-stem set guitar/piano simply contribute nothing, matching the muted lanes.
            sample_rate: Output sample rate of the buffer.
            crossfade_ms: Internal loop-repeat crossfade length (irrelevant for a single,
                un-looped span; honoured when the block loops).
            loop_variation: Drum-fill variation, same meaning as elsewhere.
            grid: Source beatgrid. Falls back to the one this renderer was constructed with.

        Returns:
            A float32 ``(frames, channels)`` buffer of exactly ``length_bars`` at the given
            tempo. Not normalised and not written to disk — the caller decides.

        Raises:
            RenderError: No usable beatgrid, no stems on disk, or a zero-length section.
        """
        grid = grid or self._beatgrid
        if grid is None or grid.seconds_per_bar <= 0:
            raise RenderError(
                "a source beatgrid is required to render a custom section — construct the "
                "renderer as StemRenderer(analysis.beatgrid)"
            )

        sr = int(sample_rate) if sample_rate else 44100
        if sr <= 0:
            raise RenderError(f"invalid sample rate {sample_rate!r}")

        loaded, channels = self._load_stems(stems, sr)
        if not loaded:
            raise RenderError(
                "no stems are on disk for "
                f"{Path(stems.source_path).name} — separation must run first"
            )

        mixdown: np.ndarray | None = None
        if self._use_source_mixdown:
            mixdown = self._load_mixdown(Path(stems.source_path), sr, channels)

        xf = max(0, int(round(float(crossfade_ms) * sr / 1000.0)))
        internal_xf = max(xf, int(round(MIN_INTERNAL_CROSSFADE_MS * sr / 1000.0)))

        ctx = _Ctx(
            sample_rate=sr,
            channels=channels,
            seconds_per_bar=grid.seconds_per_bar,
            beatgrid=grid,
            stems=loaded,
            mixdown=mixdown,
            crossfade_samples=xf,
            internal_crossfade_samples=internal_xf,
            loop_variation=float(loop_variation),
        )

        out_len = output_bar_span(0, block.length_bars, ctx.seconds_per_bar, sr)
        if out_len <= 0:
            raise RenderError(
                "custom section resolves to zero samples — check the beatgrid tempo"
            )

        anchor, _drift, _found = self._resolve_anchor(ctx, block, False, None)
        chunk, _vocal_tail, _src_end = self._build_block(
            ctx, block, 0, out_len, anchor, lead_in=0, is_last=True
        )
        return chunk

    # ── setup ───────────────────────────────────────────────────────────────

    def _build_context(self, request: RenderRequest, grid: Beatgrid | None) -> _Ctx:
        """Load stems, resolve the grid, and derive every sample-domain constant."""
        sr = int(request.sample_rate) if request.sample_rate else 44100
        if sr <= 0:
            raise RenderError(f"invalid output sample rate {request.sample_rate!r}")

        plan = request.plan
        warnings: list[AnalysisWarning] = []
        log_lines: list[str] = []

        if grid is None or grid.seconds_per_bar <= 0:
            spb = plan.seconds_per_bar()
            if spb <= 0:
                raise RenderError(
                    "no beatgrid, and the plan has no usable seconds-per-bar; construct "
                    "the renderer as StemRenderer(analysis.beatgrid)"
                )
            grid = Beatgrid(bpm=(60.0 * 4.0) / spb, downbeat_sec=0.0, confidence=0.0)
            warnings.append(
                AnalysisWarning(
                    code="low_confidence",
                    message=(
                        "No beatgrid was supplied, so source positions come from a "
                        "uniform grid starting at 0:00."
                    ),
                    severity="warn",
                    suggested_fallback="re-render with the track's analysis attached",
                )
            )
            log_lines.append("no beatgrid supplied — derived a uniform grid from the plan")

        spb = grid.seconds_per_bar
        if spb <= 0:
            raise RenderError("beatgrid has no usable tempo (seconds_per_bar <= 0)")

        plan_spb = plan.seconds_per_bar()
        if plan_spb > 0 and abs(plan_spb - spb) / spb > 0.02:
            log_lines.append(
                f"plan seconds/bar {plan_spb:.4f} differs from the beatgrid's {spb:.4f}; "
                "using the beatgrid"
            )

        stems, channels = self._load_stems(request.stems, sr)
        if not stems:
            raise RenderError(
                "no stems are present on disk for "
                f"{Path(request.stems.source_path).name} — separation must run first"
            )
        missing = [n for n in STEM_NAMES if n not in stems]
        if missing:
            log_lines.append(f"stems missing from disk: {', '.join(missing)}")

        mixdown: np.ndarray | None = None
        if self._use_source_mixdown:
            mixdown = self._load_mixdown(Path(request.stems.source_path), sr, channels)
            if mixdown is not None:
                log_lines.append(
                    "source blocks at unity read from the original file, not the stem sum"
                )

        xf = max(0, int(round(float(request.crossfade_ms) * sr / 1000.0)))
        internal_xf = max(xf, int(round(MIN_INTERNAL_CROSSFADE_MS * sr / 1000.0)))

        ctx = _Ctx(
            sample_rate=sr,
            channels=channels,
            seconds_per_bar=spb,
            beatgrid=grid,
            stems=stems,
            mixdown=mixdown,
            crossfade_samples=xf,
            internal_crossfade_samples=internal_xf,
            loop_variation=float(request.loop_variation),
            dead_air_fill=str(getattr(request, "dead_air_fill", "loop")),
            redrum=list(getattr(request, "redrum", []) or []),
            track_key=getattr(plan.source_track, "key", None),
            log_lines=log_lines,
            warnings=warnings,
        )
        if grid.is_drifting:
            ctx.warn(
                "tempo_drift",
                f"tempo drifts by {grid.drift_bpm:.1f} BPM across the record; a fixed "
                "grid will slip inside the longer blocks",
                "shorten the generated blocks, or re-analyse with per-section grids",
            )
        if missing:
            ctx.warn(
                "low_confidence",
                f"{', '.join(missing)} stem(s) are not on disk; blocks that use them will "
                "be thinner than planned",
                "re-run separation before rendering",
            )
        return ctx

    def _load_stems(
        self, stems: StemSet, sr: int
    ) -> tuple[dict[StemName, np.ndarray], int]:
        """Decode every stem that is actually on disk, matched to ``sr`` and channel count.

        Iterates ``StemSet.available`` (which stats the filesystem) rather than trusting
        the paths, because stems are ephemeral by default and a queued request can outlive
        its own scratch files.
        """
        loaded: dict[StemName, np.ndarray] = {}
        channels = 2
        for name in stems.available:
            path = stems[name]
            if path is None:
                continue
            arr = self._read_audio(Path(path), sr)
            if arr is None:
                log.warning("stem %s at %s could not be decoded; skipping", name, path)
                continue
            loaded[name] = arr
            channels = max(channels, arr.shape[1])
        if loaded:
            loaded = {n: _match_channels(a, channels) for n, a in loaded.items()}
        return loaded, channels

    def _load_mixdown(self, path: Path, sr: int, channels: int) -> np.ndarray | None:
        """Decode the original record, or ``None`` if it is gone or undecodable."""
        try:
            if not path.is_file():
                return None
        except OSError:
            return None
        arr = self._read_audio(path, sr)
        if arr is None:
            return None
        return _match_channels(arr, channels)

    def _read_audio(self, path: Path, sr: int) -> np.ndarray | None:
        """Decode ``path`` to float32 frames at ``sr``, via soundfile then ffmpeg.

        Returns ``None`` rather than raising: a missing or malformed stem is an expected
        condition on this path, and the caller decides whether it is fatal.
        """
        data: np.ndarray | None
        native_sr: int
        try:
            data, native_sr = sf.read(str(path), dtype="float32", always_2d=True)
        except Exception as exc:  # noqa: BLE001 - libsndfile raises many types
            log.debug("soundfile could not read %s (%s); trying ffmpeg", path, exc)
            data, native_sr = _ffmpeg_decode(path, sr), sr
        if data is None or data.size == 0:
            return None
        if int(native_sr) != int(sr):
            data = _resample(data, int(native_sr), int(sr))
        return np.ascontiguousarray(data, dtype=np.float32)

    # ── assembly ────────────────────────────────────────────────────────────

    def _assemble(
        self,
        ctx: _Ctx,
        plan: ArrangementPlan,
        bus: np.ndarray,
        progress: ProgressCallback | None,
    ) -> list[_Seam]:
        """Fill ``bus`` block by block, returning one :class:`_Seam` per boundary."""
        starts = plan.block_starts()
        seams: list[_Seam] = []
        n_blocks = len(plan.blocks)
        drum_beds = self._runway_drum_beds(plan)
        # A re-drum spec that matches no block is almost always a target typo — surface it
        # rather than letting the added drums silently never appear.
        for spec in ctx.redrum:
            if not any(spec.matches(b.name) for b in plan.blocks):
                ctx.warn(
                    "low_confidence",
                    f"re-drum targets {spec.targets!r} matched no block in this arrangement",
                    "check the target names against the block list",
                )
        prev_block: Block | None = None
        prev_out_len = 0
        prev_src_end: int | None = None
        pending_vocal_tail = False

        for i, (block, start_bar) in enumerate(zip(plan.blocks, starts)):
            self._emit(
                progress, 0.02 + 0.84 * (i / max(1, n_blocks)), f"Rendering {block.name}"
            )
            out_start = ctx.out_bar_sample(start_bar)
            out_end = ctx.out_bar_sample(start_bar + block.length_bars)
            out_len = out_end - out_start
            if out_len <= 0:
                ctx.warn(
                    "short_section",
                    f"block {block.name!r} resolves to zero samples and was skipped",
                    "increase its bar count",
                )
                continue

            continuous = _is_continuous(prev_block, block) and prev_src_end is not None
            # A crossfade can never be longer than either side of the seam, or it would
            # reach back past the start of the outgoing block and eat the seam before it.
            seam_xf = 0
            if i > 0 and not continuous:
                seam_xf = max(0, min(ctx.crossfade_samples, out_len, prev_out_len))

            anchor, drift_ms, transient_found = self._resolve_anchor(
                ctx, block, continuous, prev_src_end
            )

            # Re-drum: the first spec whose target matches this block wins. In "replace"
            # mode we mute the block's drums stem before building — that also drops the
            # block off the whole-mix passthrough fast-path onto the per-stem summing path,
            # so the record's drums are actually removed with no bespoke subtraction DSP;
            # the programmed pattern then goes on in their place.
            redrum_spec = self._redrum_for_block(ctx, block)
            build_block = block
            if redrum_spec is not None and redrum_spec.mode == "replace":
                muted = dict(block.stem_levels)
                muted["drums"] = 0.0
                build_block = replace(block, stem_levels=muted)

            chunk, vocal_tail, src_end = self._build_block(
                ctx,
                build_block,
                start_bar,
                out_len,
                anchor,
                lead_in=seam_xf,
                is_last=(i == n_blocks - 1),
                drum_bed=drum_beds.get(i),
            )

            if redrum_spec is not None:
                self._apply_redrum(ctx, block, redrum_spec, chunk, seam_xf, out_len)

            body = chunk[seam_xf:]
            pre = chunk[:seam_xf] if seam_xf > 0 else None
            _splice_into(bus, out_start, body, pre)

            if i > 0 and prev_block is not None:
                seams.append(
                    _Seam(
                        index=len(seams),
                        from_block=prev_block.name,
                        to_block=block.name,
                        at_bar=start_bar,
                        at_sample=out_start,
                        drift_ms=drift_ms,
                        vocal_tail=pending_vocal_tail,
                        continuous=continuous,
                        transient_found=transient_found,
                        crossfade_samples=seam_xf,
                    )
                )
            pending_vocal_tail = vocal_tail
            prev_block = block
            prev_out_len = out_len
            prev_src_end = src_end

        return seams

    def _runway_drum_beds(
        self, plan: ArrangementPlan
    ) -> dict[int, tuple[LoopCandidate, int]]:
        """Map each intro/outro *runway* instrumental block to ``(loop, phase_bars)`` — the
        clean drum loop its beat should be tiled from, and its whole-bar phase within a
        runway-wide continuous tiling.

        The problem this fixes: the runway in/out is built from two kinds of block —
        a pure drum-loop block (Drums Intro/Outro: ``loop_from`` set, no ``src_start_bar``,
        drums only) that tiles a clean drum cycle, and an instrumental block (Hook Intro/
        Outro, Instr. Tail: ``src_start_bar`` set, drums on, vocals muted) that carries the
        hook's beat + melody. The instrumental block reads its DRUMS straight from the source
        section, so when that chorus is a breakdown/quiet spot the drums are holey and the
        beat drops out of the runway — including a dip at the seam into the pure Drums
        Outro. This maps those instrumental runway blocks to the loop the pure drum block in
        the same runway is built from, so :meth:`_build_block` can tile a continuous clean
        drum bed under them while their melody still comes from the source.

        Runway detection is structural, not by name, and deliberately narrow:

        * The runway is the maximal *leading* (intro) and *trailing* (outro) run of blocks
          that are each either a pure drum-loop block or a runway instrumental block. The run
          stops at the first real body block — a full-vocal passthrough/repeat (vocals on) or
          a breakdown (drums off) — so nothing in the middle of the edit is ever touched.
          (``ArrangementPlan.intro_bars``/``outro_bars`` can't be used: Quick Hit marks every
          block ``generated``, so they'd swallow the whole plan.)
        * Only instrumental blocks (drums on, vocals muted) that lift drums from a source
          section get a bed; the pure drum-loop blocks already tile the loop themselves, and
          full-vocal body blocks (Hook/Verse/Chorus repeats) keep their true source drums.
        * The bed for a runway is the ``loop_from`` of the pure drum-loop block in that same
          runway (falling back to any ``loop_from`` in the plan). No candidate → no bed, and
          the block renders exactly as before.
        * ``phase_bars`` places the block on a single runway-wide tiling: it is the block's
          start-bar offset from the runway's pure drum-loop block (which sits at loop phase
          0), so the instrumental block plays the loop bar the adjacent Drums block would be
          on at that point — the beat flows across the Hook↔Drums seam on the loop's own wrap
          point. With no drum-loop block in the runway (fallback loop) the phase is 0.
        """

        is_drum_loop_block = _is_drum_loop_block
        is_runway_instrumental = _is_runway_instrumental

        blocks = plan.blocks
        n = len(blocks)
        if n == 0:
            return {}

        # Leading run (intro) and trailing run (outro) of runway members.
        lead_end, trail_start = _runway_bounds(blocks)

        any_loop = next(
            (b.loop_from for b in blocks if b.loop_from is not None), None
        )
        starts = plan.block_starts()

        beds: dict[int, tuple[LoopCandidate, int]] = {}
        for lo, hi in ((0, lead_end), (trail_start, n)):
            if lo >= hi:
                continue
            runway = range(lo, hi)
            # Phase reference = the pure drum-loop block in this runway (loop phase 0). Its
            # bed candidate anchors the whole runway's continuous tiling; fall back to any
            # loop in the plan (phase 0, no continuous reference) when the runway has none.
            ref_idx = next(
                (i for i in runway if is_drum_loop_block(blocks[i])), None
            )
            if ref_idx is not None:
                bed = blocks[ref_idx].loop_from
                ref_bar = starts[ref_idx]
            else:
                bed = any_loop
                ref_bar = None
            if bed is None:
                continue  # no clean loop anywhere — leave the source drums as-is
            for i in runway:
                if is_runway_instrumental(blocks[i]):
                    phase = 0 if ref_bar is None else (starts[i] - ref_bar) % max(
                        1, int(bed.length_bars)
                    )
                    beds[i] = (bed, int(phase))
        return beds

    def _resolve_anchor(
        self,
        ctx: _Ctx,
        block: Block,
        continuous: bool,
        prev_src_end: int | None,
    ) -> tuple[int, float, bool]:
        """Where in the source this block starts reading, and how far that had to move.

        A continuous seam — a source block whose ``src_start_bar`` is exactly where the
        previous source block ended, at identical stem levels — reads straight on from the
        previous block's last sample. Nudging there would tear a phrase in half to fix a
        seam that does not exist.
        """
        if continuous and prev_src_end is not None:
            return prev_src_end, 0.0, True

        nominal = self._nominal_anchor(ctx, block)
        search = int(round(TRANSIENT_SEARCH_MS * ctx.sample_rate / 1000.0))
        reference = ctx.stems.get("drums")
        if reference is None:
            reference = (
                ctx.mixdown
                if ctx.mixdown is not None
                else next(iter(ctx.stems.values()), None)
            )
        if reference is None or search <= 0:
            return nominal, 0.0, False

        found = _find_transient(reference, nominal, search)
        if found is None:
            return nominal, 0.0, False
        drift_ms = abs(found - nominal) * 1000.0 / ctx.sample_rate
        return found, drift_ms, True

    def _nominal_anchor(self, ctx: _Ctx, block: Block) -> int:
        """Source sample the block's material nominally starts at."""
        if block.loop_from is not None:
            return ctx.source_bar_sample(int(block.loop_from.start_bar))
        if block.src_start_bar is not None:
            return ctx.source_bar_sample(int(block.src_start_bar))
        raise RenderError(
            f"block {block.name!r} is marked {block.source!r} but carries neither "
            "src_start_bar nor loop_from — MixStem has no material to build it from"
        )

    def _build_block(
        self,
        ctx: _Ctx,
        block: Block,
        start_bar: int,
        out_len: int,
        anchor: int,
        *,
        lead_in: int,
        is_last: bool,
        drum_bed: tuple[LoopCandidate, int] | None = None,
    ) -> tuple[np.ndarray, bool, int]:
        """Build one block's audio.

        Returns ``(chunk, vocal_tail, src_end)``: ``chunk`` carries ``lead_in`` frames of
        pre-roll ahead of ``out_len`` frames of body, ``vocal_tail`` says whether a vocal
        was still sounding at the block's end, and ``src_end`` is the source sample the
        read finished on so a continuous successor can pick it up exactly.

        ``drum_bed`` (intro/outro runway blocks only) is the clean drum loop the block's
        DRUMS stem should be tiled from instead of read from ``src_start_bar``: a runway
        instrumental block (Hook Intro/Outro, Instr. Tail) keeps the beat but lifts its
        drums from a source section that may be a quiet breakdown, so the beat drops out.
        Tiling the same loop the adjacent Drums Intro/Outro uses keeps the runway's beat
        continuous; the melodic stems still come from the source section on top. See
        :meth:`_runway_drum_beds`.
        """
        loop_bars, reps = _loop_shape(block)
        total = lead_in + out_len

        # Whole-mix passthrough: a source block with all four stems at unity. Read the
        # original file when we have it — it is what the record actually sounds like, with
        # no separation artefacts anywhere MixStem was not asked to intervene.
        if (
            ctx.mixdown is not None
            and block.source == "source"
            and reps == 1
            and all(block.level(n) >= 0.999 for n in STEM_NAMES)
            # A pitched block cannot read the un-pitched original: any per-stem or
            # whole-section pitch move forces the per-stem summing path below, where the
            # shift is actually applied. Only a truly untouched span takes the fast lane.
            and all(abs(block.effective_pitch(n)) < 1e-6 for n in STEM_NAMES)
        ):
            chunk = _gather(ctx.mixdown, anchor - lead_in, total)
            vocal_tail = self._detect_vocal_tail(ctx, block, anchor, out_len, is_last)
            if vocal_tail:
                self._duck_mixdown_tail(ctx, chunk)
            self._apply_block_fade(ctx, block, chunk, lead_in, out_len)
            return chunk, vocal_tail, anchor + out_len

        chunk = np.zeros((total, ctx.channels), dtype=np.float32)
        vocal_tail = False
        any_material = False

        for stem in STEM_NAMES:
            gain = level_to_gain(block.level(stem))
            if gain <= 0.0:
                continue
            if ctx.stems.get(stem) is None:
                continue
            if stem == "drums" and drum_bed is not None:
                # Runway drum bed: tile the clean loop instead of reading the (possibly
                # holey) source section, so the beat never drops out across the runway.
                bed_cand, bed_phase = drum_bed
                stem_chunk = self._build_drum_bed_chunk(
                    ctx, block, bed_cand, out_len, lead_in=lead_in, phase_bars=bed_phase
                )
            else:
                stem_chunk = self._build_stem_chunk(
                    ctx,
                    block,
                    stem,
                    start_bar,
                    out_len,
                    anchor,
                    lead_in=lead_in,
                    loop_bars=loop_bars,
                    reps=reps,
                    is_last=is_last,
                )
            if stem_chunk is None:
                continue
            if gain != 1.0:
                stem_chunk *= np.float32(gain)
            if stem == "vocals" and not is_last:
                if self._vocal_tail_in(ctx, stem_chunk[lead_in:]):
                    vocal_tail = True
                    fade = min(
                        int(round(VOCAL_TAIL_FADE_MS * ctx.sample_rate / 1000.0)), out_len
                    )
                    _apply_tail_fade(stem_chunk[lead_in:], fade)
            chunk += stem_chunk
            any_material = True

        if not any_material:
            ctx.warn(
                "low_confidence",
                f"block {block.name!r} has no available stems at a non-zero level and "
                "rendered silent",
                "re-run separation, or drop the block from the arrangement",
            )

        self._apply_block_fade(ctx, block, chunk, lead_in, out_len)
        return chunk, vocal_tail, anchor + out_len

    def _build_stem_chunk(
        self,
        ctx: _Ctx,
        block: Block,
        stem: StemName,
        start_bar: int,
        out_len: int,
        anchor: int,
        *,
        lead_in: int,
        loop_bars: int,
        reps: int,
        is_last: bool,
    ) -> np.ndarray | None:
        """Assemble one stem's contribution to one block, including repeats and fills.

        Loop repeats are joined with the same equal-power crossfade as block seams — the
        loop point is a splice like any other, and a butt-joined loop clicks on every
        single cycle.
        """
        arr = ctx.stems.get(stem)
        if arr is None or arr.size == 0:
            return None

        # Total pitch move for this stem = its own offset + the whole-section nudge. Applied
        # once, to the fully assembled buffer (pre-roll + body, all repeats), so the phase
        # vocoder sees one continuous signal and the loop-crossfade seams inside it are
        # shifted coherently rather than each fragment being pitched in isolation.
        semis = block.effective_pitch(stem)

        total = lead_in + out_len
        out = np.zeros((total, ctx.channels), dtype=np.float32)

        if reps <= 1:
            out[lead_in:] = _gather(arr, anchor, out_len)
            if lead_in > 0:
                out[:lead_in] = _gather(arr, anchor - lead_in, lead_in)
            return _apply_stem_pitch(ctx, semis, out)

        internal_xf = min(ctx.internal_crossfade_samples, max(1, out_len // (reps * 2)))
        fill_every = fill_interval_cycles(ctx.loop_variation)
        fill_bar = self._fill_bar_for(ctx, block, loop_bars) if stem == "drums" else None
        base_out = ctx.out_bar_sample(start_bar)
        block_end_bar = start_bar + block.length_bars

        for r in range(reps):
            rep_start_bar = start_bar + r * loop_bars
            rep_end_bar = min(start_bar + (r + 1) * loop_bars, block_end_bar)
            if rep_end_bar <= rep_start_bar:
                break
            local_a = ctx.out_bar_sample(rep_start_bar) - base_out
            local_b = ctx.out_bar_sample(rep_end_bar) - base_out
            need = local_b - local_a
            if need <= 0:
                continue
            body = _gather(arr, anchor, need)

            # Fill substitution: swap the cycle's last bar for a busier one off the
            # record. Always on the bar before the block hands over to new material,
            # otherwise at whatever interval the loop-variation slider asks for.
            is_final_rep = rep_end_bar >= block_end_bar
            wants_fill = fill_bar is not None and (
                (is_final_rep and not is_last)
                or (fill_every is not None and (r + 1) % fill_every == 0)
            )
            if wants_fill and fill_bar is not None:
                body = self._substitute_fill(
                    ctx, arr, body, rep_start_bar, rep_end_bar, base_out, fill_bar
                )

            if r == 0:
                out[lead_in : lead_in + need] = body
                if lead_in > 0:
                    out[:lead_in] = _gather(arr, anchor - lead_in, lead_in)
            else:
                pre = _gather(arr, anchor - internal_xf, internal_xf)
                _splice_into(out, lead_in + local_a, body, pre)
        return _apply_stem_pitch(ctx, semis, out)

    def _build_drum_bed_chunk(
        self,
        ctx: _Ctx,
        block: Block,
        bed: LoopCandidate,
        out_len: int,
        *,
        lead_in: int,
        phase_bars: int,
    ) -> np.ndarray | None:
        """Tile the clean drum loop ``bed`` under a runway block's drums, phase-continuous.

        This is the drums-only counterpart to :meth:`_build_stem_chunk` for the intro/outro
        runway (see :meth:`_runway_drum_beds`). The whole runway — the pure Drums Intro/Outro
        plus the instrumental Hook Intro/Outro / Instr. Tail beside it — is treated as ONE
        continuous tiling of the same loop, so the beat never restarts mid-runway and the
        Hook↔Drums seam falls on the loop's own wrap point rather than a mid-loop jump.

        ``phase_bars`` is this block's whole-bar offset from the runway's phase reference (the
        start bar of the pure drum-loop block, which is at loop phase 0). The loop is tiled
        seamlessly from phase 0 via :meth:`_tile_from_stem` (equal-power crossfade at every
        cycle join) and then sliced at that phase, so the body's first frame is the loop bar
        the adjacent Drums block would be playing at this point on the grid. Because the loop
        anchor is a source downbeat and the block start is an output bar line, the tiled bars
        stay beat-aligned. ``lead_in`` frames of pre-roll are taken from the same continuous
        tiling immediately before the body, so the block-seam crossfade in :meth:`_assemble`
        joins identical loop material — no dip, no phase break.

        Returns ``None`` when there is no usable drum stem or the loop cycle is empty, so the
        caller falls back to the normal source read.
        """
        drums = ctx.stems.get("drums")
        if drums is None or drums.size == 0 or int(bed.length_bars) <= 0:
            return None
        anchor = ctx.source_bar_sample(int(bed.start_bar))
        cycle = ctx.source_bar_sample(int(bed.start_bar) + int(bed.length_bars)) - anchor
        if cycle <= 0:
            return None
        total = lead_in + out_len
        xf = ctx.internal_crossfade_samples
        # Phase within the loop, in source samples, from whole-bar offset (mod loop length).
        loop_bars = max(1, int(bed.length_bars))
        roll = int(round(((int(phase_bars) % loop_bars) / loop_bars) * cycle))
        # Generate the seamless tiling from phase 0 with one extra cycle of headroom so the
        # pre-roll slice (roll2 - lead_in) can never underflow, then slice the window this
        # block occupies. Every cycle join inside the generated buffer is equal-power
        # crossfaded, so any slice of it is itself a seamless, phase-shifted loop bed.
        roll2 = roll + cycle
        gen = self._tile_from_stem(ctx, drums, anchor, cycle, roll2 + out_len, xf)
        lo = max(0, roll2 - lead_in)
        seg = gen[lo : lo + total]
        if seg.shape[0] < total:  # defensive: pad a short tail so the block stays full length
            seg = np.concatenate(
                [seg, np.zeros((total - seg.shape[0], ctx.channels), dtype=np.float32)],
                axis=0,
            )
        out = np.ascontiguousarray(seg, dtype=np.float32)
        # Honour any pitch move on the drums (0 for every preset runway block; a hand-edited
        # block could set one). Applied to the assembled bed so seams shift coherently.
        return _apply_stem_pitch(ctx, block.effective_pitch("drums"), out)

    def _substitute_fill(
        self,
        ctx: _Ctx,
        arr: np.ndarray,
        body: np.ndarray,
        rep_start_bar: int,
        rep_end_bar: int,
        base_out: int,
        fill_bar: int,
    ) -> np.ndarray:
        """Swap the final bar of ``body`` for the drum fill at source bar ``fill_bar``.

        Level-matched (within ±6 dB) to the bar it replaces so the fill does not jump out
        of the loop, and crossfaded in over a few milliseconds so the substitution is
        itself a splice rather than a cut.
        """
        a = (ctx.out_bar_sample(rep_end_bar - 1) - base_out) - (
            ctx.out_bar_sample(rep_start_bar) - base_out
        )
        n = body.shape[0] - a
        if a <= 0 or n <= 0:
            return body

        fill_start = ctx.source_bar_sample(fill_bar)
        fill = _gather(arr, fill_start, n)
        if fill.size == 0:
            return body

        target = _rms_dbfs(body[a:])
        donor = _rms_dbfs(fill)
        if math.isfinite(target) and math.isfinite(donor):
            fill = fill * np.float32(db_to_gain(max(-6.0, min(6.0, target - donor))))

        xf = min(ctx.internal_crossfade_samples, a, n)
        out = body.copy()
        pre = _gather(arr, fill_start - xf, xf) if xf > 0 else None
        _splice_into(out, a, fill, pre)
        return out

    def _fill_bar_for(self, ctx: _Ctx, block: Block, loop_bars: int) -> int | None:
        """Source bar to lift a drum fill from, or ``None`` if the record has none.

        Prefers a candidate the loop finder already flagged ``has_fill``; otherwise scans
        the drum stem for a bar whose last beat is markedly busier than the bar's own
        average, at a level comparable to the loop it will sit inside.
        """
        loop_start = (
            int(block.loop_from.start_bar)
            if block.loop_from is not None
            else int(block.src_start_bar or 0)
        )
        key = (loop_start, loop_bars)
        if key in ctx.fill_cache:
            return ctx.fill_cache[key]

        chosen: int | None = None
        for cand in self._loop_candidates:
            if cand.has_fill and cand.length_bars > 0:
                chosen = int(cand.start_bar + cand.length_bars - 1)
                break
        if chosen is None:
            chosen = self._detect_fill_bar(ctx, loop_start, loop_bars)

        ctx.fill_cache[key] = chosen
        if chosen is None:
            ctx.note("no usable drum fill found; loops run without variation")
        else:
            ctx.note(f"drum fill donor: source bar {chosen}")
        return chosen

    def _detect_fill_bar(self, ctx: _Ctx, loop_start: int, loop_bars: int) -> int | None:
        """Scan the drum stem for the most fill-like bar at a level near the loop's.

        A fill is characterised here as a bar whose final beat carries much more onset
        energy than the bar's own average — rolls, flams and crash set-ups all push that
        ratio up, and it is nearly free to compute off a cumulative sum.
        """
        flux_cs, pow_cs = ctx.drum_analysis()
        if flux_cs is None or pow_cs is None:
            return None
        n = flux_cs.shape[0] - 1
        if n <= 0:
            return None

        def window(cs: np.ndarray, a: int, b: int) -> float:
            a = max(0, min(n, a))
            b = max(0, min(n, b))
            if b <= a:
                return 0.0
            return float(cs[b] - cs[a]) / float(b - a)

        loop_power = window(
            pow_cs,
            ctx.source_bar_sample(loop_start),
            ctx.source_bar_sample(loop_start + max(1, loop_bars)),
        )
        if loop_power <= 0.0:
            return None

        bars = ctx.beatgrid.bar_count
        if bars <= 0:
            per_bar = max(1.0, ctx.seconds_per_bar * ctx.sample_rate)
            bars = int(n / per_bar)
        bars = min(max(bars, 0), _MAX_FILL_SCAN_BARS)

        best_bar: int | None = None
        best_score = 1.25  # a fill must beat the average bar by 25 % to be worth using
        loop_last_bar = loop_start + loop_bars - 1

        for bar in range(max(0, bars - 1)):
            if bar == loop_last_bar:
                continue  # the loop's own last bar is not a variation on itself
            a = ctx.source_bar_sample(bar)
            b = ctx.source_bar_sample(bar + 1)
            if b - a < ctx.sample_rate // 8:
                continue
            power = window(pow_cs, a, b)
            if power <= 0.0:
                continue
            if not (0.25 <= power / loop_power <= 4.0):
                continue  # too quiet or too loud to sit inside this loop
            bar_flux = window(flux_cs, a, b)
            if bar_flux <= 0.0:
                continue
            score = window(flux_cs, a + int((b - a) * 0.75), b) / bar_flux
            if score > best_score:
                best_score = score
                best_bar = bar
        return best_bar

    # ── no dead air ──────────────────────────────────────────────────────────

    def _guard_dead_air(
        self, ctx: _Ctx, plan: ArrangementPlan, bus: np.ndarray
    ) -> list[tuple[int, int]]:
        """Backfill any internal silent hole in ``bus`` in place; never crash a render.

        Detects runs of near-silence on the assembled bus, excludes the deliberate quiet
        regions (the leading lead-in and the outro fade-out tail), and fills what remains
        beat-aligned, level-matched under the surrounding mix, cosine-tapered into the gap
        edges. Returns the ``(start, length)`` of every filled gap (also useful to the
        tests) and notes each in the render log.

        Two thresholds apply. Anywhere in the edit a hole ≥ :data:`DEAD_AIR_MIN_GAP_SEC`
        (0.35 s — a vocal-led breakdown bar) is filled, as before. Inside the intro/outro
        RUNWAY the bar is tighter — any hole ≥ :data:`DEAD_AIR_RUNWAY_MIN_GAP_SEC` (0.18 s)
        is filled — because the runway is what a DJ beat-matches against and a sparse
        half-time record leaves sub-0.35 s holes there that still read as the beat stopping.

        The FILL SOURCE is selected by ``ctx.dead_air_fill``: ``"loop"`` rebuilds the groove
        from the track's own (densified) drums, ``"808"`` synthesizes a beat-aligned kick
        pattern, ``"off"`` disables the pass. See :meth:`_fill_gap`.

        The whole pass is wrapped so a defect here degrades to "no fill" rather than
        failing an otherwise-good render — dead air is bad, a lost render is worse.
        """
        filled: list[tuple[int, int]] = []
        mode = getattr(ctx, "dead_air_fill", "loop")
        if not DEAD_AIR_GUARD_ENABLED or mode == "off" or bus.size == 0:
            return filled
        try:
            # Detect at the tighter runway resolution so a sub-0.35 s runway hole is seen;
            # the per-gap threshold below decides whether it is acted on. The detection
            # window matches the acceptance measure (0.1 s RMS) so the guard fills exactly the
            # holes the verification flags: a shorter window can read the decaying tail of a
            # kick as "not silent" while the 0.1 s average over the same span is below floor,
            # which is precisely the runway spot a sparse record leaves open.
            gaps = _find_silent_gaps(
                _mono(bus), ctx.sample_rate,
                min_gap_sec=DEAD_AIR_RUNWAY_MIN_GAP_SEC,
                window_ms=100.0, hop_ms=50.0,
            )
            if not gaps:
                return filled

            keep_from, keep_to = self._dead_air_active_span(ctx, plan, bus.shape[0])
            runway = self._runway_sample_spans(ctx, plan)
            loop = self._arrangement_drum_loop(ctx, plan)
            xf = max(1, int(round(DEAD_AIR_FILL_XFADE_MS * ctx.sample_rate / 1000.0)))
            body_min = int(round(DEAD_AIR_MIN_GAP_SEC * ctx.sample_rate))
            runway_min = int(round(DEAD_AIR_RUNWAY_MIN_GAP_SEC * ctx.sample_rate))

            for g_start, g_end in gaps:
                # Trim the gap to the region we are allowed to touch, then re-check length:
                # a hole that is only silent because it overlaps the outro fade is not dead
                # air, it is the fade, and must be left exactly as authored.
                s = max(g_start, keep_from)
                e = min(g_end, keep_to)
                if e <= s:
                    continue
                in_runway = any(rs < e and s < re for rs, re in runway)
                # The body keeps the conservative 0.35 s gate so a musical rest is left
                # alone; the runway is filled down to 0.18 s so it reads as a solid beat.
                min_len = runway_min if in_runway else body_min
                if e - s < min_len:
                    continue
                if self._fill_gap(ctx, plan, bus, s, e, loop, xf):
                    filled.append((s, e - s))

            if filled:
                total = sum(n for _, n in filled) / float(ctx.sample_rate)
                how = {
                    "loop": "the track's own (densified) drum groove",
                    "808": "a beat-aligned synthesized kick pattern",
                }.get(mode, "the arrangement's drum loop")
                ctx.warn(
                    "low_confidence",
                    f"{len(filled)} internal silent gap(s) totalling {total:.2f}s were "
                    f"backfilled with {how} so the edit has no dead air",
                    "audition the filled region(s); if the silence was intentional, set "
                    "dead_air_fill='off' for this render",
                )
        except Exception:  # noqa: BLE001 - a guard must never be the thing that fails a render
            log.debug("dead-air guard raised; leaving the bus unfilled", exc_info=True)
        return filled

    def _runway_sample_spans(
        self, ctx: _Ctx, plan: ArrangementPlan
    ) -> list[tuple[int, int]]:
        """Output sample ranges of the intro and outro runway (leading/trailing runs).

        Uses the same :func:`_runway_bounds` detection as the drum-bed mapper, so the fill
        and the bed agree on exactly what the runway is. Returns ``[]`` when the plan is all
        body (no runway), which is what keeps a dense record's clean body untouched.
        """
        blocks = plan.blocks
        if not blocks:
            return []
        lead_end, trail_start = _runway_bounds(blocks)
        starts = plan.block_starts()
        n = len(blocks)
        spans: list[tuple[int, int]] = []
        if lead_end > 0:
            spans.append((ctx.out_bar_sample(0), ctx.out_bar_sample(starts[lead_end - 1] + blocks[lead_end - 1].length_bars)))
        if trail_start < n:
            spans.append((ctx.out_bar_sample(starts[trail_start]), ctx.out_bar_sample(starts[-1] + blocks[-1].length_bars)))
        return spans

    def _dead_air_active_span(
        self, ctx: _Ctx, plan: ArrangementPlan, total: int
    ) -> tuple[int, int]:
        """The ``[from, to)`` sample window the guard is allowed to fill.

        Excludes two deliberately-quiet regions: the leading lead-in (any silence that
        starts the file, before the first block's content begins) and the outro fade — if
        the last block carries ``fade="out"``, everything from where its 8-bar fade begins
        to the end of the file is off-limits, so the guard can never fill over the tail the
        edit is meant to fade into.
        """
        keep_from = 0
        starts = plan.block_starts()

        keep_to = total
        if plan.blocks:
            last = plan.blocks[-1]
            last_start_bar = starts[-1]
            last_end_bar = last_start_bar + last.length_bars
            if last.fade == "out":
                fade_bars = min(FADE_TAIL_BARS, last.length_bars)
                fade_start_bar = last_end_bar - fade_bars
                keep_to = min(keep_to, ctx.out_bar_sample(fade_start_bar))
        return keep_from, max(keep_from, keep_to)

    def _arrangement_drum_loop(
        self, ctx: _Ctx, plan: ArrangementPlan
    ) -> tuple[int, int, int] | None:
        """Source ``(anchor, cycle_len_samples, length_bars)`` of the loop to fill with.

        Reuses whatever drum loop the arrangement already chose: the first block carrying a
        ``loop_from`` candidate (the Drums Intro/Outro blocks). The loop is read from the
        ``drums`` stem over that candidate's source span — exactly the material those
        blocks are built from — so a backfill sounds like the same edit, not a patch.
        Returns ``None`` when there is no drum stem or no loop candidate in the plan.
        """
        drums = ctx.stems.get("drums")
        if drums is None or drums.size == 0:
            return None
        for blk in plan.blocks:
            lf = blk.loop_from
            if lf is not None and lf.length_bars > 0:
                anchor = ctx.source_bar_sample(int(lf.start_bar))
                end = ctx.source_bar_sample(int(lf.start_bar) + int(lf.length_bars))
                if end - anchor > 0:
                    return anchor, end - anchor, int(lf.length_bars)
        return None

    def _fill_gap(
        self,
        ctx: _Ctx,
        plan: ArrangementPlan,
        bus: np.ndarray,
        g_start: int,
        g_end: int,
        loop: tuple[int, int, int] | None,
        xf: int,
    ) -> bool:
        """Backfill ``bus[g_start:g_end]`` with a beat-aligned, level-matched fill.

        Beat alignment: the fill is built from the output bar line at or before the gap so
        its downbeats sit on the grid, then the covering slice is added over the gap with a
        cosine head/tail so it enters and leaves from the (already near-silent) gap edges
        without a click. Level: the fill plays at its own level, pulled down toward the
        energy of the bar preceding the gap but never boosted (and never below
        ``DEAD_AIR_FILL_MAX_ATTEN_DB``), so it fills the hole without jumping out.

        The fill SOURCE follows ``ctx.dead_air_fill``:

        * ``"loop"`` — the track's own drums, densified so the groove has no internal hole of
          its own (see :meth:`_densified_loop_fill`);
        * ``"808"`` — a synthesized, beat-aligned kick pattern (see :meth:`_build_808_fill`);

        falling back to a plain loop tile and then to looping the last non-silent bar of the
        mix so a hole is never left open. Returns True if audio was written.
        """
        need_out = g_end - g_start
        if need_out <= 0:
            return False

        bar_samples = max(1, int(round(ctx.seconds_per_bar * ctx.sample_rate)))
        bar_idx = max(0, g_start // bar_samples)
        b0 = min(ctx.out_bar_sample(bar_idx), g_start)  # bar line at/just before the gap
        span = g_end - b0  # build from the bar line so the fill is grid-aligned

        mode = getattr(ctx, "dead_air_fill", "loop")
        drums = ctx.stems.get("drums")
        fill: np.ndarray | None = None
        source = ""
        if mode == "808":
            fill = self._build_808_fill(ctx, span, xf)
            source = "synth kick (808)"
        elif mode == "loop" and loop is not None and drums is not None:
            fill = self._densified_loop_fill(ctx, drums, loop, span, xf)
            source = "own-drums groove"
        # Fallback 1: a plain loop tile (also the whole path for any unknown mode).
        if (fill is None or fill.size == 0) and loop is not None and drums is not None:
            anchor, cycle, _bars = loop
            fill = self._tile_from_stem(ctx, drums, anchor, cycle, span, xf)
            source = source or "drum loop"
        # Fallback 2: loop the record's own last audible bar.
        if fill is None or fill.size == 0:
            unit = self._last_non_silent_bar(bus, g_start, bar_samples)
            if unit is None:
                return False
            fill = self._tile_unit(unit, span, xf)
            source = "last non-silent bar"
        if fill is None or fill.size == 0:
            return False

        # The slice of the grid-aligned fill that actually covers the gap.
        off = g_start - b0
        seg = fill[off : off + need_out]
        if seg.shape[0] < need_out:
            pad = np.zeros((need_out - seg.shape[0], bus.shape[1]), dtype=np.float32)
            seg = np.concatenate([seg, pad], axis=0)
        seg = seg.copy()

        # Level: pull the fill down under the bar preceding the gap; never boost.
        pre_win = bus[max(0, g_start - bar_samples) : g_start]
        target = _rms_dbfs(pre_win)
        donor = _rms_dbfs(seg)
        gain_db = 0.0
        if math.isfinite(target) and math.isfinite(donor):
            gain_db = max(DEAD_AIR_FILL_MAX_ATTEN_DB, min(0.0, target - donor))
        if gain_db != 0.0:
            seg *= np.float32(db_to_gain(gain_db))

        # Cosine in/out so the fill enters and leaves from the silent gap edges cleanly.
        edge = min(xf, seg.shape[0] // 2)
        if edge > 0:
            _apply_head_fade(seg, edge)
            _apply_tail_fade(seg, edge)

        bus[g_start:g_end] += seg
        ctx.note(
            f"dead-air fill: {source} over {g_start / ctx.sample_rate:.2f}s"
            f"–{g_end / ctx.sample_rate:.2f}s "
            f"({need_out / ctx.sample_rate:.2f}s, {gain_db:+.1f} dB)"
        )
        return True

    # ── fill sources: own-drums (densified) and synthesized 808 ────────────────

    def _densified_loop_fill(
        self,
        ctx: _Ctx,
        drums: np.ndarray,
        loop: tuple[int, int, int],
        span: int,
        xf: int,
    ) -> np.ndarray | None:
        """A gap-free groove tiled from the track's OWN drums (``dead_air_fill='loop'``).

        The arrangement's drum loop can itself be sparse — a half-time hip-hop stem has real
        silence between kick and snare, so tiling it straight back reproduces the very holes
        we are trying to close. This takes the loop's *densest* bar and overlays phase-offset
        (half-bar, then quarter-bar) copies of it onto itself until its own internal holes are
        covered, producing a continuous groove entirely from the original audio — no
        synthesis. On a very sparse stem the overlays may not fully close every hole; that
        residual is intentional and reported (the 808 mode exists for the cases this cannot).
        """
        anchor, cycle, bars = loop
        if cycle <= 0 or span <= 0:
            return None
        bars = max(1, int(bars))
        bar_len = max(1, cycle // bars)
        unit = self._densest_bar_unit(ctx, drums, anchor, cycle, bars, bar_len)
        if unit is None or unit.size == 0:
            return None
        unit = self._densify_unit(unit, ctx.sample_rate)
        return self._tile_unit(unit, span, xf)

    def _densest_bar_unit(
        self,
        ctx: _Ctx,
        drums: np.ndarray,
        anchor: int,
        cycle: int,
        bars: int,
        bar_len: int,
    ) -> np.ndarray | None:
        """The single bar of the loop cycle with the most drum energy (highest RMS).

        Collapsing to one bar and repeating it is what removes a *whole-bar* hole in the
        loop (a bar the kit sits out): every filled bar is guaranteed to be the busiest one.
        """
        best: np.ndarray | None = None
        best_rms = float("-inf")
        for b in range(bars):
            start = anchor + b * bar_len
            seg = _gather(drums, start, bar_len)
            if seg.size == 0:
                continue
            r = _rms_dbfs(seg)
            if r > best_rms:
                best_rms = r
                best = seg
        return None if best is None else best.copy()

    def _densify_unit(self, unit: np.ndarray, sample_rate: int) -> np.ndarray:
        """Overlay phase-offset copies of ``unit`` onto itself until it has no internal hole.

        ``unit`` is one bar and periodic, so an overlay is a wrap-around roll (``np.roll``) —
        the hits it adds are the bar's own hits at a new phase, never new material. Each pass
        finds the LONGEST surviving sub-−45 dB hole and rolls a copy by half that hole, which
        drops a hit into the middle of it; halving the worst hole each pass converges the
        groove toward a target inter-hit spacing in a handful of steps. This is what lets a
        half-time loop (kick on 1, snare on 3, ~0.6 s of space between) become a continuous
        bed. The sum is scaled back to the original bar's peak so densifying never changes the
        drum level going into the mix. Capped so a stem too sparse to ever close (real
        P.I.M.P.) degrades to "as dense as we could get" rather than looping forever.
        """
        work = np.ascontiguousarray(unit, dtype=np.float32)
        n = work.shape[0]
        if n <= 1:
            return work
        orig_peak = float(np.max(np.abs(work))) or 0.0
        for _ in range(6):
            gaps = _find_silent_gaps(
                _mono(work), sample_rate, min_gap_sec=0.12, floor_dbfs=-45.0
            )
            if not gaps:
                break
            g_start, g_end = max(gaps, key=lambda g: g[1] - g[0])
            shift = max(1, (g_end - g_start) // 2)
            work = work + np.roll(work, shift, axis=0)
        peak = float(np.max(np.abs(work))) or 0.0
        if orig_peak > 0.0 and peak > orig_peak:
            work = (work * np.float32(orig_peak / peak)).astype(np.float32)
        return work

    def _build_808_fill(self, ctx: _Ctx, span: int, xf: int) -> np.ndarray | None:
        """A beat-aligned synthesized kick pattern covering ``span`` (``dead_air_fill='808'``).

        Built from MixStem's re-drum engine (:func:`~mixstem.audio.sequencer.render_pattern`
        + the synthesized 808 kit) at the track's own tempo, so the pattern locks to the
        output grid: index 0 is a downbeat, which the caller aligns to the bar line before the
        gap. The pattern is a 4-on-the-floor kick with an 808 sub on beats 1 and 3, plus a hat
        laid on a per-tempo fine grid — chosen so no two onsets are more than
        :data:`DEAD_AIR_808_MAX_IOI_SEC` apart — so the beat literally never stops even on a
        slow half-time record where quarter-note kicks alone would leave 0.6 s between hits.
        """
        spb = ctx.seconds_per_bar
        sr = ctx.sample_rate
        if spb <= 0 or span <= 0:
            return None
        bar_samples = spb * sr
        # Hat subdivision fine enough to keep every onset within the verification window,
        # rounded up to a multiple of 4 so the kick still lands on the quarter notes.
        raw = max(8, int(math.ceil(spb / DEAD_AIR_808_MAX_IOI_SEC)))
        steps = ((raw + 3) // 4) * 4
        kick_stride = max(1, steps // 4)
        # One bar of the pattern; render_pattern places a list index at its absolute step and
        # does NOT repeat per bar, so we render exactly one bar and tile it across the span.
        pattern = {
            "kick": [110 if i % kick_stride == 0 else 0 for i in range(steps)],
            "hat": [60] * steps,
            "eight08": [
                100 if i == 0 else (78 if i == steps // 2 else 0) for i in range(steps)
            ],
        }
        try:
            bar = render_pattern(
                pattern,
                bars=1,
                seconds_per_bar=spb,
                sr=sr,
                kit="808",
                steps_per_bar=steps,
            )
        except Exception:  # noqa: BLE001 - a synth defect must not fail the render
            log.debug("808 fill synthesis raised; falling back", exc_info=True)
            return None
        if bar.size == 0:
            return None
        unit = np.tile(bar[:, None], (1, ctx.channels)).astype(np.float32)
        return self._tile_unit(unit, span, xf)

    # ── re-drum (step-sequenced kit over/into a block) ──────────────────────────

    def _redrum_for_block(self, ctx: _Ctx, block: Block) -> ReDrumSpec | None:
        """The first re-drum spec targeting ``block``, or ``None``.

        First-match-wins, so a request that carries a specific spec ("hook 2") ahead of a
        catch-all ("*") applies the specific one to that block and the catch-all elsewhere.
        """
        for spec in ctx.redrum:
            if spec.matches(block.name):
                return spec
        return None

    def _redrum_root_hz(self, ctx: _Ctx, spec: ReDrumSpec) -> float | None:
        """808 root frequency for ``spec``: its own note, else the track key, else the kit
        default (``None`` lets :func:`render_pattern` pick the kit's own root)."""
        if spec.root_note:
            return note_to_hz(spec.root_note, spec.root_octave)
        root = _key_root_note(ctx.track_key)
        if root is not None:
            return note_to_hz(root, spec.root_octave)
        return None

    def _apply_redrum(
        self,
        ctx: _Ctx,
        block: Block,
        spec: ReDrumSpec,
        chunk: np.ndarray,
        lead_in: int,
        out_len: int,
    ) -> None:
        """Mix ``spec``'s sequenced kit pattern onto ``chunk``'s body, in place.

        The pattern is voiced for exactly ``block.length_bars`` at the output's own
        seconds-per-bar, so its hits fall on the same integer-sample grid the renderer
        assembled the block against — no alignment step, and index 0 is the block's
        downbeat. Only the body (``chunk[lead_in:]``) is touched: the ``lead_in`` pre-roll
        is the previous block's crossfade tail and belongs to the seam, not to these bars.
        A synth defect must never fail the render, so any error degrades to "block as built".
        """
        try:
            bed = render_pattern(
                spec.pattern,
                bars=block.length_bars,
                seconds_per_bar=ctx.seconds_per_bar,
                sr=ctx.sample_rate,
                kit=spec.kit,
                steps_per_bar=spec.steps_per_bar,
                level_db=spec.level_db,
                root_hz=self._redrum_root_hz(ctx, spec),
                per_instrument_db=spec.per_instrument_db or None,
            )
        except Exception:  # noqa: BLE001 - a synth defect must not fail the render
            log.debug("re-drum synthesis raised; block left as built", exc_info=True)
            ctx.warn(
                "low_confidence",
                f"re-drum on {block.name!r} failed to synthesize",
                "block rendered without the added drums",
            )
            return
        if bed.size == 0:
            return
        body = chunk[lead_in:]
        n = min(bed.shape[0], body.shape[0])
        if n <= 0:
            return
        # bed is mono; (n, 1) broadcasts across however many output channels the bus has.
        body[:n] += bed[:n, None].astype(np.float32)
        ctx.note(
            f"re-drum [{spec.mode}] {spec.kit} on {block.name} "
            f"({block.length_bars} bars, {len(spec.pattern)} voices)"
        )

    def _tile_from_stem(
        self, ctx: _Ctx, arr: np.ndarray, anchor: int, cycle: int, need: int, xf: int
    ) -> np.ndarray:
        """Tile ``need`` output frames from the loop cycle at ``arr[anchor:anchor+cycle]``.

        Mirrors the loop-repeat path in :meth:`_build_stem_chunk`: each cycle re-reads the
        same source anchor (so every repeat is identical) and is equal-power crossfaded
        onto the previous cycle's tail via :func:`_splice_into`, with the pre-roll read from
        immediately before the loop start — a butt-joined loop clicks on every cycle.
        """
        if cycle <= 0 or need <= 0:
            return np.zeros((max(0, need), ctx.channels), dtype=np.float32)
        out = np.zeros((need, ctx.channels), dtype=np.float32)
        pos = 0
        first = True
        while pos < need:
            take = min(cycle, need - pos)
            body = _gather(arr, anchor, take)
            if first:
                out[pos : pos + take] = body
                first = False
            else:
                pre = _gather(arr, anchor - xf, xf) if xf > 0 else None
                _splice_into(out, pos, body, pre)
            pos += take
        return out

    def _tile_unit(self, unit: np.ndarray, need: int, xf: int) -> np.ndarray:
        """Tile an in-memory ``unit`` to ``need`` frames, crossfading at each loop join."""
        if unit.size == 0 or need <= 0:
            return np.zeros((max(0, need), unit.shape[1] if unit.ndim > 1 else 1),
                            dtype=np.float32)
        ch = unit.shape[1] if unit.ndim > 1 else 1
        out = np.zeros((need, ch), dtype=np.float32)
        ul = unit.shape[0]
        pos = 0
        first = True
        pre = unit[-xf:] if xf > 0 and ul >= xf else None
        while pos < need:
            take = min(ul, need - pos)
            body = unit[:take]
            if first:
                out[pos : pos + take] = body
                first = False
            else:
                _splice_into(out, pos, body, pre)
            pos += take
        return out

    def _last_non_silent_bar(
        self, bus: np.ndarray, before: int, bar_samples: int
    ) -> np.ndarray | None:
        """The one-bar window of ``bus`` ending at the last audible sample before ``before``.

        The fallback loop source when the arrangement has no drum candidate: better to
        repeat the record's own last audible bar than to leave a hole.
        """
        a = max(0, before - bar_samples)
        unit = bus[a:before]
        if unit.size == 0 or _rms_dbfs(unit) <= DEAD_AIR_SILENCE_FLOOR_DBFS:
            return None
        return unit.copy()

    # ── fades, tails, envelopes ─────────────────────────────────────────────

    def _apply_block_fade(
        self, ctx: _Ctx, block: Block, chunk: np.ndarray, lead_in: int, out_len: int
    ) -> None:
        """Apply ``Block.fade`` to the block body — over 8 bars, not the whole block."""
        if block.fade not in ("in", "out"):
            return
        bars = min(FADE_TAIL_BARS, block.length_bars)
        length = int(round(bars * ctx.seconds_per_bar * ctx.sample_rate))
        length = max(1, min(length, out_len))
        body = chunk[lead_in:]
        if block.fade == "out":
            _apply_tail_fade(body, length)
            ctx.note(f"{block.name}: fade out over the last {bars} bars")
        else:
            _apply_head_fade(body, length)
            ctx.note(f"{block.name}: fade in over the first {bars} bars")

    def _vocal_tail_in(self, ctx: _Ctx, body: np.ndarray) -> bool:
        """True when the vocal is still sounding in the last 200 ms of ``body``."""
        if body.size == 0:
            return False
        w = min(body.shape[0], int(round(VOCAL_TAIL_WINDOW_MS * ctx.sample_rate / 1000.0)))
        if w <= 0:
            return False
        return _rms_dbfs(body[-w:]) > VOCAL_TAIL_FLOOR_DBFS

    def _detect_vocal_tail(
        self, ctx: _Ctx, block: Block, anchor: int, out_len: int, is_last: bool
    ) -> bool:
        """Vocal-tail check for a block rendered from the original mixdown.

        The mixdown has no separable vocal, so the check runs against the vocals *stem*
        over the same source window — which is exactly what that stem is for.
        """
        if is_last or block.level("vocals") <= 0.0:
            return False
        vocals = ctx.stems.get("vocals")
        if vocals is None:
            return False
        w = int(round(VOCAL_TAIL_WINDOW_MS * ctx.sample_rate / 1000.0))
        if w <= 0:
            return False
        return _rms_dbfs(_gather(vocals, anchor + out_len - w, w)) > VOCAL_TAIL_FLOOR_DBFS

    def _duck_mixdown_tail(self, ctx: _Ctx, chunk: np.ndarray) -> None:
        """Duck the tail of a mixdown block when a vocal is hanging over the seam.

        Less surgical than the stem-only fade — with no separated vocal on this path the
        whole mix has to come down — so it is deliberately short and shallow: enough to
        stop the word dead on the bar line, not enough to read as a fade.
        """
        n = min(chunk.shape[0], int(round(VOCAL_TAIL_FADE_MS * ctx.sample_rate / 1000.0)))
        if n <= 0:
            return
        t = np.linspace(0.0, 1.0, n, dtype=np.float64)
        env = (1.0 - 0.45 * (0.5 * (1.0 - np.cos(math.pi * t)))).astype(np.float32)
        chunk[-n:] *= env[:, None]

    # ── mastering + output ──────────────────────────────────────────────────

    def _normalise(
        self, ctx: _Ctx, bus: np.ndarray, target_lufs: float | None
    ) -> tuple[float | None, float | None]:
        """Loudness-normalise ``bus`` in place; return ``(peak_dbtp, lufs)`` as written.

        Two stages, in this order: gain to the integrated target, then pull back if the
        true peak exceeds the ceiling. Pulling back *after* is what keeps the output from
        clipping while staying as close to target as the material allows — and the
        returned LUFS is re-measured after the pull-back, so the number the queue reports
        is the number actually in the file.
        """
        if _pyln is None:
            ctx.note("pyloudnorm unavailable — output left at source level")
        measured = measure_loudness(bus, ctx.sample_rate)
        if target_lufs is not None and measured is not None:
            gain_db = max(-24.0, min(24.0, float(target_lufs) - measured))
            bus *= np.float32(db_to_gain(gain_db))
            ctx.note(
                f"loudness: {measured:.2f} LUFS -> target {float(target_lufs):.1f} "
                f"({gain_db:+.2f} dB)"
            )
        elif target_lufs is not None:
            ctx.warn(
                "low_confidence",
                "integrated loudness could not be measured; output left at source level",
                "check the render manually before playing it out",
            )

        peak = true_peak_dbfs(bus, ctx.sample_rate)
        if peak is not None and peak > TRUE_PEAK_CEILING_DBTP:
            trim = TRUE_PEAK_CEILING_DBTP - peak
            bus *= np.float32(db_to_gain(trim))
            ctx.note(f"true peak {peak:+.2f} dBTP -> ceiling ({trim:+.2f} dB)")
            peak = true_peak_dbfs(bus, ctx.sample_rate)
        if _resample_poly is None:
            ctx.note("scipy unavailable — peak reported is a sample peak, not a true peak")

        return peak, measure_loudness(bus, ctx.sample_rate)

    def _write(self, ctx: _Ctx, bus: np.ndarray, request: RenderRequest) -> Path:
        """Write ``bus`` to ``request.output_path`` atomically; return the final path.

        Temp file in the destination directory, then ``os.replace``. A crash or a full
        disk can therefore never leave a half-length "[Extended Mix]" sitting in the
        user's music folder looking like a finished edit.
        """
        out_path = Path(request.output_path)
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise RenderError(
                f"cannot create output directory {out_path.parent}: {exc}"
            ) from exc

        fmt = (request.output_format or "aiff").lower()
        data = bus
        if self._dither and int(request.bit_depth) <= 16 and fmt in ("aiff", "wav"):
            data = _dither(bus, int(request.bit_depth))
        np.clip(data, -1.0, 1.0, out=data)

        suffix = out_path.suffix or f".{fmt}"
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{out_path.stem}.", suffix=f"{suffix}.part", dir=str(out_path.parent)
        )
        os.close(fd)
        tmp = Path(tmp_name)
        try:
            if fmt == "mp3":
                _write_mp3(tmp, data, ctx.sample_rate)
            else:
                sf.write(
                    str(tmp),
                    data,
                    ctx.sample_rate,
                    subtype=_subtype_for(int(request.bit_depth)),
                    format="AIFF" if fmt == "aiff" else "WAV",
                )
            os.replace(tmp, out_path)
        except Exception as exc:  # noqa: BLE001 - always clean up the partial file
            tmp.unlink(missing_ok=True)
            raise RenderError(f"failed writing {out_path.name}: {exc}") from exc
        return out_path

    # ── reporting ───────────────────────────────────────────────────────────

    def _to_splice_points(self, ctx: _Ctx, seams: Iterable[_Seam]) -> list[SplicePoint]:
        """Turn internal seam records into the auditionable list ARRANGE renders."""
        points: list[SplicePoint] = []
        for seam in seams:
            confidence, reason = _verdict(seam)
            points.append(
                SplicePoint(
                    index=seam.index,
                    from_block=seam.from_block,
                    to_block=seam.to_block,
                    at_bar=seam.at_bar,
                    at_sec=seam.at_sample / float(ctx.sample_rate),
                    drift_ms=seam.drift_ms,
                    confidence=confidence,
                    reason=reason,
                )
            )
        bad = [p for p in points if p.confidence == "bad"]
        if bad:
            ctx.warn(
                "low_confidence",
                f"{len(bad)} seam(s) could not be transient-aligned within "
                f"{TRANSIENT_SEARCH_MS:.0f} ms",
                "audition those seams, or nudge the block boundary in ARRANGE",
            )
        return points

    @staticmethod
    def _emit(progress: ProgressCallback | None, fraction: float, message: str) -> None:
        """Call ``progress`` defensively — a broken callback must never fail a render."""
        if progress is None:
            return
        try:
            progress(max(0.0, min(1.0, float(fraction))), message)
        except Exception:  # noqa: BLE001
            log.debug("progress callback raised; continuing", exc_info=True)


# ─────────────────────────────────────────────────────────────────────────────
# Custom Section Builder entry point
# ─────────────────────────────────────────────────────────────────────────────


def render_custom_section(
    spec_or_block: CustomSectionSpec | Block,
    stems: StemSet,
    beatgrid: Beatgrid,
    *,
    sample_rate: int = 44100,
    crossfade_ms: float = 12.0,
    loop_variation: float = 0.62,
    loop_candidates: Sequence[LoopCandidate] | None = None,
    use_source_mixdown: bool = False,
) -> np.ndarray:
    """Render one custom section to a float32 ``(frames, channels)`` buffer.

    The function both the preview endpoint and the final render lean on: give it what the
    panel POSTs (a :class:`~mixstem.contracts.CustomSectionSpec`) or the ``Block`` that spec
    resolves to, plus the loaded stems and the source beatgrid, and it returns the section's
    audio — the chosen source region, read/looped to ``length_bars``, each kept stem at its
    dB level and semitone offset, with the whole-section pitch folded in. It is a thin wrapper
    around :meth:`StemRenderer.build_section_buffer`, so it walks the identical block-building
    code the arrangement renderer uses; nothing about a custom section is rendered twice.

    ``use_source_mixdown`` defaults to ``False`` here: a custom section is always a
    ``generated`` block, so it never takes the whole-mix passthrough, and skipping the
    mixdown load avoids decoding the full source file for a quick audition.

    Args:
        spec_or_block: The section to render. A ``CustomSectionSpec`` is resolved via
            ``to_block()``; a ``Block`` is rendered as given.
        stems: The loaded track's stems (kept for the session by the builder).
        beatgrid: The SOURCE track's grid — locates ``src_start_bar`` and sets the tempo.
        sample_rate: Output sample rate of the returned buffer.
        crossfade_ms: Internal loop-repeat crossfade (only relevant when the block loops).
        loop_variation: Drum-fill variation for looped sections.
        loop_candidates: Optional loop-finder hints, passed through for fill donors.
        use_source_mixdown: Whether to load the original mix for passthrough (off by default;
            a generated section never uses it).

    Returns:
        The section's float32 ``(frames, channels)`` buffer, un-normalised.

    Raises:
        RenderError: No usable beatgrid, no stems on disk, or a zero-length section.
    """
    block = (
        spec_or_block.to_block()
        if isinstance(spec_or_block, CustomSectionSpec)
        else spec_or_block
    )
    renderer = StemRenderer(
        beatgrid,
        loop_candidates=loop_candidates,
        use_source_mixdown=use_source_mixdown,
    )
    return renderer.build_section_buffer(
        block,
        stems,
        sample_rate=sample_rate,
        crossfade_ms=crossfade_ms,
        loop_variation=loop_variation,
        grid=beatgrid,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Module-private helpers
# ─────────────────────────────────────────────────────────────────────────────


def _verdict(seam: _Seam) -> tuple[SpliceConfidence, str]:
    """Confidence badge and reason string for one seam, in the mockup's own wording.

    Classification is done on the *rounded* drift so the badge can never contradict the
    number printed next to it — a seam reading "1.0 ms drift" must not be labelled good
    when the threshold is stated as 1 ms.
    """
    shown = round(seam.drift_ms, 1)
    smeared = seam.transient_found and shown >= DRIFT_WARN_MS
    if seam.vocal_tail:
        # A hanging vocal is handled, but it does not excuse a badly aligned transient:
        # report the worse of the two rather than hiding the smear behind the fade.
        if smeared:
            return "bad", f"VOCAL TAIL + SMEAR · {shown:.1f} ms"
        return "warn", "VOCAL TAIL AT SEAM · auto-fade applied"
    if seam.continuous:
        return "good", "CONTINUOUS · no splice"
    if not seam.transient_found:
        return "good", "GRID-ALIGNED · no transient in window"
    if shown < DRIFT_GOOD_MS:
        return "good", f"TRANSIENT-ALIGNED · {shown:.1f} ms drift"
    if shown < DRIFT_WARN_MS:
        return "warn", f"TRANSIENT DRIFT · {shown:.1f} ms"
    return "bad", f"TRANSIENT SMEAR · {shown:.1f} ms"


def _is_continuous(prev: Block | None, cur: Block) -> bool:
    """True when ``cur`` is literally the next bars of the record after ``prev``.

    A continuous pair must NOT be crossfaded: the two sides are the same correlated audio,
    so an equal-power sum would put a +3 dB bump right on the bar line. A sample-exact
    butt join is already perfect.
    """
    if prev is None:
        return False
    if prev.source != "source" or cur.source != "source":
        return False
    if prev.src_start_bar is None or cur.src_start_bar is None:
        return False
    if cur.src_start_bar != prev.src_start_bar + prev.length_bars:
        return False
    return all(abs(prev.level(n) - cur.level(n)) < 1e-6 for n in STEM_NAMES)


def _loop_shape(block: Block) -> tuple[int, int]:
    """``(loop_length_bars, repeat_count)`` for a block.

    ``loop_from`` is authoritative when present. Otherwise a generated block named "×N" is
    read as N repeats of ``length_bars / N``; anything else is one contiguous span.
    """
    if block.loop_from is not None and block.loop_from.length_bars > 0:
        loop_bars = int(block.loop_from.length_bars)
        return loop_bars, max(1, math.ceil(block.length_bars / loop_bars))
    if block.source == "generated" and block.src_start_bar is not None:
        hint = _repeat_hint(block.name)
        if hint > 1 and block.length_bars % hint == 0:
            return block.length_bars // hint, hint
    return int(block.length_bars), 1


def _find_transient(x: np.ndarray, center: int, search: int) -> int | None:
    """Index of the strongest onset within ``center ± search``, or ``None``.

    A centred moving-RMS envelope (centred so the estimate is not biased late the way a
    causal window would be), differentiated and half-wave rectified: the peak of that is
    where the attack begins. Returns ``None`` when nothing in the window rises above the
    local floor — a pad or a reverb tail has no transient to align to, and inventing one
    would be worse than trusting the grid.
    """
    if x.size == 0 or search <= 0:
        return None
    win = max(8, int(search // 8))
    a = max(0, center - search - win)
    b = min(x.shape[0], center + search + win)
    if b - a < 4 * win:
        return None
    region = _mono(x[a:b]).astype(np.float64)
    kernel = np.ones(win, dtype=np.float64) / float(win)
    env = np.sqrt(np.convolve(np.square(region), kernel, mode="same"))
    if env.size < 2:
        return None
    flux = np.diff(env, prepend=env[:1])
    np.maximum(flux, 0.0, out=flux)

    lo = max(0, (center - search) - a)
    hi = min(flux.shape[0], (center + search) - a + 1)
    if hi <= lo:
        return None
    window_flux = flux[lo:hi]
    peak = float(window_flux.max())
    env_max = float(env.max())
    # Reject non-transients. An attack that fully opens the envelope inside one analysis
    # window has a per-sample rise of about ``env_max / win``; anything below a fifth of
    # that is a swell or a reverb tail, not an onset, and there is nothing to align to.
    if peak <= 0.0 or env_max < 1e-5 or peak < 0.2 * env_max / float(win):
        return None
    return a + lo + int(np.argmax(window_flux))


def _match_channels(x: np.ndarray, channels: int) -> np.ndarray:
    """Force ``x`` to ``channels`` channels by duplicating mono or trimming extras."""
    if x.ndim == 1:
        x = x[:, None]
    if x.shape[1] == channels:
        return x
    if x.shape[1] == 1:
        return np.repeat(x, channels, axis=1)
    if x.shape[1] > channels:
        return np.ascontiguousarray(x[:, :channels])
    pad = np.repeat(x[:, -1:], channels - x.shape[1], axis=1)
    return np.concatenate([x, pad], axis=1)


def _resample(x: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Resample ``x`` from ``src_sr`` to ``dst_sr``.

    Polyphase when scipy is present, otherwise linear interpolation with a loud log line.
    Linear interpolation aliases, but a stem at the wrong rate is a guaranteed pitch error
    and this is a corner case to begin with — Demucs emits 44.1 kHz.
    """
    if src_sr == dst_sr or x.size == 0:
        return x
    if _resample_poly is not None:
        g = math.gcd(int(src_sr), int(dst_sr))
        return np.asarray(
            _resample_poly(x, int(dst_sr) // g, int(src_sr) // g, axis=0), dtype=np.float32
        )
    log.warning("scipy unavailable; resampling %d->%d by interpolation", src_sr, dst_sr)
    n_out = int(round(x.shape[0] * dst_sr / src_sr))
    t_in = np.arange(x.shape[0], dtype=np.float64)
    t_out = np.linspace(0.0, x.shape[0] - 1, n_out, dtype=np.float64)
    return np.stack(
        [np.interp(t_out, t_in, x[:, c]) for c in range(x.shape[1])], axis=1
    ).astype(np.float32)


def _dither(x: np.ndarray, bit_depth: int) -> np.ndarray:
    """Add 1-LSB TPDF dither ahead of a 16-bit (or shallower) quantisation.

    Undithered truncation to 16 bits turns the tail of a long outro fade into correlated
    quantisation distortion — which is precisely where MixStem spends 8 bars fading out,
    and precisely where a DJ is listening for the next record.
    """
    lsb = 1.0 / float(1 << max(1, int(bit_depth) - 1))
    rng = np.random.default_rng()
    noise = rng.random(x.shape, dtype=np.float32) - rng.random(x.shape, dtype=np.float32)
    return x + noise * np.float32(lsb)


def _subtype_for(bit_depth: int) -> str:
    """libsndfile subtype for a bit depth, defaulting to 16-bit PCM."""
    return {8: "PCM_S8", 16: "PCM_16", 24: "PCM_24", 32: "PCM_32"}.get(
        int(bit_depth), "PCM_16"
    )


def _write_mp3(path: Path, data: np.ndarray, sample_rate: int) -> None:
    """Write MP3 via libsndfile, falling back to ffmpeg.

    Raises on failure — the caller removes the temp file and reports a ``RenderError``.
    """
    try:
        sf.write(str(path), data, sample_rate, format="MP3")
        return
    except Exception as exc:  # noqa: BLE001
        log.debug("libsndfile MP3 write failed (%s); trying ffmpeg", exc)

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RenderError("MP3 output needs ffmpeg on PATH and libsndfile refused it")
    wav = path.with_suffix(".wav.tmp")
    try:
        sf.write(str(wav), data, sample_rate, subtype="PCM_24", format="WAV")
        subprocess.run(
            [ffmpeg, "-y", "-loglevel", "error", "-i", str(wav), "-b:a", "320k", str(path)],
            check=True,
            capture_output=True,
        )
    finally:
        wav.unlink(missing_ok=True)


def _ffmpeg_decode(path: Path, sample_rate: int) -> np.ndarray | None:
    """Decode ``path`` to float32 stereo at ``sample_rate`` via ffmpeg.

    The escape hatch for containers libsndfile will not open (m4a, some mp3s). Returns
    ``None`` on any failure — the caller treats an undecodable stem as a missing one.
    """
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None
    try:
        proc = subprocess.run(
            [
                ffmpeg, "-v", "error", "-i", str(path),
                "-f", "f32le", "-acodec", "pcm_f32le",
                "-ac", "2", "-ar", str(int(sample_rate)), "-",
            ],
            check=True,
            capture_output=True,
        )
    except (subprocess.CalledProcessError, OSError) as exc:
        log.warning("ffmpeg could not decode %s: %s", path, exc)
        return None
    raw = np.frombuffer(proc.stdout, dtype=np.float32)
    if raw.size == 0:
        return None
    return raw.reshape(-1, 2).copy()
