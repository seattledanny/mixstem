"""Time-preserving pitch shifting — the one DSP primitive the Custom Section Builder adds.

Everything in MixStem up to now moves audio in time but never in pitch: the renderer locks
every bar to the grid and refuses to time-stretch (see ``render.py``'s module docstring).
The Custom Section Builder is the first place a DJ asks MixStem to move *pitch* — pitch the
vocals down five semitones for the chopped-and-screwed effect, nudge a whole section to sit
in the neighbouring key for a harmonic blend — and it must do so **without touching tempo**.
The output is the same number of samples as the input; only the perceived pitch changes, so
the bar math in ``render.py`` stays exactly as sample-accurate as it was.

That "length is invariant" property is load-bearing, not cosmetic. The renderer assembles a
block by writing ``out_len`` samples per stem into a fixed slot on the mix bus; a pitch
shifter that returned a different length would tear the block off the grid and every seam
after it would drift. So :func:`pitch_shift` guarantees the returned array has the same frame
count as the input, padding or trimming by at most a couple of samples if the backend's
internal STFT/OLA rounding lands off by one.

Backends
--------
* **librosa** (default, always present): ``librosa.effects.pitch_shift`` is a pure-Python
  phase vocoder. It ships in the venv, needs no external binary, and is the guaranteed
  working path. Small shifts are effectively transparent; large vocal shifts carry the
  characteristic phase-vocoder "smear", which for the −5 st chopped effect is *wanted*.
* **rubberband** (optional quality upgrade): if the ``rubberband`` CLI is on ``PATH`` and
  ``pyrubberband`` imports, it is used instead — its formant/transient handling is cleaner
  on vocals. This is strictly a bonus: there is **no hard dependency** on it, detection is
  lazy and cached, and any failure falls straight back to librosa.

Zero-shift is a true passthrough: ``pitch_shift(x, sr, 0)`` returns ``x`` untouched, so a
stem with no pitch offset pays no quality cost and no CPU — the renderer only calls this when
``Block.effective_pitch(stem)`` is non-zero anyway, but the guard keeps the function honest
for direct callers and tests.
"""

from __future__ import annotations

import logging
import math
import shutil

import numpy as np

log = logging.getLogger(__name__)

__all__ = [
    "pitch_shift",
    "semitone_ratio",
    "rubberband_available",
]

#: Shifts smaller than this (in semitones) are treated as zero — a passthrough. A hundredth
#: of a semitone is one cent, well below audibility, and running the phase vocoder for it
#: would add smear for no musical gain.
_PASSTHROUGH_EPS: float = 1e-3

#: Buffers shorter than this many frames are returned unshifted. A phase vocoder needs at
#: least an analysis window of context; a sub-millisecond fragment has nothing to shift and
#: some backends raise on it. Musically irrelevant — no audible section is this short.
_MIN_SHIFT_FRAMES: int = 64

#: Cached result of the (filesystem + import) probe for the rubberband backend.
_RB_AVAILABLE: bool | None = None


def semitone_ratio(semitones: float) -> float:
    """Frequency ratio for a pitch move of ``semitones`` (``2 ** (semitones / 12))``.

    Exposed because a couple of callers (tests, any future resampling shortcut) want the
    ratio without importing the whole shifter, and because stating it once keeps the
    twelve-tone-equal-temperament assumption in exactly one place.
    """
    return float(2.0 ** (float(semitones) / 12.0))


def rubberband_available() -> bool:
    """True when the optional rubberband backend can be used, probed once and cached.

    Requires both the ``rubberband`` CLI on ``PATH`` *and* an importable ``pyrubberband``
    shim. Anything missing → ``False`` and librosa is used. The probe is cached because it
    hits the filesystem and an import, and the answer cannot change within a process.
    """
    global _RB_AVAILABLE
    if _RB_AVAILABLE is not None:
        return _RB_AVAILABLE
    ok = False
    if shutil.which("rubberband"):
        try:  # pragma: no cover - depends on optional binary being installed
            import pyrubberband  # noqa: F401

            ok = True
        except Exception:  # noqa: BLE001 - any import trouble means "no rubberband"
            ok = False
    _RB_AVAILABLE = ok
    return ok


def pitch_shift(
    samples: np.ndarray,
    sr: int,
    semitones: float,
    *,
    backend: str | None = None,
) -> np.ndarray:
    """Shift ``samples`` by ``semitones`` while preserving its length (and therefore tempo).

    Args:
        samples: Audio as a float array. Either mono ``(n,)`` or interleaved-by-column
            ``(n, channels)`` — the same frames-first layout the renderer and soundfile use.
            Each channel is shifted independently.
        sr: Sample rate in Hz.
        semitones: Pitch offset. Positive is up, negative is down. ``±12`` is an octave.
            ``0`` (within a cent) is a passthrough. NaN/inf are treated as ``0``.
        backend: Force ``"librosa"`` or ``"rubberband"``. ``None`` (default) auto-selects
            rubberband when available, else librosa.

    Returns:
        A float32 array the **same shape** as ``samples``. For a zero shift the input array
        is returned unchanged (bit-identical), so a no-op costs nothing.

    Design notes:
        * **Length is guaranteed.** Whatever the backend returns is trimmed or zero-padded
          back to the input frame count. Backends aim to preserve length but can land a
          sample or two off from OLA rounding; the renderer's grid math cannot tolerate even
          that, so it is corrected here rather than at every call site.
        * **Tempo is untouched.** This is a pure pitch move — no time-stretch, no resample of
          the timeline. Pitching only the vocals down is the chopped-and-screwed effect; a
          whole-section nudge re-keys the block for a blend. Both keep the bars on the grid.
        * **Defensive.** A tiny buffer, a non-finite shift, or a backend failure all degrade
          to returning the (length-correct) input rather than raising into an audio render.
    """
    arr = np.asarray(samples)
    semis = float(semitones)

    # Passthrough: zero (or non-finite) shift returns the input untouched. This is what
    # makes "no pitch offset" free and bit-identical — the property tests rely on it.
    if not math.isfinite(semis) or abs(semis) < _PASSTHROUGH_EPS:
        return samples if isinstance(samples, np.ndarray) else arr

    if arr.dtype != np.float32:
        arr = arr.astype(np.float32)

    n = int(arr.shape[0]) if arr.ndim >= 1 else 0
    if n < _MIN_SHIFT_FRAMES or arr.size == 0:
        # Nothing meaningful to shift; hand back a length-correct copy so the caller's slot
        # is filled and no exception escapes into the render.
        log.debug("pitch_shift: buffer of %d frames too short to shift; returning as-is", n)
        return arr.copy()

    srate = int(sr) if sr and sr > 0 else 44100
    chosen = backend or ("rubberband" if rubberband_available() else "librosa")

    try:
        if chosen == "rubberband":
            shifted = _shift_rubberband(arr, srate, semis)
        else:
            shifted = _shift_librosa(arr, srate, semis)
    except Exception as exc:  # noqa: BLE001 - a shift must never fail a render
        if chosen == "rubberband":
            # The bonus backend faltered — fall back to the guaranteed one before giving up.
            try:
                shifted = _shift_librosa(arr, srate, semis)
            except Exception as exc2:  # noqa: BLE001
                log.warning("pitch_shift failed on both backends (%s / %s); passing "
                            "audio through unshifted", exc, exc2)
                return arr.copy()
        else:
            log.warning("pitch_shift failed (%s); passing audio through unshifted", exc)
            return arr.copy()

    out = np.ascontiguousarray(np.asarray(shifted, dtype=np.float32))
    return _fix_time_length(out, n)


# ─────────────────────────────────────────────────────────────────────────────
# Backends
# ─────────────────────────────────────────────────────────────────────────────


def _shift_librosa(arr: np.ndarray, sr: int, semitones: float) -> np.ndarray:
    """Phase-vocoder shift via librosa. Handles mono ``(n,)`` and multichannel ``(n, ch)``.

    librosa works along the LAST axis and treats leading axes as a batch, while our audio is
    frames-first, so a multichannel buffer is transposed to ``(channels, n)`` for the call
    and back again. Each channel is shifted with identical parameters.
    """
    import librosa

    if arr.ndim == 1:
        return librosa.effects.pitch_shift(arr, sr=sr, n_steps=float(semitones))
    # (n, channels) -> (channels, n) so time is the last axis librosa expects.
    y = np.ascontiguousarray(arr.T)
    shifted = librosa.effects.pitch_shift(y, sr=sr, n_steps=float(semitones))
    return np.ascontiguousarray(np.asarray(shifted).T)


def _shift_rubberband(arr: np.ndarray, sr: int, semitones: float) -> np.ndarray:
    """Higher-quality shift via the rubberband CLI (through pyrubberband), when installed.

    pyrubberband already speaks the frames-first ``(n,)`` / ``(n, channels)`` layout, so no
    transpose is needed. Only reached when :func:`rubberband_available` (or an explicit
    ``backend="rubberband"``) selected it.
    """
    import pyrubberband as pyrb  # pragma: no cover - optional dependency

    return pyrb.pitch_shift(arr, sr, float(semitones))


def _fix_time_length(x: np.ndarray, n: int) -> np.ndarray:
    """Force ``x`` to exactly ``n`` frames along axis 0 by trimming or zero-padding.

    The correction is at most a handful of samples of OLA/STFT rounding. Padding with zeros
    (rather than reflecting) is right for the renderer: any pad lands at a block edge that is
    already crossfaded, so silence there is inaudible and never introduces a click.
    """
    m = int(x.shape[0]) if x.ndim >= 1 else 0
    if m == n:
        return x
    if m > n:
        return np.ascontiguousarray(x[:n])
    pad_shape = (n - m,) + x.shape[1:]
    return np.concatenate([x, np.zeros(pad_shape, dtype=x.dtype)], axis=0)
