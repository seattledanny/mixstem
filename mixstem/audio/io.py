"""Decode, resample and write audio. The only module that shells out to ffmpeg.

Owned by the audio-IO agent. Expected surface: loading a source file to float32 samples
at a known sample rate, writing AIFF/WAV/MP3, and probing duration/tags without a full
decode. Every entry point must handle malformed and zero-length files defensively.

Channel layout — read this before using anything here
-----------------------------------------------------
Every sample array that crosses a MixStem module boundary is **channel-first float32**,
shape ``(channels, frames)``, values nominally in ``[-1.0, 1.0]``.

WHY channel-first: librosa, Demucs and torchaudio are all channel-first, and the render
stage spends its life slicing *time*, which is the fast axis in a C-contiguous
``(channels, frames)`` array. ``soundfile`` is frame-first, so this module transposes at
the libsndfile boundary and nowhere else — if you find yourself transposing in
``render.py`` or ``loops.py``, something upstream is wrong.

Decode-once discipline
----------------------
A 4-minute stereo track at 44.1 kHz float32 is ~42 MB; an 8-minute one ~84 MB. Decoding is
also the single slowest non-Demucs step in the pipeline. So: **decode once per operation
and pass the array around.** Nothing in this module memoises for you — that is deliberate,
because a hidden cache of 84 MB buffers is worse than a slow call. Use
:func:`load_audio` at the top of a stage, then :meth:`AudioBuffer.slice_seconds` /
:func:`slice_frames` for every sub-range you need.

Duration truth
--------------
:func:`probe` reads the *header*. For CBR wav/aiff/flac the header is exact; for VBR mp3
without a Xing/VBRI frame it is a bitrate extrapolation and can be off by seconds.
:attr:`AudioProbe.duration_is_estimated` flags that case, and :func:`measure_duration`
decodes to get the real number. A decoded :class:`AudioBuffer` is always the truth —
``buf.duration_sec`` is derived from the sample count, never from a header.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Literal, Mapping, Sequence

import numpy as np

from ..contracts import TrackInfo

__all__ = [
    "AudioIOError",
    "DecodeError",
    "EncodeError",
    "MissingToolError",
    "AudioBuffer",
    "AudioProbe",
    "DEFAULT_SAMPLE_RATE",
    "OutputFormat",
    "ffmpeg_path",
    "ffprobe_path",
    "tools_available",
    "probe",
    "measure_duration",
    "read_tags",
    "track_info",
    "load_audio",
    "load_aligned",
    "write_audio",
    "resample",
    "to_mono",
    "to_channels",
    "as_channel_first",
    "slice_frames",
    "slice_seconds",
    "peak_dbfs",
    "rms",
    "linear_to_db",
    "db_to_linear",
    "apply_gain",
    "fade",
]

log = logging.getLogger(__name__)

DEFAULT_SAMPLE_RATE = 44100
"""MixStem's working rate. Demucs emits 44100 and AIFF edits ship at 44100, so resampling
anywhere in the middle of the pipeline is a bug, not a feature."""

OutputFormat = Literal["aiff", "wav", "mp3", "flac"]

#: Formats libsndfile handles directly. Everything else goes out through ffmpeg.
_SOUNDFILE_FORMATS: dict[str, str] = {"aiff": "AIFF", "aif": "AIFF", "wav": "WAV", "flac": "FLAC"}

#: Extensions we will attempt to decode. Not a whitelist — ffmpeg is tried on anything.
_KNOWN_INPUT_SUFFIXES = frozenset(
    {".mp3", ".wav", ".aif", ".aiff", ".aifc", ".flac", ".m4a", ".mp4", ".ogg", ".opus", ".wma"}
)

#: Generous but finite. A stuck ffmpeg on a corrupt file must not wedge the job runner.
_SUBPROCESS_TIMEOUT_SEC = 900

#: Homebrew's bin is not always on PATH under a pywebview/launchd process.
_TOOL_FALLBACK_DIRS = ("/opt/homebrew/bin", "/usr/local/bin", "/usr/bin")


# ─────────────────────────────────────────────────────────────────────────────
# Errors
# ─────────────────────────────────────────────────────────────────────────────


class AudioIOError(RuntimeError):
    """Base class for every failure raised by this module.

    WHY a dedicated base: the job runner needs to distinguish "this file is broken, fail
    the job with a user-facing message" from a genuine bug in MixStem. Everything
    reachable through bad *input* raises a subclass of this; everything else is a real
    exception and should propagate.
    """


class DecodeError(AudioIOError):
    """A file could not be turned into samples (missing, unreadable, empty, corrupt)."""


class EncodeError(AudioIOError):
    """Samples could not be written to disk in the requested format."""


class MissingToolError(AudioIOError):
    """ffmpeg/ffprobe is not installed or not reachable on PATH."""


# ─────────────────────────────────────────────────────────────────────────────
# Tool discovery
# ─────────────────────────────────────────────────────────────────────────────


def _which(name: str) -> str | None:
    """Locate ``name`` on PATH, falling back to the usual macOS install dirs."""
    found = shutil.which(name)
    if found:
        return found
    for d in _TOOL_FALLBACK_DIRS:
        candidate = Path(d) / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def ffmpeg_path() -> str:
    """Absolute path to ffmpeg.

    Raises:
        MissingToolError: if ffmpeg cannot be found.
    """
    p = _which("ffmpeg")
    if not p:
        raise MissingToolError(
            "ffmpeg was not found. Install it with `brew install ffmpeg` — MixStem needs it "
            "to decode mp3/m4a and to write mp3."
        )
    return p


def ffprobe_path() -> str:
    """Absolute path to ffprobe.

    Raises:
        MissingToolError: if ffprobe cannot be found.
    """
    p = _which("ffprobe")
    if not p:
        raise MissingToolError(
            "ffprobe was not found. Install it with `brew install ffmpeg` — MixStem needs it "
            "to read track durations and tags."
        )
    return p


def tools_available() -> bool:
    """True when both ffmpeg and ffprobe are reachable.

    Checked at startup so the UI can say "install ffmpeg" once instead of failing every
    job individually.
    """
    return _which("ffmpeg") is not None and _which("ffprobe") is not None


def _run(cmd: Sequence[str], *, stdin: bytes | None = None, what: str) -> subprocess.CompletedProcess[bytes]:
    """Run a subprocess with a timeout, translating failures into ``AudioIOError``.

    WHY not ``check=True``: ffmpeg exits non-zero on some recoverable conditions (a
    truncated final frame, an unreadable ID3v2 chunk) while still producing usable audio
    on stdout. Callers decide whether the payload is good; this helper only guarantees the
    process ran and did not hang.
    """
    try:
        return subprocess.run(
            list(cmd),
            input=stdin,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=_SUBPROCESS_TIMEOUT_SEC,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:  # pragma: no cover - needs a wedged binary
        raise AudioIOError(f"{what} timed out after {_SUBPROCESS_TIMEOUT_SEC}s") from exc
    except OSError as exc:
        raise MissingToolError(f"{what} could not be launched: {exc}") from exc


def _stderr_tail(proc: subprocess.CompletedProcess[bytes], limit: int = 400) -> str:
    """Last ``limit`` characters of a subprocess's stderr, for error messages."""
    text = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
    return text[-limit:]


# ─────────────────────────────────────────────────────────────────────────────
# Array helpers
# ─────────────────────────────────────────────────────────────────────────────


def as_channel_first(samples: np.ndarray) -> np.ndarray:
    """Coerce ``samples`` to a C-contiguous float32 ``(channels, frames)`` array.

    Accepts 1-D mono, 2-D channel-first, and — only when unambiguous — 2-D frame-first.

    WHY the ambiguity rule: a ``(2, N)`` array is channel-first stereo and a ``(N, 2)``
    array is frame-first stereo, and for ``N == 2`` there is no way to tell. Rather than
    guess, this function treats "first axis is small" as channel-first and everything else
    as frame-first, which is correct for every real audio buffer (no one has 3+ channels
    and 2 frames). A degenerate 2×2 buffer is treated as channel-first.
    """
    arr = np.asarray(samples)
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32, copy=False)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    elif arr.ndim == 2:
        rows, cols = arr.shape
        if rows > 8 and cols <= 8:
            # Frame-first (N, channels) — the shape libsndfile hands back.
            arr = arr.T
    else:
        raise ValueError(f"expected 1-D or 2-D samples, got shape {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.float32)


def to_mono(samples: np.ndarray) -> np.ndarray:
    """Downmix to a single channel by averaging, returning shape ``(1, frames)``.

    Averaging (not summing) keeps the peak in range so a mono fold-down never clips a
    buffer that was legal in stereo.
    """
    arr = as_channel_first(samples)
    if arr.shape[0] == 1:
        return arr
    return np.ascontiguousarray(arr.mean(axis=0, keepdims=True, dtype=np.float32))


def to_channels(samples: np.ndarray, channels: int) -> np.ndarray:
    """Force ``samples`` to exactly ``channels`` channels.

    Fewer channels than requested are duplicated (mono → stereo); more are averaged down
    to mono first and then duplicated, so a 5.1 source still produces a sane stereo bed.
    """
    if channels < 1:
        raise ValueError(f"channels must be >= 1, got {channels}")
    arr = as_channel_first(samples)
    have = arr.shape[0]
    if have == channels:
        return arr
    if have > channels:
        if channels == 1:
            return to_mono(arr)
        arr = to_mono(arr)
        have = 1
    reps = int(math.ceil(channels / max(have, 1)))
    return np.ascontiguousarray(np.tile(arr, (reps, 1))[:channels, :])


def slice_frames(samples: np.ndarray, start: int, end: int) -> np.ndarray:
    """Return ``samples[:, start:end]``, clamped to the buffer and never negative-length.

    WHY clamping rather than raising: arrangement math routinely asks for a bar that runs
    a few milliseconds past the end of the record (the beatgrid extrapolates past the last
    detected bar by design). Returning a short — possibly empty — slice and letting the
    caller pad is correct; an IndexError here would fail an otherwise good render.
    """
    arr = as_channel_first(samples)
    n = arr.shape[1]
    a = max(0, min(int(start), n))
    b = max(a, min(int(end), n))
    return arr[:, a:b]


def slice_seconds(
    samples: np.ndarray, sample_rate: int, start_sec: float, end_sec: float
) -> np.ndarray:
    """Time-domain equivalent of :func:`slice_frames`. Rounds to the nearest sample."""
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
    return slice_frames(
        samples, int(round(start_sec * sample_rate)), int(round(end_sec * sample_rate))
    )


def linear_to_db(x: float) -> float:
    """Amplitude ratio → dB. Silence maps to ``-inf``; callers scrub that at the boundary."""
    x = abs(float(x))
    if x <= 0.0:
        return float("-inf")
    return 20.0 * math.log10(x)


def db_to_linear(db: float) -> float:
    """dB → amplitude ratio."""
    return float(10.0 ** (float(db) / 20.0))


def peak_dbfs(samples: np.ndarray) -> float:
    """True sample peak in dBFS (negative for anything below full scale).

    Returns ``-inf`` for digital silence and for an empty buffer.
    """
    arr = np.asarray(samples)
    if arr.size == 0:
        return float("-inf")
    return linear_to_db(float(np.max(np.abs(arr))))


def rms(samples: np.ndarray) -> float:
    """Mean RMS amplitude across all channels, linear (not dB). ``0.0`` when empty."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(arr))))


def apply_gain(samples: np.ndarray, gain: float) -> np.ndarray:
    """Scale ``samples`` by a linear ``gain``, returning a new array.

    Unity gain short-circuits to avoid a pointless 42 MB copy in the common case where a
    block passes a stem through untouched.
    """
    arr = as_channel_first(samples)
    if gain == 1.0:
        return arr
    return np.ascontiguousarray(arr * np.float32(gain))


def fade(samples: np.ndarray, kind: Literal["in", "out"], frames: int | None = None) -> np.ndarray:
    """Apply an equal-power fade over ``frames`` samples at the head or tail.

    Equal-power (``sin``/``cos``) rather than linear because these envelopes exist to be
    crossfaded against each other at splices — two linear ramps sum to a 3 dB dip in the
    middle, which is exactly the audible "hole" at a seam that MixStem must not produce.

    Args:
        samples: Channel-first buffer. Not modified.
        kind: ``"in"`` ramps up from the start, ``"out"`` ramps down to the end.
        frames: Fade length in samples. ``None`` or longer than the buffer fades the
            whole buffer.

    Returns:
        A new channel-first float32 array.
    """
    arr = as_channel_first(samples).copy()
    n = arr.shape[1]
    if n == 0:
        return arr
    length = n if frames is None else max(0, min(int(frames), n))
    if length == 0:
        return arr
    # Quarter-cycle sine from 0 to 1 inclusive: a fade-in starts at true silence and
    # reaches unity on its last sample, so a fade-in and a reversed fade-out of the same
    # length sum to constant *power* when overlapped — which is what keeps a splice from
    # dipping in the middle.
    ramp = np.sin(np.linspace(0.0, math.pi / 2.0, length, dtype=np.float32))
    if kind == "in":
        arr[:, :length] *= ramp
    elif kind == "out":
        arr[:, n - length :] *= ramp[::-1]
    else:
        raise ValueError(f"fade kind must be 'in' or 'out', got {kind!r}")
    return arr


def resample(samples: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Resample a channel-first buffer from ``sr_in`` to ``sr_out``.

    Prefers ``soxr`` (the VHQ resampler librosa ships with) and falls back to
    ``scipy.signal.resample_poly``. WHY the preference order: soxr's default quality is
    transparent for music, and a cheap linear/poly resampler smears exactly the drum
    transients that every splice in MixStem is aligned to.

    Returns ``samples`` unchanged when the rates match — no copy, no cost.
    """
    arr = as_channel_first(samples)
    if sr_in <= 0 or sr_out <= 0:
        raise ValueError(f"sample rates must be > 0, got {sr_in} -> {sr_out}")
    if sr_in == sr_out or arr.shape[1] == 0:
        return arr
    try:
        import soxr  # type: ignore

        # soxr is frame-first.
        out = soxr.resample(arr.T, sr_in, sr_out, quality="VHQ")
        return np.ascontiguousarray(np.asarray(out, dtype=np.float32).T)
    except Exception:  # pragma: no cover - exercised only without soxr
        log.debug("soxr unavailable or failed; falling back to scipy.resample_poly")
    try:
        from math import gcd

        from scipy.signal import resample_poly  # type: ignore

        g = gcd(int(sr_in), int(sr_out))
        up, down = int(sr_out // g), int(sr_in // g)
        out = resample_poly(arr, up, down, axis=1)
        return np.ascontiguousarray(np.asarray(out, dtype=np.float32))
    except Exception as exc:
        raise AudioIOError(
            f"no resampler available to convert {sr_in} Hz -> {sr_out} Hz: {exc}"
        ) from exc


# ─────────────────────────────────────────────────────────────────────────────
# AudioBuffer
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(slots=True)
class AudioBuffer:
    """Decoded audio plus the two facts you always need with it.

    Unpacks like a tuple so both styles read naturally::

        buf = load_audio(path)
        y, sr = load_audio(path)          # same object, destructured

    Attributes:
        samples: Channel-first float32, shape ``(channels, frames)``.
        sample_rate: Samples per second.
        source_path: Where it came from, when known. Carried for error messages and for
            the ``TrackInfo.path`` round-trip; never used as a cache key.
    """

    samples: np.ndarray
    sample_rate: int
    source_path: Path | None = None

    def __post_init__(self) -> None:
        self.samples = as_channel_first(self.samples)
        self.sample_rate = int(self.sample_rate)
        if self.sample_rate <= 0:
            raise ValueError(f"sample_rate must be > 0, got {self.sample_rate}")
        if self.source_path is not None:
            self.source_path = Path(self.source_path)

    def __iter__(self) -> Iterator[Any]:
        """Yield ``(samples, sample_rate)`` so the buffer can be destructured."""
        yield self.samples
        yield self.sample_rate

    @property
    def channels(self) -> int:
        """Number of channels."""
        return int(self.samples.shape[0])

    @property
    def frames(self) -> int:
        """Number of sample frames."""
        return int(self.samples.shape[1])

    @property
    def duration_sec(self) -> float:
        """Exact duration from the sample count — the authoritative duration."""
        return self.frames / float(self.sample_rate)

    @property
    def is_empty(self) -> bool:
        """True when there are no frames."""
        return self.frames == 0

    def mono(self) -> AudioBuffer:
        """A mono copy (or ``self`` when already mono)."""
        if self.channels == 1:
            return self
        return AudioBuffer(to_mono(self.samples), self.sample_rate, self.source_path)

    def mono_samples(self) -> np.ndarray:
        """1-D mono view of the audio — the shape librosa wants."""
        return to_mono(self.samples)[0]

    def with_channels(self, channels: int) -> AudioBuffer:
        """A copy forced to ``channels`` channels."""
        if channels == self.channels:
            return self
        return AudioBuffer(to_channels(self.samples, channels), self.sample_rate, self.source_path)

    def resampled(self, sample_rate: int) -> AudioBuffer:
        """A copy at ``sample_rate`` (or ``self`` when the rate already matches)."""
        if sample_rate == self.sample_rate:
            return self
        return AudioBuffer(
            resample(self.samples, self.sample_rate, sample_rate), sample_rate, self.source_path
        )

    def slice_frames(self, start: int, end: int) -> AudioBuffer:
        """Sub-range by sample index, clamped. See :func:`slice_frames`."""
        return AudioBuffer(slice_frames(self.samples, start, end), self.sample_rate, self.source_path)

    def slice_seconds(self, start_sec: float, end_sec: float) -> AudioBuffer:
        """Sub-range by time, clamped. See :func:`slice_seconds`."""
        return AudioBuffer(
            slice_seconds(self.samples, self.sample_rate, start_sec, end_sec),
            self.sample_rate,
            self.source_path,
        )

    def peak_dbfs(self) -> float:
        """True sample peak in dBFS."""
        return peak_dbfs(self.samples)

    def rms(self) -> float:
        """Mean RMS amplitude, linear."""
        return rms(self.samples)


# ─────────────────────────────────────────────────────────────────────────────
# Probing + tags
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(slots=True)
class AudioProbe:
    """Header-level facts about a file, obtained without a full decode.

    Attributes:
        path: The file probed.
        duration_sec: Best available duration, seconds. See ``duration_is_estimated``.
        sample_rate: Stream sample rate, Hz.
        channels: Stream channel count.
        codec: ffprobe codec name ("mp3", "pcm_s16le", "aac", …), or ``""``.
        bit_rate: Nominal bits per second, or ``None``.
        format_name: Container name ("mp3", "aiff", "mov,mp4,m4a,…"), or ``""``.
        title / artist / album: Tags, when present.
        tag_bpm: BPM from the tags, when present and parseable. NOT an analysis result —
            plenty of libraries carry a wrong TBPM and MixStem's own beat grid wins.
        tag_key: Musical key from the tags (``TKEY`` / ``initialkey``), when present.
        duration_is_estimated: True when the container had no reliable duration and the
            number above is a bitrate extrapolation. VBR mp3s ripped without a Xing
            header land here, and their headline duration can be seconds out.
    """

    path: Path
    duration_sec: float = 0.0
    sample_rate: int = 0
    channels: int = 0
    codec: str = ""
    bit_rate: int | None = None
    format_name: str = ""
    title: str | None = None
    artist: str | None = None
    album: str | None = None
    tag_bpm: float | None = None
    tag_key: str | None = None
    duration_is_estimated: bool = False

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form. Not part of the ``contracts`` API surface — debug/logging only."""
        return {
            "path": str(self.path),
            "duration_sec": self.duration_sec,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "codec": self.codec,
            "bit_rate": self.bit_rate,
            "format_name": self.format_name,
            "title": self.title,
            "artist": self.artist,
            "album": self.album,
            "tag_bpm": self.tag_bpm,
            "tag_key": self.tag_key,
            "duration_is_estimated": self.duration_is_estimated,
        }


def _as_float(value: Any) -> float | None:
    """Parse a possibly-``"N/A"`` ffprobe field into a float, or ``None``."""
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return f


def _as_int(value: Any) -> int | None:
    """Parse a possibly-``"N/A"`` ffprobe field into an int, or ``None``."""
    f = _as_float(value)
    return int(f) if f is not None else None


_BPM_RE = re.compile(r"(\d{2,3}(?:\.\d+)?)")


def _parse_bpm(raw: Any) -> float | None:
    """Extract a plausible BPM from a tag value.

    Tags carry ``"128"``, ``"128.00"``, ``"128 BPM"`` and occasionally garbage. Anything
    outside 40–250 is rejected rather than propagated — a wrong BPM shown next to a
    correct beat grid is worse than no BPM.
    """
    if raw is None:
        return None
    m = _BPM_RE.search(str(raw))
    if not m:
        return None
    try:
        v = float(m.group(1))
    except ValueError:
        return None
    return v if 40.0 <= v <= 250.0 else None


def probe(path: Path | str, *, exact_duration: bool = False) -> AudioProbe:
    """Read duration, format and tags from ``path`` without decoding the audio.

    Falls back through ffprobe → soundfile → mutagen so a missing ffmpeg degrades to
    "wav/aiff still work" instead of "nothing works".

    Args:
        path: File to probe.
        exact_duration: When True, and only when the header duration looks estimated,
            decode-scan the file with ffmpeg to get the real duration. Costs roughly a
            second per track, so it is off by default and worth turning on for VBR mp3
            libraries where the arrangement math must line up with the file.

    Returns:
        An :class:`AudioProbe`. Fields that could not be determined keep their defaults
        rather than raising — a file with no tags is normal, not exceptional.

    Raises:
        DecodeError: if the file does not exist or is empty on disk.
    """
    p = Path(path)
    if not p.exists():
        raise DecodeError(f"file not found: {p}")
    if not p.is_file():
        raise DecodeError(f"not a file: {p}")
    try:
        if p.stat().st_size == 0:
            raise DecodeError(f"file is zero bytes: {p}")
    except OSError as exc:
        raise DecodeError(f"cannot stat {p}: {exc}") from exc

    result = AudioProbe(path=p)
    got_stream = False

    try:
        result, got_stream = _probe_ffprobe(p)
    except MissingToolError:
        log.debug("ffprobe unavailable; falling back to soundfile for %s", p.name)
    except AudioIOError as exc:
        log.debug("ffprobe failed on %s: %s", p.name, exc)

    if not got_stream:
        got_stream = _probe_soundfile(p, result)

    # mutagen is the better tag reader (it understands ID3v2.4 frames ffprobe skips), so
    # it always gets a pass and fills anything still missing.
    _merge_mutagen_tags(p, result)

    if not got_stream and result.duration_sec <= 0.0:
        log.warning("could not determine any stream properties for %s", p.name)

    if exact_duration and result.duration_is_estimated:
        try:
            measured = measure_duration(p)
            if measured > 0.0:
                if abs(measured - result.duration_sec) > 0.5:
                    log.info(
                        "%s: header says %.2fs, decode says %.2fs — using the decode",
                        p.name,
                        result.duration_sec,
                        measured,
                    )
                result.duration_sec = measured
                result.duration_is_estimated = False
        except AudioIOError as exc:
            log.debug("exact duration scan failed for %s: %s", p.name, exc)

    return result


def _probe_ffprobe(p: Path) -> tuple[AudioProbe, bool]:
    """ffprobe branch of :func:`probe`. Returns ``(result, found_audio_stream)``."""
    cmd = [
        ffprobe_path(),
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        "-select_streams",
        "a:0",
        str(p),
    ]
    proc = _run(cmd, what="ffprobe")
    if proc.returncode != 0:
        raise AudioIOError(f"ffprobe exited {proc.returncode}: {_stderr_tail(proc)}")
    try:
        data = json.loads(proc.stdout.decode("utf-8", errors="replace") or "{}")
    except json.JSONDecodeError as exc:
        raise AudioIOError(f"ffprobe emitted unparseable JSON for {p.name}: {exc}") from exc

    streams = data.get("streams") or []
    fmt = data.get("format") or {}
    result = AudioProbe(path=p)
    result.format_name = str(fmt.get("format_name") or "")

    fmt_duration = _as_float(fmt.get("duration"))
    stream_duration: float | None = None

    if streams:
        s = streams[0]
        result.codec = str(s.get("codec_name") or "")
        result.sample_rate = _as_int(s.get("sample_rate")) or 0
        result.channels = _as_int(s.get("channels")) or 0
        result.bit_rate = _as_int(s.get("bit_rate")) or _as_int(fmt.get("bit_rate"))
        stream_duration = _as_float(s.get("duration"))

    result.duration_sec = float(stream_duration or fmt_duration or 0.0)

    # A duration is trustworthy when the container states it AND the stream agrees.
    # Compressed formats with no stream duration (VBR mp3 lacking a Xing header, raw
    # AAC in a bare stream) are the ones that lie.
    if stream_duration is None or fmt_duration is None:
        result.duration_is_estimated = result.codec in {"mp3", "aac", "vorbis", "opus"}
    elif abs(stream_duration - fmt_duration) > 0.5:
        result.duration_is_estimated = True

    tags: dict[str, Any] = {}
    for src in (fmt.get("tags") or {}, (streams[0].get("tags") if streams else {}) or {}):
        for k, v in src.items():
            tags.setdefault(str(k).lower(), v)
    result.title = _clean_tag(tags.get("title"))
    result.artist = _clean_tag(tags.get("artist") or tags.get("album_artist"))
    result.album = _clean_tag(tags.get("album"))
    result.tag_bpm = _parse_bpm(tags.get("bpm") or tags.get("tbpm"))
    result.tag_key = _clean_tag(tags.get("initial_key") or tags.get("tkey") or tags.get("key"))

    return result, bool(streams)


def _probe_soundfile(p: Path, into: AudioProbe) -> bool:
    """soundfile branch of :func:`probe`. Mutates ``into``; returns True on success."""
    try:
        import soundfile as sf  # type: ignore

        info = sf.info(str(p))
    except Exception as exc:
        log.debug("soundfile could not probe %s: %s", p.name, exc)
        return False
    into.sample_rate = int(info.samplerate)
    into.channels = int(info.channels)
    into.codec = str(getattr(info, "subtype", "") or "")
    into.format_name = str(getattr(info, "format", "") or "").lower()
    if info.frames and info.samplerate:
        # Frame count from libsndfile is exact; nothing estimated about it.
        into.duration_sec = float(info.frames) / float(info.samplerate)
        into.duration_is_estimated = False
    return True


def _clean_tag(value: Any) -> str | None:
    """Normalise a tag value to a non-empty stripped string, or ``None``."""
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
        if value is None:
            return None
    text = str(value).strip().replace("\x00", "")
    return text or None


def read_tags(path: Path | str) -> dict[str, str | None]:
    """Read title/artist/album/bpm/key from ``path`` using mutagen.

    Returns a dict with those five keys, values ``None`` when absent. Never raises for a
    tagless or malformed-tag file — an unreadable ID3 block is a cosmetic problem, and
    failing analysis over it would be absurd.
    """
    out: dict[str, str | None] = {
        "title": None,
        "artist": None,
        "album": None,
        "bpm": None,
        "key": None,
    }
    try:
        import mutagen  # type: ignore

        mf = mutagen.File(str(path), easy=True)
    except Exception as exc:
        log.debug("mutagen could not read tags from %s: %s", Path(path).name, exc)
        return out
    if mf is None or not getattr(mf, "tags", None):
        return out
    tags = mf.tags
    for key, names in (
        ("title", ("title",)),
        ("artist", ("artist", "albumartist", "performer")),
        ("album", ("album",)),
        ("bpm", ("bpm",)),
        ("key", ("initialkey", "key")),
    ):
        for name in names:
            try:
                value = tags.get(name)
            except Exception:  # pragma: no cover - exotic tag containers
                value = None
            cleaned = _clean_tag(value)
            if cleaned:
                out[key] = cleaned
                break
    return out


def _merge_mutagen_tags(p: Path, into: AudioProbe) -> None:
    """Fill any tag fields still missing on ``into`` from mutagen."""
    tags = read_tags(p)
    into.title = into.title or tags["title"]
    into.artist = into.artist or tags["artist"]
    into.album = into.album or tags["album"]
    if into.tag_bpm is None:
        into.tag_bpm = _parse_bpm(tags["bpm"])
    into.tag_key = into.tag_key or tags["key"]


_FFMPEG_TIME_RE = re.compile(rb"time=(\d+):(\d{2}):(\d{2}(?:\.\d+)?)")


def measure_duration(path: Path | str) -> float:
    """Decode-scan ``path`` and return its real duration in seconds.

    WHY this exists: a VBR mp3 without a Xing header reports a duration extrapolated from
    the first frame's bitrate, which on a dynamic track can be several seconds wrong. Bar
    math built on a wrong duration puts the outro splice in the wrong place, so anywhere
    the number has to be right, measure it.

    Decodes to ``-f null``, so it costs a decode but no memory.

    Returns:
        Duration in seconds, or ``0.0`` if ffmpeg produced no timestamp at all.

    Raises:
        MissingToolError: if ffmpeg is unavailable.
    """
    p = Path(path)
    # `-map 0:a:0 -vn` is load-bearing: a track with embedded cover art has a video
    # stream, and without this ffmpeg reports the *artwork's* timeline (one frame,
    # time=00:00:00.00) instead of the audio's.
    cmd = [
        ffmpeg_path(),
        "-nostdin",
        "-hide_banner",
        "-stats",
        "-i",
        str(p),
        "-map",
        "0:a:0",
        "-vn",
        "-sn",
        "-dn",
        "-f",
        "null",
        "-",
    ]
    proc = _run(cmd, what="ffmpeg duration scan")
    matches = _FFMPEG_TIME_RE.findall(proc.stderr or b"")
    if not matches:
        if proc.returncode != 0:
            raise DecodeError(f"ffmpeg could not scan {p.name}: {_stderr_tail(proc)}")
        return 0.0
    h, m, s = matches[-1]
    return int(h) * 3600 + int(m) * 60 + float(s)


def track_info(path: Path | str, *, probe_result: AudioProbe | None = None) -> TrackInfo:
    """Build a :class:`~mixstem.contracts.TrackInfo` for ``path``.

    ``bpm`` and ``key`` come from the file's *tags* here — this function never analyses
    audio. The analyser overwrites ``bpm`` with its own measurement, which is the number
    the arrangement actually uses.

    Args:
        path: The record.
        probe_result: A probe you already have, to avoid a second ffprobe call. Pass it
            whenever the caller has one; probing is cheap but not free.
    """
    p = Path(path)
    pr = probe_result if probe_result is not None else probe(p)
    return TrackInfo(
        path=p,
        title=pr.title,
        artist=pr.artist,
        duration_sec=float(pr.duration_sec or 0.0),
        bpm=pr.tag_bpm,
        key=pr.tag_key,
        sample_rate=int(pr.sample_rate or DEFAULT_SAMPLE_RATE),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Decoding
# ─────────────────────────────────────────────────────────────────────────────


def load_audio(
    path: Path | str,
    *,
    sample_rate: int | None = DEFAULT_SAMPLE_RATE,
    channels: int = 2,
    mono: bool = False,
    offset: float = 0.0,
    duration: float | None = None,
) -> AudioBuffer:
    """Decode ``path`` to a channel-first float32 :class:`AudioBuffer`.

    ffmpeg is tried first because it is the only decoder here that handles mp3/m4a/opus
    and that tolerates broken headers; soundfile is the fallback for wav/aiff/flac so the
    product still works on a machine without ffmpeg.

    The channel count is always *forced*, never inherited. WHY: the render stage sums
    stems from several sources, and one mono file in a stereo arrangement is a
    broadcasting bug waiting to happen. Ask for what you want.

    Args:
        path: File to decode.
        sample_rate: Target rate. ``None`` keeps the file's native rate.
        channels: Target channel count. Ignored when ``mono`` is True.
        mono: Shorthand for ``channels=1``.
        offset: Start time in seconds. Accurate (output-side) seek, not keyframe seek.
        duration: Length in seconds to decode, or ``None`` for "to the end".

    Returns:
        An :class:`AudioBuffer` whose ``duration_sec`` is the authoritative duration of
        the decoded range.

    Raises:
        DecodeError: file missing, unreadable, or decoded to zero samples.
        AudioIOError: no decoder available.
    """
    p = Path(path)
    if not p.exists():
        raise DecodeError(f"file not found: {p}")
    if not p.is_file():
        raise DecodeError(f"not a file: {p}")
    if offset < 0:
        raise ValueError(f"offset must be >= 0, got {offset}")
    if duration is not None and duration <= 0:
        raise ValueError(f"duration must be > 0 or None, got {duration}")

    want_channels = 1 if mono else int(channels)
    if want_channels < 1:
        raise ValueError(f"channels must be >= 1, got {channels}")

    if p.suffix.lower() not in _KNOWN_INPUT_SUFFIXES:
        log.debug("%s has an unfamiliar suffix; attempting decode anyway", p.name)

    errors: list[str] = []

    if _which("ffmpeg"):
        try:
            return _load_ffmpeg(
                p,
                sample_rate=sample_rate,
                channels=want_channels,
                offset=offset,
                duration=duration,
            )
        except AudioIOError as exc:
            errors.append(f"ffmpeg: {exc}")
            log.debug("ffmpeg decode failed for %s (%s); trying soundfile", p.name, exc)

    try:
        return _load_soundfile(
            p, sample_rate=sample_rate, channels=want_channels, offset=offset, duration=duration
        )
    except AudioIOError as exc:
        errors.append(f"soundfile: {exc}")

    raise DecodeError(f"could not decode {p.name}. Tried — " + "; ".join(errors))


def _load_ffmpeg(
    p: Path,
    *,
    sample_rate: int | None,
    channels: int,
    offset: float,
    duration: float | None,
) -> AudioBuffer:
    """ffmpeg branch of :func:`load_audio`, piping raw f32le on stdout."""
    # `-err_detect ignore_err` plus `-fflags +discardcorrupt` keeps a file with a mangled
    # header or a corrupt frame decodable: we would rather build an edit from 99% of a
    # damaged rip than refuse the track outright.
    cmd = [
        ffmpeg_path(),
        "-nostdin",
        "-hide_banner",
        "-v",
        "error",
        "-err_detect",
        "ignore_err",
        "-i",
        str(p),
    ]
    # Output-side -ss/-t: sample-accurate, unlike input-side keyframe seeking. MixStem's
    # splices are aligned to the millisecond, so a keyframe-rounded offset is not usable.
    if offset > 0:
        cmd += ["-ss", f"{offset:.6f}"]
    if duration is not None:
        cmd += ["-t", f"{duration:.6f}"]
    cmd += ["-map", "0:a:0", "-vn", "-sn", "-dn", "-ac", str(channels)]
    if sample_rate is not None:
        cmd += ["-ar", str(int(sample_rate))]
    cmd += ["-f", "f32le", "-acodec", "pcm_f32le", "-"]

    proc = _run(cmd, what="ffmpeg decode")
    raw = proc.stdout or b""
    if not raw:
        raise DecodeError(
            f"ffmpeg produced no audio for {p.name} (exit {proc.returncode}): {_stderr_tail(proc)}"
        )
    if proc.returncode != 0:
        # Partial output with a non-zero exit is the classic truncated-file case. Keep
        # what decoded and say so; the analyser will see a short track, not a corrupt one.
        log.warning(
            "%s decoded with errors (exit %s); keeping %.1f s of audio: %s",
            p.name,
            proc.returncode,
            len(raw) / (4 * max(channels, 1) * float(sample_rate or DEFAULT_SAMPLE_RATE)),
            _stderr_tail(proc, 200),
        )

    frame_bytes = 4 * channels
    usable = len(raw) - (len(raw) % frame_bytes)
    if usable <= 0:
        raise DecodeError(f"ffmpeg produced a partial frame only for {p.name}")
    flat = np.frombuffer(raw, dtype="<f4", count=usable // 4)
    samples = np.ascontiguousarray(flat.reshape(-1, channels).T)
    if sample_rate is None:
        # We asked ffmpeg to keep the native rate, so we have to ask what it was.
        native = probe(p).sample_rate or DEFAULT_SAMPLE_RATE
        return AudioBuffer(samples, native, p)
    return AudioBuffer(samples, int(sample_rate), p)


def _load_soundfile(
    p: Path,
    *,
    sample_rate: int | None,
    channels: int,
    offset: float,
    duration: float | None,
) -> AudioBuffer:
    """soundfile branch of :func:`load_audio` — wav/aiff/flac without ffmpeg."""
    try:
        import soundfile as sf  # type: ignore
    except Exception as exc:
        raise AudioIOError(f"soundfile is not importable: {exc}") from exc

    try:
        with sf.SoundFile(str(p)) as f:
            native_sr = int(f.samplerate)
            start = int(round(offset * native_sr))
            if start:
                f.seek(min(start, len(f)))
            n = -1 if duration is None else int(round(duration * native_sr))
            data = f.read(frames=n, dtype="float32", always_2d=True)
    except Exception as exc:
        raise DecodeError(f"soundfile could not read {p.name}: {exc}") from exc

    if data.size == 0:
        raise DecodeError(f"{p.name} decoded to zero samples")

    samples = as_channel_first(np.ascontiguousarray(data.T))
    samples = to_channels(samples, channels)
    if sample_rate is not None and sample_rate != native_sr:
        samples = resample(samples, native_sr, sample_rate)
        native_sr = int(sample_rate)
    return AudioBuffer(samples, native_sr, p)


def load_aligned(
    paths: Mapping[str, Path | str | None],
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    channels: int = 2,
    frames: int | None = None,
) -> dict[str, np.ndarray]:
    """Load several files to a common rate, channel count and length.

    Built for stems: a :class:`~mixstem.contracts.StemSet` can be missing a stem (``None``)
    or have had its ephemeral files deleted, and Demucs occasionally emits a stem one or
    two samples shorter than its siblings. This returns a dense dict — every requested key
    present, every array exactly the same shape — so downstream mixing is a plain sum with
    no length guards.

    Args:
        paths: ``{name: path_or_None}``. Missing/unreadable entries become silence.
        sample_rate: Target rate for every output array.
        channels: Target channel count for every output array.
        frames: Force this length. ``None`` uses the longest successfully loaded file.

    Returns:
        ``{name: (channels, frames) float32}`` with the same keys as ``paths``.

    Raises:
        ValueError: if ``paths`` is empty.
    """
    if not paths:
        raise ValueError("load_aligned needs at least one path")

    loaded: dict[str, np.ndarray] = {}
    for name, p in paths.items():
        if p is None:
            continue
        candidate = Path(p)
        if not candidate.exists():
            log.warning("aligned load: %r is missing at %s — substituting silence", name, candidate)
            continue
        try:
            buf = load_audio(candidate, sample_rate=sample_rate, channels=channels)
        except AudioIOError as exc:
            log.warning("aligned load: %r failed to decode (%s) — substituting silence", name, exc)
            continue
        loaded[name] = buf.samples

    target = frames if frames is not None else max((a.shape[1] for a in loaded.values()), default=0)
    target = max(int(target), 0)

    out: dict[str, np.ndarray] = {}
    for name in paths:
        arr = loaded.get(name)
        if arr is None:
            out[name] = np.zeros((channels, target), dtype=np.float32)
            continue
        if arr.shape[1] == target:
            out[name] = arr
        elif arr.shape[1] > target:
            out[name] = np.ascontiguousarray(arr[:, :target])
        else:
            padded = np.zeros((channels, target), dtype=np.float32)
            padded[:, : arr.shape[1]] = arr
            out[name] = padded
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Encoding
# ─────────────────────────────────────────────────────────────────────────────

_SUBTYPE_BY_DEPTH: dict[int, str] = {16: "PCM_16", 24: "PCM_24", 32: "FLOAT"}


def write_audio(
    path: Path | str,
    samples: np.ndarray,
    sample_rate: int,
    *,
    output_format: OutputFormat | None = None,
    bit_depth: int = 16,
    atomic: bool = True,
    mp3_bitrate: str = "320k",
) -> Path:
    """Write ``samples`` to ``path``, atomically by default.

    Atomic means: write to a temp file in the same directory, fsync, then ``os.replace``.
    WHY it matters here specifically — the destination is the user's music folder and the
    filename ends in ``[Extended Mix]``. A crash mid-render must never leave a half-length
    file that looks finished, gets dragged into Serato, and dies at a wedding.

    Args:
        path: Destination. Parent directories are created.
        samples: Channel-first (or mono 1-D) buffer. Values outside ±1.0 are hard-clipped
            and logged; that is a bug upstream, but silently wrapping would be worse.
        sample_rate: Output sample rate.
        output_format: ``aiff`` / ``wav`` / ``flac`` / ``mp3``. Inferred from the suffix
            when ``None``.
        bit_depth: 16, 24 or 32 (32 = float). Ignored for mp3.
        atomic: Set False only when writing to a scratch path nobody else can observe.
        mp3_bitrate: Constant bitrate for mp3 output.

    Returns:
        The path written.

    Raises:
        EncodeError: nothing could be written.
        ValueError: empty buffer or an unsupported bit depth.
    """
    dest = Path(path)
    arr = as_channel_first(samples)
    if arr.shape[1] == 0:
        raise ValueError(f"refusing to write a zero-length file to {dest}")
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate}")

    fmt = (output_format or dest.suffix.lstrip(".") or "aiff").lower()
    if fmt == "aif":
        fmt = "aiff"
    if fmt not in {"aiff", "wav", "flac", "mp3"}:
        raise ValueError(f"unsupported output format {fmt!r}; expected aiff/wav/flac/mp3")
    if fmt != "mp3" and bit_depth not in _SUBTYPE_BY_DEPTH:
        raise ValueError(f"unsupported bit depth {bit_depth}; expected one of {sorted(_SUBTYPE_BY_DEPTH)}")

    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > 1.0:
        log.warning(
            "clipping %s: peak was %.3f (%.2f dBFS) before write — check the render gain stage",
            dest.name,
            peak,
            linear_to_db(peak),
        )
        arr = np.clip(arr, -1.0, 1.0)

    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise EncodeError(f"cannot create output directory {dest.parent}: {exc}") from exc

    if not atomic:
        _encode_to(dest, arr, sample_rate, fmt, bit_depth, mp3_bitrate)
        return dest

    tmp_fd, tmp_name = tempfile.mkstemp(
        prefix=f".{dest.stem}.", suffix=f".partial.{fmt}", dir=str(dest.parent)
    )
    os.close(tmp_fd)
    tmp = Path(tmp_name)
    try:
        _encode_to(tmp, arr, sample_rate, fmt, bit_depth, mp3_bitrate)
        _fsync_file(tmp)
        os.replace(tmp, dest)
    except BaseException:
        # Includes KeyboardInterrupt: a cancelled render must not leave the .partial file.
        tmp.unlink(missing_ok=True)
        raise
    return dest


def _fsync_file(p: Path) -> None:
    """Flush ``p`` to the platform's stable storage.

    Best-effort: some network and container filesystems refuse fsync on a closed handle,
    and failing a completed render over that would be gratuitous.
    """
    try:
        fd = os.open(p, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError as exc:  # pragma: no cover - filesystem dependent
        log.debug("fsync of %s failed (harmless on most filesystems): %s", p, exc)


def _encode_to(
    dest: Path,
    arr: np.ndarray,
    sample_rate: int,
    fmt: str,
    bit_depth: int,
    mp3_bitrate: str,
) -> None:
    """Encode ``arr`` (channel-first) into ``dest``, dispatching on format."""
    if fmt == "mp3":
        _encode_mp3(dest, arr, sample_rate, mp3_bitrate)
        return
    try:
        import soundfile as sf  # type: ignore
    except Exception as exc:
        raise EncodeError(f"soundfile is not importable, cannot write {fmt}: {exc}") from exc
    try:
        sf.write(
            str(dest),
            arr.T,  # libsndfile is frame-first; this is the only transpose in the module.
            int(sample_rate),
            format=_SOUNDFILE_FORMATS[fmt],
            subtype=_SUBTYPE_BY_DEPTH[bit_depth],
        )
    except Exception as exc:
        raise EncodeError(f"could not write {dest.name} as {fmt}: {exc}") from exc


def _encode_mp3(dest: Path, arr: np.ndarray, sample_rate: int, bitrate: str) -> None:
    """Encode to mp3 by piping raw f32le into ffmpeg/libmp3lame."""
    channels = arr.shape[0]
    payload = np.ascontiguousarray(arr.T, dtype="<f4").tobytes()
    cmd = [
        ffmpeg_path(),
        "-nostdin",
        "-hide_banner",
        "-v",
        "error",
        "-y",
        "-f",
        "f32le",
        "-ar",
        str(int(sample_rate)),
        "-ac",
        str(channels),
        "-i",
        "-",
        "-c:a",
        "libmp3lame",
        "-b:a",
        str(bitrate),
        str(dest),
    ]
    proc = _run(cmd, stdin=payload, what="ffmpeg mp3 encode")
    if proc.returncode != 0 or not dest.exists():
        raise EncodeError(f"ffmpeg failed to write {dest.name}: {_stderr_tail(proc)}")
