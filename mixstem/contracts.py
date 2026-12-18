"""Shared interface for every layer of MixStem — the DJ Edit Factory.

This module is the *contract*. Analysis, stem separation, loop finding, arrangement
building, rendering, the job runner and the Flask/JS frontend all speak in the types
defined here and nothing else. Nothing in this file imports numpy, torch, librosa or
soundfile: it must stay importable in a bare interpreter so that the web layer, tests
and tooling can load it before (or without) the heavy audio dependencies.

Why dataclasses + Protocols rather than ABCs
--------------------------------------------
The audio pipeline has several plausible implementations per stage (Demucs vs. a
cached-stems shortcut; librosa beat tracking vs. ReadySet's precomputed grid). Structural
typing via ``Protocol`` lets a fake implementation be substituted in tests without an
inheritance relationship, and keeps the concrete modules free of import cycles back into
this one beyond plain data.

The ``to_dict()`` contract
--------------------------
Every dataclass exposes ``to_dict()`` returning **only JSON-safe primitives**
(``str | int | float | bool | None | list | dict``). ``Path`` becomes ``str``. The Flask
layer serialises these verbatim — the key names below ARE the HTTP API and the frontend
reads them by name. Renaming a key is a breaking change; adding one is safe.

Canonical key map (dataclass -> JSON keys)::

    Beatgrid        bpm, downbeat_sec, beat_times, bars, confidence, drift_bpm,
                    beats_per_bar, bar_count, seconds_per_bar
    Section         label, start_bar, end_bar, start_sec, end_sec, confidence, length_bars
    SectionMap      sections, total_bars
    StemSet         source_path, sample_rate, is_ephemeral,
                    paths{drums,bass,other,vocals,guitar,piano}, available
    LoopCandidate   start_bar, length_bars, cleanliness, has_fill, rms, score
    Block           name, source, length_bars,
                    stem_levels{drums,bass,other,vocals,guitar,piano},
                    stem_pitch{drums,bass,other,vocals,guitar,piano}, section_pitch,
                    src_start_bar, loop_from, fade
    StemLayer       on, level_db, pitch_st
    CustomSectionSpec  name, length_bars, src_start_bar, source_label,
                    layers{<stem>: StemLayer}, section_pitch_st
    ArrangementPlan blocks, total_bars, estimated_seconds, template_name, source_track
    SplicePoint     index, from_block, to_block, at_bar, at_sec, drift_ms, confidence,
                    reason
    TrackInfo       path, title, artist, duration_sec, bpm, key, sample_rate, filename
    AnalysisWarning code, message, severity, suggested_fallback
    AnalysisResult  track, beatgrid, sections, warnings
    RenderRequest   plan, stems, output_path, crossfade_ms, loop_variation, target_lufs,
                    output_format, sample_rate, bit_depth, keep_stems
    RenderResult    output_path, duration_sec, peak_dbfs, lufs, splices, warnings,
                    render_log, elapsed_sec
    Job             id, track_path, template_name, state, progress, message, result,
                    error, created_at, updated_at, eta_sec

See also: ``mixstem/arrangement/model.py`` (plan construction),
``mixstem/web/app.py`` (serialisation boundary).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, ClassVar, Literal, Protocol, runtime_checkable

__all__ = [
    "StemName",
    "STEM_NAMES",
    "FOUR_STEM_NAMES",
    "SIX_STEM_NAMES",
    "EXTRA_STEM_NAMES",
    "BlockSource",
    "SectionLabel",
    "FadeKind",
    "ReDrumKit",
    "ReDrumMode",
    "REDRUM_INSTRUMENTS",
    "ReDrumSpec",
    "SpliceConfidence",
    "WarningCode",
    "Severity",
    "JobState",
    "JOB_STATES",
    "ProgressCallback",
    "Beatgrid",
    "Section",
    "SectionMap",
    "StemSet",
    "LoopCandidate",
    "Block",
    "StemLayer",
    "CustomSectionSpec",
    "TrackInfo",
    "ArrangementPlan",
    "SplicePoint",
    "AnalysisWarning",
    "AnalysisResult",
    "RenderRequest",
    "RenderResult",
    "Job",
    "Analyzer",
    "StemSeparator",
    "LoopFinder",
    "Renderer",
    "ArrangementBuilder",
    "all_stems",
    "only_stems",
    "db_to_gain",
    "gain_to_db",
]


# ─────────────────────────────────────────────────────────────────────────────
# Literal vocabularies
# ─────────────────────────────────────────────────────────────────────────────

StemName = Literal["drums", "bass", "other", "vocals", "guitar", "piano"]
"""Every stem MixStem can separate. Two models produce these:

* ``htdemucs`` (4 stems): drums, bass, other, vocals.
* ``htdemucs_6s`` (6 stems): the same four PLUS guitar and piano, which are split out of
  the ``other`` grab-bag into their own layers for the Custom Section Builder.

The literal lists all six so that every ``dict[StemName, ...]`` typechecks whether the
map came off a 4-stem or a 6-stem separation."""

STEM_NAMES: tuple[StemName, ...] = (
    "drums",
    "bass",
    "other",
    "vocals",
    "guitar",
    "piano",
)
"""Canonical iteration order for ALL stems. Use this instead of ``dict.keys()`` so that
timeline lanes render in a stable order.

**Index stability (locked):** the first four entries are exactly the legacy 4-stem order
(drums, bass, other, vocals) in the same positions, so any code that historically did
``STEM_NAMES[:4]`` or indexed a Demucs output tensor by position keeps working unchanged.
guitar and piano are appended (indices 4 and 5) — the two extra layers ``htdemucs_6s``
adds — never inserted in the middle."""

FOUR_STEM_NAMES: tuple[StemName, ...] = ("drums", "bass", "other", "vocals")
"""The legacy 4-stem set (``htdemucs``). A ``StemSet`` with these four present and
guitar/piano ``None`` is a fully valid, "4-stem complete" set — every 4-stem preset,
render and timeline path must keep working with exactly these."""

SIX_STEM_NAMES: tuple[StemName, ...] = STEM_NAMES
"""Alias for readability at call sites that specifically require the full 6-stem palette
(the Custom Section Builder). Identical to ``STEM_NAMES``."""

EXTRA_STEM_NAMES: tuple[StemName, ...] = ("guitar", "piano")
"""The two stems ``htdemucs_6s`` adds on top of the legacy four. Iterate this when you
need to treat the 6-stem-only layers specially (e.g. "hide these lanes when only 4 stems
were separated")."""

SectionLabel = Literal["intro", "verse", "chorus", "bridge", "breakdown", "outro"]
"""Structural labels MixStem can act on. Deliberately small: a section vocabulary richer
than this cannot be recovered reliably from a 3-minute radio edit, and the arrangement
templates only ever reference these six."""

BlockSource = Literal["generated", "source"]
"""Drives the single most important read on the ARRANGE timeline (mockup §5).

``"generated"`` blocks are MixStem's own work — looped drums, bass builds, doubled
breakdowns — and render coral with a top rule. ``"source"`` blocks came off the record
untouched and render neutral. Never mark a block ``"source"`` unless its audio is a
contiguous, unmodified span of the original file."""

FadeKind = Literal["none", "in", "out"]
"""Whole-block amplitude envelope. ``"out"`` on the final drums outro is what the
"fades over last 8" copy in the preset cards refers to."""

ReDrumKit = Literal["808", "909", "acoustic"]
"""Which synthesized kit the re-drum sequencer voices. Mirrors
``mixstem.audio.drumkit.KITS`` — keep the two in sync (this module stays numpy-free, so it
cannot import that tuple)."""

ReDrumMode = Literal["layer", "replace"]
"""How a :class:`ReDrumSpec` sits against a targeted block. ``"layer"`` mixes the pattern
*over* the block's own audio (add an 808 under the existing groove); ``"replace"`` mutes
the block's drums stem and swaps the pattern in for them (re-drum the section outright).
On a whole-mix passthrough block ``"replace"`` cannot subtract drums from the un-separated
file, so it degrades to ``"layer"`` with a render warning."""

#: The instruments a re-drum ``pattern`` may name. Mirrors
#: ``mixstem.audio.drumkit.INSTRUMENTS`` — kept as a local literal so this module stays
#: importable without the audio stack. An unknown key is dropped with a warning, never a
#: hard failure (a UI on a newer kit must not 500 an older renderer).
REDRUM_INSTRUMENTS: tuple[str, ...] = (
    "kick",
    "snare",
    "clap",
    "hat",
    "openhat",
    "tom",
    "eight08",
)

SpliceConfidence = Literal["good", "warn", "bad"]
"""Maps 1:1 onto the ``.sp-conf`` treatments in mockup §5: green TRANSIENT-ALIGNED,
amber VOCAL TAIL AT SEAM, rose (blocks render)."""

WarningCode = Literal["tempo_drift", "no_clean_loop", "short_section", "low_confidence"]
"""Maps 1:1 onto the failure banners in mockup §7. Every code has a designed banner; do
not invent a fifth code without adding the banner to the mockup first."""

Severity = Literal["warn", "error"]
"""``"warn"`` renders an amber banner and the render proceeds with the stated fallback.
``"error"`` renders a rose banner and the render is blocked until the user chooses a
fallback or skips the track."""

JobState = Literal[
    "queued", "analysing", "separating", "arranging", "rendering", "done", "failed"
]
JOB_STATES: tuple[JobState, ...] = (
    "queued",
    "analysing",
    "separating",
    "arranging",
    "rendering",
    "done",
    "failed",
)
"""Ordered so that ``JOB_STATES.index(state)`` is a monotonic progress ordinal for the
queue UI. ``"failed"`` sorts last by convention, not by reachability."""

ProgressCallback = Callable[[float, str], None]
"""``(fraction, message)`` where ``fraction`` is 0.0–1.0 *within the current stage*.

Stages do not know their weight in the overall job — the job runner owns the mapping from
stage-local fraction to ``Job.progress``. Implementations must tolerate this being
``None`` and must never raise out of a progress callback failure."""


def _f(value: float | None) -> float | None:
    """Coerce to a JSON-safe float, mapping NaN/inf to ``None``.

    WHY: librosa and pyloudnorm both return ``-inf`` for silence and ``nan`` for
    degenerate windows. ``json.dumps`` emits bare ``NaN``/``Infinity`` tokens for those,
    which is invalid JSON and makes the frontend's ``JSON.parse`` throw. Scrubbing at the
    serialisation boundary is cheaper than auditing every producer.
    """
    if value is None:
        return None
    v = float(value)
    if math.isnan(v) or math.isinf(v):
        return None
    return v


def _clamp_pitch(value: float | None, limit: float) -> float:
    """Clamp a semitone value into ``[-limit, +limit]``, mapping ``None``/NaN to 0.0.

    WHY: the pitch fields round-trip through JSON from the frontend, where a stuck ± button
    or a hand-edited plan could send ±40. A pitch shift that large is not "screwed", it is
    an unrenderable artefact, so the contract pins every producer to the same ceiling.
    """
    if value is None:
        return 0.0
    v = float(value)
    if math.isnan(v) or math.isinf(v):
        return 0.0
    return max(-limit, min(limit, v))


def db_to_gain(db: float) -> float:
    """Convert a decibel level to a linear amplitude gain.

    WHY it lives in contracts: the Custom Section Builder speaks in dB (0 dB = unity,
    ``-6`` = half-ish), but ``Block.stem_levels`` and the renderer speak in linear gain
    (0.0–1.0+). This is the single conversion both the frontend round-trip and
    ``CustomSectionSpec.to_block`` agree on, so it must not drift between call sites.
    ``0 dB`` maps exactly to ``1.0``; very negative dB floors at ``0.0`` (silence) rather
    than an ever-shrinking float.
    """
    d = float(db)
    if d <= -120.0:
        return 0.0
    return float(10.0 ** (d / 20.0))


def gain_to_db(gain: float) -> float:
    """Convert a linear amplitude gain back to decibels (inverse of :func:`db_to_gain`).

    A gain of ``0.0`` (or negative) maps to ``-inf``; callers that must serialise this
    should clamp to a display floor (the UI shows "off"). Used when an existing linear
    ``stem_levels`` map needs to be shown on the dB-based builder sliders.
    """
    g = float(gain)
    if g <= 0.0:
        return float("-inf")
    return float(20.0 * math.log10(g))


def all_stems(level: float = 1.0) -> dict[StemName, float]:
    """Return a full stem-level map with every stem at ``level``.

    Convenience for ``source`` blocks, which almost always pass all stems through at
    unity. Always returns all six ``STEM_NAMES`` keys so the timeline lanes never have
    holes — on a 4-stem track guitar/piano simply have no audio behind their (present)
    level entries, which is harmless.
    """
    return {name: float(level) for name in STEM_NAMES}


def only_stems(*names: StemName, level: float = 1.0) -> dict[StemName, float]:
    """Return a stem-level map with ``names`` at ``level`` and everything else muted.

    ``only_stems("drums")`` is the drums-only intro; ``only_stems("drums", "bass")`` is
    the bass build. Every one of the six ``STEM_NAMES`` is present in the result:
    unnamed stems are explicitly ``0.0`` rather than absent — the UI distinguishes
    "muted" from "unknown".
    """
    levels = {name: 0.0 for name in STEM_NAMES}
    for name in names:
        if name not in levels:
            raise ValueError(f"unknown stem {name!r}; expected one of {STEM_NAMES}")
        levels[name] = float(level)
    return levels


# ─────────────────────────────────────────────────────────────────────────────
# Analysis products
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(slots=True)
class Beatgrid:
    """Tempo, phase and bar lines for one track.

    ``bars`` is the list that actually matters to the rest of the pipeline: every splice
    MixStem makes lands on one of these times. ``beat_times`` is retained for loop
    scoring (transient alignment is measured against beats, not bars) and for the
    per-section-grid fallback when ``drift_bpm`` is large.

    Attributes:
        bpm: Global tempo estimate in beats per minute.
        downbeat_sec: Time of the first detected downbeat (bar 0), in seconds.
        beat_times: Every detected beat onset in seconds, ascending.
        bars: Downbeat times in seconds, ascending. ``bars[n]`` is the start of bar ``n``.
        confidence: 0.0–1.0 tracker confidence. Below ~0.5 emit a ``low_confidence``
            warning — the grid is probably phase-locked to an off-beat.
        drift_bpm: Maximum tempo deviation observed across the track, in BPM. This is the
            live-drums detector: a programmed record sits near 0.0, a band playing to no
            click can hit 4+. Above ``TEMPO_DRIFT_THRESHOLD_BPM`` a fixed grid will slip
            audibly by the last chorus and looped bars will not line up, so the caller
            must emit a ``tempo_drift`` warning and offer per-section grids.
    """

    bpm: float
    downbeat_sec: float
    beat_times: list[float] = field(default_factory=list)
    bars: list[float] = field(default_factory=list)
    confidence: float = 0.0
    drift_bpm: float = 0.0
    #: Provenance. ``"detected"`` is the analyzer's grid; ``"manual"`` is one the DJ set by
    #: tapping the tempo (see :func:`~mixstem.audio.analysis.beatgrid_from_taps`).
    source: Literal["detected", "manual"] = "detected"
    #: Raw tap timestamps (seconds) a manual grid was derived from — an audit trail so the
    #: grid round-trips and the UI can show what was tapped. Empty for a detected grid.
    tap_times: list[float] = field(default_factory=list)
    #: When True, downstream must NOT re-detect/re-fold tempo or re-pick phase — the DJ's
    #: grid is authoritative. Set on manual grids so a later re-analysis can't clobber them.
    locked: bool = False

    #: Above this, a single fixed grid is not trustworthy for loop construction.
    #: ClassVar, NOT a field — ``@dataclass`` would otherwise turn an annotated class
    #: attribute into a fifth constructor argument.
    TEMPO_DRIFT_THRESHOLD_BPM: ClassVar[float] = 1.5

    @property
    def beats_per_bar(self) -> int:
        """Beats per bar. Fixed at 4 for v0.1 — MixStem is a 4/4 tool.

        WHY a property rather than a field: shipping a settable meter invites templates
        that assume 3/4 support the rest of the pipeline does not have. When odd meters
        land, this becomes a field and the templates get audited in the same change.
        """
        return 4

    @property
    def seconds_per_bar(self) -> float:
        """Duration of one bar at ``bpm``. Zero-safe: returns 0.0 for a zero/absent tempo."""
        if not self.bpm or self.bpm <= 0:
            return 0.0
        return (60.0 / float(self.bpm)) * self.beats_per_bar

    @property
    def bar_count(self) -> int:
        """Number of detected bars."""
        return len(self.bars)

    @property
    def is_drifting(self) -> bool:
        """True when a single fixed grid should not be trusted for looping."""
        return self.drift_bpm > self.TEMPO_DRIFT_THRESHOLD_BPM

    def bar_time(self, bar: int) -> float:
        """Time in seconds of the start of ``bar``.

        Extrapolates linearly past the end of ``bars`` using ``seconds_per_bar`` so that
        arrangement math never index-errors on a plan longer than the source. Negative
        bars extrapolate backwards from ``downbeat_sec``.
        """
        if not self.bars:
            return self.downbeat_sec + bar * self.seconds_per_bar
        if 0 <= bar < len(self.bars):
            return self.bars[bar]
        if bar < 0:
            return self.bars[0] + bar * self.seconds_per_bar
        overshoot = bar - (len(self.bars) - 1)
        return self.bars[-1] + overshoot * self.seconds_per_bar

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form. Keys: bpm, downbeat_sec, beat_times, bars, confidence,
        drift_bpm, source, tap_times, locked, beats_per_bar, bar_count,
        seconds_per_bar."""
        return {
            "bpm": _f(self.bpm),
            "downbeat_sec": _f(self.downbeat_sec),
            "beat_times": [_f(t) for t in self.beat_times],
            "bars": [_f(t) for t in self.bars],
            "confidence": _f(self.confidence),
            "drift_bpm": _f(self.drift_bpm),
            "source": self.source,
            "tap_times": [_f(t) for t in self.tap_times],
            "locked": bool(self.locked),
            "beats_per_bar": self.beats_per_bar,
            "bar_count": self.bar_count,
            "seconds_per_bar": _f(self.seconds_per_bar),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Beatgrid":
        """Rebuild from :meth:`to_dict` (or a tap payload). Tolerant: a grid given only
        ``bpm`` + ``downbeat_sec`` is fully usable — ``bar_time`` extrapolates the rest — so
        missing ``bars``/``beat_times`` are fine, and the derived keys are ignored."""
        return cls(
            bpm=float(data.get("bpm") or 0.0),
            downbeat_sec=float(data.get("downbeat_sec") or 0.0),
            beat_times=[float(t) for t in (data.get("beat_times") or [])],
            bars=[float(t) for t in (data.get("bars") or [])],
            confidence=float(data.get("confidence") or 0.0),
            drift_bpm=float(data.get("drift_bpm") or 0.0),
            source="manual" if data.get("source") == "manual" else "detected",
            tap_times=[float(t) for t in (data.get("tap_times") or [])],
            locked=bool(data.get("locked")),
        )


@dataclass(slots=True)
class Section:
    """One structural region of the source record.

    Bar indices are half-open: ``[start_bar, end_bar)``. A 16-bar chorus starting at bar
    40 is ``start_bar=40, end_bar=56``. This matches Python slicing and makes
    ``end_bar`` of one section equal ``start_bar`` of the next with no off-by-one.

    Attributes:
        label: One of ``SectionLabel``.
        start_bar: Inclusive bar index into the source track's beatgrid.
        end_bar: Exclusive bar index. Must be > ``start_bar``.
        start_sec: Convenience mirror of ``beatgrid.bar_time(start_bar)``.
        end_sec: Convenience mirror of ``beatgrid.bar_time(end_bar)``.
        confidence: 0.0–1.0 confidence in the label *and* the boundary. Low confidence on
            a boundary is what causes the vocal-ad-lib-in-the-drums-intro failure, so
            loop finders should prefer high-confidence section interiors.
    """

    label: SectionLabel
    start_bar: int
    end_bar: int
    start_sec: float
    end_sec: float
    confidence: float = 0.0

    def __post_init__(self) -> None:
        if self.end_bar <= self.start_bar:
            raise ValueError(
                f"Section {self.label!r} has non-positive length: "
                f"start_bar={self.start_bar} end_bar={self.end_bar}"
            )

    @property
    def length_bars(self) -> int:
        """Length in bars. Always >= 1 (enforced in ``__post_init__``)."""
        return self.end_bar - self.start_bar

    @property
    def duration_sec(self) -> float:
        """Length in seconds, from the mirrored second boundaries."""
        return max(0.0, self.end_sec - self.start_sec)

    @property
    def is_phrase_aligned(self) -> bool:
        """True when the section is a multiple of 4 bars.

        WHY it matters: the ``short_section`` warning fires on odd-length sections (the
        6-bar bridge in mockup §7). Doubling a 6-bar bridge lands the following chorus
        off-phrase, so the builder shortens the breakdown instead of doubling blindly.
        """
        return self.length_bars % 4 == 0

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form. Keys: label, start_bar, end_bar, start_sec, end_sec,
        confidence, length_bars."""
        return {
            "label": self.label,
            "start_bar": int(self.start_bar),
            "end_bar": int(self.end_bar),
            "start_sec": _f(self.start_sec),
            "end_sec": _f(self.end_sec),
            "confidence": _f(self.confidence),
            "length_bars": self.length_bars,
        }


@dataclass(slots=True)
class SectionMap:
    """The ordered structural map of a track.

    Sections are expected to be in ascending bar order and non-overlapping, but this is
    not enforced — a detector that emits overlaps should be fixed at the detector, and
    raising here would take down the whole analysis for a recoverable defect.
    """

    sections: list[Section] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.sections)

    def __iter__(self):
        return iter(self.sections)

    @property
    def total_bars(self) -> int:
        """Highest ``end_bar`` across all sections, i.e. the structural length."""
        return max((s.end_bar for s in self.sections), default=0)

    def find(self, label: SectionLabel) -> list[Section]:
        """All sections carrying ``label``, in timeline order.

        Returns a list because labels repeat — a record has two or three choruses, and
        "chorus 3 with the ad-libs" is a different splice target from "chorus 1".
        Returns an empty list rather than raising when nothing matches; callers building
        a breakdown from a missing bridge must degrade, not crash.
        """
        return [s for s in self.sections if s.label == label]

    def first(self, label: SectionLabel) -> Section | None:
        """The earliest section carrying ``label``, or ``None``."""
        matches = self.find(label)
        return matches[0] if matches else None

    def last(self, label: SectionLabel) -> Section | None:
        """The latest section carrying ``label``, or ``None``.

        The instrumental-tail block is built from ``last("chorus")`` — the final chorus
        is the one worth carrying with the vocals muted.
        """
        matches = self.find(label)
        return matches[-1] if matches else None

    def at_bar(self, bar: int) -> Section | None:
        """The section containing ``bar``, or ``None`` if the bar falls in a gap."""
        for s in self.sections:
            if s.start_bar <= bar < s.end_bar:
                return s
        return None

    def bars_per_section(self) -> list[int]:
        """Bar length of each section, parallel to ``self.sections``.

        Returns a list rather than a ``{label: bars}`` dict on purpose: labels repeat, so
        a dict would silently drop the second verse. Zip with ``self.sections`` when you
        need labels alongside.
        """
        return [s.length_bars for s in self.sections]

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form. Keys: sections (list), total_bars."""
        return {
            "sections": [s.to_dict() for s in self.sections],
            "total_bars": self.total_bars,
        }


@dataclass(slots=True)
class TrackInfo:
    """Identity + basic audio properties of a source record.

    ``path`` is the canonical key everywhere in the Groovix suite (ARCHITECTURE §3) —
    never persist a rowid or an asset_id in its place. Fields other than ``path`` may be
    ``None`` when a file has no usable tags; the UI falls back to the filename.
    """

    path: Path
    title: str | None = None
    artist: str | None = None
    duration_sec: float = 0.0
    bpm: float | None = None
    key: str | None = None
    sample_rate: int = 44100

    @property
    def filename(self) -> str:
        """Basename of ``path`` — the display fallback when tags are missing."""
        return Path(self.path).name

    @property
    def display_name(self) -> str:
        """``"Artist - Title"`` when both are known, else the filename."""
        if self.artist and self.title:
            return f"{self.artist} - {self.title}"
        return self.title or self.filename

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form. Keys: path, title, artist, duration_sec, bpm, key,
        sample_rate, filename."""
        return {
            "path": str(self.path),
            "title": self.title,
            "artist": self.artist,
            "duration_sec": _f(self.duration_sec),
            "bpm": _f(self.bpm),
            "key": self.key,
            "sample_rate": int(self.sample_rate),
            "filename": self.filename,
        }


@dataclass(slots=True)
class AnalysisWarning:
    """A named failure mode with a named fallback.

    Every warning MixStem raises has a designed banner in mockup §7. The product rule is
    that MixStem says plainly what it cannot do and offers the fallback, rather than
    rendering something that falls apart at a venue — so ``suggested_fallback`` is
    required, not optional, and must name a concrete action the user or the builder can
    take.

    Attributes:
        code: One of ``WarningCode``; selects the banner.
        message: Human sentence for the banner body. Written in product voice, present
            tense, no jargon the DJ would not use ("a fixed grid will slip about half a
            beat by the last chorus").
        severity: ``"warn"`` proceeds with the fallback; ``"error"`` blocks the render.
        suggested_fallback: What MixStem will do (or offer to do) instead.
    """

    code: WarningCode
    message: str
    severity: Severity = "warn"
    suggested_fallback: str = ""

    @property
    def is_blocking(self) -> bool:
        """True when the render must not proceed without user input."""
        return self.severity == "error"

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form. Keys: code, message, severity, suggested_fallback."""
        return {
            "code": self.code,
            "message": self.message,
            "severity": self.severity,
            "suggested_fallback": self.suggested_fallback,
        }


@dataclass(slots=True)
class AnalysisResult:
    """Everything MixStem learns about a record before it touches stems.

    Produced by ``Analyzer.analyze``. Cheap enough to cache and to reuse from ReadySet's
    ``readyset.db`` when that product has already processed the track (mockup §2 shows
    those steps marked *reused*).
    """

    track: TrackInfo
    beatgrid: Beatgrid
    sections: SectionMap
    warnings: list[AnalysisWarning] = field(default_factory=list)

    @property
    def is_blocked(self) -> bool:
        """True when any warning is severity ``"error"``."""
        return any(w.is_blocking for w in self.warnings)

    def warnings_by_code(self, code: WarningCode) -> list[AnalysisWarning]:
        """All warnings carrying ``code``."""
        return [w for w in self.warnings if w.code == code]

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form. Keys: track, beatgrid, sections, warnings, is_blocked."""
        return {
            "track": self.track.to_dict(),
            "beatgrid": self.beatgrid.to_dict(),
            "sections": self.sections.to_dict(),
            "warnings": [w.to_dict() for w in self.warnings],
            "is_blocked": self.is_blocked,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Stems + loops
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(slots=True)
class StemSet:
    """The separated stems for one source track — four (``htdemucs``) or six
    (``htdemucs_6s``).

    Storage policy (locked): **ephemeral stems, persistent edits**. ``is_ephemeral=True``
    means the renderer's caller deletes these files once the edit is on disk. The Custom
    Section Builder is the exception: while a track is loaded its six stems are kept for
    the session (``is_ephemeral=False``, see ``keep_session_stems``) so auditioning layers
    is instant; they are cleared on unload.

    **4-stem back-compat rule (locked):** guitar and piano are *optional*. A ``StemSet``
    from an ``htdemucs`` separation has ``guitar=None`` and ``piano=None`` and is a
    perfectly valid set — ``is_four_stem_complete`` is True, ``is_complete`` (which now
    means "all six") is False. Never assume ``guitar``/``piano`` exist; branch on
    ``available`` / ``has_six_stems`` instead. The Custom Section Builder requires
    ``has_six_stems``; every other feature works from the first four.

    Attributes:
        drums / bass / other / vocals: The legacy four stems. May be ``None`` when
            separation partially failed; consumers must check ``available``.
        guitar / piano: The two extra stems ``htdemucs_6s`` splits out of ``other``.
            ``None`` whenever a 4-stem model was used — the normal, expected state.
        sample_rate: Sample rate of the separated files (Demucs emits 44100).
        source_path: The record these were separated from — the cache key.
        is_ephemeral: True when these files are scratch and will be deleted after render.
    """

    source_path: Path
    drums: Path | None = None
    bass: Path | None = None
    other: Path | None = None
    vocals: Path | None = None
    guitar: Path | None = None
    piano: Path | None = None
    sample_rate: int = 44100
    is_ephemeral: bool = True

    def __getitem__(self, name: StemName) -> Path | None:
        """Index by stem name so callers can loop ``STEM_NAMES`` without a match block."""
        if name not in STEM_NAMES:
            raise KeyError(f"unknown stem {name!r}; expected one of {STEM_NAMES}")
        return getattr(self, name)

    @property
    def paths(self) -> dict[StemName, Path | None]:
        """All six stems keyed by name, in canonical ``STEM_NAMES`` order.

        On a 4-stem set the ``guitar``/``piano`` entries are present with value ``None`` —
        the keys never disappear, so ``paths["guitar"]`` is a safe lookup everywhere.
        """
        return {name: getattr(self, name) for name in STEM_NAMES}

    @property
    def available(self) -> list[StemName]:
        """Stems that were produced AND still exist on disk, in canonical order.

        WHY the existence check: stems are ephemeral by default, so a ``StemSet`` handed
        around after cleanup can reference files that are gone. Every audio path must
        treat a missing stem as a real, expected condition. On a 4-stem set this returns
        at most the first four names; guitar/piano simply never appear.
        """
        out: list[StemName] = []
        for name in STEM_NAMES:
            p = getattr(self, name)
            if p is not None and Path(p).exists():
                out.append(name)
        return out

    @property
    def is_four_stem_complete(self) -> bool:
        """True when all four legacy stems (drums, bass, other, vocals) are on disk.

        This is the bar every non-builder feature needs. A 6-stem set also satisfies it.
        """
        have = set(self.available)
        return all(name in have for name in FOUR_STEM_NAMES)

    @property
    def has_six_stems(self) -> bool:
        """True when guitar AND piano are also on disk — i.e. a usable 6-stem set.

        The Custom Section Builder gates on this; when False it offers a 6-stem
        re-separation or degrades to the four available layers.
        """
        have = set(self.available)
        return all(name in have for name in EXTRA_STEM_NAMES)

    @property
    def is_complete(self) -> bool:
        """True when ALL SIX stems are present on disk.

        NOTE the semantic shift from the 4-stem era: "complete" now means the full
        6-stem palette. Code that only needs the classic four must use
        ``is_four_stem_complete`` instead — that is the 4-stem back-compat entry point.
        """
        return len(self.available) == len(STEM_NAMES)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form. Keys: source_path, sample_rate, is_ephemeral,
        paths{drums,bass,other,vocals,guitar,piano}, available, is_four_stem_complete,
        has_six_stems, is_complete."""
        return {
            "source_path": str(self.source_path),
            "sample_rate": int(self.sample_rate),
            "is_ephemeral": bool(self.is_ephemeral),
            "paths": {
                name: (str(p) if p is not None else None)
                for name, p in self.paths.items()
            },
            "available": list(self.available),
            "is_four_stem_complete": self.is_four_stem_complete,
            "has_six_stems": self.has_six_stems,
            "is_complete": self.is_complete,
        }


@dataclass(slots=True)
class LoopCandidate:
    """A span of the drum stem that is a candidate for looping into an intro or outro.

    Scoring these well is the difference between a usable extended mix and a robotic one.
    ``cleanliness`` is the primary sort key: a 4-bar cycle with a horn stab bleeding
    through from the ``other`` stem will loop 8 times in the intro and the bleed becomes
    the most audible thing in the record.

    Attributes:
        start_bar: Bar index into the source beatgrid where the loop begins.
        length_bars: Loop length in bars — 4 and 8 are the useful cases; 2 is the
            documented fallback when no clean 4-bar cycle exists (mockup §7).
        cleanliness: 0.0–1.0, higher = less bleed from the non-drum stems inside this
            span. Computed from the residual energy of bass/other/vocals over the same
            window, not from the drum stem itself.
        has_fill: True when the span contains a detected drum fill. Fills are what
            ``loop_variation`` stitches in to keep a 32-bar loop from sounding robotic —
            so a fill is *desirable* in a variation loop and *undesirable* in the base
            loop. Callers pick accordingly; this flag does not imply better or worse.
        rms: Mean RMS amplitude of the drum stem over the span, linear (not dB). Used to
            reject near-silent candidates and to level-match variation loops against the
            base loop.
    """

    start_bar: int
    length_bars: int
    cleanliness: float = 0.0
    has_fill: bool = False
    rms: float = 0.0
    gapfree: float = 1.0  # 1.0 = no internal silence; < 1 = has a hole (see loops.gap_free_score)
    rank_score: float = 0.0  # the finder's FULL combined score (clean+loop+energy+context+gapfree)

    def __post_init__(self) -> None:
        if self.length_bars <= 0:
            raise ValueError(f"LoopCandidate.length_bars must be > 0, got {self.length_bars}")

    @property
    def end_bar(self) -> int:
        """Exclusive end bar of the loop."""
        return self.start_bar + self.length_bars

    @property
    def score(self) -> float:
        """Default ranking score: cleanliness × length preference × gap-free.

        WHY length matters: an 8-bar cycle repeated 4 times reads as musical; a 2-bar
        cycle repeated 16 times reads as a stuck CD. The weighting is gentle so a clean
        4-bar always beats a dirty 8-bar.

        WHY gap-free matters: ``cleanliness`` measures BLEED, and a near-silent bar has
        none, so a loop with an internal hole looks maximally clean and wins — then loops
        an audible silence into the intro. ``gapfree`` (from the loop finder) multiplies it
        down so a hole-free loop is preferred. This is the same term ``combined_score``
        uses; keeping it here means ``attach_best_loop`` (which sorts on this property)
        picks the same loop the finder ranked best.
        """
        length_bonus = min(float(self.length_bars), 8.0) / 8.0
        return float(self.cleanliness) * (0.85 + 0.15 * length_bonus) * float(self.gapfree)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form. Keys: start_bar, length_bars, cleanliness, has_fill, rms,
        score, end_bar."""
        return {
            "start_bar": int(self.start_bar),
            "length_bars": int(self.length_bars),
            "cleanliness": _f(self.cleanliness),
            "has_fill": bool(self.has_fill),
            "rms": _f(self.rms),
            "gapfree": _f(self.gapfree),
            "rank_score": _f(self.rank_score),
            "score": _f(self.score),
            "end_bar": self.end_bar,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Arrangement
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(slots=True)
class Block:
    """One horizontal cell of the arrangement timeline.

    A block is either a contiguous span lifted off the record (``source="source"``,
    ``src_start_bar`` set) or something MixStem built by looping (``source="generated"``,
    usually with ``loop_from`` set). The coral-vs-neutral treatment in mockup §5 reads
    directly off ``source``, so setting it wrongly is a *visual* lie as well as a
    structural one.

    Attributes:
        name: Display label — "Drums Intro", "Verse 1", "Breakdown x2". Shown in the
            block and reused in ``SplicePoint.from_block`` / ``to_block``.
        source: ``"generated"`` or ``"source"``. See ``BlockSource``.
        length_bars: Length of this block in the *output* timeline.
        stem_levels: Gain per stem, 0.0 = muted, 1.0 = full, intermediate = attenuated
            (the "other stem at -6 dB" atmosphere block is ~0.5). Back-filled to contain
            all six ``STEM_NAMES`` keys — the timeline lanes render one cell per stem per
            block and a missing key would leave a hole. A block built from a 4-stem
            preset simply carries guitar/piano at ``0.0`` (muted), which is the correct
            4-stem back-compat behaviour: extra lanes read "off".
        stem_pitch: Per-stem pitch offset in SEMITONES, ``0.0`` = no shift. Time-preserving
            (tempo stays locked to the grid; only pitch moves). Pitching just ``vocals``
            down −5 is the "chopped & screwed" effect — intended, not a bug. Back-filled to
            all six keys and defaulted to ``0.0`` so existing presets are pitch-neutral and
            unaffected. Clamped to ±12 semitones.
        section_pitch: Whole-block pitch nudge in semitones applied on top of ``stem_pitch``
            (the "pitch the section to sit in a different key for a blend" control).
            ``0.0`` by default, so presets are untouched. Clamped to ±12.
        src_start_bar: For ``source`` blocks, the bar in the ORIGINAL track this span
            starts at. For ``generated`` blocks this is ``None`` unless the block is a
            straight repeat of a source span (a doubled breakdown), in which case it
            points at the span being repeated.
        loop_from: The drum-loop candidate this block was built from, when applicable.
            Carried through to the UI so "loops the 4-bar cycle @ 1:12" helper text can
            be rendered without re-deriving it.
        fade: Whole-block envelope. ``None`` is equivalent to ``"none"``.
    """

    #: Widest musically useful pitch move; the builder UI caps its ± buttons here too.
    PITCH_LIMIT_ST: ClassVar[float] = 12.0

    name: str
    source: BlockSource
    length_bars: int
    stem_levels: dict[StemName, float] = field(default_factory=lambda: all_stems(1.0))
    stem_pitch: dict[StemName, float] = field(default_factory=dict)
    section_pitch: float = 0.0
    src_start_bar: int | None = None
    loop_from: LoopCandidate | None = None
    fade: FadeKind | None = None

    def __post_init__(self) -> None:
        if self.length_bars <= 0:
            raise ValueError(
                f"Block {self.name!r} has non-positive length_bars={self.length_bars}"
            )
        # Back-fill every stem key so no lane is ever a hole. A builder that forgets a
        # stem gets a muted, un-pitched lane, not a 500 in the middle of a render — and a
        # 4-stem preset transparently gains muted guitar/piano lanes here.
        for n in STEM_NAMES:
            if n not in self.stem_levels:
                self.stem_levels[n] = 0.0
            if n not in self.stem_pitch:
                self.stem_pitch[n] = 0.0
            else:
                self.stem_pitch[n] = _clamp_pitch(self.stem_pitch[n], self.PITCH_LIMIT_ST)
        self.section_pitch = _clamp_pitch(self.section_pitch, self.PITCH_LIMIT_ST)

    @property
    def is_generated(self) -> bool:
        """True for coral blocks — MixStem's own work."""
        return self.source == "generated"

    def level(self, stem: StemName) -> float:
        """Gain for ``stem`` in this block, defaulting to muted."""
        return float(self.stem_levels.get(stem, 0.0))

    def pitch(self, stem: StemName) -> float:
        """Per-stem pitch offset for ``stem`` in semitones, defaulting to 0.0 (no shift).

        This does NOT fold in ``section_pitch`` — the renderer sums them so it can decide
        whether a single combined shift or two passes is cheaper. Use
        ``effective_pitch`` when you want the total move for one stem.
        """
        return float(self.stem_pitch.get(stem, 0.0))

    def effective_pitch(self, stem: StemName) -> float:
        """Total pitch move for ``stem`` = per-stem offset + whole-block ``section_pitch``.

        WHY it lives here: the builder shows the vocal chip as "−5 st" (per-stem) while a
        whole-section −2 nudge means the renderer must actually shift vocals −7. Both the
        renderer and any "will this be audible" check want that sum from one place.
        """
        return float(self.pitch(stem) + self.section_pitch)

    def lane_state(self, stem: StemName) -> Literal["on", "half", "fade", "off"]:
        """UI lane class for ``stem`` in this block.

        Mirrors the ``.on`` / ``.half`` / ``.fade`` / ``.off`` classes in mockup §5 so
        the frontend does not have to re-derive thresholds and drift from the design.
        """
        lvl = self.level(stem)
        if lvl <= 0.0:
            return "off"
        if self.fade in ("in", "out"):
            return "fade"
        if lvl >= 0.85:
            return "on"
        return "half"

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form. Keys: name, source, length_bars, stem_levels, stem_pitch,
        section_pitch, src_start_bar, loop_from, fade."""
        return {
            "name": self.name,
            "source": self.source,
            "length_bars": int(self.length_bars),
            "stem_levels": {n: _f(self.level(n)) for n in STEM_NAMES},
            "stem_pitch": {n: _f(self.pitch(n)) for n in STEM_NAMES},
            "section_pitch": _f(self.section_pitch),
            "src_start_bar": (
                int(self.src_start_bar) if self.src_start_bar is not None else None
            ),
            "loop_from": self.loop_from.to_dict() if self.loop_from else None,
            "fade": self.fade or "none",
        }


@dataclass(slots=True)
class StemLayer:
    """One stem's settings in the Custom Section Builder panel (mockup §2/§3).

    A layer is one row of the builder: a toggle, a level, and a pitch nudge. It is the
    *authoring* view of a stem — dB and on/off, what the DJ actually manipulates — as
    opposed to ``Block.stem_levels`` which is the *render* view (linear gain, muted = 0.0).
    ``CustomSectionSpec.to_block`` converts a set of these into that render view.

    Attributes:
        on: Whether the layer is kept. ``False`` renders the row dimmed and contributes no
            audio regardless of ``level_db``.
        level_db: Level in decibels, ``0.0`` = unity (full), negative = quieter. The mockup
            rows show ``0 dB`` / ``-3 dB`` / ``-6 dB``. Positive values are allowed (a
            gentle boost) but the UI slider tops out at unity. Converted to linear gain via
            :func:`db_to_gain` on the way to a ``Block``.
        pitch_st: Per-stem pitch offset in semitones, ``0.0`` = none, clamped to ±12. This
            is the "vocals −5 st" chopped-and-screwed control.
    """

    on: bool = True
    level_db: float = 0.0
    pitch_st: float = 0.0

    #: Mirrors ``Block.PITCH_LIMIT_ST`` so a layer can never author a shift a block rejects.
    PITCH_LIMIT_ST: ClassVar[float] = 12.0

    def __post_init__(self) -> None:
        self.on = bool(self.on)
        self.level_db = float(self.level_db)
        self.pitch_st = _clamp_pitch(self.pitch_st, self.PITCH_LIMIT_ST)

    @property
    def gain(self) -> float:
        """Linear gain this layer contributes: ``db_to_gain(level_db)`` when on, else 0.0.

        This is exactly what lands in ``Block.stem_levels`` for the stem — the one place
        the on/off toggle and the dB level collapse into a single render number.
        """
        return db_to_gain(self.level_db) if self.on else 0.0

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form. Keys: on, level_db, pitch_st."""
        return {
            "on": bool(self.on),
            "level_db": _f(self.level_db),
            "pitch_st": _f(self.pitch_st),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StemLayer":
        """Rebuild from a ``to_dict`` payload (the frontend round-trips these).

        Tolerant of missing keys — an absent ``on`` defaults to kept, absent numbers to
        neutral — so a partial row from an older panel build still loads.
        """
        return cls(
            on=bool(data.get("on", True)),
            level_db=float(data.get("level_db", 0.0) or 0.0),
            pitch_st=float(data.get("pitch_st", 0.0) or 0.0),
        )


@dataclass(slots=True)
class CustomSectionSpec:
    """What the Custom Section Builder panel sends to render one hand-built section.

    This is the authoring document for the whole panel (mockup §1–§5): a source region, a
    length, a per-stem ``{on, level, pitch}`` map, and a whole-section pitch nudge. It is
    pure JSON-safe data and round-trips through the frontend verbatim — the builder edits a
    ``CustomSectionSpec``, POSTs it for preview/insert, and ``to_block`` turns it into a
    normal generated ``Block`` the existing renderer already knows how to build.

    The 6-stem palette is required to author freely, but the spec itself is tolerant: a
    ``layers`` map missing guitar/piano is back-filled to muted layers, so a 4-stem track
    still produces a valid (four-layer) custom section.

    Attributes:
        name: Display label for the resulting block ("Chorus (screwed)").
        length_bars: Output length of the section in bars. Must be > 0.
        src_start_bar: Bar in the ORIGINAL track the source audio is lifted from. When the
            chosen region is longer than ``length_bars`` the renderer takes the first
            ``length_bars`` phrase-aligned bars from here (mockup §4).
        source_label: The detected section label chosen in the picker ("chorus", "verse",
            "bridge") for display, or ``None`` when the user pinned a bar-precise start with
            no label. Purely informational — ``src_start_bar`` is the load-bearing field.
        layers: Per-stem ``StemLayer``, keyed by ``StemName``. Back-filled on construction
            so every one of the six ``STEM_NAMES`` is present (missing → muted, off).
        section_pitch_st: Whole-section pitch nudge in semitones, clamped to ±12, applied on
            top of each layer's own ``pitch_st``. This becomes ``Block.section_pitch``.
    """

    name: str
    length_bars: int
    src_start_bar: int
    source_label: SectionLabel | str | None = None
    layers: dict[StemName, StemLayer] = field(default_factory=dict)
    section_pitch_st: float = 0.0

    #: Same ceiling as ``Block`` / ``StemLayer`` — one clamp value across the whole feature.
    PITCH_LIMIT_ST: ClassVar[float] = 12.0

    def __post_init__(self) -> None:
        if self.length_bars <= 0:
            raise ValueError(
                f"CustomSectionSpec {self.name!r} has non-positive "
                f"length_bars={self.length_bars}"
            )
        if self.src_start_bar < 0:
            raise ValueError(
                f"CustomSectionSpec {self.name!r} has negative "
                f"src_start_bar={self.src_start_bar}"
            )
        # Back-fill every stem so downstream code never has to guard a missing layer.
        # A stem the panel did not send is treated as an intentionally-off layer.
        for n in STEM_NAMES:
            if n not in self.layers:
                self.layers[n] = StemLayer(on=False, level_db=0.0, pitch_st=0.0)
        self.section_pitch_st = _clamp_pitch(self.section_pitch_st, self.PITCH_LIMIT_ST)

    def layer(self, stem: StemName) -> StemLayer:
        """The ``StemLayer`` for ``stem`` (always present after back-fill)."""
        return self.layers[stem]

    @property
    def kept_stems(self) -> list[StemName]:
        """Stems whose layer is ``on``, in canonical order — what actually gets mixed."""
        return [n for n in STEM_NAMES if self.layers[n].on]

    def to_block(self) -> Block:
        """Resolve this spec into a generated ``Block`` for the renderer.

        The mapping (locked):

        * ``source="generated"`` — a custom section is always MixStem's own work, so it
          renders coral on the timeline.
        * ``stem_levels[stem]`` = ``layer.gain`` — linear gain, ``0.0`` for off layers.
        * ``stem_pitch[stem]`` = ``layer.pitch_st`` — the per-stem semitone offset.
        * ``section_pitch`` = ``section_pitch_st`` — the whole-block nudge.
        * ``src_start_bar`` = ``src_start_bar`` — so the renderer knows where to lift the
          source audio from, exactly as it does for a repeated source span.

        The renderer sums per-stem and section pitch via ``Block.effective_pitch`` at mix
        time; this method deliberately keeps them separate so the seam is inspectable.
        """
        return Block(
            name=self.name,
            source="generated",
            length_bars=int(self.length_bars),
            stem_levels={n: self.layers[n].gain for n in STEM_NAMES},
            stem_pitch={n: self.layers[n].pitch_st for n in STEM_NAMES},
            section_pitch=float(self.section_pitch_st),
            src_start_bar=int(self.src_start_bar),
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form. Keys: name, length_bars, src_start_bar, source_label,
        layers{<stem>: {on, level_db, pitch_st}}, section_pitch_st, kept_stems."""
        return {
            "name": self.name,
            "length_bars": int(self.length_bars),
            "src_start_bar": int(self.src_start_bar),
            "source_label": self.source_label,
            "layers": {n: self.layers[n].to_dict() for n in STEM_NAMES},
            "section_pitch_st": _f(self.section_pitch_st),
            "kept_stems": list(self.kept_stems),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CustomSectionSpec":
        """Rebuild from a ``to_dict`` payload — the panel POSTs exactly this shape.

        Unknown ``layers`` keys are dropped (never a hard failure on a stem name a newer
        panel invented); missing stems are back-filled to off by ``__post_init__``.
        """
        raw_layers = data.get("layers") or {}
        layers: dict[StemName, StemLayer] = {}
        for name, ld in raw_layers.items():
            if name in STEM_NAMES and isinstance(ld, dict):
                layers[name] = StemLayer.from_dict(ld)
        return cls(
            name=str(data.get("name", "Custom Section")),
            length_bars=int(data.get("length_bars", 8)),
            src_start_bar=int(data.get("src_start_bar", 0)),
            source_label=data.get("source_label"),
            layers=layers,
            section_pitch_st=float(data.get("section_pitch_st", 0.0) or 0.0),
        )


@dataclass(slots=True)
class ArrangementPlan:
    """The full output arrangement — what the renderer will build, block by block.

    This is the object the ARRANGE screen edits and the renderer consumes. It is pure
    data: no audio, no file handles, safe to serialise into ``edits.plan_json`` so an
    edit can be reproduced or re-rendered later.

    Attributes:
        blocks: Output blocks in playback order.
        total_bars: Sum of block lengths. Stored rather than derived so a plan
            round-tripped through JSON keeps whatever the builder asserted, and a
            mismatch is detectable.
        estimated_seconds: Predicted output duration. Approximate — the renderer's
            actual crossfades shorten it by a few milliseconds per splice.
        template_name: The preset this came from ("Wedding Extended"), possibly modified.
        source_track: The record this plan extends.
    """

    blocks: list[Block]
    total_bars: int
    estimated_seconds: float
    template_name: str
    source_track: TrackInfo

    @property
    def computed_total_bars(self) -> int:
        """Sum of block lengths — compare against ``total_bars`` to detect drift."""
        return sum(b.length_bars for b in self.blocks)

    def block_starts(self) -> list[int]:
        """Start bar of each block in the OUTPUT timeline, parallel to ``self.blocks``."""
        starts: list[int] = []
        cursor = 0
        for b in self.blocks:
            starts.append(cursor)
            cursor += b.length_bars
        return starts

    def seconds_per_bar(self) -> float:
        """Output seconds per bar, derived from ``estimated_seconds`` / ``total_bars``.

        WHY derived and not taken from the beatgrid: a plan may be serialised without its
        beatgrid (it lives in ``edits.plan_json``), and the timeline only needs a
        consistent bar→second scale, not the source tempo.
        """
        if self.total_bars <= 0:
            return 0.0
        return float(self.estimated_seconds) / float(self.total_bars)

    def intro_bars(self) -> int:
        """Leading generated bars — the mixable runway in."""
        n = 0
        for b in self.blocks:
            if not b.is_generated:
                break
            n += b.length_bars
        return n

    def outro_bars(self) -> int:
        """Trailing generated bars — the mixable runway out."""
        n = 0
        for b in reversed(self.blocks):
            if not b.is_generated:
                break
            n += b.length_bars
        return n

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form. Keys: blocks, total_bars, estimated_seconds, template_name,
        source_track, intro_bars, outro_bars."""
        return {
            "blocks": [b.to_dict() for b in self.blocks],
            "total_bars": int(self.total_bars),
            "estimated_seconds": _f(self.estimated_seconds),
            "template_name": self.template_name,
            "source_track": self.source_track.to_dict(),
            "intro_bars": self.intro_bars(),
            "outro_bars": self.outro_bars(),
        }

    def to_timeline_json(self) -> dict[str, Any]:
        """Render-ready payload for the two-axis ARRANGE timeline (mockup §5).

        The frontend draws three stacked rows from this and nothing else:

        * ``ruler`` — bar-number ticks. Each entry is ``{bar, span_bars}``; ``span_bars``
          is the flex weight, so the tick widths track the blocks beneath them.
        * ``blocks`` — one entry per arrangement block with ``span_bars`` as the flex
          weight and ``source`` selecting coral vs. neutral. Carries ``stem_pitch`` and
          ``section_pitch`` so the builder can show pitched blocks.
        * ``lanes`` — SIX entries in ``STEM_NAMES`` order (drums, bass, other, vocals,
          guitar, piano), each with one ``cells`` entry per block:
          ``{block_index, span_bars, level, pitch, state}`` where ``state`` is the
          ``on|half|fade|off`` class. Consumers read lanes BY NAME, so the two appended
          guitar/piano lanes are additive: a 4-stem-era consumer that only looks up the
          first four names is unaffected, and on a 4-stem track those two lanes are simply
          all ``off``.

        Everything is expressed in bars, never pixels — the timeline is fluid and the
        block widths are ``flex: <span_bars>``.

        Returns:
            A dict with keys: ``template_name``, ``total_bars``, ``estimated_seconds``,
            ``seconds_per_bar``, ``intro_bars``, ``outro_bars``, ``ruler``, ``blocks``,
            ``lanes``.
        """
        spb = self.seconds_per_bar()
        starts = self.block_starts()

        blocks_json: list[dict[str, Any]] = []
        for i, (blk, start) in enumerate(zip(self.blocks, starts)):
            blocks_json.append(
                {
                    "index": i,
                    "name": blk.name,
                    "source": blk.source,
                    "span_bars": blk.length_bars,
                    "start_bar": start,
                    "end_bar": start + blk.length_bars,
                    "start_sec": _f(start * spb),
                    "end_sec": _f((start + blk.length_bars) * spb),
                    "fade": blk.fade or "none",
                    "src_start_bar": (
                        int(blk.src_start_bar) if blk.src_start_bar is not None else None
                    ),
                    "loop_from": blk.loop_from.to_dict() if blk.loop_from else None,
                    "stem_levels": {n: _f(blk.level(n)) for n in STEM_NAMES},
                    "stem_pitch": {n: _f(blk.pitch(n)) for n in STEM_NAMES},
                    "section_pitch": _f(blk.section_pitch),
                }
            )

        lanes_json: list[dict[str, Any]] = []
        for stem in STEM_NAMES:
            lanes_json.append(
                {
                    "stem": stem,
                    "label": stem.capitalize(),
                    "cells": [
                        {
                            "block_index": i,
                            "span_bars": blk.length_bars,
                            "level": _f(blk.level(stem)),
                            "pitch": _f(blk.effective_pitch(stem)),
                            "state": blk.lane_state(stem),
                        }
                        for i, blk in enumerate(self.blocks)
                    ],
                }
            )

        return {
            "template_name": self.template_name,
            "total_bars": int(self.total_bars),
            "estimated_seconds": _f(self.estimated_seconds),
            "seconds_per_bar": _f(spb),
            "intro_bars": self.intro_bars(),
            "outro_bars": self.outro_bars(),
            "ruler": [
                {"bar": start, "span_bars": blk.length_bars}
                for blk, start in zip(self.blocks, starts)
            ],
            "blocks": blocks_json,
            "lanes": lanes_json,
        }


@dataclass(slots=True)
class SplicePoint:
    """One seam between two blocks, with an honest quality verdict.

    Surfaced in the ARRANGE screen as an auditionable list. The product promise is that a
    DJ can hear every seam before committing, so ``at_sec`` must be the time in the
    OUTPUT file, not the source.

    Attributes:
        index: Position in the splice list, 0-based, ascending by time.
        from_block: Name of the block ending at this seam.
        to_block: Name of the block starting at this seam.
        at_bar: Bar index in the output timeline where the seam falls.
        at_sec: Time in seconds in the OUTPUT file.
        drift_ms: Absolute misalignment between the two sides' nearest transients, in
            milliseconds. Sub-millisecond is inaudible; ~10 ms is a flam; ~40 ms and up
            smears the transient audibly.
        confidence: ``"good"`` / ``"warn"`` / ``"bad"`` — selects the badge treatment.
        reason: Short uppercase-able explanation ("TRANSIENT-ALIGNED",
            "VOCAL TAIL AT SEAM · auto-fade applied"). Written for the badge, so keep it
            under ~40 characters.
    """

    index: int
    from_block: str
    to_block: str
    at_bar: int
    at_sec: float
    drift_ms: float = 0.0
    confidence: SpliceConfidence = "good"
    reason: str = ""

    @property
    def label(self) -> str:
        """Display string for the seam ("Drums Intro → Build").

        A property rather than only a ``to_dict`` key so that Python-side callers — the
        render log, the CLI, tests — render a seam name the same way the UI does instead
        of each re-inventing the arrow.
        """
        return f"{self.from_block} → {self.to_block}"

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form. Keys: index, from_block, to_block, at_bar, at_sec, drift_ms,
        confidence, reason, label."""
        return {
            "index": int(self.index),
            "from_block": self.from_block,
            "to_block": self.to_block,
            "at_bar": int(self.at_bar),
            "at_sec": _f(self.at_sec),
            "drift_ms": _f(self.drift_ms),
            "confidence": self.confidence,
            "reason": self.reason,
            "label": self.label,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Render
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(slots=True)
class ReDrumSpec:
    """One re-drum instruction: a step-sequenced kit pattern laid onto chosen blocks.

    This is the *authoring* view of the re-drum feature — the render integration
    (:mod:`mixstem.audio.render`) reads it, voices ``pattern`` through the synthesized kit
    at the output's own tempo, and mixes the result onto every block the spec targets.
    Because the sequencer places hits on the same bar/sample grid the renderer assembles
    against, a re-drum bed is phase-locked to the edit with no alignment step.

    A :class:`RenderRequest` may carry several specs (an 808 under the choruses, a busier
    trap hat over the outro); the first spec whose target matches a block wins for that
    block, so order specs most-specific first.

    Attributes:
        pattern: ``{instrument: [velocity per step]}`` where velocity is 0–127 (0 = rest)
            and instrument is one of :data:`REDRUM_INSTRUMENTS`. A row longer than
            ``steps_per_bar`` spans multiple bars; the sequencer tiles/truncates the pattern
            to the target block's length. Unknown instrument keys are dropped (see
            :data:`REDRUM_INSTRUMENTS`).
        kit: Which synthesized kit voices the pattern. See :data:`ReDrumKit`.
        mode: ``"layer"`` over the block, or ``"replace"`` its drums. See :data:`ReDrumMode`.
        targets: Case-insensitive substrings matched against ``Block.name``. Empty (the
            default) or a bare ``"*"`` targets **every** block; ``["verse"]`` hits every
            block whose name contains "verse"; ``["hook 2"]`` hits just that one. A target
            that matches nothing is reported so a typo is not silent.
        steps_per_bar: Grid resolution — 16 = sixteenth notes (the default), 4 = quarters.
        level_db: Overall gain on the drum bus, in dB (0 = the kit's own level).
        per_instrument_db: Optional per-row dB trims (e.g. ``{"hat": -6}``).
        root_note: 808 tuning as a note name (``"C"``…``"B"``, optional ``#``/``b``). ``None``
            derives it from the track's key; if that is unknown too, the kit's default root.
        root_octave: Octave for ``root_note`` / the derived key root. 1 is the classic 808
            sub octave.
    """

    pattern: dict[str, list[int]]
    kit: ReDrumKit = "808"
    mode: ReDrumMode = "layer"
    targets: list[str] = field(default_factory=list)
    steps_per_bar: int = 16
    level_db: float = 0.0
    per_instrument_db: dict[str, float] = field(default_factory=dict)
    root_note: str | None = None
    root_octave: int = 1

    def __post_init__(self) -> None:
        if self.steps_per_bar <= 0:
            raise ValueError(
                f"ReDrumSpec.steps_per_bar must be > 0, got {self.steps_per_bar}"
            )
        if not self.pattern:
            raise ValueError("ReDrumSpec.pattern is empty — nothing to sequence")
        # Clamp velocities into the MIDI range rather than trusting the caller; a stray
        # 300 would clip the bus. Drop rows that name an unknown instrument.
        cleaned: dict[str, list[int]] = {}
        for inst, steps in self.pattern.items():
            if inst not in REDRUM_INSTRUMENTS:
                continue
            cleaned[inst] = [max(0, min(127, int(v))) for v in steps]
        if not cleaned:
            raise ValueError(
                "ReDrumSpec.pattern names no known instruments "
                f"(allowed: {', '.join(REDRUM_INSTRUMENTS)})"
            )
        self.pattern = cleaned

    def matches(self, block_name: str) -> bool:
        """Whether this spec applies to a block called ``block_name``.

        Empty ``targets`` (or a bare ``"*"``) matches everything; otherwise a block matches
        when any target token is a case-insensitive substring of its name.
        """
        toks = [t.strip().lower() for t in self.targets if t.strip()]
        if not toks or "*" in toks:
            return True
        name = block_name.lower()
        return any(t in name for t in toks)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form. Keys: pattern, kit, mode, targets, steps_per_bar, level_db,
        per_instrument_db, root_note, root_octave."""
        return {
            "pattern": {k: [int(v) for v in vs] for k, vs in self.pattern.items()},
            "kit": self.kit,
            "mode": self.mode,
            "targets": list(self.targets),
            "steps_per_bar": int(self.steps_per_bar),
            "level_db": _f(self.level_db),
            "per_instrument_db": {k: _f(v) for k, v in self.per_instrument_db.items()},
            "root_note": self.root_note,
            "root_octave": int(self.root_octave),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ReDrumSpec":
        """Rebuild from :meth:`to_dict` output (the HTTP layer hands the render worker this)."""
        return cls(
            pattern={
                str(k): [int(v) for v in vs]
                for k, vs in dict(data.get("pattern") or {}).items()
            },
            kit=data.get("kit", "808"),
            mode=data.get("mode", "layer"),
            targets=list(data.get("targets") or []),
            steps_per_bar=int(data.get("steps_per_bar", 16)),
            level_db=float(data.get("level_db", 0.0) or 0.0),
            per_instrument_db={
                str(k): float(v)
                for k, v in dict(data.get("per_instrument_db") or {}).items()
            },
            root_note=data.get("root_note"),
            root_octave=int(data.get("root_octave", 1)),
        )


@dataclass(slots=True)
class RenderRequest:
    """Everything the renderer needs to produce one edit.

    Deliberately self-contained: a request can be queued, serialised, and rendered by a
    worker that never saw the analysis. The plan carries structure, the stem set carries
    audio, and the remaining fields carry the tuning the user set in TUNE.

    Attributes:
        plan: The arrangement to build.
        stems: Separated stems for ``plan.source_track``.
        output_path: Destination file. Convention is
            ``"<track> [Extended Mix].aiff"`` — bracket suffix, DJ edit-shop style, so
            edits sort next to the user's existing ones.
        crossfade_ms: Equal-power crossfade length at every splice. 12 ms is the default;
            above ~40 ms transients smear audibly and the TUNE helper warns about it.
        loop_variation: 0.0–1.0. How often the record's own detected drum fills are
            stitched into a looped block instead of the base cycle. 0.0 = never (robotic
            but perfectly consistent), 1.0 = every available fill.
        target_lufs: Integrated loudness target for the output, or ``None`` to leave the
            render at the source's level.
        output_format: Container/codec. AIFF is the default because it is what DJ edit
            shops ship and what Serato analyses fastest.
        sample_rate: Output sample rate.
        bit_depth: Output bit depth. Ignored for lossy formats.
        keep_stems: When True the caller must NOT delete ``stems`` after the render.
        dead_air_fill: How the renderer fills dead air (silent holes) in the intro/outro
            runway. ``"loop"`` (default) rebuilds a continuous groove from the track's OWN
            drums — the arrangement's drum loop, densified by overlaying phase-offset copies
            so the loop's own silent stretches are covered (all original audio, no synthesis).
            ``"808"`` fills the same holes with a beat-aligned synthesized kick pattern from
            MixStem's re-drum engine, so the beat never stops even where the record's drums
            are too sparse to close the gap. ``"off"`` disables the fill entirely (dead air
            is left as-is — for debugging or a deliberately spare edit).
    """

    plan: ArrangementPlan
    stems: StemSet
    output_path: Path
    crossfade_ms: int = 12
    loop_variation: float = 0.62
    target_lufs: float | None = -14.0
    output_format: Literal["aiff", "wav", "mp3"] = "aiff"
    sample_rate: int = 44100
    bit_depth: int = 16
    keep_stems: bool = False
    # Default "off": ship the on-beat runway drum-bed + clean loop selection only. The
    # "loop"/"808" gap-fabricators produce off-beat fills on ultra-sparse hip-hop, so they
    # stay opt-in until the phase-locked fill lands (follow-up).
    dead_air_fill: Literal["off", "loop", "808"] = "off"
    #: Re-drum instructions layered onto the edit at render time (empty = none). Each spec
    #: voices a step-sequenced kit pattern over the blocks it targets; the first matching
    #: spec wins per block. See :class:`ReDrumSpec`.
    redrum: list[ReDrumSpec] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form. Keys: plan, stems, output_path, crossfade_ms, loop_variation,
        target_lufs, output_format, sample_rate, bit_depth, keep_stems, dead_air_fill,
        redrum."""
        return {
            "plan": self.plan.to_dict(),
            "stems": self.stems.to_dict(),
            "output_path": str(self.output_path),
            "crossfade_ms": int(self.crossfade_ms),
            "loop_variation": _f(self.loop_variation),
            "target_lufs": _f(self.target_lufs),
            "output_format": self.output_format,
            "sample_rate": int(self.sample_rate),
            "bit_depth": int(self.bit_depth),
            "keep_stems": bool(self.keep_stems),
            "dead_air_fill": self.dead_air_fill,
            "redrum": [s.to_dict() for s in self.redrum],
        }


@dataclass(slots=True)
class RenderResult:
    """What actually came out of a render.

    ``peak_dbfs`` and ``lufs`` are measured on the finished file, not predicted — the
    queue screen reports real numbers and a lying meter is worse than none.

    Attributes:
        output_path: The file that was written.
        duration_sec: Measured duration of the output.
        peak_dbfs: True peak in dBFS (negative). ``None`` if measurement failed.
        lufs: Integrated loudness in LUFS. ``None`` if measurement failed.
        splices: Every seam in the output, with its quality verdict.
        warnings: Warnings raised during render (may repeat analysis warnings that
            became relevant only at render time).
        render_log: Human-readable log, persisted to ``edits.render_log`` so a user can
            answer "why does this one sound off" a month later.
        elapsed_sec: Wall-clock render time, used to keep queue estimates honest.
    """

    output_path: Path
    duration_sec: float
    peak_dbfs: float | None = None
    lufs: float | None = None
    splices: list[SplicePoint] = field(default_factory=list)
    warnings: list[AnalysisWarning] = field(default_factory=list)
    render_log: str = ""
    elapsed_sec: float = 0.0

    @property
    def worst_splice(self) -> SplicePoint | None:
        """The lowest-confidence seam, for the one-line queue summary."""
        if not self.splices:
            return None
        rank = {"good": 0, "warn": 1, "bad": 2}
        return max(self.splices, key=lambda s: rank.get(s.confidence, 0))

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form. Keys: output_path, duration_sec, peak_dbfs, lufs, splices,
        warnings, render_log, elapsed_sec, filename."""
        return {
            "output_path": str(self.output_path),
            "duration_sec": _f(self.duration_sec),
            "peak_dbfs": _f(self.peak_dbfs),
            "lufs": _f(self.lufs),
            "splices": [s.to_dict() for s in self.splices],
            "warnings": [w.to_dict() for w in self.warnings],
            "render_log": self.render_log,
            "elapsed_sec": _f(self.elapsed_sec),
            "filename": Path(self.output_path).name,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Jobs
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(slots=True)
class Job:
    """One track's trip through the factory, as the queue screen sees it.

    Stem separation saturates the CPU, so the runner serialises that stage and pipelines
    everything downstream. ``progress`` is whole-job (0.0–1.0), not stage-local — the
    runner maps each stage's local fraction into its slice of the bar.

    Attributes:
        id: Opaque unique id (uuid4 hex). The frontend polls ``/api/jobs/<id>``.
        track_path: Source record. Canonical key per ARCHITECTURE §3.
        template_name: Preset applied ("Wedding Extended").
        state: Current ``JobState``.
        progress: 0.0–1.0 across the whole job.
        message: Current human status line ("Demucs v4 htdemucs · drums ✓ bass ✓ …").
        result: Populated only when ``state == "done"``.
        error: Populated only when ``state == "failed"``. Short, user-facing.
        created_at / updated_at: Unix timestamps, seconds.
        eta_sec: Estimated seconds remaining, or ``None`` when not yet estimable. Only
            emit a number the runner actually believes.
    """

    id: str
    track_path: Path
    template_name: str
    state: JobState = "queued"
    progress: float = 0.0
    message: str = ""
    result: RenderResult | None = None
    error: str | None = None
    created_at: float = 0.0
    updated_at: float = 0.0
    eta_sec: float | None = None

    @property
    def is_terminal(self) -> bool:
        """True when the job will not change state again."""
        return self.state in ("done", "failed")

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form. Keys: id, track_path, template_name, state, progress, message,
        result, error, created_at, updated_at, eta_sec, is_terminal, filename."""
        return {
            "id": self.id,
            "track_path": str(self.track_path),
            "template_name": self.template_name,
            "state": self.state,
            "progress": _f(self.progress),
            "message": self.message,
            "result": self.result.to_dict() if self.result else None,
            "error": self.error,
            "created_at": _f(self.created_at),
            "updated_at": _f(self.updated_at),
            "eta_sec": _f(self.eta_sec),
            "is_terminal": self.is_terminal,
            "filename": Path(self.track_path).name,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Protocols — the pluggable stages
# ─────────────────────────────────────────────────────────────────────────────


@runtime_checkable
class Analyzer(Protocol):
    """Produces beatgrid + section map for a source record.

    Implementations: a librosa/madmom analyser, and a pass-through that reuses
    ReadySet's ``readyset.db`` when the track has already been processed (mockup §2 marks
    those steps *reused*). Both must return the same shape.
    """

    def analyze(
        self, path: Path, *, progress: ProgressCallback | None = None
    ) -> AnalysisResult:
        """Analyse ``path``.

        Must not raise for a musically difficult record — return an ``AnalysisResult``
        with the appropriate ``AnalysisWarning``s instead. Raise only for genuine I/O or
        decode failures.
        """
        ...


@runtime_checkable
class StemSeparator(Protocol):
    """Splits a record into stems.

    Two models are in play and both satisfy this Protocol — the choice is a construction/
    config concern (``Settings.six_stem`` / ``resolved_stem_model``), NOT a parameter of
    ``separate``, so this interface is unchanged for 6-stem support:

    * ``htdemucs`` → 4 stems (drums, bass, other, vocals); the returned ``StemSet`` has
      ``guitar``/``piano`` = ``None``.
    * ``htdemucs_6s`` → 6 stems; guitar and piano are populated too.

    Callers that need six must check ``StemSet.has_six_stems`` on the result rather than
    assuming the configured model succeeded at producing them.
    """

    @property
    def model_name(self) -> str:
        """Model identifier for the log and the UI ("htdemucs" or "htdemucs_6s")."""
        ...

    def is_available(self) -> bool:
        """True when the model weights are present and the backend can run.

        Checked before enqueuing so the UI can prompt for the ~500 MB first-run download
        rather than failing a job halfway through.
        """
        ...

    def separate(
        self,
        path: Path,
        out_dir: Path,
        *,
        progress: ProgressCallback | None = None,
    ) -> StemSet:
        """Separate ``path`` into ``out_dir`` and return the resulting ``StemSet``.

        A partial result is a valid return; set any missing stem to ``None``. For a 4-stem
        model, guitar and piano are ``None`` by definition (not a failure). Raise only when
        nothing usable was produced.
        """
        ...


@runtime_checkable
class LoopFinder(Protocol):
    """Finds loopable drum cycles for intro/outro construction."""

    def find_loops(
        self,
        stems: StemSet,
        beatgrid: Beatgrid,
        *,
        length_bars: int = 4,
        sections: SectionMap | None = None,
    ) -> list[LoopCandidate]:
        """Return candidates of ``length_bars``, best first (descending ``score``).

        Returns an empty list when nothing clean exists at that length — the caller then
        retries at a shorter length and raises ``no_clean_loop`` if even 2 bars fail.
        ``sections`` is optional context: candidates drawn from a high-confidence section
        interior are safer than ones straddling a boundary.
        """
        ...


@runtime_checkable
class ArrangementBuilder(Protocol):
    """Turns an analysis + a template into a concrete plan."""

    def build(
        self,
        analysis: AnalysisResult,
        template_name: str,
        overrides: dict[str, Any] | None = None,
    ) -> ArrangementPlan:
        """Build the plan.

        ``overrides`` carries the TUNE-tier numeric edits, keyed by the template's own
        parameter names (``"drums_intro_bars"``, ``"drums_outro_bars"``,
        ``"breakdown_reps"``, …). Unknown keys must be ignored, not fatal — a plan saved
        by a newer build should still open.

        Must degrade rather than fail: a record with no detectable bridge gets a plan
        without a breakdown block plus a ``short_section`` or ``low_confidence`` warning.
        """
        ...


@runtime_checkable
class Renderer(Protocol):
    """Writes the finished edit to disk."""

    def render(
        self, request: RenderRequest, *, progress: ProgressCallback | None = None
    ) -> RenderResult:
        """Render ``request`` and return measured results.

        Must be atomic from the user's point of view: write to a temp file beside the
        destination and move into place on success, so a crash never leaves a half-length
        "[Extended Mix]" in the user's music folder.
        """
        ...
