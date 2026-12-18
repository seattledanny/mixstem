"""allin1 section detection — an alternate, flag-gated section source for MixStem.

This is workstream "A" of the dual-platform migration: best-in-class functional section
detection via the `allin1` deep model, which recovers proper verse/chorus alternation on
the hard cases (sparse/half-time hip-hop like PIMP) where the librosa McFee–Ellis
segmenter collapses into one giant "intro". See
``Groovix MixStem - Section Detection Bake-off.md`` for the decision and the design.

The load-bearing constraints (from the design)
----------------------------------------------
1. **allin1 is an isolated sidecar.** Its stack (Python 3.11 + torch 2.2.2 + natten 0.14.6
   + madmom + numpy<2) cannot share MixStem's Python 3.13 / torch 2.13 interpreter, so it
   runs as its own subprocess (:mod:`packaging.allin1_sidecar`) and we talk to it over
   JSON. See :func:`run_sidecar`.
2. **MixStem keeps its OWN beatgrid.** allin1 is used for section *boundaries and labels*
   only; :func:`~mixstem.audio.analysis.estimate_beatgrid` stays the sole bar/tempo
   authority. allin1's ``bpm``/``downbeats`` are discarded — that also designs out the
   madmom double-beat risk. allin1's boundary *seconds* are snapped onto MixStem's grid
   with the EXISTING :func:`~mixstem.audio.analysis.snap_times_to_bars`.
3. **Everything is additive and flag-gated.** The default detector is unchanged (librosa);
   ``config.Settings.section_detector`` selects ``"librosa"`` | ``"allin1"`` | ``"hybrid"``.
   A missing/broken/timed-out sidecar (e.g. on Windows, which has no allin1 yet) logs a
   warning and falls back to the librosa map — a failed sidecar must NEVER break a render.

The output of :func:`sections_from_allin1` is a
:class:`~mixstem.contracts.SectionMap`, a drop-in for what
:func:`~mixstem.audio.analysis.detect_sections` returns, so the arrangement builder and the
rest of the pipeline are unchanged.
"""

from __future__ import annotations

import json
import logging
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Sequence

from .. import config
from ..contracts import (
    AnalysisResult,
    Beatgrid,
    ProgressCallback,
    Section,
    SectionLabel,
    SectionMap,
)
from .analysis import (
    MIN_SECTION_BARS,
    LibrosaAnalyzer,
    _merge_adjacent_same_label,
    build_warnings,
    snap_times_to_bars,
)

log = logging.getLogger(__name__)

__all__ = [
    "PROTO_PYTHON",
    "SIDECAR_SCRIPT",
    "SIDECAR_TIMEOUT_SEC",
    "LABEL_MAP",
    "AllIn1SidecarError",
    "map_allin1_label",
    "run_sidecar",
    "sections_from_allin1",
    "is_degenerate_map",
    "AllInOneAnalyzer",
]


# ─────────────────────────────────────────────────────────────────────────────
# Sidecar location (constants now, promoted to Settings later — see design §3)
# ─────────────────────────────────────────────────────────────────────────────

#: The allin1 proto venv's python — the ULTIMATE FALLBACK when settings resolve nothing.
#: This is the ONLY interpreter that can import allin1 from source; MixStem's own ``.venv``
#: cannot (interpreter/torch mismatch). Production reads the path from
#: :meth:`config.Settings.resolved_allin1_python` (frozen bundle, else this); this constant
#: is the last resort so a call with no settings still targets the dev proto venv.
PROTO_PYTHON: Path = config.ALLIN1_PROTO_PYTHON

#: The sidecar script shipped in this repo — the ULTIMATE FALLBACK for
#: :meth:`config.Settings.resolved_allin1_sidecar_script`. Run by :data:`PROTO_PYTHON`,
#: never by MixStem. ``None`` in the frozen case, where the executable embeds the script.
SIDECAR_SCRIPT: Path = config.ALLIN1_SIDECAR_SCRIPT

#: Hard ceiling on one sidecar call. Generous because a COLD run lets allin1 self-separate
#: with HTDemucs on CPU first (several minutes); a warm run (demix pre-populated) is ~30 s.
#: A timeout is treated as a failure and falls back to the librosa map.
SIDECAR_TIMEOUT_SEC: float = 1200.0


# ─────────────────────────────────────────────────────────────────────────────
# Label vocabulary mapping (design §1)
# ─────────────────────────────────────────────────────────────────────────────

#: allin1's Harmonix label set → MixStem :data:`~mixstem.contracts.SectionLabel`.
#: ``None`` means DROP the segment (a zero-length boundary token, not a real section).
#: See the design table: intro/verse/chorus/bridge/outro are direct; ``break`` →
#: ``breakdown`` (the stripped/quiet section); ``inst`` → ``verse`` (neutral replaceable
#: body, no instrumental label); ``solo`` → ``bridge`` (nearest one-off-feature concept);
#: ``start``/``end`` → dropped; anything unknown falls back to ``verse`` (never crash).
LABEL_MAP: dict[str, SectionLabel | None] = {
    "intro": "intro",
    "verse": "verse",
    "chorus": "chorus",
    "bridge": "bridge",
    "outro": "outro",
    "break": "breakdown",
    "inst": "verse",
    "solo": "bridge",
    "start": None,
    "end": None,
}

#: Safe neutral default for a label allin1 emits that we have never seen. ``verse`` is a
#: replaceable body section, so an unknown-but-real region is treated as one rather than
#: dropped or crashing the analysis.
_UNKNOWN_LABEL: SectionLabel = "verse"

#: Confidence stamped on allin1-derived sections. allin1's segments carry no per-segment
#: confidence, and these come from a strong supervised model, so a fixed, clearly-non-zero
#: value is used (zero has special meaning downstream — "the builder keeps its hands off").
_ALLIN1_SECTION_CONFIDENCE: float = 0.75


def map_allin1_label(label: str) -> SectionLabel | None:
    """Map one allin1 label to a MixStem :data:`~mixstem.contracts.SectionLabel`.

    Returns ``None`` for the zero-length ``start``/``end`` boundary tokens (which must be
    dropped), the mapped label for a known label, and the neutral ``verse`` fallback for
    anything unrecognised — the mapping never raises, per design §1.
    """
    key = str(label).strip().lower()
    if key in LABEL_MAP:
        return LABEL_MAP[key]
    return _UNKNOWN_LABEL


# ─────────────────────────────────────────────────────────────────────────────
# The sidecar boundary
# ─────────────────────────────────────────────────────────────────────────────


class AllIn1SidecarError(RuntimeError):
    """The allin1 sidecar could not produce a usable result.

    Raised for a missing interpreter/script, a non-zero exit, a timeout, or malformed
    JSON. Callers catch it and fall back to the librosa section map — it is never fatal.
    """


def run_sidecar(
    audio_path: Path | str,
    *,
    demix_dir: Path | str | None = None,
    spec_dir: Path | str | None = None,
    python: Path = PROTO_PYTHON,
    script: Path | None = SIDECAR_SCRIPT,
    timeout: float = SIDECAR_TIMEOUT_SEC,
) -> dict:
    """Invoke the allin1 sidecar and return its parsed JSON payload.

    Runs the sidecar under ``python`` — NEVER under MixStem's own interpreter. Two shapes:

    * **Dev:** ``python`` is the proto venv interpreter and ``script`` is
      :data:`SIDECAR_SCRIPT`; the command is ``python script --audio …``.
    * **Frozen:** ``python`` is the self-contained PyInstaller sidecar executable and
      ``script`` is ``None``; the command is ``exe --audio …`` (the script is embedded).

    The sidecar writes its JSON to a temp file (so allin1's own stdout/tqdm chatter can
    never corrupt the payload), which this function reads back.

    Args:
        audio_path: The source track.
        demix_dir: HTDemucs demix root. Pre-populate ``<dir>/htdemucs/<stem>/`` with the
            4 stems to skip separation entirely; otherwise the sidecar self-separates into
            it (slow first time, cached after).
        spec_dir: allin1 spectrogram cache dir.
        python: Interpreter or frozen executable path.
        script: Sidecar ``.py`` path, or ``None`` for a frozen executable.
        timeout: Hard ceiling; a timeout is a failure the caller turns into a librosa map.

    Returns:
        ``{"bpm", "downbeats": [...], "segments": [{"label", "start", "end"}, ...]}``.

    Raises:
        AllIn1SidecarError: interpreter/script missing, non-zero exit, timeout, or bad JSON.
    """
    python = Path(python)
    script = Path(script) if script is not None else None
    if not python.exists():
        raise AllIn1SidecarError(f"allin1 sidecar interpreter not found: {python}")
    if script is not None and not script.exists():
        raise AllIn1SidecarError(f"allin1 sidecar script not found: {script}")

    with tempfile.NamedTemporaryFile(
        prefix="allin1_", suffix=".json", delete=False
    ) as tmp:
        out_path = Path(tmp.name)
    try:
        cmd = [str(python)]
        if script is not None:
            cmd.append(str(script))
        cmd += [
            "--audio",
            str(Path(audio_path)),
            "--out",
            str(out_path),
        ]
        if demix_dir is not None:
            cmd += ["--demix-dir", str(Path(demix_dir))]
        if spec_dir is not None:
            cmd += ["--spec-dir", str(Path(spec_dir))]

        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=timeout, check=False
            )
        except subprocess.TimeoutExpired as exc:
            raise AllIn1SidecarError(
                f"allin1 sidecar timed out after {timeout:.0f}s"
            ) from exc

        if proc.returncode != 0:
            tail = (proc.stderr or "").strip()[-600:]
            raise AllIn1SidecarError(
                f"allin1 sidecar exited {proc.returncode}: {tail}"
            )

        try:
            text = out_path.read_text(encoding="utf-8")
            data = json.loads(text)
        except (OSError, json.JSONDecodeError) as exc:
            raise AllIn1SidecarError(f"allin1 sidecar produced no valid JSON: {exc}") from exc
    finally:
        try:
            out_path.unlink()
        except OSError:
            pass

    if not isinstance(data, dict) or "segments" not in data:
        raise AllIn1SidecarError(f"allin1 sidecar JSON missing 'segments': {data!r:.200}")
    if "error" in data:
        raise AllIn1SidecarError(f"allin1 sidecar reported: {data['error']}")
    return data


# ─────────────────────────────────────────────────────────────────────────────
# Seconds → bars, onto MixStem's own grid (design §2)
# ─────────────────────────────────────────────────────────────────────────────


def _sliver_merge(bounds: list[int], min_section_bars: int) -> list[int]:
    """Drop interior boundaries that would make a sub-``min_section_bars`` section.

    Mirrors the sliver-merge pass inside
    :func:`~mixstem.audio.analysis.detect_sections`: a 1-bar "section" is a detector
    artefact the renderer cannot build a loop from. The final sliver absorbs *backwards*
    (there is nothing after it to merge into).
    """
    if len(bounds) < 2:
        return list(bounds)
    merged = [bounds[0]]
    for bar in bounds[1:]:
        if bar - merged[-1] < min_section_bars and bar != bounds[-1]:
            continue
        merged.append(bar)
    if len(merged) >= 3 and merged[-1] - merged[-2] < min_section_bars:
        merged.pop(-2)
    return merged


def _label_for_interval(
    a_bar: int,
    b_bar: int,
    beatgrid: Beatgrid,
    mapped: Sequence[tuple[SectionLabel, float, float]],
) -> SectionLabel:
    """Pick the allin1 label covering the MIDPOINT time of bar interval ``[a_bar, b_bar)``.

    Labelling by midpoint (rather than zipping labels to boundaries) is robust to the
    snap + phrase-pull moving boundaries: whichever allin1 segment owns the middle of the
    snapped section wins. Falls back to the nearest segment when the midpoint lands in a
    gap, and to ``verse`` when there are no segments at all.
    """
    if not mapped:
        return _UNKNOWN_LABEL
    # Midpoint TIME of the interval. bar_time wants an integer index, so interpolate
    # between the two integer bar times (the grid is uniform, so this is exact).
    mid = 0.5 * (beatgrid.bar_time(int(a_bar)) + beatgrid.bar_time(int(b_bar)))
    for label, start, end in mapped:
        if start <= mid < end:
            return label
    # Midpoint fell in a gap (rare after snapping) — take the segment whose span is closest.
    best = min(
        mapped,
        key=lambda seg: 0.0 if seg[1] <= mid < seg[2] else min(abs(mid - seg[1]), abs(mid - seg[2])),
    )
    return best[0]


def sections_from_allin1(
    allin1_json: dict,
    beatgrid: Beatgrid,
    *,
    min_section_bars: int = MIN_SECTION_BARS,
    phrase_pull: bool = True,
    total_bars: int | None = None,
) -> SectionMap:
    """Turn an allin1 sidecar payload into a MixStem :class:`SectionMap` on MixStem's grid.

    Steps (design §2), reusing MixStem's existing machinery so the output matches
    :func:`~mixstem.audio.analysis.detect_sections`:

    1. Map allin1 labels → ``SectionLabel``; drop ``start``/``end`` and zero-length tokens.
    2. Collect boundary seconds (each kept segment's start/end, plus 0 and the grid end)
       and snap them onto MixStem's grid with the EXISTING
       :func:`~mixstem.audio.analysis.snap_times_to_bars` (``phrase_pull``).
    3. Sliver-merge the bar boundaries (``min_section_bars``).
    4. Label each resulting bar interval by the allin1 segment covering its midpoint.
    5. Fold adjacent same-label runs with the EXISTING
       :func:`~mixstem.audio.analysis._merge_adjacent_same_label` (this is what cleans
       allin1's over-split adjacent same-label halves — Like a G6 / Candy Shop).

    allin1's ``bpm``/``downbeats`` are ignored — MixStem's grid is authoritative.

    Returns an empty :class:`SectionMap` (never raises) when the grid is unusable or allin1
    gave nothing mappable, so the caller can fall back to the librosa map.
    """
    limit = int(total_bars if total_bars is not None else beatgrid.bar_count)
    if limit < 2 or beatgrid.seconds_per_bar <= 0:
        return SectionMap(sections=[])

    raw_segments = allin1_json.get("segments") or []
    mapped: list[tuple[SectionLabel, float, float]] = []
    for seg in raw_segments:
        try:
            start = float(seg["start"])
            end = float(seg["end"])
        except (KeyError, TypeError, ValueError):
            continue
        label = map_allin1_label(seg.get("label", ""))
        if label is None:  # start/end boundary token
            continue
        if end - start <= 1e-6:  # zero-length token that survived label-mapping
            continue
        mapped.append((label, start, end))

    if not mapped:
        return SectionMap(sections=[])

    grid_end = beatgrid.bar_time(limit)
    boundary_times: set[float] = {0.0, grid_end}
    for _, start, end in mapped:
        boundary_times.add(start)
        boundary_times.add(min(end, grid_end))

    bar_bounds, _errors = snap_times_to_bars(
        sorted(boundary_times), beatgrid, phrase_pull=phrase_pull, max_bar=limit
    )
    if 0 not in bar_bounds:
        bar_bounds.insert(0, 0)
    if bar_bounds[-1] != limit:
        bar_bounds.append(limit)
    bar_bounds = sorted(set(bar_bounds))
    if len(bar_bounds) < 2:
        return SectionMap(sections=[])

    bar_bounds = _sliver_merge(bar_bounds, min_section_bars)
    if len(bar_bounds) < 2:
        return SectionMap(sections=[])

    sections: list[Section] = []
    for a_bar, b_bar in zip(bar_bounds[:-1], bar_bounds[1:]):
        if b_bar <= a_bar:
            continue
        label = _label_for_interval(a_bar, b_bar, beatgrid, mapped)
        sections.append(
            Section(
                label=label,
                start_bar=int(a_bar),
                end_bar=int(b_bar),
                start_sec=float(beatgrid.bar_time(int(a_bar))),
                end_sec=float(beatgrid.bar_time(int(b_bar))),
                confidence=_ALLIN1_SECTION_CONFIDENCE,
            )
        )

    sections = _merge_adjacent_same_label(sections)
    return SectionMap(sections=sections)


# ─────────────────────────────────────────────────────────────────────────────
# Degenerate-map heuristic (hybrid trigger, design §3)
# ─────────────────────────────────────────────────────────────────────────────

#: Fewer than this many sections is not a usable structural map.
_DEGENERATE_MIN_SECTIONS = 3
#: A single section covering more than this fraction of the track is a collapse (PIMP's
#: librosa map is one 66-of-88-bar "intro" = 75%). Calibrated so the easy tracks
#: (disco 18%, Like a G6 21%, Candy Shop 20%) stay well clear.
_DEGENERATE_MAX_SPAN_FRACTION = 0.40
#: Below this grid confidence the map is suspect. Set so Candy Shop (0.40) does NOT trip
#: while staying meaningful; PIMP (0.386) trips on the span rule anyway.
_DEGENERATE_MIN_CONFIDENCE = 0.35


def is_degenerate_map(sections: SectionMap, beatgrid: Beatgrid) -> bool:
    """Whether the librosa section map looks collapsed enough to warrant allin1.

    Degenerate when ANY of: fewer than :data:`_DEGENERATE_MIN_SECTIONS` sections; a single
    section spans more than :data:`_DEGENERATE_MAX_SPAN_FRACTION` of the track; or the beat
    grid confidence is below :data:`_DEGENERATE_MIN_CONFIDENCE`. Calibrated on the bake-off:
    PIMP trips (75% span), disco/Like a G6/Candy Shop do not.
    """
    secs = list(sections)
    if len(secs) < _DEGENERATE_MIN_SECTIONS:
        return True
    total = sections.total_bars or int(beatgrid.bar_count)
    if total > 0:
        longest = max((s.length_bars for s in secs), default=0)
        if longest / float(total) > _DEGENERATE_MAX_SPAN_FRACTION:
            return True
    if float(beatgrid.confidence) < _DEGENERATE_MIN_CONFIDENCE:
        return True
    return False


# ─────────────────────────────────────────────────────────────────────────────
# The analyzer
# ─────────────────────────────────────────────────────────────────────────────


def _trimmed_total_bars(beatgrid: Beatgrid, duration_sec: float) -> int:
    """Last bar that finishes inside ``duration_sec`` — mirrors detect_sections' trim.

    The grid extrapolates past its last detected bar, so an untrimmed final section would
    claim audio that does not exist. Keeps allin1 sections from overrunning the file.
    """
    total = int(beatgrid.bar_count)
    if duration_sec <= 0:
        return total
    while total > 1 and beatgrid.bar_time(total) > duration_sec + 1e-6:
        total -= 1
    return total


class AllInOneAnalyzer:
    """A flag-gated :class:`~mixstem.contracts.Analyzer` that sources sections from allin1.

    A thin hybrid over :class:`~mixstem.audio.analysis.LibrosaAnalyzer`: it always runs the
    librosa analyzer first (for the authoritative beatgrid, and as the fallback map), then —
    depending on ``mode`` — replaces the section map with allin1's:

    * ``"allin1"`` — always try allin1 for sections.
    * ``"hybrid"`` — only try allin1 when the librosa map is degenerate
      (:func:`is_degenerate_map`); otherwise keep the (good) librosa map untouched.

    The beatgrid, warnings-rebuild and result shape are unchanged, so this is a drop-in for
    the librosa analyzer. If the sidecar is missing / errors / times out, or returns nothing
    usable, the librosa result is returned as-is — a failed sidecar never breaks a render
    (essential for Windows, which has no allin1 sidecar yet).

    Args:
        mode: ``"allin1"`` or ``"hybrid"``.
        base: Injectable base analyzer (tests pass a fake); defaults to a fresh
            :class:`LibrosaAnalyzer` with matching ``min_section_bars`` / ``phrase_pull``.
        demix_dir / spec_dir: allin1 scratch roots; default under
            :data:`config.CACHE_DIR`. Pre-populating ``demix_dir/htdemucs/<stem>/`` with
            MixStem's 4 stems skips allin1's own separation.
        python / script / timeout: sidecar location + ceiling (constants for now).
    """

    def __init__(
        self,
        *,
        mode: str = "allin1",
        base: LibrosaAnalyzer | None = None,
        demix_dir: Path | str | None = None,
        spec_dir: Path | str | None = None,
        python: Path = PROTO_PYTHON,
        script: Path | None = SIDECAR_SCRIPT,
        timeout: float = SIDECAR_TIMEOUT_SEC,
        min_section_bars: int = MIN_SECTION_BARS,
        phrase_pull: bool = True,
        defer_to_stems: bool = False,
    ) -> None:
        if mode not in ("allin1", "hybrid"):
            raise ValueError(f"mode must be 'allin1' or 'hybrid', got {mode!r}")
        self.mode = mode
        self.min_section_bars = int(min_section_bars)
        self.phrase_pull = bool(phrase_pull)
        self.base = base or LibrosaAnalyzer(
            min_section_bars=self.min_section_bars, phrase_pull=self.phrase_pull
        )
        self._demix_dir = Path(demix_dir) if demix_dir else (config.CACHE_DIR / "allin1" / "demix")
        self._spec_dir = Path(spec_dir) if spec_dir else (config.CACHE_DIR / "allin1" / "spec")
        self.python = Path(python)
        self.script = Path(script) if script is not None else None
        self.timeout = float(timeout)
        #: When True, :meth:`analyze` returns the librosa base only and the job pipeline
        #: calls :meth:`sections_with_stems` AFTER its own separation, so allin1 reuses those
        #: stems instead of running Demucs a second time. See :meth:`sections_with_stems`.
        self.defer_to_stems = bool(defer_to_stems)

    def __repr__(self) -> str:
        return f"AllInOneAnalyzer(mode={self.mode!r}, base={self.base!r})"

    def wants_allin1(self, result: AnalysisResult) -> bool:
        """Whether allin1 should replace the librosa sections for ``result``.

        ``"allin1"`` mode always says yes (the owner's consistent default); ``"hybrid"``
        only when the librosa map is degenerate (:func:`is_degenerate_map`).
        """
        if self.mode == "allin1":
            return True
        return is_degenerate_map(result.sections, result.beatgrid)

    def analyze(
        self, path: Path, *, progress: ProgressCallback | None = None
    ) -> AnalysisResult:
        """Analyse ``path`` with the librosa grid + (conditionally) allin1 sections.

        In :attr:`defer_to_stems` mode the librosa base is returned untouched — the caller
        is responsible for the deferred allin1 pass via :meth:`sections_with_stems`. This is
        the path the job pipeline uses so allin1 reuses MixStem's stems (no double Demucs).
        """
        result = self.base.analyze(path, progress=progress)

        if self.defer_to_stems:
            return result

        if not self.wants_allin1(result):
            log.info(
                "hybrid: librosa map for %s is healthy (%d sections); keeping it",
                Path(path).name,
                len(result.sections),
            )
            return result

        return self._apply_allin1(Path(path), result, stems=None)

    def sections_with_stems(
        self,
        path: Path,
        result: AnalysisResult,
        stems: Any,
    ) -> AnalysisResult:
        """Deferred allin1 detection reusing already-separated ``stems`` (no second Demucs).

        The job pipeline separates once, then calls this with MixStem's
        :class:`~mixstem.contracts.StemSet`. The 4 core stems are copied into allin1's demix
        layout so its own separation is skipped entirely. Returns a NEW
        :class:`AnalysisResult` carrying allin1 sections, or the unchanged librosa ``result``
        when allin1 is not wanted, is unavailable, or yields nothing usable — never raises.
        """
        if not self.wants_allin1(result):
            return result
        return self._apply_allin1(Path(path), result, stems=stems)

    def _apply_allin1(
        self, path: Path, result: AnalysisResult, *, stems: Any
    ) -> AnalysisResult:
        """Run the sidecar (optionally seeding its demix from ``stems``) and map its sections.

        The single place the sidecar call + label-mapping + result-rebuild lives, shared by
        the eager :meth:`analyze` path and the deferred :meth:`sections_with_stems` path. Any
        failure — missing sidecar, timeout, empty map — falls back to the librosa ``result``.
        """
        try:
            self._demix_dir.mkdir(parents=True, exist_ok=True)
            self._spec_dir.mkdir(parents=True, exist_ok=True)
            if stems is not None:
                self._seed_demix_from_stems(path, stems)
            data = run_sidecar(
                path,
                demix_dir=self._demix_dir,
                spec_dir=self._spec_dir,
                python=self.python,
                script=self.script,
                timeout=self.timeout,
            )
            total_bars = _trimmed_total_bars(result.beatgrid, result.track.duration_sec)
            sections = sections_from_allin1(
                data,
                result.beatgrid,
                min_section_bars=self.min_section_bars,
                phrase_pull=self.phrase_pull,
                total_bars=total_bars,
            )
        except AllIn1SidecarError as exc:
            log.warning(
                "allin1 sidecar unavailable for %s (%s); falling back to the librosa map",
                path.name,
                exc,
            )
            return result
        except Exception:  # noqa: BLE001 — any allin1-side failure falls back, never breaks
            log.warning(
                "allin1 section detection failed for %s; falling back to the librosa map",
                path.name,
                exc_info=True,
            )
            return result

        if len(sections) == 0:
            log.warning(
                "allin1 returned no usable sections for %s; keeping the librosa map",
                path.name,
            )
            return result

        log.info(
            "allin1 sections for %s: %d sections (%s)",
            path.name,
            len(sections),
            " / ".join(s.label for s in sections),
        )
        warnings = build_warnings(result.beatgrid, sections)
        return AnalysisResult(
            track=result.track,
            beatgrid=result.beatgrid,
            sections=sections,
            warnings=warnings,
        )

    def _seed_demix_from_stems(self, path: Path, stems: Any) -> None:
        """Copy MixStem's 4 core stems into allin1's demix layout so it skips separation.

        allin1 reuses ``<demix_dir>/htdemucs/<track-stem>/{drums,bass,other,vocals}.wav``
        when all four exist (see ``allin1.demix``). MixStem already writes stems as
        ``<name>.wav`` at 44.1 kHz, so a plain copy into that layout is all it takes. This is
        the mechanism that stops a hybrid/allin1 job separating twice.

        Best-effort and self-contained: any problem (a missing stem, an unwritable cache) is
        swallowed and leaves the demix absent or partial, so the sidecar self-separates and
        the job still completes. Never raises.
        """
        import shutil

        try:
            paths = stems.paths if hasattr(stems, "paths") else {
                n: getattr(stems, n, None) for n in ("drums", "bass", "other", "vocals")
            }
            core = {n: paths.get(n) for n in ("drums", "bass", "other", "vocals")}
            if any(p is None or not Path(p).is_file() for p in core.values()):
                log.info(
                    "allin1: MixStem stems for %s are incomplete; the sidecar will "
                    "self-separate instead of reusing them",
                    path.name,
                )
                return
            out = self._demix_dir / "htdemucs" / path.stem
            out.mkdir(parents=True, exist_ok=True)
            for name, src in core.items():
                dest = out / f"{name}.wav"
                if dest.is_file() and dest.stat().st_size > 0:
                    continue
                shutil.copy2(str(src), str(dest))
            log.info("allin1: seeded demix for %s from MixStem stems (no second Demucs)", path.name)
        except Exception:  # noqa: BLE001 — seeding is an optimisation, not a requirement
            log.warning(
                "allin1: could not seed demix from MixStem stems for %s; "
                "the sidecar will self-separate",
                path.name,
                exc_info=True,
            )
