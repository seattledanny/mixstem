"""Template + analysis + TUNE overrides → plan. The :class:`ArrangementBuilder` impl.

This is where the musical judgement lives. A template says "extend the bridge twice"; this
module decides what that means for a record whose bridge is six bars long, or which has no
bridge at all, and says so in words the DJ can act on.

Governing rule: **degrade, never fail.** A record with no detectable bridge gets a plan
without a breakdown block plus a ``short_section`` warning. A record with no detectable
structure at all gets its audio passed through as one block between the generated intro and
outro. Unknown override keys are ignored so a plan saved by a newer build still opens. The
only exceptions raised here are programming errors (an unknown texture, a corrupt preset).

Phrase safety — the case mocked in §7
-------------------------------------
Every block MixStem *generates* must be a whole number of 4-bar phrases, because its length
shifts the phase of everything after it. The visible instance is the six-bar bridge: two
passes is twelve bars, and any attempt to stretch that to the nominal sixteen would restart
the loop mid-phrase and land the following chorus on beat three. So the breakdown is snapped
down to a phrase multiple and a ``short_section`` warning explains the shortening, in the
words of the mockup banner.

What this module does *not* do
------------------------------
It never touches audio. ``loop_from`` is left ``None`` on generated blocks because loop
candidates come from the stems, which do not exist yet at build time; call
:func:`mixstem.arrangement.model.attach_loop_candidate` once the loop finder has run.
Splice ``drift_ms`` stays 0.0 for the same reason — the renderer measures it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from ..contracts import (
    STEM_NAMES,
    AnalysisResult,
    AnalysisWarning,
    ArrangementPlan,
    Block,
    CustomSectionSpec,
    Section,
    SectionLabel,
    SplicePoint,
    all_stems,
)
from . import model
from .templates import (
    BreakdownLoop,
    CustomSection,
    Directive,
    GeneratedBlock,
    InstrumentalOf,
    Marker,
    SourcePassthrough,
    SourceRepeat,
    Template,
    Which,
    resolve_template,
    texture_levels,
    unknown_param_keys,
)

__all__ = [
    "BuildResult",
    "DefaultArrangementBuilder",
    "build_arrangement",
    "LABEL_DISPLAY",
    "InsertResult",
    "custom_section_block",
    "insert_block",
    "insert_custom_section",
]

_log = logging.getLogger(__name__)

#: Absolute ceiling on a plan's total length, in bars, past which the arrangement is almost
#: certainly the product of a section-map defect rather than a real edit. Purely a tripwire:
#: exceeding it logs a warning and adds a plan note — it never clamps or fails the plan. The
#: longest legitimate preset (Club Extended against a full record) lands comfortably under
#: this; a plausible source record + generous drops stays well below 200 bars, while the
#: 8-minute Quick Hit failure (mis-detected 76-bar section, doubled) sailed past it.
_PLAN_SANITY_CEILING_BARS: int = 200


LABEL_DISPLAY: dict[SectionLabel, str] = {
    "intro": "Intro",
    "verse": "Verse",
    "chorus": "Chorus",
    "bridge": "Bridge",
    "breakdown": "Breakdown",
    "outro": "Outro",
}
"""Display names for section labels. Numbered per label when a label repeats, so a record
reads "Verse 1 · Chorus 1 · Verse 2 · Chorus 2 … Chorus 3" exactly as in mockup §5."""


# ─────────────────────────────────────────────────────────────────────────────
# Result
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(slots=True)
class BuildResult:
    """Everything one build produced: the plan plus what could not be honoured.

    ``ArrangementPlan`` carries no warnings and no splices (both are contract-fixed), but
    the UI needs all three from one call — the ARRANGE screen draws the timeline, the splice
    list and the §7 banners together. Hence this envelope. ``plan`` alone is what
    :meth:`DefaultArrangementBuilder.build` returns, for protocol conformance.

    Attributes:
        plan: The arrangement.
        splices: Predicted seams (structural only — see :func:`model.derive_splice_points`).
        warnings: Builder warnings, in the same vocabulary as analysis warnings. These are
            *additional* to ``analysis.warnings``; the caller merges them.
        template: The resolved template with overrides already merged into ``params``.
        ignored_overrides: Override keys this build does not understand.
        notes: Adjustments too small for a banner but worth a log line ("snapped the drums
            intro from 15 to 12 bars").
        seconds_per_bar: The bar duration the estimate was computed at. 0.0 = unknown tempo.
    """

    plan: ArrangementPlan
    splices: list[SplicePoint] = field(default_factory=list)
    warnings: list[AnalysisWarning] = field(default_factory=list)
    template: Template | None = None
    ignored_overrides: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    seconds_per_bar: float = 0.0

    @property
    def crossfade_ms(self) -> int:
        """Crossfade to put in the ``RenderRequest``, after clamping. Defaults to 12 ms."""
        if self.template is None:
            return 12
        return int(self.template.param("crossfade_ms", 12))

    @property
    def loop_variation(self) -> float:
        """Loop-variation amount for the ``RenderRequest``. Defaults to 0.62."""
        if self.template is None:
            return 0.62
        return float(self.template.param("loop_variation", 0.62))

    @property
    def is_blocked(self) -> bool:
        """True when a builder warning is severe enough to stop the render."""
        return any(w.is_blocking for w in self.warnings)

    @property
    def problems(self) -> list[str]:
        """Structural invariant violations, if any (see :func:`model.validate_plan`)."""
        return model.validate_plan(self.plan)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form for the Flask layer.

        Keys: ``plan``, ``timeline``, ``splices``, ``warnings``, ``template``,
        ``ignored_overrides``, ``notes``, ``seconds_per_bar``, ``crossfade_ms``,
        ``loop_variation``, ``is_blocked``, ``problems``.
        """
        return {
            "plan": self.plan.to_dict(),
            "timeline": model.timeline_json(self.plan, splices=self.splices),
            "splices": [s.to_dict() for s in self.splices],
            "warnings": [w.to_dict() for w in self.warnings],
            "template": self.template.to_dict() if self.template else None,
            "ignored_overrides": list(self.ignored_overrides),
            "notes": list(self.notes),
            "seconds_per_bar": self.seconds_per_bar or 0.0,
            "crossfade_ms": self.crossfade_ms,
            "loop_variation": self.loop_variation,
            "is_blocked": self.is_blocked,
            "problems": self.problems,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Builder
# ─────────────────────────────────────────────────────────────────────────────


class DefaultArrangementBuilder:
    """The v0.1 :class:`~mixstem.contracts.ArrangementBuilder`.

    Stateless and reusable across tracks — all per-build state lives in a private
    resolution context, so one instance can serve the whole queue.

    Args:
        phrase_bars: Phrase length used for every safety snap. 4 unless you have a very
            good reason; the templates and the UI copy both assume it.
    """

    def __init__(self, *, phrase_bars: int = model.PHRASE_BARS) -> None:
        if phrase_bars <= 0:
            raise ValueError(f"phrase_bars must be > 0, got {phrase_bars}")
        self.phrase_bars = int(phrase_bars)

    # -- protocol ---------------------------------------------------------

    def build(
        self,
        analysis: AnalysisResult,
        template_name: str | Template | None = None,
        overrides: Mapping[str, Any] | None = None,
    ) -> ArrangementPlan:
        """Build a plan (``ArrangementBuilder`` protocol).

        Accepts a :class:`Template` as well as a name, so a user preset that is not in the
        registry can still be built — a superset of the protocol, not a deviation.
        Warnings and splices are discarded here; use :meth:`build_detailed` to keep them.
        """
        return self.build_detailed(analysis, template_name, overrides).plan

    # -- the real entry point ---------------------------------------------

    def build_detailed(
        self,
        analysis: AnalysisResult,
        template_name: str | Template | None = None,
        overrides: Mapping[str, Any] | None = None,
    ) -> BuildResult:
        """Build a plan and keep everything the UI needs alongside it.

        Args:
            analysis: Beatgrid + section map for the source record.
            template_name: Preset name, a :class:`Template`, or ``None`` for the default.
                An unknown name falls back to the default and adds a note rather than
                raising — a job referencing a deleted preset should still render.
            overrides: TUNE-tier numeric edits keyed by ``PARAM_SPECS`` names. Unknown keys
                are collected into :attr:`BuildResult.ignored_overrides`.

        Returns:
            A :class:`BuildResult` whose plan always satisfies
            :func:`model.validate_plan` (possibly with zero blocks, if every directive
            resolved to nothing).
        """
        base = resolve_template(template_name)
        notes: list[str] = []
        if isinstance(template_name, str) and template_name and template_name != base.name:
            notes.append(
                f"Preset {template_name!r} is not installed — built with {base.name!r}."
            )

        template = base.with_params(overrides)
        ignored = unknown_param_keys(overrides)

        ctx = _Resolution(
            analysis=analysis,
            template=template,
            phrase_bars=self.phrase_bars,
            notes=notes,
        )
        blocks: list[Block] = []
        for directive in template.directives:
            blocks.extend(ctx.resolve(directive))

        plan = model.build_plan(
            blocks,
            template_name=template.name,
            source_track=analysis.track,
            seconds_per_bar=ctx.seconds_per_bar,
        )
        # Defense in depth: the per-directive clamps above bound each block, but a future
        # section-map defect could still stack many blocks into an implausibly long plan.
        # Rather than let that render silently (the 8-minute Quick Hit failure mode), trip a
        # visible warning + plan note when the total blows past an absolute ceiling. This is
        # a tripwire only — we never clamp or fail the plan here, because a genuinely long
        # legitimate edit must still be renderable; we just make the anomaly loud.
        if plan.total_bars > _PLAN_SANITY_CEILING_BARS:
            _log.warning(
                "Arrangement %r totals %d bars (> %d-bar sanity ceiling) for %r — likely a "
                "section-map defect; rendering anyway.",
                template.name,
                plan.total_bars,
                _PLAN_SANITY_CEILING_BARS,
                analysis.track.title,
            )
            ctx.notes.append(
                f"Heads up: this arrangement totals {plan.total_bars} bars, well past the "
                f"usual range — double-check the section detection before rendering a very "
                f"long file."
            )
        splices = model.derive_splice_points(
            plan,
            ctx.seconds_per_bar,
            drift_bpm=analysis.beatgrid.drift_bpm if analysis.beatgrid.is_drifting else 0.0,
            phrase=self.phrase_bars,
        )
        return BuildResult(
            plan=plan,
            splices=splices,
            warnings=ctx.warnings,
            template=template,
            ignored_overrides=ignored,
            notes=ctx.notes,
            seconds_per_bar=ctx.seconds_per_bar,
        )


def build_arrangement(
    analysis: AnalysisResult,
    template_name: str | Template | None = None,
    overrides: Mapping[str, Any] | None = None,
    *,
    phrase_bars: int = model.PHRASE_BARS,
) -> BuildResult:
    """Convenience wrapper — one call, no instance to keep.

    The Flask layer wants exactly this: ``build_arrangement(analysis, name, overrides)
    .to_dict()``.
    """
    return DefaultArrangementBuilder(phrase_bars=phrase_bars).build_detailed(
        analysis, template_name, overrides
    )


# ─────────────────────────────────────────────────────────────────────────────
# Custom Section — build one block, insert it into a live plan
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(slots=True)
class InsertResult:
    """The product of dropping a block into an existing plan (the "Add to arrangement" action).

    The ARRANGE screen needs the same three things after an insert as after a full build — a
    plan whose totals are back in sync, the re-derived seam list, and where the new block
    landed so it can scroll to and select it.

    Attributes:
        plan: The rebuilt plan (``total_bars`` / ``estimated_seconds`` recomputed via
            :func:`model.build_plan`, never mutated in place on the caller's original).
        splices: Splice points re-derived across the whole new block list.
        index: The output index the inserted block occupies (after clamping).
        notes: Any adjustments worth a log line (e.g. a clamped insert index).
    """

    plan: ArrangementPlan
    splices: list[SplicePoint] = field(default_factory=list)
    index: int = 0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form for the Flask layer.

        Keys: ``plan``, ``timeline`` (custom block dash-outlined — see
        :func:`model.timeline_json`), ``splices``, ``index``, ``notes``.
        """
        return {
            "plan": self.plan.to_dict(),
            "timeline": model.timeline_json(self.plan, splices=self.splices),
            "splices": [s.to_dict() for s in self.splices],
            "index": int(self.index),
            "notes": list(self.notes),
        }


def custom_section_block(
    spec: CustomSectionSpec, *, phrase_bars: int = model.PHRASE_BARS
) -> tuple[Block, list[str]]:
    """Resolve a :class:`CustomSectionSpec` (what the builder panel POSTs) into one ``Block``.

    This is the spec-first entry point (as opposed to the directive-first :meth:`_custom`,
    which a saved preset drives). The only judgement it applies is phrase-snapping the length —
    ``spec.src_start_bar`` is already load-bearing and the per-stem ``{on, level, pitch}`` map
    is carried verbatim through the locked :meth:`CustomSectionSpec.to_block` mapping.

    Degrades with only four stems: a spec whose guitar/piano layers are off simply produces a
    block with those lanes muted (``__post_init__`` on the spec already back-filled them), so
    the same code path serves 4-stem and 6-stem tracks.

    Returns:
        ``(block, notes)`` — the resolved generated block and any human-readable adjustments.
    """
    notes: list[str] = []
    snapped = model.snap_to_phrase(
        int(spec.length_bars), phrase=phrase_bars, minimum=phrase_bars
    )
    if snapped != int(spec.length_bars):
        notes.append(
            f"Snapped {spec.name} from {spec.length_bars} to {snapped} bars to stay on-phrase."
        )
    # Reuse the contract's locked spec→block mapping; only the (phrase-snapped) length differs
    # from spec.length_bars, so rebuild the spec rather than reaching into Block by hand.
    resolved = CustomSectionSpec(
        name=spec.name,
        length_bars=snapped,
        src_start_bar=int(spec.src_start_bar),
        source_label=spec.source_label,
        layers={n: spec.layers[n] for n in STEM_NAMES},
        section_pitch_st=float(spec.section_pitch_st),
    )
    return resolved.to_block(), notes


def insert_block(
    plan: ArrangementPlan,
    block: Block,
    index: int,
    *,
    seconds_per_bar: float | None = None,
    drift_bpm: float = 0.0,
    phrase_bars: int = model.PHRASE_BARS,
) -> InsertResult:
    """Insert ``block`` into ``plan`` at ``index`` and re-derive everything that depends on it.

    Non-mutating: the caller's ``plan`` is left untouched and a fresh plan is returned, so an
    audition insert can be discarded by simply dropping the result. ``index`` is clamped to
    ``[0, len(blocks)]`` (an out-of-range drop appends/prepends rather than raising, because it
    usually means the timeline scrolled). The rebuilt plan goes through :func:`model.build_plan`
    so ``total_bars`` and ``estimated_seconds`` are recomputed — inserting 16 bars grows the
    plan by 16 bars and the timeline redraws at the right scale.

    Args:
        plan: The plan to insert into (not mutated).
        block: The block to insert — typically a custom section from
            :func:`custom_section_block`, but any valid block works.
        index: Target output position. Clamped to the block count.
        seconds_per_bar: Output bar duration for the estimate + seam times. Defaults to the
            plan's own ``seconds_per_bar()`` so an isolated insert keeps the existing scale.
        drift_bpm: Source tempo drift, to downgrade real cuts in the re-derived seams.
        phrase_bars: Phrase length for the off-phrase seam check.
    """
    spb = plan.seconds_per_bar() if seconds_per_bar is None else float(seconds_per_bar)
    blocks = list(plan.blocks)
    idx = max(0, min(int(index), len(blocks)))
    notes: list[str] = []
    if idx != int(index):
        notes.append(f"Insert index {index} clamped to {idx}.")
    blocks.insert(idx, block)

    new_plan = model.build_plan(
        blocks,
        template_name=plan.template_name,
        source_track=plan.source_track,
        seconds_per_bar=spb,
    )
    splices = model.derive_splice_points(
        new_plan, spb, drift_bpm=drift_bpm, phrase=phrase_bars
    )
    return InsertResult(plan=new_plan, splices=splices, index=idx, notes=notes)


def insert_custom_section(
    plan: ArrangementPlan,
    spec: CustomSectionSpec,
    index: int,
    *,
    seconds_per_bar: float | None = None,
    drift_bpm: float = 0.0,
    phrase_bars: int = model.PHRASE_BARS,
) -> InsertResult:
    """One-call "Add to arrangement": resolve ``spec`` to a block and insert it at ``index``.

    The panel's primary action. Combines :func:`custom_section_block` (phrase-snap + locked
    spec→block mapping) with :func:`insert_block` (non-mutating rebuild + re-derived seams), and
    threads the snap/adjustment notes through so the UI can surface them.
    """
    block, notes = custom_section_block(spec, phrase_bars=phrase_bars)
    result = insert_block(
        plan,
        block,
        index,
        seconds_per_bar=seconds_per_bar,
        drift_bpm=drift_bpm,
        phrase_bars=phrase_bars,
    )
    result.notes = notes + result.notes
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Resolution context
# ─────────────────────────────────────────────────────────────────────────────


class _Resolution:
    """Per-build mutable state: the section cursor, warnings and notes.

    Kept private and per-call so :class:`DefaultArrangementBuilder` stays reusable across
    the render queue without leaking one track's warnings into the next track's plan.
    """

    def __init__(
        self,
        *,
        analysis: AnalysisResult,
        template: Template,
        phrase_bars: int,
        notes: list[str],
    ) -> None:
        self.analysis = analysis
        self.template = template
        self.phrase = phrase_bars
        self.notes = notes
        self.warnings: list[AnalysisWarning] = []
        self._warning_keys: set[tuple[str, str]] = set()

        beatgrid = analysis.beatgrid
        self.seconds_per_bar = float(beatgrid.seconds_per_bar or 0.0)
        if self.seconds_per_bar <= 0.0:
            self.warn(
                "low_confidence",
                "MixStem could not read a tempo for this record, so the length estimate "
                "below is blank.",
                fallback="The arrangement still builds in bars; re-run analysis for timings.",
            )

        self.sections, self.names, synthesised = self._prepare_sections()
        if synthesised:
            self.warn(
                "low_confidence",
                "No structure was detected in this record, so the original is passed "
                "through as a single block.",
                fallback="The intro and outro are still built; the arrangement is untouched.",
            )
        self.cursor = 0

        # Re-state tempo drift only if the analyser has not already flagged it, so the UI
        # never shows the same banner twice.
        if beatgrid.is_drifting and not analysis.warnings_by_code("tempo_drift"):
            self.warn(
                "tempo_drift",
                f"Tempo drifts {beatgrid.drift_bpm:.1f} BPM across this record — a fixed "
                "grid will slip by the last chorus, so looped bars won't line up.",
                fallback="Render anyway with per-section grids, or skip this one.",
            )

    # -- helpers ----------------------------------------------------------

    def _prepare_sections(self) -> tuple[list[Section], list[str], bool]:
        """Sorted sections plus their display names; synthesise one when none were found.

        Returns ``(sections, names, synthesised)``. Sections are sorted defensively — a
        detector emitting them out of order would otherwise scramble the arrangement, and
        sorting is cheaper than trusting.
        """
        sections = sorted(
            list(self.analysis.sections.sections), key=lambda s: (s.start_bar, s.end_bar)
        )
        if sections:
            return sections, _display_names(sections), False

        bars = self.analysis.beatgrid.bar_count
        if bars <= 0:
            bars = model.seconds_to_bars(
                self.analysis.track.duration_sec, self.seconds_per_bar
            )
        if bars <= 0:
            # Nothing to pass through at all. The plan will be generated-only; say so.
            self.warn(
                "low_confidence",
                "This record has no usable beatgrid, so MixStem cannot place the original "
                "audio in the arrangement.",
                severity="error",
                fallback="Re-run analysis, or skip this track.",
            )
            return [], [], False

        whole = Section(
            label="verse",
            start_bar=0,
            end_bar=int(bars),
            start_sec=self.analysis.beatgrid.bar_time(0),
            end_sec=self.analysis.beatgrid.bar_time(int(bars)),
            confidence=0.0,
        )
        return [whole], ["Original"], True

    def warn(
        self,
        code: str,
        message: str,
        *,
        severity: str = "warn",
        fallback: str = "",
    ) -> None:
        """Record a warning once. Duplicates by (code, message) are dropped."""
        key = (code, message)
        if key in self._warning_keys:
            return
        self._warning_keys.add(key)
        self.warnings.append(
            AnalysisWarning(
                code=code,  # type: ignore[arg-type]
                message=message,
                severity=severity,  # type: ignore[arg-type]
                suggested_fallback=fallback,
            )
        )

    def param(self, key: str | None, default: float) -> float:
        """Resolved parameter value, falling back to the directive's own default."""
        if not key:
            return float(default)
        return self.template.param(key, default)

    def pick(
        self, label: SectionLabel, which: Which, fallbacks: Sequence[SectionLabel] = ()
    ) -> tuple[Section, str] | None:
        """Find a section by label, trying ``fallbacks`` in order. ``None`` when absent."""
        for candidate in (label, *fallbacks):
            hits = [
                (s, self.names[i])
                for i, s in enumerate(self.sections)
                if s.label == candidate
            ]
            if hits:
                return hits[0] if which == "first" else hits[-1]
        return None

    def marker_index(self, marker: Marker) -> int:
        """Section index a passthrough stops *before*.

        ``breakdown_anchor`` degrades through bridge → breakdown → last chorus → end of
        track, so a record with no bridge still passes through cleanly and simply gets no
        breakdown insertion.
        """
        n = len(self.sections)
        if marker == "end":
            return n
        if marker == "breakdown_anchor":
            for label in ("bridge", "breakdown", "chorus"):
                hits = [i for i, s in enumerate(self.sections) if s.label == label]
                if hits:
                    return hits[-1]
            return n
        if marker == "final_chorus_end":
            hits = [i for i, s in enumerate(self.sections) if s.label == "chorus"]
            return hits[-1] + 1 if hits else n
        raise ValueError(f"unknown passthrough marker {marker!r}")

    def phrase_safe_repeat(
        self, section: Section, reps: int, *, what: str
    ) -> int:
        """Bars for ``reps`` passes of ``section``, snapped so nothing lands off-phrase.

        This is the §7 six-bar-bridge case. A section that is not a whole number of phrases
        cannot be repeated to a phrase-aligned length by whole passes, so the result is
        snapped *down* to the nearest phrase — the last pass ends early rather than the
        following section starting on the wrong beat — and the shortening is explained.

        Returns:
            A multiple of the phrase length, possibly 0 (meaning: skip the block).
        """
        nominal = max(0, int(section.length_bars) * max(0, int(reps)))
        bars = model.snap_to_phrase(nominal, phrase=self.phrase, minimum=0)
        if section.length_bars % self.phrase != 0:
            expected = model.snap_to_phrase(
                section.length_bars, phrase=self.phrase, mode="up", minimum=self.phrase
            )
            label = LABEL_DISPLAY.get(section.label, section.label)
            self.warn(
                "short_section",
                f"The {label.lower()} is {section.length_bars} bars, not {expected} — "
                f"repeating it lands the {what} off-phrase.",
                fallback=(
                    f"Shortened the {what} to {bars} bars so the following section still "
                    "starts on a phrase boundary."
                )
                if bars
                else f"Skipped the {what} — there is no phrase-safe length available.",
            )
        elif bars != nominal:  # defensive; whole phrases in, whole phrases out
            self.notes.append(f"Trimmed the {what} from {nominal} to {bars} bars.")
        return bars

    # -- directive dispatch ------------------------------------------------

    def resolve(self, directive: Directive) -> list[Block]:
        """Turn one directive into zero or more blocks.

        Raises:
            TypeError: On a directive type this build does not know. Loud on purpose —
                silently dropping a block would open a saved preset as a different
                arrangement than the one that was saved.
        """
        if isinstance(directive, GeneratedBlock):
            return self._generated(directive)
        if isinstance(directive, SourcePassthrough):
            return self._passthrough(directive)
        if isinstance(directive, BreakdownLoop):
            return self._breakdown(directive)
        if isinstance(directive, InstrumentalOf):
            return self._instrumental(directive)
        if isinstance(directive, SourceRepeat):
            return self._repeat(directive)
        if isinstance(directive, CustomSection):
            return self._custom(directive)
        raise TypeError(f"unsupported directive {type(directive).__name__}")

    def _generated(self, d: GeneratedBlock) -> list[Block]:
        """Looped-texture block: drums intro, bass build, atmosphere, drums outro."""
        requested = int(self.param(d.param, d.bars))
        if requested <= 0:
            # 0 is a real setting, not an error — it is how "Intro Only" has no outro.
            self.notes.append(f"{d.name} is set to 0 bars and was left out.")
            return []
        bars = model.snap_to_phrase(requested, phrase=self.phrase, minimum=self.phrase)
        if bars != requested:
            self.notes.append(
                f"Snapped {d.name} from {requested} to {bars} bars to stay on-phrase."
            )
        return [
            Block(
                name=d.name,
                source="generated",
                length_bars=bars,
                stem_levels=texture_levels(d.texture),
                fade=d.fade,
            )
        ]

    def _passthrough(self, d: SourcePassthrough) -> list[Block]:
        """The record's own sections, one block each, up to the directive's marker."""
        stop = self.marker_index(d.upto)
        skip_nth = set(d.skip_occurrences)
        seen: dict[str, int] = {}
        blocks: list[Block] = []
        while self.cursor < stop and self.cursor < len(self.sections):
            index = self.cursor
            self.cursor += 1
            section = self.sections[index]
            # 1-based occurrence of this label so far, for skip_occurrences matching.
            occurrence = seen.get(section.label, 0) + 1
            seen[section.label] = occurrence
            if section.label in d.skip_labels:
                self.notes.append(f"Dropped the record's {section.label}.")
                continue
            if (section.label, occurrence) in skip_nth:
                self.notes.append(
                    f"Dropped the record's {self.names[index].lower()} to tighten the edit."
                )
                continue
            blocks.append(
                Block(
                    name=self.names[index],
                    source="source",
                    length_bars=section.length_bars,
                    stem_levels=all_stems(1.0),
                    src_start_bar=section.start_bar,
                )
            )
        return blocks

    def _breakdown(self, d: BreakdownLoop) -> list[Block]:
        """Extended breakdown — the bridge repeated with the drums pulled out."""
        reps = int(self.param(d.param, d.reps))
        if reps <= 0:
            self.notes.append("Breakdown extension is switched off.")
            return []

        found = self.pick(d.section, d.which, d.fallbacks)
        if found is None:
            self.warn(
                "short_section",
                f"This record has no {d.section} for MixStem to extend.",
                fallback="Skipped the breakdown; the arrangement passes through untouched.",
            )
            return []

        section, _name = found
        bars = self.phrase_safe_repeat(section, reps, what="breakdown")
        if bars <= 0:
            return []

        name = f"{d.name} ×{reps}" if reps > 1 else d.name
        return [
            Block(
                name=name,
                source="generated",
                length_bars=bars,
                stem_levels=texture_levels(d.texture),
                src_start_bar=section.start_bar,
            )
        ]

    def _instrumental(self, d: InstrumentalOf) -> list[Block]:
        """A section carried with its vocals muted.

        Two uses: the instrumental TAIL before the outro (``soft=False`` — the final chorus,
        and a record with no chorus is worth a banner), and a melodic HOOK RUNWAY inside a
        generated intro/outro (``soft=True`` — the hook's beat/melody instead of bare drums).
        A soft block degrades to a *note* rather than a warning banner when the section is
        missing or too short, because the drums runway beside it already covers the space —
        no hole to warn about.
        """
        requested = int(self.param(d.param, d.bars))
        if requested <= 0:
            self.notes.append(f"{d.name} is set to 0 bars and was left out.")
            return []

        found = self.pick(d.section, d.which)
        if found is None:
            if d.soft:
                self.notes.append(
                    f"No {d.section} to build {d.name} from — the drums runway stands alone."
                )
            else:
                self.warn(
                    "short_section",
                    f"This record has no {d.section} to build an instrumental tail from.",
                    fallback="Skipped the tail; the drums outro follows the record directly.",
                )
            return []

        section, name = found
        available = model.snap_to_phrase(section.length_bars, phrase=self.phrase, minimum=0)
        bars = min(requested, available) if available else 0
        bars = model.snap_to_phrase(bars, phrase=self.phrase, minimum=0)
        if bars <= 0:
            if d.soft:
                self.notes.append(
                    f"The {d.section} is too short for {d.name} — the drums runway stands alone."
                )
            else:
                self.warn(
                    "short_section",
                    f"The final {d.section} is only {section.length_bars} bars — too short to "
                    "carry as an instrumental tail.",
                    fallback="Skipped the tail; the drums outro follows the record directly.",
                )
            return []
        if bars < requested:
            self.notes.append(
                f"{d.name} shortened to {bars} bars — the final {d.section} is only "
                f"{section.length_bars} bars long."
            )
        return [
            Block(
                name=d.name,
                source="generated",
                length_bars=bars,
                stem_levels=texture_levels("instrumental"),
                src_start_bar=section.start_bar,
            )
        ]

    def _repeat(self, d: SourceRepeat) -> list[Block]:
        """Drop repeat — a source section played again at full level, for hype."""
        reps = int(self.param(d.param, d.reps))
        if reps <= 0:
            self.notes.append("Drop repeats are switched off.")
            return []

        found = self.pick(d.section, d.which)
        if found is None:
            self.warn(
                "short_section",
                f"This record has no {d.section} to repeat.",
                fallback="Skipped the drop repeat; the arrangement is unchanged.",
            )
            return []

        section, _name = found
        # Play the FULL detected section rather than snapping its length down to a phrase.
        # A picked hook/verse should be heard in full — the analyser's section boundary is
        # the true musical edge, so honour it even when the section is an odd bar count.
        # (G6: a 6-bar chorus was being snapped to 4, cutting the hook mid-phrase into the
        # verse. Downstream phrase alignment matters less than not lopping off the chorus.)
        #
        # ...but honour it only up to ``max_bars`` (default 32). A real hook/verse is never
        # longer than that, so a normal section is unaffected and the G6 "play it in full"
        # intent stands. A *mis-detected* section can be far longer, and since render
        # duration = Σ(block bars) × seconds_per_bar with no other bound, one bad section
        # map balloons the whole render: a Quick Hit once played 8:04 instead of 2:26
        # because a chorus was mislabelled as 76 bars and both SourceRepeat hooks adopted it
        # in full. Clamping here is the fix — the renderer is faithful and must stay so.
        detected = int(section.length_bars)
        max_bars = None if d.max_bars is None else int(d.max_bars)
        capped = min(detected, max_bars) if max_bars else detected
        bars = max(0, capped * reps)
        if bars <= 0:
            return []
        if max_bars is not None and detected > max_bars:
            label = LABEL_DISPLAY.get(section.label, section.label)
            # Only fires on a pathological section — the visible tell that a section-map
            # defect was caught rather than silently rendered into a very long file.
            self.notes.append(
                f"clamped_section: detected {label.lower()} of {detected} bars exceeded the "
                f"{max_bars}-bar cap; clamped to {capped} so the render can't balloon."
            )
        if capped % self.phrase != 0:
            label = LABEL_DISPLAY.get(section.label, section.label)
            self.notes.append(
                f"Played the full {int(section.length_bars)}-bar {label.lower()} "
                f"(off-phrase by {int(section.length_bars) % self.phrase}) so none of it is cut."
            )
        name = f"{d.name} ×{reps}" if reps > 1 else d.name
        return [
            Block(
                name=name,
                source="generated",
                length_bars=bars,
                stem_levels=all_stems(1.0),
                src_start_bar=section.start_bar,
            )
        ]

    def _custom(self, d: CustomSection) -> list[Block]:
        """A hand-built Custom Section (mockup §2–§5) — the general case of ``_instrumental``.

        Resolves the source region (a pinned ``src_start_bar`` wins; otherwise the named
        ``section``), snaps the requested length to a phrase so nothing downstream lands
        off-beat, and hands the per-stem ``{on, level, pitch}`` map plus the whole-section
        pitch to :meth:`CustomSectionSpec.to_block`. Degrades to nothing (with a
        ``short_section`` warning) when a named section is absent — never a crash.
        """
        requested = int(d.length_bars)
        if requested <= 0:
            self.notes.append(f"{d.name} is set to 0 bars and was left out.")
            return []

        # Resolve the source region. A pinned start is load-bearing; otherwise resolve the
        # label exactly as the other section-referencing directives do.
        section: Section | None = None
        if d.src_start_bar is not None:
            start = int(d.src_start_bar)
        elif d.section is not None:
            found = self.pick(d.section, d.which)
            if found is None:
                self.warn(
                    "short_section",
                    f"This record has no {d.section} for the custom section "
                    f"{d.name!r} to lift.",
                    fallback="Skipped the custom section; the arrangement is unchanged.",
                )
                return []
            section, _name = found
            start = int(section.start_bar)
        else:
            # Neither a pinned start nor a label: default to the top of the record rather than
            # dropping the block, and say so — a malformed spec should still audition.
            start = 0
            self.notes.append(
                f"{d.name} named no source region; lifted from the start of the record."
            )

        bars = model.snap_to_phrase(requested, phrase=self.phrase, minimum=self.phrase)
        if bars != requested:
            self.notes.append(
                f"Snapped {d.name} from {requested} to {bars} bars to stay on-phrase."
            )
        # When the source is shorter than the section we know about, the renderer loops it
        # phrase-locked; note it so the UI can explain the repeat.
        if section is not None and bars > section.length_bars:
            self.notes.append(
                f"{d.name} ({bars} bars) is longer than its {section.length_bars}-bar "
                "source — the region loops phrase-locked to fill it."
            )

        spec = d.to_spec(src_start_bar=start, length_bars=bars)
        return [spec.to_block()]


def _display_names(sections: Sequence[Section]) -> list[str]:
    """Display name per section: numbered only when the label repeats.

    "Intro" (once) but "Verse 1"/"Verse 2" and "Chorus 1".."Chorus 3" — matching mockup §5,
    and giving every block a unique name so splice labels ("Chorus 2 → Breakdown ×2") are
    unambiguous.
    """
    totals: dict[str, int] = {}
    for s in sections:
        totals[s.label] = totals.get(s.label, 0) + 1

    seen: dict[str, int] = {}
    names: list[str] = []
    for s in sections:
        seen[s.label] = seen.get(s.label, 0) + 1
        base = LABEL_DISPLAY.get(s.label, str(s.label).capitalize())
        names.append(base if totals[s.label] == 1 else f"{base} {seen[s.label]}")
    return names
