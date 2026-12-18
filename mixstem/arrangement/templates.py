"""Built-in arrangement presets, expressed as data.

A template is a *name*, a *parameter dict* and an ordered tuple of *directives*. It
contains no branching logic and no track-specific knowledge: the builder
(:mod:`mixstem.arrangement.builder`) resolves the directives against one record's
:class:`~mixstem.contracts.SectionMap` and turns them into blocks.

WHY data rather than code branches
----------------------------------
1. The TUNE tier edits numbers, not code — every field in mockup §4 is one key in
   :attr:`Template.params`, so "apply the user's overrides" is a dict merge.
2. "Save as preset…" must round-trip through ``arrangements.params_json`` in
   ``mixstem.db``. A template that is data serialises; a template that is an ``if`` ladder
   does not.
3. A fifth preset is a literal, not a new branch in the builder — which is what keeps the
   builder's musical judgement (phrase safety, missing sections) in one place.

The four built-ins
------------------
``Wedding Extended`` (default)
    16 drums intro · 8 bass build · 8 atmosphere · the original arrangement passed through
    · 16 breakdown (bridge ×2) · the bridge and final chorus · 16 instrumental tail
    (final chorus, vocals muted) · 32 drums outro fading over the last 8. No drop repeats.
``Club Extended``
    32 in / 32 out, breakdown doubled again (bridge ×4) and the final chorus repeated.
``Open Format``
    16 in / 16 out, no breakdown extension — tight mixable windows for genre-hopping.
``Intro Only``
    16 in / 0 out. Leaves the record's own ending completely untouched.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, ClassVar, Iterable, Literal, Mapping, Union

from ..contracts import (
    STEM_NAMES,
    CustomSectionSpec,
    SectionLabel,
    StemLayer,
    StemName,
    all_stems,
    only_stems,
)

__all__ = [
    "Texture",
    "Marker",
    "Which",
    "ATMOSPHERE_LEVEL",
    "texture_levels",
    "GeneratedBlock",
    "SourcePassthrough",
    "BreakdownLoop",
    "InstrumentalOf",
    "SourceRepeat",
    "CustomSection",
    "Directive",
    "directive_from_dict",
    "ParamSpec",
    "PARAM_SPECS",
    "unknown_param_keys",
    "Template",
    "DEFAULT_TEMPLATE_NAME",
    "BUILTIN_TEMPLATES",
    "list_templates",
    "get_template",
    "resolve_template",
    "register_template",
    "unregister_template",
    "template_from_dict",
    "template_from_saved_row",
    "saved_row_payload",
    "load_saved_templates",
]


# ─────────────────────────────────────────────────────────────────────────────
# Stem textures
# ─────────────────────────────────────────────────────────────────────────────

Texture = Literal["drums", "build", "atmosphere", "breakdown", "instrumental", "full"]
"""Named stem-level recipes. These ARE the lane states in mockup §5 — change one and the
timeline changes with it, which is the point of naming them instead of writing dicts
inline in four places."""

#: Level for the ``other`` stem in the atmosphere and breakdown textures. ~0.4 linear is
#: about −8 dB and renders as the ``half`` lane state (``Block.lane_state`` calls anything
#: below 0.85 "half"). The TUNE helper text calls this "'other' stem at −6 dB"; the exact
#: trim is a taste value, not a contract.
ATMOSPHERE_LEVEL: float = 0.4


def texture_levels(texture: Texture, *, atmosphere: float = ATMOSPHERE_LEVEL) -> dict[StemName, float]:
    """Stem levels for a named ``texture``.

    Args:
        texture: One of :data:`Texture`.
        atmosphere: Level for the ``other`` stem in the atmosphere/breakdown textures.

    Returns:
        A fresh dict with all four stems keyed (never a shared mutable default — ``Block``
        stores the mapping it is handed).

    Raises:
        ValueError: On an unknown texture. Deliberately loud: a typo here would silently
            render a block at the wrong balance, which is only discovered on a dancefloor.
    """
    if texture == "drums":
        return only_stems("drums")
    if texture == "build":
        return only_stems("drums", "bass")
    if texture == "atmosphere":
        levels = only_stems("drums", "bass")
        levels["other"] = float(atmosphere)
        return levels
    if texture == "breakdown":
        # No drums — that is what makes a breakdown a breakdown. Bass carries it, the
        # 'other' stem sits underneath, vocals out.
        levels = only_stems("bass")
        levels["other"] = float(atmosphere)
        return levels
    if texture == "instrumental":
        levels = all_stems(1.0)
        levels["vocals"] = 0.0
        return levels
    if texture == "full":
        return all_stems(1.0)
    raise ValueError(f"unknown texture {texture!r}")


# ─────────────────────────────────────────────────────────────────────────────
# Directives
# ─────────────────────────────────────────────────────────────────────────────

Marker = Literal["breakdown_anchor", "final_chorus_end", "end"]
"""Where a :class:`SourcePassthrough` stops.

``breakdown_anchor``
    The start of the last bridge (or, failing that, the last ``breakdown`` section, or
    failing that the last chorus) — the point the extended breakdown is inserted *before*.
``final_chorus_end``
    The end of the last chorus. Stopping here is what drops the record's own outro, which
    the generated drums outro is replacing.
``end``
    Every remaining section, outro included — used by ``Intro Only``, whose whole promise
    is that the record's ending is left alone.
"""

Which = Literal["first", "last"]
"""Which occurrence of a repeated section label to reference. ``last`` for the final
chorus — the one with the ad-libs, and the one worth carrying as an instrumental tail."""


@dataclass(frozen=True, slots=True)
class GeneratedBlock:
    """Loop a stem texture for a fixed number of bars. The intro, build, atmos and outro.

    Attributes:
        name: Display name, verbatim onto the timeline block ("Drums Intro").
        bars: Default length. Overridden by ``params[param]`` when ``param`` is set.
        texture: Stem recipe — see :func:`texture_levels`.
        param: Key in :attr:`Template.params` a TUNE override writes to. ``None`` pins the
            length so the user cannot edit it.
        fade: Whole-block envelope; ``"out"`` on the drums outro. The *span* of the fade is
            :func:`mixstem.arrangement.model.fade_bars_for`, not the whole block.
        loop_length_bars: Preferred drum-loop cycle length to build this from. The loop
            finder is asked for this first and falls back shorter; 4 is the useful default.
    """

    name: str
    bars: int
    texture: Texture = "drums"
    param: str | None = None
    fade: Literal["none", "in", "out"] | None = None
    loop_length_bars: int = 4

    KIND: ClassVar[str] = "generated"

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form; ``kind`` selects the class on the way back in."""
        return {
            "kind": self.KIND,
            "name": self.name,
            "bars": int(self.bars),
            "texture": self.texture,
            "param": self.param,
            "fade": self.fade,
            "loop_length_bars": int(self.loop_length_bars),
        }


@dataclass(frozen=True, slots=True)
class SourcePassthrough:
    """Pass the record's own sections through, one block per section, up to ``upto``.

    One block per section rather than one big block: the timeline's job is to show that the
    original arrangement survived intact, and "Verse 1 · Chorus 1 · Verse 2" says that where
    a single 72-bar "Original" block does not. The seams between them are contiguous audio
    and are graded as non-cuts by
    :func:`mixstem.arrangement.model.derive_splice_points`.

    Attributes:
        upto: Stop marker — see :data:`Marker`.
        skip_labels: Section labels to drop *entirely* — every occurrence (e.g. an ``intro``
            a preset would rather replace). Empty by default: dropping the record's own
            material is a decision a preset should have to state out loud.
        skip_occurrences: Drop specific *occurrences* of a label, 1-based within that label,
            as ``(label, n)`` pairs — e.g. ``(("verse", 2),)`` keeps verse 1 but drops the
            second. This is what a Short Edit needs and ``skip_labels`` cannot express: an
            all-or-nothing label drop would take both verses. Pairs are additive with
            ``skip_labels`` (a label in both is simply gone).
    """

    upto: Marker = "end"
    skip_labels: tuple[SectionLabel, ...] = ()
    skip_occurrences: tuple[tuple[SectionLabel, int], ...] = ()

    KIND: ClassVar[str] = "passthrough"

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form."""
        return {
            "kind": self.KIND,
            "upto": self.upto,
            "skip_labels": list(self.skip_labels),
            "skip_occurrences": [[lbl, n] for lbl, n in self.skip_occurrences],
        }


@dataclass(frozen=True, slots=True)
class BreakdownLoop:
    """Insert an extended breakdown built by repeating a section, drums removed.

    The classic bootleg move: hold the crowd on the bridge for twice as long before the
    final chorus lands. Degrades to nothing when the record has no bridge — the builder
    emits a ``short_section`` warning and the arrangement passes through untouched.

    Attributes:
        name: Base display name; the builder appends "×N" when ``reps`` > 1.
        section: Section label to repeat.
        fallbacks: Labels to try when ``section`` is absent, in order.
        which: Which occurrence to use.
        reps: How many times to repeat it. Overridden by ``params[param]``.
        param: TUNE override key.
        texture: Stem recipe for the repeated span — ``"breakdown"`` (no drums) by default.
    """

    name: str = "Breakdown"
    section: SectionLabel = "bridge"
    fallbacks: tuple[SectionLabel, ...] = ("breakdown",)
    which: Which = "last"
    reps: int = 2
    param: str | None = "breakdown_reps"
    texture: Texture = "breakdown"

    KIND: ClassVar[str] = "breakdown"

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form."""
        return {
            "kind": self.KIND,
            "name": self.name,
            "section": self.section,
            "fallbacks": list(self.fallbacks),
            "which": self.which,
            "reps": int(self.reps),
            "param": self.param,
            "texture": self.texture,
        }


@dataclass(frozen=True, slots=True)
class InstrumentalOf:
    """Carry a section with its vocals muted — the instrumental tail before the outro.

    Attributes:
        name: Display name ("Instr. Tail").
        section: Section label to lift.
        which: Which occurrence — ``"last"`` chorus is the one that earns this.
        bars: Requested length. Trimmed to the section when the section is shorter, and
            snapped to a phrase either way.
        param: TUNE override key.
    """

    name: str = "Instr. Tail"
    section: SectionLabel = "chorus"
    which: Which = "last"
    bars: int = 16
    param: str | None = "instrumental_tail_bars"
    soft: bool = False

    KIND: ClassVar[str] = "instrumental"

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form."""
        return {
            "kind": self.KIND,
            "name": self.name,
            "section": self.section,
            "which": self.which,
            "bars": int(self.bars),
            "param": self.param,
            "soft": bool(self.soft),
        }


@dataclass(frozen=True, slots=True)
class SourceRepeat:
    """Repeat a source section at full level — the Club preset's drop repeat.

    Marked ``generated`` on the timeline even though every sample came off the record: the
    coral treatment means "MixStem put this here", and it did.

    Attributes:
        name: Display name.
        section: Section label to repeat.
        which: Which occurrence.
        reps: Number of extra passes. 1 = the section plays once more.
        param: TUNE override key.
        max_bars: Defensive upper bound on the section length this directive will honour,
            per repeat. ``None`` disables the cap. Default 32: a real hook/verse is never
            longer, but a *mis-detected* section can be — see :meth:`_repeat` for the
            8-minute Quick Hit failure this guards against.
    """

    name: str = "Chorus (repeat)"
    section: SectionLabel = "chorus"
    which: Which = "last"
    reps: int = 1
    param: str | None = "chorus_repeats"
    max_bars: int | None = 32

    KIND: ClassVar[str] = "repeat"

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form."""
        return {
            "kind": self.KIND,
            "name": self.name,
            "section": self.section,
            "which": self.which,
            "reps": int(self.reps),
            "param": self.param,
            "max_bars": None if self.max_bars is None else int(self.max_bars),
        }


#: One stem's authoring row inside a :class:`CustomSection`, in the *hashable* form a
#: frozen directive needs: ``(stem, on, level_db, pitch_st)``. WHY a flat tuple rather than
#: a ``dict[StemName, StemLayer]`` (which is what the panel and :class:`CustomSectionSpec`
#: speak): a directive is frozen and lives inside a ``Template`` that is shared, hashed and
#: compared for equality across the whole registry — a dict field would make the directive
#: unhashable and mutable-by-reference, exactly the trap ``skip_occurrences`` avoids by being
#: a tuple of pairs. :meth:`CustomSection.layer_map` reconstitutes the ``StemLayer`` view.
CustomLayer = tuple[str, bool, float, float]


def _custom_layers_to_json(
    layers: tuple[CustomLayer, ...],
) -> dict[str, dict[str, Any]]:
    """Emit the hashable layer tuple as the ``{stem: {on, level_db, pitch_st}}`` JSON the
    panel and :class:`CustomSectionSpec` round-trip in — see :meth:`CustomSection.to_dict`."""
    return {
        stem: {"on": bool(on), "level_db": float(level_db), "pitch_st": float(pitch_st)}
        for stem, on, level_db, pitch_st in layers
    }


def _custom_layers_from_json(raw: Any) -> tuple[CustomLayer, ...]:
    """Restore the hashable layer tuple from JSON.

    Accepts both shapes so a directive round-trips regardless of which producer wrote it:

    * ``{stem: {on, level_db, pitch_st}}`` — the :meth:`CustomSection.to_dict` / panel form;
    * a list of ``[stem, on, level_db, pitch_st]`` rows — a directive that was serialised as
      a bare list (older/hand-edited plans).

    Unknown stem names are dropped (never fatal, mirroring ``directive_from_dict``'s tolerance
    for unknown *keys*); the result is sorted into canonical ``STEM_NAMES`` order so equal
    specs compare equal no matter the input ordering.
    """
    rows: list[CustomLayer] = []
    if isinstance(raw, Mapping):
        for stem, spec in raw.items():
            if stem in STEM_NAMES and isinstance(spec, Mapping):
                rows.append(
                    (
                        str(stem),
                        bool(spec.get("on", True)),
                        float(spec.get("level_db", 0.0) or 0.0),
                        float(spec.get("pitch_st", 0.0) or 0.0),
                    )
                )
    elif isinstance(raw, (list, tuple)):
        for row in raw:
            if isinstance(row, (list, tuple)) and len(row) >= 4 and row[0] in STEM_NAMES:
                rows.append(
                    (str(row[0]), bool(row[1]), float(row[2] or 0.0), float(row[3] or 0.0))
                )
    order = {name: i for i, name in enumerate(STEM_NAMES)}
    rows.sort(key=lambda r: order[r[0]])
    return tuple(rows)


@dataclass(frozen=True, slots=True)
class CustomSection:
    """A hand-built section from the Custom Section Builder panel (mockup §2–§5).

    This is the general case of :class:`InstrumentalOf` — instead of "carry a section with
    exactly the vocals muted", it carries *any* source region at a caller-chosen length with a
    per-stem ``{on, level, pitch}`` map plus a whole-section pitch nudge. ``InstrumentalOf``
    is left intact (it is what every preset references); ``CustomSection`` is the authoring
    primitive the panel emits, and the two coexist.

    The source region is named one of two ways, checked in this order:

    * ``src_start_bar`` — a bar-precise start the DJ pinned in the picker. Load-bearing when
      set; ``section`` is then only a label for display.
    * ``section`` (+ ``which``) — resolve the region from the detected section map, exactly as
      the other section-referencing directives do. Degrades to *nothing* (with a
      ``short_section`` warning) when that label is absent, never a crash.

    Attributes:
        name: Display label for the resulting block ("Chorus (screwed)").
        length_bars: Output length in bars, snapped to a phrase by the builder. When the
            source region is shorter the renderer loops it phrase-locked; when longer it takes
            the first ``length_bars``.
        src_start_bar: Bar-precise source start, or ``None`` to resolve ``section`` instead.
        section: Detected section label to lift the region from when ``src_start_bar`` is
            ``None``. Also carried as the block's ``source_label`` for display.
        which: Which occurrence of ``section`` to use — ``"last"`` chorus is the usual pick.
        layers: Per-stem ``(stem, on, level_db, pitch_st)`` rows, in the hashable
            :data:`CustomLayer` form. Missing stems are treated as off by the resolver.
        section_pitch_st: Whole-section pitch nudge in semitones, applied on top of each
            layer's own ``pitch_st``. Becomes ``Block.section_pitch``.
    """

    name: str = "Custom Section"
    length_bars: int = 8
    src_start_bar: int | None = None
    section: SectionLabel | None = None
    which: Which = "last"
    layers: tuple[CustomLayer, ...] = ()
    section_pitch_st: float = 0.0

    KIND: ClassVar[str] = "custom"

    def layer_map(self) -> dict[StemName, StemLayer]:
        """The per-stem rows as ``{StemName: StemLayer}`` — the view the renderer speaks.

        Only the stems actually present in :attr:`layers` appear; the resolver back-fills the
        rest to off via :class:`CustomSectionSpec`, so a directive that names four stems on a
        4-stem track produces four kept layers and two muted guitar/piano lanes.
        """
        out: dict[StemName, StemLayer] = {}
        for stem, on, level_db, pitch_st in self.layers:
            if stem in STEM_NAMES:
                out[stem] = StemLayer(on=on, level_db=level_db, pitch_st=pitch_st)  # type: ignore[index]
        return out

    def to_spec(self, *, src_start_bar: int, length_bars: int | None = None) -> CustomSectionSpec:
        """Build the :class:`CustomSectionSpec` the renderer/contract consume.

        ``src_start_bar`` is passed in because it may have been *resolved* from
        :attr:`section` by the builder; ``length_bars`` overrides the directive's own value
        after phrase-snapping. Everything else maps straight across.
        """
        return CustomSectionSpec(
            name=self.name,
            length_bars=int(self.length_bars if length_bars is None else length_bars),
            src_start_bar=int(src_start_bar),
            source_label=self.section,
            layers=self.layer_map(),
            section_pitch_st=float(self.section_pitch_st),
        )

    @classmethod
    def from_spec(
        cls,
        spec: CustomSectionSpec,
        *,
        section: SectionLabel | None = None,
        which: Which = "last",
    ) -> "CustomSection":
        """Lift a :class:`CustomSectionSpec` (what the panel POSTs) into a saveable directive.

        This is how a hand-built section becomes part of a "Save as preset…" template: the
        spec's bar-precise ``src_start_bar`` is preserved, and ``section``/``which`` may be
        supplied so a re-resolve against a *different* record still finds the right region.
        """
        return cls(
            name=spec.name,
            length_bars=int(spec.length_bars),
            src_start_bar=int(spec.src_start_bar),
            section=section if section is not None else (
                spec.source_label if spec.source_label in _SECTION_LABELS else None  # type: ignore[arg-type]
            ),
            which=which,
            layers=tuple(
                (name, layer.on, layer.level_db, layer.pitch_st)
                for name, layer in (
                    (n, spec.layers[n]) for n in STEM_NAMES
                )
            ),
            section_pitch_st=float(spec.section_pitch_st),
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form; ``kind`` selects the class on the way back in.

        Layers serialise as the ``{stem: {on, level_db, pitch_st}}`` map — the exact shape the
        panel and :class:`CustomSectionSpec.to_dict` use — so a saved section and a live panel
        edit are byte-for-byte interchangeable.
        """
        return {
            "kind": self.KIND,
            "name": self.name,
            "length_bars": int(self.length_bars),
            "src_start_bar": (
                int(self.src_start_bar) if self.src_start_bar is not None else None
            ),
            "section": self.section,
            "which": self.which,
            "layers": _custom_layers_to_json(self.layers),
            "section_pitch_st": float(self.section_pitch_st),
        }


#: The section labels a ``source_label`` may legitimately re-resolve against (the rest of a
#: ``CustomSectionSpec.source_label`` may be a free string the user typed for a pinned start).
_SECTION_LABELS: frozenset[str] = frozenset(
    ("intro", "verse", "chorus", "bridge", "breakdown", "outro")
)


Directive = Union[
    GeneratedBlock,
    SourcePassthrough,
    BreakdownLoop,
    InstrumentalOf,
    SourceRepeat,
    CustomSection,
]
"""Anything a template can contain. A closed union on purpose — the builder must handle
every member exhaustively, and an open one would let a saved preset smuggle in a directive
no builder version understands."""

_DIRECTIVE_CLASSES: dict[str, type] = {
    GeneratedBlock.KIND: GeneratedBlock,
    SourcePassthrough.KIND: SourcePassthrough,
    BreakdownLoop.KIND: BreakdownLoop,
    InstrumentalOf.KIND: InstrumentalOf,
    SourceRepeat.KIND: SourceRepeat,
    CustomSection.KIND: CustomSection,
}


def directive_from_dict(data: Mapping[str, Any]) -> Directive:
    """Rebuild a directive from :meth:`to_dict` output.

    Unknown *keys* are ignored (a preset saved by a newer build still opens); an unknown
    ``kind`` raises, because silently dropping a block would open the preset as a different
    arrangement than the one the user saved.

    Raises:
        ValueError: On a missing or unrecognised ``kind``.
    """
    kind = data.get("kind")
    cls = _DIRECTIVE_CLASSES.get(str(kind))
    if cls is None:
        raise ValueError(
            f"unknown directive kind {kind!r}; expected one of {sorted(_DIRECTIVE_CLASSES)}"
        )
    fields = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
    kwargs: dict[str, Any] = {k: v for k, v in data.items() if k in fields}
    # Tuple-typed fields survive JSON as lists; restore them so the dataclass stays hashable.
    for key in ("skip_labels", "fallbacks"):
        if key in kwargs and kwargs[key] is not None:
            kwargs[key] = tuple(kwargs[key])
    # skip_occurrences is a tuple of (label, n) pairs — restore the nesting too. Convert
    # whenever the key is present (an empty list must become an empty tuple, not stay a
    # list — a list field is unhashable and breaks equality with the default ()).
    if kwargs.get("skip_occurrences") is not None and "skip_occurrences" in kwargs:
        kwargs["skip_occurrences"] = tuple(
            (str(lbl), int(n)) for lbl, n in kwargs["skip_occurrences"]
        )
    # CustomSection.layers is a nested per-stem map in JSON but a hashable tuple of pairs on
    # the frozen directive — restore the nesting exactly as skip_occurrences does, so a saved
    # custom section stays hashable and compares equal to the panel's live edit.
    if "layers" in kwargs:
        kwargs["layers"] = _custom_layers_from_json(kwargs["layers"])
    return cls(**kwargs)  # type: ignore[return-value]


# ─────────────────────────────────────────────────────────────────────────────
# Parameters
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class ParamSpec:
    """UI metadata for one TUNE field (mockup §4).

    Shipped from the engine so the form and the builder cannot disagree about what a
    parameter means or what range is sane.

    Attributes:
        key: Parameter name, the same key TUNE sends back as an override.
        label: Field label, sentence case as drawn ("Drums intro").
        unit: Unit suffix inside the input ("bars", "reps", "ms").
        minimum / maximum: Inclusive clamp range applied by the builder.
        integer: True when the value must be a whole number.
        helper: Static part of the helper line; the live seconds math is computed per track.
    """

    key: str
    label: str
    unit: str
    minimum: float
    maximum: float
    integer: bool = True
    helper: str = ""

    def clamp(self, value: float) -> float:
        """Clamp ``value`` into range, rounding when :attr:`integer`."""
        v = max(float(self.minimum), min(float(self.maximum), float(value)))
        return float(int(round(v))) if self.integer else v

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form for the form renderer."""
        return {
            "key": self.key,
            "label": self.label,
            "unit": self.unit,
            "minimum": self.minimum,
            "maximum": self.maximum,
            "integer": self.integer,
            "helper": self.helper,
        }


PARAM_SPECS: dict[str, ParamSpec] = {
    s.key: s
    for s in (
        ParamSpec("drums_intro_bars", "Drums intro", "bars", 0, 128, True,
                  "loops the cleanest drum cycle"),
        ParamSpec("bass_build_bars", "Bass build", "bars", 0, 64, True, "bass stem enters"),
        ParamSpec("atmosphere_bars", "Atmosphere", "bars", 0, 64, True,
                  "'other' stem at −6 dB"),
        ParamSpec("breakdown_reps", "Breakdown ×", "reps", 0, 8, True, "bridge looped"),
        ParamSpec("chorus_repeats", "Drop repeats", "reps", 0, 4, True,
                  "final chorus repeated for hype"),
        ParamSpec("instrumental_tail_bars", "Instrumental tail", "bars", 0, 64, True,
                  "final chorus, vocals muted"),
        ParamSpec("hook_intro_bars", "Hook intro", "bars", 0, 32, True,
                  "hook's beat/melody after the drums (0 = drums only)"),
        ParamSpec("hook_outro_bars", "Hook outro", "bars", 0, 32, True,
                  "hook's beat/melody before the drums out (0 = drums only)"),
        ParamSpec("drums_outro_bars", "Drums outro", "bars", 0, 128, True,
                  "fades over the last 8"),
        ParamSpec("outro_fade_bars", "Outro fade", "bars", 0, 32, True,
                  "length of the fade at the very end"),
        ParamSpec("crossfade_ms", "Splice crossfade", "ms", 0, 120, True,
                  "above ~40 ms you'll hear the seam smear on transients"),
        ParamSpec("loop_variation", "Loop variation", "", 0.0, 1.0, False,
                  "higher = more of the record's own fills stitched into the loop"),
    )
}
"""Every tunable parameter, keyed by name. The builder ignores override keys that are not
in here — an old plan opening in a new build, or vice versa, must not be fatal."""


# ─────────────────────────────────────────────────────────────────────────────
# Template
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class Template:
    """A named preset: directives + the parameters those directives read.

    Frozen because a template is shared state — the registry hands the same object to every
    build, and a builder that mutated one would change the preset for every later track.
    :meth:`with_params` returns a new instance instead.

    Attributes:
        name: Display name and registry key.
        description: The sentence on the preset card (mockup §3).
        directives: Ordered directives, resolved left to right by the builder.
        params: Default parameter values; TUNE overrides are merged over these.
        is_default: True for the one preset carrying the DEFAULT badge.
        based_on: For user presets, the built-in they were derived from.
    """

    name: str
    description: str
    directives: tuple[Directive, ...]
    params: Mapping[str, float] = field(default_factory=dict)
    is_default: bool = False
    based_on: str | None = None

    @property
    def intro_bars(self) -> int:
        """Headline "N in" for the preset card — the drums intro, not the whole runway."""
        return int(self.params.get("drums_intro_bars", 0))

    @property
    def outro_bars(self) -> int:
        """Headline "N out" for the preset card."""
        return int(self.params.get("drums_outro_bars", 0))

    @property
    def shape(self) -> str:
        """``"16 in · 32 out"`` — the card's shape line, minus the per-track duration."""
        return f"{self.intro_bars} in · {self.outro_bars} out"

    def param(self, key: str, default: float = 0.0) -> float:
        """Value of ``key``, or ``default`` when the template does not define it."""
        try:
            return float(self.params.get(key, default))
        except (TypeError, ValueError):
            return float(default)

    def with_params(
        self, overrides: Mapping[str, Any] | None, *, name: str | None = None
    ) -> "Template":
        """Return a copy with ``overrides`` merged over :attr:`params`.

        Keys absent from :data:`PARAM_SPECS` and non-numeric values are dropped — a preset
        saved by a newer build must still open here. Accepted values are clamped to their
        spec range. Use :func:`unknown_param_keys` if you need to tell the user what was
        ignored.

        Args:
            overrides: TUNE-tier edits. ``None`` returns an equivalent copy.
            name: Optional new name (for "Save as preset…").
        """
        merged = dict(self.params)
        for key, value in (overrides or {}).items():
            spec = PARAM_SPECS.get(key)
            if spec is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            merged[key] = spec.clamp(value)
        return replace(
            self,
            name=name or self.name,
            params=merged,
            based_on=self.based_on if name is None else (self.based_on or self.name),
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form; round-trips through :func:`template_from_dict`."""
        return {
            "name": self.name,
            "description": self.description,
            "directives": [d.to_dict() for d in self.directives],
            "params": {k: (float(v) if v is not None else None) for k, v in self.params.items()},
            "is_default": bool(self.is_default),
            "based_on": self.based_on,
            "intro_bars": self.intro_bars,
            "outro_bars": self.outro_bars,
            "shape": self.shape,
        }


def unknown_param_keys(overrides: Mapping[str, Any] | None) -> list[str]:
    """Override keys this build does not understand — for an honest "ignored: …" note."""
    return sorted(k for k in (overrides or {}) if k not in PARAM_SPECS)


def template_from_dict(data: Mapping[str, Any]) -> Template:
    """Rebuild a :class:`Template` from :meth:`Template.to_dict` output.

    Raises:
        ValueError: On a missing name or an unrecognised directive kind.
    """
    name = str(data.get("name") or "").strip()
    if not name:
        raise ValueError("template needs a name")
    directives = tuple(directive_from_dict(d) for d in data.get("directives") or ())
    params: dict[str, float] = {}
    for key, value in (data.get("params") or {}).items():
        try:
            params[str(key)] = float(value)
        except (TypeError, ValueError):
            continue
    return Template(
        name=name,
        description=str(data.get("description") or ""),
        directives=directives,
        params=params,
        is_default=bool(data.get("is_default", False)),
        based_on=data.get("based_on"),
    )


# ─────────────────────────────────────────────────────────────────────────────
# The built-ins
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_TEMPLATE_NAME: str = "Wedding Extended"

_WEDDING_EXTENDED = Template(
    name=DEFAULT_TEMPLATE_NAME,
    description=(
        "Long runway out, short runway in. No drop repeats. Vocal fade on the outro."
    ),
    is_default=True,
    params={
        "drums_intro_bars": 16,
        "bass_build_bars": 8,
        "atmosphere_bars": 8,
        "breakdown_reps": 2,
        "instrumental_tail_bars": 16,
        "drums_outro_bars": 32,
        "outro_fade_bars": 8,
        "crossfade_ms": 12,
        "loop_variation": 0.62,
    },
    directives=(
        GeneratedBlock("Drums Intro", 16, "drums", param="drums_intro_bars"),
        GeneratedBlock("Build", 8, "build", param="bass_build_bars"),
        GeneratedBlock("Atmos", 8, "atmosphere", param="atmosphere_bars"),
        # Everything up to the bridge, exactly as the record plays it.
        SourcePassthrough(upto="breakdown_anchor"),
        BreakdownLoop(name="Breakdown", section="bridge", reps=2),
        # The bridge and the final chorus, then stop — the record's own outro is replaced.
        SourcePassthrough(upto="final_chorus_end"),
        InstrumentalOf(name="Instr. Tail", section="chorus", which="last", bars=16),
        GeneratedBlock("Drums Outro", 32, "drums", param="drums_outro_bars", fade="out"),
    ),
)

_CLUB_EXTENDED = Template(
    name="Club Extended",
    description=(
        "32 in, 32 out, breakdown doubled and the final chorus repeated for hype."
    ),
    params={
        "drums_intro_bars": 32,
        "bass_build_bars": 16,
        "atmosphere_bars": 8,
        # "Breakdown doubled" reads against Wedding's ×2 — this is the hold-the-room
        # version, four passes of the bridge before the drop.
        "breakdown_reps": 4,
        "chorus_repeats": 1,
        "instrumental_tail_bars": 16,
        "drums_outro_bars": 32,
        "outro_fade_bars": 8,
        "crossfade_ms": 12,
        "loop_variation": 0.62,
    },
    directives=(
        GeneratedBlock("Drums Intro", 32, "drums", param="drums_intro_bars"),
        GeneratedBlock("Build", 16, "build", param="bass_build_bars"),
        GeneratedBlock("Atmos", 8, "atmosphere", param="atmosphere_bars"),
        SourcePassthrough(upto="breakdown_anchor"),
        BreakdownLoop(name="Breakdown", section="bridge", reps=4),
        SourcePassthrough(upto="final_chorus_end"),
        SourceRepeat(name="Chorus (drop repeat)", section="chorus", which="last", reps=1),
        InstrumentalOf(name="Instr. Tail", section="chorus", which="last", bars=16),
        GeneratedBlock("Drums Outro", 32, "drums", param="drums_outro_bars", fade="out"),
    ),
)

_OPEN_FORMAT = Template(
    name="Open Format",
    description=(
        "Tight mixable windows, no breakdown extension. Built for fast genre-hopping."
    ),
    params={
        "drums_intro_bars": 16,
        "bass_build_bars": 8,
        "drums_outro_bars": 16,
        "outro_fade_bars": 8,
        "crossfade_ms": 12,
        "loop_variation": 0.62,
    },
    directives=(
        GeneratedBlock("Drums Intro", 16, "drums", param="drums_intro_bars"),
        GeneratedBlock("Build", 8, "build", param="bass_build_bars"),
        # No breakdown insert, no instrumental tail: the record plays, then you mix out.
        SourcePassthrough(upto="final_chorus_end"),
        GeneratedBlock("Drums Outro", 16, "drums", param="drums_outro_bars", fade="out"),
    ),
)

_INTRO_ONLY = Template(
    name="Intro Only",
    description=(
        "Leaves the record's own ending alone. Just gives you something to mix into."
    ),
    params={
        "drums_intro_bars": 16,
        "drums_outro_bars": 0,
        "crossfade_ms": 12,
        "loop_variation": 0.62,
    },
    directives=(
        GeneratedBlock("Drums Intro", 16, "drums", param="drums_intro_bars"),
        SourcePassthrough(upto="end"),
    ),
)

_QUICK_HIT = Template(
    name="Quick Hit",
    description=(
        "Cut to the hook. 8-bar intro (4 drums → 4 drums+melody), hook → verse → hook, "
        "12-bar outro (4 drums+melody → 8 drums fade). Drops the second verse and bridge."
    ),
    params={
        # An 8-bar runway split 4 + 4: 4 bars of drums to beatmatch, then 4 bars with the
        # hook's beat/melody layered on (the "instrumental" texture keeps drums on). Short
        # on purpose — a quick hit wants just enough runway to mix, not a long build.
        "drums_intro_bars": 4,
        "drums_outro_bars": 8,
        # Hook runway: the second 4 bars — the hook's beat/melody (vocals muted) over the
        # drums, before the track. 0 = plain drums-only runway (the classic behaviour).
        "hook_intro_bars": 4,
        "hook_outro_bars": 4,
        "outro_fade_bars": 8,
        "crossfade_ms": 12,
        "loop_variation": 0.62,
    },
    directives=(
        GeneratedBlock("Drums Intro", 4, "drums", param="drums_intro_bars"),
        # Drums → melody build: 4 mixable drum bars, then 4 with the hook's instrumental on top.
        InstrumentalOf(name="Hook Intro", section="chorus", which="first", bars=4,
                       param="hook_intro_bars", soft=True),
        # Pick-based directives, so they reorder the record freely (hook BEFORE verse) —
        # SourcePassthrough can't do that, it emits sections in record order. reps=1 = one
        # pass of the picked section. A track missing a chorus/verse drops that block with a
        # short_section note rather than failing. Every block is marked "generated" (coral)
        # on the timeline — correct, because a quick hit is entirely MixStem's construction.
        SourceRepeat("Hook", section="chorus", which="first", reps=1, param=None),
        SourceRepeat("Verse", section="verse", which="first", reps=1, param=None),
        SourceRepeat("Hook 2", section="chorus", which="last", reps=1, param=None),
        # Melody → drums out: the hook's instrumental resolves into the fading drums outro.
        InstrumentalOf(name="Hook Outro", section="chorus", which="last", bars=4,
                       param="hook_outro_bars", soft=True),
        GeneratedBlock("Drums Outro", 8, "drums", param="drums_outro_bars", fade="out"),
    ),
)

_SHORT_EDIT = Template(
    name="Short Edit",
    description=(
        "Radio edit. The song in its own order but tighter — drops the second verse and "
        "the bridge, 8-bar intro / 12-bar outro (drums+melody runways). Recognizable, ~2:30–3:00."
    ),
    params={
        "drums_intro_bars": 4,
        "drums_outro_bars": 8,
        "hook_intro_bars": 4,
        "hook_outro_bars": 4,
        "outro_fade_bars": 8,
        "crossfade_ms": 12,
        "loop_variation": 0.62,
    },
    directives=(
        GeneratedBlock("Drums Intro", 4, "drums", param="drums_intro_bars"),
        # Drums → melody build: the hook's instrumental after the mixable drum bars.
        InstrumentalOf(name="Hook Intro", section="chorus", which="first", bars=4,
                       param="hook_intro_bars", soft=True),
        # The record, in order, minus the fat: every bridge/breakdown and the SECOND verse.
        # skip_occurrences=(("verse", 2),) is the per-occurrence drop skip_labels can't do —
        # it keeps verse 1 (the one that sets the song up) and takes only the reprise.
        SourcePassthrough(
            upto="end",
            skip_labels=("bridge", "breakdown"),
            skip_occurrences=(("verse", 2),),
        ),
        # Melody → drums out.
        InstrumentalOf(name="Hook Outro", section="chorus", which="last", bars=4,
                       param="hook_outro_bars", soft=True),
        GeneratedBlock("Drums Outro", 8, "drums", param="drums_outro_bars", fade="out"),
    ),
)

_INTRO_OUTRO = Template(
    name="Intro-Outro",
    description=(
        "Don't touch the song — just make it mixable. 8-bar intro (4 drums → 4 drums+melody), "
        "the full record untouched, 12-bar outro (4 drums+melody → 8 drums fade). The everyday DJ edit."
    ),
    params={
        "drums_intro_bars": 4,
        "drums_outro_bars": 8,
        "hook_intro_bars": 4,
        "hook_outro_bars": 4,
        "outro_fade_bars": 8,
        "crossfade_ms": 12,
        "loop_variation": 0.62,
    },
    directives=(
        GeneratedBlock("Drums Intro", 4, "drums", param="drums_intro_bars"),
        # Drums → melody build: the hook's instrumental after the mixable drum bars.
        InstrumentalOf(name="Hook Intro", section="chorus", which="first", bars=4,
                       param="hook_intro_bars", soft=True),
        SourcePassthrough(upto="end"),  # the whole record, in order, nothing dropped
        # Melody → drums out.
        InstrumentalOf(name="Hook Outro", section="chorus", which="last", bars=4,
                       param="hook_outro_bars", soft=True),
        GeneratedBlock("Drums Outro", 8, "drums", param="drums_outro_bars", fade="out"),
    ),
)

BUILTIN_TEMPLATES: dict[str, Template] = {
    t.name: t
    for t in (
        _WEDDING_EXTENDED,
        _CLUB_EXTENDED,
        _OPEN_FORMAT,
        _INTRO_ONLY,
        _QUICK_HIT,
        _SHORT_EDIT,
        _INTRO_OUTRO,
    )
}
"""The four shipped presets, in card order (mockup §3). Never mutate — call
:meth:`Template.with_params` for a modified copy."""

#: User presets registered at runtime from ``arrangements`` in ``mixstem.db``. Kept
#: separate from the built-ins so a user preset can never shadow-delete a shipped one.
_USER_TEMPLATES: dict[str, Template] = {}


def list_templates(*, include_user: bool = True) -> list[Template]:
    """All known templates, built-ins first in card order, then user presets by name."""
    out = list(BUILTIN_TEMPLATES.values())
    if include_user:
        out.extend(_USER_TEMPLATES[k] for k in sorted(_USER_TEMPLATES))
    return out


def get_template(name: str) -> Template:
    """Look up a template by exact name, user presets taking precedence.

    Raises:
        KeyError: With the available names in the message, because this surfaces in the UI
            when a saved edit references a preset the user has since deleted.
    """
    if name in _USER_TEMPLATES:
        return _USER_TEMPLATES[name]
    if name in BUILTIN_TEMPLATES:
        return BUILTIN_TEMPLATES[name]
    known = ", ".join(t.name for t in list_templates())
    raise KeyError(f"unknown template {name!r}; known templates: {known}")


def resolve_template(name: str | Template | None) -> Template:
    """Best-effort lookup that always returns a template.

    An unknown or empty name falls back to the default preset rather than raising: a job
    referencing a deleted preset should still render something sane, and the caller is
    expected to note the substitution (the builder does).
    """
    if isinstance(name, Template):
        return name
    if name:
        try:
            return get_template(str(name))
        except KeyError:
            pass
    return BUILTIN_TEMPLATES[DEFAULT_TEMPLATE_NAME]


def register_template(template: Template) -> Template:
    """Add or replace a user preset.

    Raises:
        ValueError: When the name collides with a built-in — shadowing "Wedding Extended"
            would make the DEFAULT badge lie.
    """
    if template.name in BUILTIN_TEMPLATES:
        raise ValueError(
            f"{template.name!r} is a built-in preset; save under a different name"
        )
    _USER_TEMPLATES[template.name] = template
    return template


def unregister_template(name: str) -> bool:
    """Forget a user preset. Returns True when one was removed."""
    return _USER_TEMPLATES.pop(name, None) is not None


def saved_row_payload(template: Template) -> dict[str, Any]:
    """Arguments for ``db.save_arrangement`` — ``name``, ``based_on`` and ``params``.

    ``params`` carries the whole template (params *and* directives) so a preset whose
    blocks were edited in ARRANGE round-trips, not just its numbers. Readers that only
    understand numbers still find them under ``params``.
    """
    return {
        "name": template.name,
        "based_on": template.based_on,
        "params": {
            "params": {k: float(v) for k, v in template.params.items()},
            "directives": [d.to_dict() for d in template.directives],
            "description": template.description,
        },
    }


def template_from_saved_row(row: Mapping[str, Any]) -> Template:
    """Rebuild a user preset from a ``db.get_arrangement`` row.

    Accepts both shapes the ``arrangements`` table can hold:

    * ``params`` = ``{"params": {...}, "directives": [...]}`` — a full template
      (:func:`saved_row_payload`);
    * ``params`` = a flat ``{key: number}`` dict — numbers only, in which case the
      directives come from the ``based_on`` built-in.

    Raises:
        ValueError: When the row has no name, or names a ``based_on`` that no longer
            exists and carries no directives of its own.
    """
    name = str(row.get("name") or "").strip()
    if not name:
        raise ValueError("saved arrangement row has no name")
    based_on = row.get("based_on")
    payload = row.get("params")
    if not isinstance(payload, Mapping):
        payload = {}

    directives_data = payload.get("directives")
    params_data = payload.get("params") if isinstance(payload.get("params"), Mapping) else payload

    if directives_data:
        return template_from_dict(
            {
                "name": name,
                "description": payload.get("description") or "",
                "directives": directives_data,
                "params": params_data,
                "based_on": based_on,
            }
        )

    base = resolve_template(based_on)
    if based_on and based_on not in BUILTIN_TEMPLATES and based_on not in _USER_TEMPLATES:
        raise ValueError(
            f"saved arrangement {name!r} is based on unknown preset {based_on!r} "
            "and carries no directives of its own"
        )
    return replace(
        base,
        name=name,
        based_on=based_on or base.name,
        is_default=False,
    ).with_params(params_data)


def load_saved_templates(rows: Iterable[Mapping[str, Any]]) -> list[Template]:
    """Register every valid row from ``db.list_arrangements``; skip the broken ones.

    A single corrupt preset must not stop the app from starting, so failures are skipped
    silently here and the caller can diff the counts if it wants to warn.
    """
    loaded: list[Template] = []
    for row in rows:
        try:
            loaded.append(register_template(template_from_saved_row(row)))
        except (ValueError, KeyError, TypeError):
            continue
    return loaded
