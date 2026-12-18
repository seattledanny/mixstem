"""Plan construction and validation helpers over :class:`~mixstem.contracts.ArrangementPlan`.

Pure data: block assembly, bar accounting, splice-point derivation, the invariants a plan
must satisfy before it reaches the renderer, and the timeline payload the ARRANGE screen
draws (mockup §5).

Why this module exists when ``ArrangementPlan`` already has ``to_timeline_json()``
---------------------------------------------------------------------------------
The contract owns the *key names* the frontend reads; this module owns the *arithmetic*
that keeps a plan internally consistent. ``ArrangementPlan.total_bars`` and
``estimated_seconds`` are stored fields, not derived ones, so every plan must be built
through :func:`build_plan` — that is the single place they are kept in sync with the block
list. :func:`timeline_json` wraps (never replaces) ``plan.to_timeline_json()`` and only
*adds* keys, per the contract's "renaming a key is a breaking change; adding one is safe".

Bar conventions
---------------
* Everything is 4/4 — ``Beatgrid.beats_per_bar`` is fixed at 4 in v0.1.
* A *phrase* is 4 bars. Every block MixStem generates should be a whole number of phrases,
  because a block whose length is not a multiple of 4 shifts every downstream section off
  the grid the DJ is counting against.
* Block positions in the output timeline are derived, never stored — always via
  ``ArrangementPlan.block_starts()``.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Iterable, Sequence

from ..contracts import (
    STEM_NAMES,
    ArrangementPlan,
    Block,
    LoopCandidate,
    SpliceConfidence,
    SplicePoint,
    TrackInfo,
)

__all__ = [
    "PHRASE_BARS",
    "DEFAULT_FADE_BARS",
    "bars_to_seconds",
    "seconds_to_bars",
    "snap_to_phrase",
    "is_phrase_aligned",
    "format_timecode",
    "format_bars_caption",
    "fade_bars_for",
    "build_plan",
    "validate_plan",
    "plan_summary",
    "block_at_bar",
    "is_custom_block",
    "attach_loop_candidate",
    "attach_best_loop",
    "derive_splice_points",
    "timeline_json",
]

log = logging.getLogger(__name__)


#: One musical phrase, in bars. Four bars is the unit a DJ counts in; every generated block
#: length is snapped to a multiple of this so nothing downstream lands off-phrase.
PHRASE_BARS: int = 4

#: How many bars the fade envelope covers when a block carries ``fade="out"`` / ``"in"``.
#:
#: WHY a module constant rather than a ``Block`` field: ``Block`` is contract-owned and
#: carries only ``fade: FadeKind`` (an envelope *kind*), but the product copy is explicit
#: that the 32-bar drums outro "fades over last 8". Encoding the span as a shared
#: convention keeps the renderer and the UI in agreement without widening the contract.
#: The renderer must call :func:`fade_bars_for` rather than fading the whole block.
DEFAULT_FADE_BARS: int = 8


def _safe_float(value: float | None) -> float | None:
    """Coerce to a JSON-safe float (NaN/inf -> ``None``).

    Mirrors ``contracts._f``; duplicated rather than imported because that helper is
    private to the contract module and this module must not reach into its privates.
    """
    if value is None:
        return None
    v = float(value)
    if math.isnan(v) or math.isinf(v):
        return None
    return v


# ─────────────────────────────────────────────────────────────────────────────
# Bar arithmetic
# ─────────────────────────────────────────────────────────────────────────────


def bars_to_seconds(bars: float, seconds_per_bar: float) -> float:
    """Duration of ``bars`` bars at ``seconds_per_bar``.

    Returns 0.0 for a non-positive or non-finite tempo rather than raising: a track whose
    BPM could not be estimated still gets a structurally valid plan, it just shows no
    duration until the analyser produces a grid.
    """
    if not seconds_per_bar or seconds_per_bar <= 0 or not math.isfinite(seconds_per_bar):
        return 0.0
    if not math.isfinite(bars):
        return 0.0
    return float(bars) * float(seconds_per_bar)


def seconds_to_bars(seconds: float, seconds_per_bar: float) -> int:
    """Whole bars that fit in ``seconds``. Zero-safe (see :func:`bars_to_seconds`)."""
    if not seconds_per_bar or seconds_per_bar <= 0 or not math.isfinite(seconds_per_bar):
        return 0
    if not math.isfinite(seconds) or seconds <= 0:
        return 0
    return int(seconds // seconds_per_bar)


def snap_to_phrase(
    bars: int, *, phrase: int = PHRASE_BARS, minimum: int = 0, mode: str = "down"
) -> int:
    """Round ``bars`` to a whole number of phrases.

    Args:
        bars: Requested length in bars. Negative is treated as 0.
        phrase: Phrase length. Defaults to :data:`PHRASE_BARS`.
        minimum: Floor applied *after* snapping. Pass ``phrase`` when the block must exist
            at all; pass 0 when a zero result should mean "skip this block".
        mode: ``"down"`` (default), ``"up"`` or ``"nearest"``. Down is the safe direction
            when shortening a breakdown — it never pushes the following section later than
            the user asked for.

    Returns:
        A multiple of ``phrase``, at least ``minimum``.

    Raises:
        ValueError: If ``phrase`` is not positive or ``mode`` is unknown.
    """
    if phrase <= 0:
        raise ValueError(f"phrase must be > 0, got {phrase}")
    n = max(0, int(bars))
    if mode == "down":
        snapped = (n // phrase) * phrase
    elif mode == "up":
        snapped = int(math.ceil(n / phrase)) * phrase
    elif mode == "nearest":
        snapped = int(round(n / phrase)) * phrase
    else:
        raise ValueError(f"unknown snap mode {mode!r}; expected down|up|nearest")
    return max(int(minimum), snapped)


def is_phrase_aligned(bars: int, *, phrase: int = PHRASE_BARS) -> bool:
    """True when ``bars`` is a whole number of phrases."""
    if phrase <= 0:
        raise ValueError(f"phrase must be > 0, got {phrase}")
    return int(bars) % phrase == 0


def format_timecode(seconds: float | None, *, decimals: int = 0) -> str:
    """``"7:24"``, or ``"4:37.60"`` with ``decimals=2`` (both appear in mockup §5).

    Returns ``"—"`` for ``None``/NaN/negative so an unknown tempo renders as an em dash
    rather than ``0:00``, which would read as a real (and wrong) duration.
    """
    v = _safe_float(seconds)
    if v is None or v < 0:
        return "—"
    minutes = int(v // 60)
    rem = v - minutes * 60
    if decimals <= 0:
        secs = int(round(rem))
        if secs == 60:  # rounding carried into the next minute
            minutes += 1
            secs = 0
        return f"{minutes}:{secs:02d}"
    text = f"{rem:0{3 + decimals}.{decimals}f}"
    if float(text) >= 60.0:  # same carry, with decimals
        minutes += 1
        text = f"{0.0:0{3 + decimals}.{decimals}f}"
    return f"{minutes}:{text}"


def format_bars_caption(block: Block) -> str:
    """Caption under a block in the timeline: ``"32 bars · fade"`` (mockup §5).

    The mockup abbreviates to a bare number on narrow blocks; that is a layout decision, so
    this always returns the long form and the frontend may truncate.
    """
    caption = f"{block.length_bars} bars"
    if block.fade in ("in", "out"):
        caption += " · fade"
    return caption


def fade_bars_for(block: Block, *, default: int = DEFAULT_FADE_BARS) -> int:
    """How many bars of ``block`` the fade envelope covers; ``0`` when it does not fade.

    Clamped to the block length — an 8-bar fade on a 4-bar block is a fade whose end the
    listener never reaches.
    """
    if block.fade not in ("in", "out"):
        return 0
    return max(1, min(int(default), int(block.length_bars)))


# ─────────────────────────────────────────────────────────────────────────────
# Plan construction
# ─────────────────────────────────────────────────────────────────────────────


def build_plan(
    blocks: Sequence[Block],
    *,
    template_name: str,
    source_track: TrackInfo,
    seconds_per_bar: float,
) -> ArrangementPlan:
    """Assemble an :class:`ArrangementPlan` with its derived totals kept in sync.

    ``total_bars`` and ``estimated_seconds`` are stored fields on the contract, so this is
    the only sanctioned way to construct a plan. Building one by hand invites a plan whose
    stored total disagrees with its blocks, which the timeline would then draw at the wrong
    scale (``seconds_per_bar()`` divides one by the other).

    Args:
        blocks: Output blocks in playback order. May be empty — an empty plan is valid and
            renders as "nothing to do" rather than crashing the UI.
        template_name: Preset the plan came from, possibly suffixed by the caller.
        source_track: The record being extended.
        seconds_per_bar: From the source beatgrid. 0.0 when tempo is unknown; the plan is
            still structurally valid, it just estimates 0 seconds.

    Returns:
        A plan whose ``total_bars == computed_total_bars``.
    """
    block_list = list(blocks)
    total_bars = sum(b.length_bars for b in block_list)
    return ArrangementPlan(
        blocks=block_list,
        total_bars=total_bars,
        estimated_seconds=bars_to_seconds(total_bars, seconds_per_bar),
        template_name=template_name,
        source_track=source_track,
    )


def validate_plan(plan: ArrangementPlan) -> list[str]:
    """Return a list of invariant violations; empty means the plan is renderable.

    Returns strings rather than raising because the ARRANGE screen lets a user edit a plan
    into a temporarily invalid state — the render button disables and shows these, which is
    friendlier than an exception mid-edit.
    """
    problems: list[str] = []
    if not plan.blocks:
        problems.append("Plan has no blocks.")
    if plan.total_bars != plan.computed_total_bars:
        problems.append(
            f"total_bars ({plan.total_bars}) disagrees with the blocks "
            f"({plan.computed_total_bars}) — rebuild via build_plan()."
        )
    for i, b in enumerate(plan.blocks):
        if b.length_bars <= 0:
            problems.append(f"Block {i} ({b.name!r}) has non-positive length.")
        missing = [n for n in STEM_NAMES if n not in b.stem_levels]
        if missing:
            problems.append(f"Block {i} ({b.name!r}) is missing stem levels: {missing}.")
        if b.source == "source" and b.src_start_bar is None:
            problems.append(
                f"Block {i} ({b.name!r}) is marked source but has no src_start_bar."
            )
        if all(b.level(n) <= 0.0 for n in STEM_NAMES):
            problems.append(f"Block {i} ({b.name!r}) has every stem muted — silent block.")
    return problems


def plan_summary(plan: ArrangementPlan) -> str:
    """One-line footer summary: ``"192 bars · 7:24 · 32 in / 48 out"`` (mockup §5)."""
    return (
        f"{plan.total_bars} bars · {format_timecode(plan.estimated_seconds)} · "
        f"{plan.intro_bars()} in / {plan.outro_bars()} out"
    )


def block_at_bar(plan: ArrangementPlan, bar: int) -> tuple[int, Block] | None:
    """``(index, block)`` containing output ``bar``, or ``None`` past the end.

    Used by the audition controls: "play from bar 104" has to resolve to a block before it
    can resolve to audio.
    """
    for i, (blk, start) in enumerate(zip(plan.blocks, plan.block_starts())):
        if start <= bar < start + blk.length_bars:
            return i, blk
    return None


#: The only linear stem levels the built-in directives ever emit: fully muted, unity, and the
#: atmosphere/breakdown trim. Kept as a literal (mirroring ``templates.ATMOSPHERE_LEVEL``)
#: rather than importing it, for the same reason ``_safe_float`` duplicates ``contracts._f`` —
#: ``model`` stays a leaf over ``contracts`` and never depends on the preset layer above it.
_STANDARD_LEVELS: tuple[float, ...] = (0.0, 1.0, 0.4)


def is_custom_block(block: Block, *, tol: float = 1e-3) -> bool:
    """True when ``block`` is a hand-built Custom Section rather than a preset-generated block.

    The ARRANGE timeline dash-outlines custom sections (mockup §5), so it needs to tell them
    apart from the loops and passthroughs a preset produces — but :class:`~mixstem.contracts.Block`
    is contract-owned and carries no "custom" flag to read. This recovers the distinction from
    the block's own data, which is durable across a ``plan_json`` round-trip:

    * A custom section is the ONLY thing that sets pitch — no built-in directive ever writes a
      non-zero ``stem_pitch`` or ``section_pitch`` — so any pitched generated block is custom.
    * A custom section authored in dB produces linear gains (−3 dB ≈ 0.71, −6 dB ≈ 0.50) that
      the fixed texture recipes never emit; a generated block carrying any level that is not
      muted / unity / the atmosphere trim is therefore custom too.

    The one benign blind spot: a custom section that keeps its stems at exactly 0 dB with no
    pitch is audibly identical to a preset block and reads as non-custom (no dash outline).
    Callers that know the truth (the builder just inserted it) can pass explicit
    ``custom_indices`` to :func:`timeline_json` to override this heuristic.

    Source blocks are never custom (a custom section is always ``generated``).
    """
    if not block.is_generated:
        return False
    if abs(float(block.section_pitch)) > tol:
        return True
    for name in STEM_NAMES:
        if abs(block.pitch(name)) > tol:
            return True
        level = block.level(name)
        if not any(abs(level - known) <= tol for known in _STANDARD_LEVELS):
            return True
    return False


def attach_loop_candidate(
    plan: ArrangementPlan,
    candidate: LoopCandidate,
    *,
    stem: str = "drums",
    block_names: Iterable[str] | None = None,
    overwrite: bool = False,
) -> int:
    """Record which drum cycle the generated blocks were looped from. Returns the count.

    The builder cannot fill ``Block.loop_from`` — loop candidates come from the stems, and
    stems do not exist until after the plan is built. The pipeline calls this once the loop
    finder has run so the UI can show "loops the 4-bar cycle @ 1:12" (mockup §4) without
    re-deriving anything.

    Args:
        plan: Plan to annotate, mutated in place.
        candidate: The winning loop.
        stem: Only annotate generated blocks in which this stem is actually sounding —
            the bass build loops the same drum cycle, the breakdown does not.
        block_names: Optional explicit block names to annotate instead of the stem test.
        overwrite: Replace an existing ``loop_from`` rather than skipping it.
    """
    wanted = set(block_names) if block_names is not None else None
    touched = 0
    for blk in plan.blocks:
        if not blk.is_generated:
            continue
        if blk.loop_from is not None and not overwrite:
            continue
        if wanted is not None:
            if blk.name not in wanted:
                continue
        elif blk.src_start_bar is not None or blk.level(stem) <= 0.0:  # type: ignore[arg-type]
            # A generated block that points at a source span (a doubled breakdown, an
            # instrumental tail) was not built from the drum loop, so it must not claim to
            # have been.
            continue
        blk.loop_from = candidate
        touched += 1
    return touched


def attach_best_loop(
    plan: ArrangementPlan, candidates: Sequence[LoopCandidate] | None
) -> int:
    """Attach the highest-scoring candidate to ``plan``. Never raises. Returns the count.

    Every caller that turns an analysis into a renderable plan needs this exact step, and
    each one that forgot it produced a plan the renderer rejects at ``_nominal_anchor``
    ("marked 'generated' but carries neither src_start_bar nor loop_from"). Keeping it in
    one defensive place is what stops that bug recurring per-callsite.

    A missing or empty candidate list is not an error: some records genuinely have no
    isolatable drum cycle. Those plans stay unattached and the caller's own guard reports
    it in product language rather than as a render crash.
    """
    if not candidates:
        return 0
    # Rank by the finder's FULL score (rank_score = combined_score incl. gap-free), not the
    # simplified LoopCandidate.score (cleanliness×length), which reintroduces the gap bug:
    # a loop with a near-silent bar reads as maximally clean and wins, then loops that
    # silence into the intro (G6: bar 85 out-cleaned the gap-free bar 72). Fall back to
    # .score for candidates built without a scorecard (rank_score left at 0).
    best = max(candidates, key=lambda c: c.rank_score or c.score)
    try:
        return attach_loop_candidate(plan, best)
    except Exception:  # pragma: no cover - defensive; a loop is an optimisation
        log.debug("could not attach loop candidate to %r", plan.template_name, exc_info=True)
        return 0


# ─────────────────────────────────────────────────────────────────────────────
# Splice points
# ─────────────────────────────────────────────────────────────────────────────


def _is_contiguous_source(prev: Block, nxt: Block) -> bool:
    """True when two adjacent blocks are one unbroken span of the original record.

    Passing the arrangement through as one block per section makes the timeline readable,
    but those seams are not cuts — the audio either side is literally adjacent in the
    source file. Saying so keeps the splice list from crying wolf twelve times a track.
    """
    return (
        prev.source == "source"
        and nxt.source == "source"
        and prev.src_start_bar is not None
        and nxt.src_start_bar is not None
        and prev.src_start_bar + prev.length_bars == nxt.src_start_bar
    )


def derive_splice_points(
    plan: ArrangementPlan,
    seconds_per_bar: float,
    *,
    drift_bpm: float = 0.0,
    phrase: int = PHRASE_BARS,
) -> list[SplicePoint]:
    """Predict every seam in ``plan`` and grade it.

    These are *predictions* made from structure alone — the builder has no audio. The
    renderer measures real transient drift and overwrites ``drift_ms`` / ``confidence`` in
    :class:`~mixstem.contracts.RenderResult`. Everything asserted here is therefore
    defensible without listening: phrase alignment, a vocal sounding into a muted-vocal
    block, contiguity, and known tempo drift. ``drift_ms`` stays 0.0 precisely because
    guessing it would put a fabricated number in front of a DJ.

    Grading, worst wins:

    * off-phrase seam → ``"warn"``; the 4-bar count the DJ is holding is broken here, but
      it is usually inherited from the record's own odd-length section rather than caused
      by MixStem
    * vocals sounding on the way in and muted on the way out → ``"warn"``; this is the
      "VOCAL TAIL AT SEAM · auto-fade applied" badge in mockup §5
    * tempo drift on the source → ``"warn"`` on every real cut
    * contiguous source spans → ``"good"``, marked as not a cut at all

    Nothing here ever returns ``"bad"``. Rose is the verdict that stops a render, and no
    structural check can earn it — only the renderer's measured transient drift can.

    Args:
        plan: The arrangement.
        seconds_per_bar: Output bar duration, for ``at_sec`` (a time in the OUTPUT file).
        drift_bpm: From the source beatgrid; > 0 downgrades every real cut.
        phrase: Phrase length in bars.

    Returns:
        One :class:`SplicePoint` per adjacent block pair, ascending by bar. A plan with
        fewer than two blocks has no seams and returns ``[]``.
    """
    rank: dict[SpliceConfidence, int] = {"good": 0, "warn": 1, "bad": 2}
    starts = plan.block_starts()
    splices: list[SplicePoint] = []

    for i in range(1, len(plan.blocks)):
        prev, nxt = plan.blocks[i - 1], plan.blocks[i]
        at_bar = starts[i]
        contiguous = _is_contiguous_source(prev, nxt)

        confidence: SpliceConfidence = "good"
        reason = "CONTINUOUS · no cut" if contiguous else "PHRASE-ALIGNED"

        def _worse(level: SpliceConfidence, text: str) -> None:
            nonlocal confidence, reason
            if rank[level] > rank[confidence]:
                confidence, reason = level, text

        if not contiguous:
            if at_bar % phrase != 0:
                _worse("warn", f"OFF-PHRASE · lands on bar {at_bar}")
            if prev.level("vocals") > 0.0 and nxt.level("vocals") <= 0.0:
                _worse("warn", "VOCAL TAIL AT SEAM · auto-fade applied")
            if drift_bpm > 0.0:
                _worse("warn", f"TEMPO DRIFT {drift_bpm:.1f} BPM · grid may slip")

        splices.append(
            SplicePoint(
                index=len(splices),
                from_block=prev.name,
                to_block=nxt.name,
                at_bar=at_bar,
                at_sec=bars_to_seconds(at_bar, seconds_per_bar),
                drift_ms=0.0,
                confidence=confidence,
                reason=reason,
            )
        )
    return splices


# ─────────────────────────────────────────────────────────────────────────────
# Timeline payload
# ─────────────────────────────────────────────────────────────────────────────


def timeline_json(
    plan: ArrangementPlan,
    *,
    splices: Iterable[SplicePoint] | None = None,
    custom_indices: Iterable[int] | None = None,
) -> dict[str, Any]:
    """The ARRANGE-screen payload (mockup §5), built on ``plan.to_timeline_json()``.

    The contract's version is authoritative for key names; this *adds* the few things the
    markup needs that pure structure does not carry, and renames nothing:

    * each block gains ``bars`` (alias of ``span_bars``), ``flex`` (the CSS flex weight —
      also ``span_bars``, because widths are bar counts and never pixels), ``caption``
      (``"32 bars · fade"``), ``fade_bars``, ``is_generated`` and ``is_custom`` (the last
      dash-outlines hand-built Custom Sections — the six lanes are already drawn by the
      contract's ``to_timeline_json`` with per-cell ``pitch``);
    * each lane cell gains ``flex`` and ``bars``;
    * each ruler tick gains ``flex`` and ``label`` (the bar number as drawn);
    * the top level gains ``duration_label`` (``"7:24"``), ``summary`` (the footer line),
      ``splices``, ``splice_count`` and ``problems`` from :func:`validate_plan`.

    Args:
        plan: The arrangement to draw.
        splices: Optional predicted seams. When omitted, ``splices`` is ``[]`` and the UI
            shows no splice list — better than showing a stale or invented one.
        custom_indices: Optional explicit block indices to mark ``is_custom``. Pass this from
            the builder right after an insert, when the exact custom block is known; omit it
            (the web path can't supply it) and each block is classified by
            :func:`is_custom_block` instead.
    """
    payload = plan.to_timeline_json()

    forced_custom = set(custom_indices) if custom_indices is not None else None

    for i, (blk_json, blk) in enumerate(zip(payload["blocks"], plan.blocks)):
        span = blk_json["span_bars"]
        blk_json["bars"] = span
        blk_json["flex"] = span
        blk_json["caption"] = format_bars_caption(blk)
        blk_json["fade_bars"] = fade_bars_for(blk)
        blk_json["is_generated"] = blk.is_generated
        blk_json["is_custom"] = (
            i in forced_custom if forced_custom is not None else is_custom_block(blk)
        )

    for lane in payload["lanes"]:
        for cell in lane["cells"]:
            cell["flex"] = cell["span_bars"]
            cell["bars"] = cell["span_bars"]

    for tick in payload["ruler"]:
        tick["flex"] = tick["span_bars"]
        tick["label"] = str(tick["bar"])

    splice_list = list(splices or [])
    payload["splices"] = [s.to_dict() for s in splice_list]
    payload["splice_count"] = len(splice_list)
    payload["duration_label"] = format_timecode(plan.estimated_seconds)
    payload["summary"] = plan_summary(plan)
    payload["problems"] = validate_plan(plan)
    return payload
