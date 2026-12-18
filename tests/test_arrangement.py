"""Tests for the arrangement layer — templates, builder, plan model.

The reference fixture is the record in the mockups: "No Diggity", 90 BPM, eight detected
sections (intro / V1 / C1 / V2 / C2 / bridge / C3 / outro). Wedding Extended against that
map must produce exactly the thirteen blocks drawn in mockup §5, totalling 192 bars. If
this file fails, the timeline in the UI no longer matches the approved design.

No audio is touched anywhere in here — the whole arrangement layer is pure data, which is
the property that makes it testable without fixtures.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mixstem.arrangement import builder as builder_mod
from mixstem.arrangement import model, templates
from mixstem.arrangement.builder import DefaultArrangementBuilder, build_arrangement
from mixstem.contracts import (
    STEM_NAMES,
    AnalysisResult,
    Beatgrid,
    Section,
    SectionMap,
    TrackInfo,
)

BPM = 90.0
SECONDS_PER_BAR = (60.0 / BPM) * 4  # 2.6667s at 90 BPM


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────


def make_beatgrid(bars: int = 96, *, bpm: float = BPM, drift: float = 0.0) -> Beatgrid:
    """A perfectly regular grid — every bar exactly ``60/bpm*4`` seconds after the last."""
    spb = (60.0 / bpm) * 4
    return Beatgrid(
        bpm=bpm,
        downbeat_sec=0.0,
        beat_times=[i * (60.0 / bpm) for i in range(bars * 4)],
        bars=[i * spb for i in range(bars)],
        confidence=0.9,
        drift_bpm=drift,
    )


def make_sections(layout: list[tuple[str, int]], grid: Beatgrid) -> SectionMap:
    """Build a contiguous section map from ``[(label, bars), ...]``."""
    sections = []
    cursor = 0
    for label, bars in layout:
        sections.append(
            Section(
                label=label,  # type: ignore[arg-type]
                start_bar=cursor,
                end_bar=cursor + bars,
                start_sec=grid.bar_time(cursor),
                end_sec=grid.bar_time(cursor + bars),
                confidence=0.8,
            )
        )
        cursor += bars
    return SectionMap(sections=sections)


#: The mockup's record: 8 sections, 96 bars of source.
NO_DIGGITY_LAYOUT: list[tuple[str, int]] = [
    ("intro", 8),
    ("verse", 16),
    ("chorus", 16),
    ("verse", 16),
    ("chorus", 16),
    ("bridge", 8),
    ("chorus", 16),
    ("outro", 8),
]


def make_analysis(
    layout: list[tuple[str, int]] | None = None,
    *,
    bpm: float = BPM,
    drift: float = 0.0,
    warnings: list | None = None,
) -> AnalysisResult:
    """An `AnalysisResult` for a synthetic record with the given section layout."""
    layout = NO_DIGGITY_LAYOUT if layout is None else layout
    total_bars = sum(bars for _, bars in layout) or 96
    grid = make_beatgrid(total_bars, bpm=bpm, drift=drift)
    return AnalysisResult(
        track=TrackInfo(
            path=Path("/Volumes/My Music Drive/No Diggity.mp3"),
            title="No Diggity",
            artist="Blackstreet",
            duration_sec=total_bars * ((60.0 / bpm) * 4),
            bpm=bpm,
            key="8A",
        ),
        beatgrid=grid,
        sections=make_sections(layout, grid),
        warnings=list(warnings or []),
    )


def block_shape(plan) -> list[tuple[str, str, int]]:
    """``[(name, source, bars), ...]`` — the readable form of a plan."""
    return [(b.name, b.source, b.length_bars) for b in plan.blocks]


# ─────────────────────────────────────────────────────────────────────────────
# Wedding Extended — the reference arrangement (mockup §5)
# ─────────────────────────────────────────────────────────────────────────────

EXPECTED_WEDDING = [
    ("Drums Intro", "generated", 16),
    ("Build", "generated", 8),
    ("Atmos", "generated", 8),
    ("Intro", "source", 8),
    ("Verse 1", "source", 16),
    ("Chorus 1", "source", 16),
    ("Verse 2", "source", 16),
    ("Chorus 2", "source", 16),
    ("Breakdown ×2", "generated", 16),
    ("Bridge", "source", 8),
    ("Chorus 3", "source", 16),
    ("Instr. Tail", "generated", 16),
    ("Drums Outro", "generated", 32),
]


def test_wedding_extended_matches_the_mockup_exactly():
    result = build_arrangement(make_analysis(), "Wedding Extended")
    plan = result.plan

    assert block_shape(plan) == EXPECTED_WEDDING
    assert plan.total_bars == 192
    assert plan.computed_total_bars == 192
    assert plan.template_name == "Wedding Extended"
    assert model.validate_plan(plan) == []
    assert not result.warnings, [w.message for w in result.warnings]


def test_wedding_extended_duration_comes_from_the_beatgrid():
    result = build_arrangement(make_analysis(), "Wedding Extended")
    assert result.plan.estimated_seconds == pytest.approx(192 * SECONDS_PER_BAR)
    # 192 bars at 90 BPM is 8:32 — the UI shows this before any render happens.
    assert model.format_timecode(result.plan.estimated_seconds) == "8:32"


def test_intro_and_outro_runways():
    plan = build_arrangement(make_analysis(), "Wedding Extended").plan
    assert plan.intro_bars() == 32  # drums intro + build + atmos
    assert plan.outro_bars() == 48  # instrumental tail + drums outro


def test_block_starts_match_the_mockup_ruler():
    plan = build_arrangement(make_analysis(), "Wedding Extended").plan
    assert plan.block_starts() == [0, 16, 24, 32, 40, 56, 72, 88, 104, 120, 128, 144, 160]


def test_stem_lanes_match_the_mockup():
    """Lane states, block by block, exactly as drawn in mockup §5."""
    plan = build_arrangement(make_analysis(), "Wedding Extended").plan
    lanes = {
        stem: [b.lane_state(stem) for b in plan.blocks] for stem in STEM_NAMES
    }
    assert lanes["drums"] == [
        "on", "on", "on", "on", "on", "on", "on", "on", "off", "on", "on", "on", "fade",
    ]
    assert lanes["bass"] == [
        "off", "on", "on", "on", "on", "on", "on", "on", "on", "on", "on", "on", "off",
    ]
    assert lanes["other"] == [
        "off", "off", "half", "on", "on", "on", "on", "on", "half", "on", "on", "on", "off",
    ]
    assert lanes["vocals"] == [
        "off", "off", "off", "on", "on", "on", "on", "on", "off", "on", "on", "off", "off",
    ]


def test_outro_fades_over_the_last_eight_bars():
    plan = build_arrangement(make_analysis(), "Wedding Extended").plan
    outro = plan.blocks[-1]
    assert outro.fade == "out"
    assert model.fade_bars_for(outro) == 8
    assert model.format_bars_caption(outro) == "32 bars · fade"


# ─────────────────────────────────────────────────────────────────────────────
# Phrase safety — the six-bar bridge from mockup §7
# ─────────────────────────────────────────────────────────────────────────────


SIX_BAR_BRIDGE_LAYOUT = [
    ("intro", 8),
    ("verse", 16),
    ("chorus", 16),
    ("verse", 16),
    ("chorus", 16),
    ("bridge", 6),  # ← the problem
    ("chorus", 16),
    ("outro", 8),
]


def test_six_bar_bridge_shortens_the_breakdown_instead_of_going_off_phrase():
    result = build_arrangement(make_analysis(SIX_BAR_BRIDGE_LAYOUT), "Wedding Extended")
    plan = result.plan

    breakdown = next(b for b in plan.blocks if b.name.startswith("Breakdown"))
    assert breakdown.length_bars == 12, "6-bar bridge ×2 = 12, not a stretched 16"
    assert model.is_phrase_aligned(breakdown.length_bars)

    warned = [w for w in result.warnings if w.code == "short_section"]
    assert warned, "the shortening must be explained, per mockup §7"
    assert "6 bars, not 8" in warned[0].message
    assert "12 bars" in warned[0].suggested_fallback
    assert warned[0].severity == "warn"  # explains, does not block


def test_six_bar_bridge_keeps_every_generated_seam_on_phrase():
    """The point of the shortening: nothing MixStem inserts pushes a seam off-phrase."""
    result = build_arrangement(make_analysis(SIX_BAR_BRIDGE_LAYOUT), "Wedding Extended")
    plan = result.plan
    starts = plan.block_starts()

    idx = next(i for i, b in enumerate(plan.blocks) if b.name.startswith("Breakdown"))
    assert starts[idx] % model.PHRASE_BARS == 0
    assert starts[idx + 1] % model.PHRASE_BARS == 0  # the bridge still starts on-phrase

    # Every block MixStem generated is a whole number of phrases.
    for blk in plan.blocks:
        if blk.is_generated:
            assert model.is_phrase_aligned(blk.length_bars), blk.name


def test_seven_bar_bridge_trebled_snaps_down_to_a_phrase():
    layout = [(lbl, 7 if lbl == "bridge" else bars) for lbl, bars in SIX_BAR_BRIDGE_LAYOUT]
    result = build_arrangement(
        make_analysis(layout), "Wedding Extended", {"breakdown_reps": 3}
    )
    breakdown = next(b for b in result.plan.blocks if b.name.startswith("Breakdown"))
    assert breakdown.length_bars == 20  # 7×3 = 21 → snapped down to 20
    assert any(w.code == "short_section" for w in result.warnings)


# ─────────────────────────────────────────────────────────────────────────────
# Graceful degradation
# ─────────────────────────────────────────────────────────────────────────────


def test_missing_bridge_skips_the_breakdown_without_crashing():
    layout = [
        ("intro", 8), ("verse", 16), ("chorus", 16),
        ("verse", 16), ("chorus", 16), ("outro", 8),
    ]
    result = build_arrangement(make_analysis(layout), "Wedding Extended")
    names = [b.name for b in result.plan.blocks]

    assert not any(n.startswith("Breakdown") for n in names)
    assert names == [
        "Drums Intro", "Build", "Atmos", "Intro", "Verse 1", "Chorus 1", "Verse 2",
        "Chorus 2", "Instr. Tail", "Drums Outro",
    ]
    warned = [w for w in result.warnings if w.code == "short_section"]
    assert warned and "no bridge" in warned[0].message
    assert not result.is_blocked
    assert model.validate_plan(result.plan) == []


def test_no_sections_passes_the_record_through_as_one_block():
    grid = make_beatgrid(96)
    analysis = AnalysisResult(
        track=TrackInfo(path=Path("/tmp/mystery.mp3"), duration_sec=96 * SECONDS_PER_BAR),
        beatgrid=grid,
        sections=SectionMap(sections=[]),
        warnings=[],
    )
    result = build_arrangement(analysis, "Wedding Extended")
    names = [b.name for b in result.plan.blocks]

    assert "Original" in names
    assert names[0] == "Drums Intro" and names[-1] == "Drums Outro"
    assert any(w.code == "low_confidence" for w in result.warnings)
    assert model.validate_plan(result.plan) == []


def test_no_beatgrid_at_all_is_an_error_not_a_crash():
    analysis = AnalysisResult(
        track=TrackInfo(path=Path("/tmp/broken.mp3"), duration_sec=0.0),
        beatgrid=Beatgrid(bpm=0.0, downbeat_sec=0.0),
        sections=SectionMap(sections=[]),
    )
    result = build_arrangement(analysis, "Wedding Extended")
    assert result.is_blocked
    assert result.plan.estimated_seconds == 0.0
    assert model.format_timecode(result.plan.estimated_seconds) == "0:00"


def test_tempo_drift_is_reported_once_and_downgrades_the_seams():
    analysis = make_analysis(drift=4.1)
    result = build_arrangement(analysis, "Wedding Extended")
    drift_warnings = [w for w in result.warnings if w.code == "tempo_drift"]
    assert len(drift_warnings) == 1
    assert "4.1" in drift_warnings[0].message
    assert all(s.confidence != "good" for s in result.splices if "CONTINUOUS" not in s.reason)


def test_tempo_drift_already_flagged_by_analysis_is_not_repeated():
    from mixstem.contracts import AnalysisWarning

    analysis = make_analysis(
        drift=4.1,
        warnings=[AnalysisWarning(code="tempo_drift", message="already said", severity="warn")],
    )
    result = build_arrangement(analysis, "Wedding Extended")
    assert not [w for w in result.warnings if w.code == "tempo_drift"]


# ─────────────────────────────────────────────────────────────────────────────
# Overrides (TUNE tier)
# ─────────────────────────────────────────────────────────────────────────────


def test_bar_count_overrides_are_applied():
    result = build_arrangement(
        make_analysis(),
        "Wedding Extended",
        {"drums_intro_bars": 32, "drums_outro_bars": 64, "breakdown_reps": 3},
    )
    shape = dict((b.name, b.length_bars) for b in result.plan.blocks)
    assert shape["Drums Intro"] == 32
    assert shape["Drums Outro"] == 64
    assert shape["Breakdown ×3"] == 24  # 8-bar bridge, three passes
    assert result.plan.total_bars == 192 + 16 + 32 + 8


def test_zero_bars_removes_a_block():
    result = build_arrangement(make_analysis(), "Wedding Extended", {"drums_outro_bars": 0})
    assert not any(b.name == "Drums Outro" for b in result.plan.blocks)
    assert any("0 bars" in n for n in result.notes)


def test_off_phrase_override_is_snapped_and_noted():
    result = build_arrangement(make_analysis(), "Wedding Extended", {"drums_intro_bars": 15})
    intro = result.plan.blocks[0]
    assert intro.length_bars == 12
    assert any("Snapped" in n for n in result.notes)


def test_unknown_override_keys_are_ignored_not_fatal():
    result = build_arrangement(
        make_analysis(), "Wedding Extended", {"drums_intro_bars": 32, "warp_factor": 9}
    )
    assert result.plan.blocks[0].length_bars == 32
    assert result.ignored_overrides == ["warp_factor"]


def test_overrides_are_clamped_to_their_spec_range():
    result = build_arrangement(
        make_analysis(), "Wedding Extended", {"crossfade_ms": 5000, "drums_intro_bars": -4}
    )
    assert result.crossfade_ms == 120  # PARAM_SPECS maximum
    assert result.plan.blocks[0].name != "Drums Intro"  # clamped to 0 → block dropped


def test_non_numeric_override_is_ignored():
    result = build_arrangement(
        make_analysis(), "Wedding Extended", {"drums_intro_bars": "lots"}
    )
    assert result.plan.blocks[0].length_bars == 16


def test_unknown_template_falls_back_to_the_default_with_a_note():
    result = build_arrangement(make_analysis(), "Deleted Preset")
    assert result.plan.template_name == "Wedding Extended"
    assert any("Deleted Preset" in n for n in result.notes)


# ─────────────────────────────────────────────────────────────────────────────
# The other three presets
# ─────────────────────────────────────────────────────────────────────────────


def test_intro_only_leaves_the_record_ending_alone():
    result = build_arrangement(make_analysis(), "Intro Only")
    shape = block_shape(result.plan)
    assert shape[0] == ("Drums Intro", "generated", 16)
    assert shape[-1] == ("Outro", "source", 8), "the record's own outro must survive"
    assert not any(b.is_generated for b in result.plan.blocks[1:])
    assert result.plan.total_bars == 16 + 104  # 16 generated + every source bar
    assert result.plan.outro_bars() == 0


def test_open_format_has_no_breakdown_and_a_short_outro():
    result = build_arrangement(make_analysis(), "Open Format")
    names = [b.name for b in result.plan.blocks]
    assert not any(n.startswith("Breakdown") for n in names)
    assert not any(n.startswith("Instr") for n in names)
    assert names[-1] == "Drums Outro"
    assert result.plan.blocks[-1].length_bars == 16
    assert result.plan.intro_bars() == 24  # 16 drums + 8 build


def test_club_extended_doubles_the_breakdown_and_repeats_the_drop():
    result = build_arrangement(make_analysis(), "Club Extended")
    shape = dict((b.name, b.length_bars) for b in result.plan.blocks)
    assert shape["Drums Intro"] == 32
    assert shape["Breakdown ×4"] == 32  # 8-bar bridge, four passes
    assert shape["Chorus (drop repeat)"] == 16
    assert result.plan.total_bars > build_arrangement(
        make_analysis(), "Wedding Extended"
    ).plan.total_bars


# ─────────────────────────────────────────────────────────────────────────────
# Splice points
# ─────────────────────────────────────────────────────────────────────────────


def test_splice_count_and_positions():
    result = build_arrangement(make_analysis(), "Wedding Extended")
    assert len(result.splices) == 12  # 13 blocks, 12 seams — mockup §5 says 12

    by_label = {f"{s.from_block} → {s.to_block}": s for s in result.splices}
    atmos = by_label["Atmos → Intro"]
    assert atmos.at_bar == 32
    assert atmos.at_sec == pytest.approx(32 * SECONDS_PER_BAR)
    assert atmos.confidence == "good"

    tail = by_label["Instr. Tail → Drums Outro"]
    assert tail.at_bar == 160
    assert tail.confidence == "good"


def test_vocal_tail_seam_is_flagged():
    result = build_arrangement(make_analysis(), "Wedding Extended")
    seam = next(s for s in result.splices if s.to_block == "Breakdown ×2")
    assert seam.confidence == "warn"
    assert "VOCAL TAIL" in seam.reason


def test_contiguous_source_seams_are_not_called_cuts():
    result = build_arrangement(make_analysis(), "Wedding Extended")
    seam = next(
        s for s in result.splices if s.from_block == "Verse 1" and s.to_block == "Chorus 1"
    )
    assert seam.confidence == "good"
    assert seam.reason == "CONTINUOUS · no cut"


def test_off_phrase_seam_warns_but_never_blocks():
    """An odd-length section inherited from the record warns; it must not grade "bad".

    Rose is the verdict that stops a render, and only the renderer's measured drift can
    earn it — a structural prediction never should.
    """
    result = build_arrangement(make_analysis(SIX_BAR_BRIDGE_LAYOUT), "Wedding Extended")
    off_phrase = [s for s in result.splices if "OFF-PHRASE" in s.reason]
    assert off_phrase, "the 6-bar bridge shifts everything after it off the 4-bar count"
    assert all(s.confidence == "warn" for s in off_phrase)
    assert all(s.confidence != "bad" for s in result.splices)


def test_contiguous_source_seam_after_an_odd_section_is_still_not_a_cut():
    layout = [("intro", 6), ("verse", 16), ("chorus", 16), ("outro", 8)]
    result = build_arrangement(make_analysis(layout), "Intro Only")
    seam = next(s for s in result.splices if s.from_block == "Drums Intro")
    assert seam.at_bar == 16 and seam.confidence == "good"
    nxt = next(s for s in result.splices if s.from_block == "Intro")
    assert nxt.reason == "CONTINUOUS · no cut"


# ─────────────────────────────────────────────────────────────────────────────
# Timeline payload
# ─────────────────────────────────────────────────────────────────────────────


def test_timeline_json_shape():
    result = build_arrangement(make_analysis(), "Wedding Extended")
    tl = model.timeline_json(result.plan, splices=result.splices)

    assert tl["total_bars"] == 192
    assert len(tl["blocks"]) == 13
    assert len(tl["ruler"]) == 13
    assert [lane["stem"] for lane in tl["lanes"]] == list(STEM_NAMES)
    assert all(len(lane["cells"]) == 13 for lane in tl["lanes"])

    first = tl["blocks"][0]
    assert first["name"] == "Drums Intro"
    assert first["bars"] == first["flex"] == first["span_bars"] == 16
    assert first["source"] == "generated" and first["is_generated"] is True
    assert first["caption"] == "16 bars"

    last = tl["blocks"][-1]
    assert last["fade"] == "out" and last["fade_bars"] == 8

    drums = tl["lanes"][0]
    assert drums["cells"][0]["state"] == "on"
    assert drums["cells"][-1]["state"] == "fade"
    assert drums["cells"][0]["flex"] == 16

    assert tl["splice_count"] == 12
    assert tl["duration_label"] == "8:32"
    assert tl["problems"] == []
    assert tl["summary"] == "192 bars · 8:32 · 32 in / 48 out"


def test_timeline_json_is_json_safe():
    import json

    result = build_arrangement(make_analysis(), "Wedding Extended")
    text = json.dumps(model.timeline_json(result.plan, splices=result.splices))
    assert "NaN" not in text and "Infinity" not in text


def test_build_result_to_dict_is_json_safe():
    import json

    payload = build_arrangement(make_analysis(), "Wedding Extended").to_dict()
    json.dumps(payload)
    assert set(payload) >= {
        "plan", "timeline", "splices", "warnings", "template", "crossfade_ms",
        "loop_variation", "notes", "problems",
    }


# ─────────────────────────────────────────────────────────────────────────────
# Templates as data
# ─────────────────────────────────────────────────────────────────────────────


def test_builtin_presets_in_card_order():
    names = [t.name for t in templates.list_templates()]
    assert names == [
        "Wedding Extended",
        "Club Extended",
        "Open Format",
        "Intro Only",
        "Quick Hit",
        "Short Edit",
        "Intro-Outro",
    ]
    assert templates.BUILTIN_TEMPLATES["Wedding Extended"].is_default
    assert templates.BUILTIN_TEMPLATES["Wedding Extended"].shape == "16 in · 32 out"
    assert templates.BUILTIN_TEMPLATES["Intro Only"].shape == "16 in · 0 out"


def test_intro_outro_leaves_the_song_untouched():
    """The everyday DJ edit: 8-bar drum top + the FULL record in order + 8-bar drum tail.
    Every source section survives, nothing is dropped or reordered."""
    analysis = make_analysis()  # intro V1 C1 V2 C2 bridge C3 outro
    plan = build_arrangement(analysis, "Intro-Outro").plan
    generated = [b for b in plan.blocks if b.is_generated]
    source = [b for b in plan.blocks if not b.is_generated]
    # Four generated blocks — the drums→melody runways, two at each end; outro fades.
    assert [b.name for b in generated] == [
        "Drums Intro", "Hook Intro", "Hook Outro", "Drums Outro"
    ]
    assert plan.blocks[0].name == "Drums Intro" and plan.blocks[-1].name == "Drums Outro"
    assert plan.blocks[-1].fade == "out"
    # Every source section is present, in record order (src_start_bar strictly increasing).
    assert len(source) == len(analysis.sections.sections)
    starts = [b.src_start_bar for b in source]
    assert starts == sorted(starts)


def test_short_edit_drops_second_verse_and_bridge_keeping_order():
    """Radio edit: verse 1 survives, verse 2 and the bridge are dropped, everything else
    stays in record order. This is the per-occurrence drop skip_labels cannot do."""
    analysis = make_analysis()  # two verses, one bridge, three choruses
    result = build_arrangement(analysis, "Short Edit")
    body = [b for b in result.plan.blocks if not b.is_generated]
    labels = [b.name for b in body]
    assert "Verse 1" in labels
    assert "Verse 2" not in labels  # the reprise verse is gone
    assert not any(b.name == "Bridge" for b in body)  # bridge dropped
    assert sum(1 for b in body if b.name.startswith("Chorus")) == 3  # all choruses kept
    # In order.
    starts = [b.src_start_bar for b in body]
    assert starts == sorted(starts)


def test_skip_occurrences_keeps_first_drops_named_occurrence():
    """The engine primitive Short Edit relies on: (label, n) drops only the n-th occurrence,
    where skip_labels would take every occurrence."""
    from mixstem.arrangement.templates import (
        SourcePassthrough,
        Template,
        directive_from_dict,
    )

    analysis = make_analysis()  # intro V1 C1 V2 C2 bridge C3 outro
    only_second_verse = Template(
        name="drop-v2",
        description="test",
        params={},
        directives=(SourcePassthrough(upto="end", skip_occurrences=(("verse", 2),)),),
    )
    blocks = build_arrangement(analysis, only_second_verse).plan.blocks
    verses = [b for b in blocks if b.name.startswith("Verse")]
    assert [b.name for b in verses] == ["Verse 1"]  # only the second verse is gone

    # And the field survives a JSON directive round-trip (user-preset persistence path).
    d = only_second_verse.directives[0].to_dict()
    restored = directive_from_dict(d)
    assert restored.skip_occurrences == (("verse", 2),)


def test_quick_hit_reorders_hook_before_verse():
    """The Quick Hit preset cuts to the hook: a chorus block precedes the verse, which
    SourcePassthrough (record order) cannot express — proves the pick-based reordering."""
    analysis = make_analysis()  # NO_DIGGITY_LAYOUT: intro V1 C1 V2 C2 bridge C3 outro
    plan = build_arrangement(analysis, "Quick Hit").plan
    names = [b.name for b in plan.blocks]
    # Drums → melody build at each end; the hook still reorders before the verse in between.
    assert names == [
        "Drums Intro", "Hook Intro", "Hook", "Verse", "Hook 2", "Hook Outro", "Drums Outro"
    ]
    hook = next(b for b in plan.blocks if b.name == "Hook")
    verse = next(b for b in plan.blocks if b.name == "Verse")
    # The hook is lifted from a later point in the record than the verse it now precedes.
    assert hook.src_start_bar > verse.src_start_bar
    # Intro/outro are generated drum loops; the body carries real source audio.
    assert plan.blocks[0].is_generated and plan.blocks[-1].fade == "out"


def test_source_repeat_clamps_a_mis_detected_section_and_notes_it():
    """A pathologically long section (a mis-detected chorus) must not balloon the render.

    Regression for the 8-minute Quick Hit: the section detector once labelled a chorus as
    76 bars, and both Quick Hit SourceRepeat hooks adopted it in full, so a 2:26 edit
    rendered at 8:04. The directive now caps at 32 bars per repeat and says so in the notes.
    A normal 16-bar section is left exactly as it was — the deliberate "play the hook in
    full" intent is preserved for real hooks.
    """
    # A record whose (only) chorus is mis-detected as 76 bars — the failure input.
    pathological = make_analysis(
        [("intro", 8), ("verse", 16), ("chorus", 76), ("outro", 8)]
    )
    result = build_arrangement(pathological, "Quick Hit")
    # Every hook block that lifted the 76-bar chorus is clamped to the 32-bar cap (reps=1).
    hook_repeats = [b for b in result.plan.blocks if b.name in ("Hook", "Hook 2")]
    assert hook_repeats, "expected the Quick Hit SourceRepeat hooks in the plan"
    assert all(b.length_bars == 32 for b in hook_repeats)
    # The clamp is visible, not silent.
    assert any(n.startswith("clamped_section:") for n in result.notes)
    assert any("76 bars" in n and "32" in n for n in result.notes)

    # A well-detected 16-bar chorus is untouched: renders 16 bars, and no clamp note fires.
    normal = make_analysis([("intro", 8), ("verse", 16), ("chorus", 16), ("outro", 8)])
    normal_result = build_arrangement(normal, "Quick Hit")
    normal_hooks = [
        b for b in normal_result.plan.blocks if b.name in ("Hook", "Hook 2")
    ]
    assert normal_hooks and all(b.length_bars == 16 for b in normal_hooks)
    assert not any(n.startswith("clamped_section:") for n in normal_result.notes)
    # Sanity: the pathological plan is bounded, not ballooned.
    assert result.plan.total_bars < 200


def test_source_repeat_max_bars_round_trips_through_json():
    """The new cap survives the preset save/load path."""
    directive = templates.SourceRepeat("Hook", section="chorus", reps=1, max_bars=32)
    revived = templates.directive_from_dict(directive.to_dict())
    assert revived == directive
    assert revived.max_bars == 32


def test_template_round_trips_through_json():
    import json

    original = templates.get_template("Wedding Extended")
    revived = templates.template_from_dict(json.loads(json.dumps(original.to_dict())))
    assert revived.directives == original.directives
    assert revived.params == original.params


def test_saved_preset_round_trips_through_the_db_row_shape():
    tuned = templates.get_template("Wedding Extended").with_params(
        {"drums_intro_bars": 32}, name="Danny's Long Intro"
    )
    row = templates.saved_row_payload(tuned)
    assert row["based_on"] == "Wedding Extended"

    revived = templates.template_from_saved_row(
        {"name": row["name"], "based_on": row["based_on"], "params": row["params"]}
    )
    assert revived.param("drums_intro_bars") == 32
    assert revived.directives == tuned.directives

    try:
        templates.register_template(revived)
        assert templates.get_template("Danny's Long Intro").param("drums_intro_bars") == 32
        plan = build_arrangement(make_analysis(), "Danny's Long Intro").plan
        assert plan.blocks[0].length_bars == 32
        assert plan.template_name == "Danny's Long Intro"
    finally:
        templates.unregister_template("Danny's Long Intro")


def test_flat_params_row_falls_back_to_the_base_directives():
    revived = templates.template_from_saved_row(
        {
            "name": "Numbers Only",
            "based_on": "Open Format",
            "params": {"drums_intro_bars": 8},
        }
    )
    assert revived.param("drums_intro_bars") == 8
    assert revived.directives == templates.get_template("Open Format").directives


def test_user_preset_cannot_shadow_a_builtin():
    clash = templates.get_template("Open Format").with_params({}, name="Wedding Extended")
    with pytest.raises(ValueError):
        templates.register_template(clash)


def test_templates_are_immutable():
    tpl = templates.get_template("Wedding Extended")
    with pytest.raises(Exception):
        tpl.name = "nope"  # type: ignore[misc]
    tuned = tpl.with_params({"drums_intro_bars": 64})
    assert tpl.param("drums_intro_bars") == 16, "the shared preset must not be mutated"
    assert tuned.param("drums_intro_bars") == 64


def test_texture_levels_are_fresh_objects():
    a = templates.texture_levels("drums")
    b = templates.texture_levels("drums")
    a["drums"] = 0.0
    assert b["drums"] == 1.0
    assert set(a) == set(STEM_NAMES)


def test_unknown_texture_raises():
    with pytest.raises(ValueError):
        templates.texture_levels("kazoo")  # type: ignore[arg-type]


def test_unknown_directive_kind_raises():
    with pytest.raises(ValueError):
        templates.directive_from_dict({"kind": "teleport"})


# ─────────────────────────────────────────────────────────────────────────────
# model helpers
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "bars,mode,expected",
    [(15, "down", 12), (15, "up", 16), (15, "nearest", 16), (0, "down", 0), (-4, "down", 0)],
)
def test_snap_to_phrase(bars, mode, expected):
    assert model.snap_to_phrase(bars, mode=mode) == expected


def test_snap_to_phrase_rejects_bad_input():
    with pytest.raises(ValueError):
        model.snap_to_phrase(8, phrase=0)
    with pytest.raises(ValueError):
        model.snap_to_phrase(8, mode="sideways")


@pytest.mark.parametrize(
    "seconds,decimals,expected",
    [(444.0, 0, "7:24"), (277.3, 2, "4:37.30"), (0.0, 0, "0:00"), (None, 0, "—"),
     (float("nan"), 0, "—"), (59.6, 0, "1:00")],
)
def test_format_timecode(seconds, decimals, expected):
    assert model.format_timecode(seconds, decimals=decimals) == expected


def test_bars_to_seconds_is_zero_safe():
    assert model.bars_to_seconds(16, 0.0) == 0.0
    assert model.seconds_to_bars(100.0, 0.0) == 0
    assert model.bars_to_seconds(16, 2.5) == 40.0


def test_block_at_bar():
    plan = build_arrangement(make_analysis(), "Wedding Extended").plan
    assert model.block_at_bar(plan, 0)[1].name == "Drums Intro"
    assert model.block_at_bar(plan, 104)[1].name == "Breakdown ×2"
    assert model.block_at_bar(plan, 191)[1].name == "Drums Outro"
    assert model.block_at_bar(plan, 192) is None


def test_validate_plan_catches_desynced_totals():
    plan = build_arrangement(make_analysis(), "Wedding Extended").plan
    plan.total_bars = 999
    problems = model.validate_plan(plan)
    assert problems and "disagrees" in problems[0]


def test_attach_loop_candidate_only_touches_real_loops():
    from mixstem.contracts import LoopCandidate

    result = build_arrangement(make_analysis(), "Wedding Extended")
    plan = result.plan
    candidate = LoopCandidate(start_bar=24, length_bars=4, cleanliness=0.9, rms=0.3)
    touched = model.attach_loop_candidate(plan, candidate)

    # Drums Intro, Build, Atmos, Drums Outro — but not the source-derived generated blocks.
    assert touched == 4
    by_name = {b.name: b for b in plan.blocks}
    assert by_name["Drums Intro"].loop_from is candidate
    assert by_name["Drums Outro"].loop_from is candidate
    assert by_name["Breakdown ×2"].loop_from is None
    assert by_name["Instr. Tail"].loop_from is None
    assert by_name["Verse 1"].loop_from is None


def test_builder_instance_is_reusable_across_tracks():
    """One builder serves the whole queue — no warning leakage between tracks."""
    b = DefaultArrangementBuilder()
    first = b.build_detailed(make_analysis(SIX_BAR_BRIDGE_LAYOUT), "Wedding Extended")
    second = b.build_detailed(make_analysis(), "Wedding Extended")
    assert first.warnings and not second.warnings


def test_builder_satisfies_the_protocol():
    from mixstem.contracts import ArrangementBuilder

    assert isinstance(DefaultArrangementBuilder(), ArrangementBuilder)
    plan = DefaultArrangementBuilder().build(make_analysis(), "Wedding Extended")
    assert plan.total_bars == 192


def test_hook_runway_builds_drums_then_melody_at_each_end():
    """The Quick Hit hook runway: 8 mixable drum bars, then the hook's instrumental (vocals
    muted, sourced from a chorus) before the track — mirrored into the outro."""
    analysis = make_analysis()
    plan = build_arrangement(analysis, "Quick Hit").plan
    intro_hook = next(b for b in plan.blocks if b.name == "Hook Intro")
    outro_hook = next(b for b in plan.blocks if b.name == "Hook Outro")
    # Vocals muted, the rest of the beat present — the "melody from the beat".
    assert intro_hook.stem_levels["vocals"] == 0.0
    assert intro_hook.stem_levels["drums"] > 0.0 and intro_hook.stem_levels["other"] > 0.0
    # Sourced from a real chorus, and coral (generated) on the timeline.
    assert intro_hook.src_start_bar is not None and intro_hook.is_generated
    # Intro hook = first chorus, outro hook = last chorus.
    assert outro_hook.src_start_bar >= intro_hook.src_start_bar


def test_hook_intro_bars_zero_is_drums_only():
    """The runway is opt-out per preset: 0 bars falls back to the classic drums-only intro."""
    analysis = make_analysis()
    plan = build_arrangement(
        analysis, "Quick Hit", {"hook_intro_bars": 0, "hook_outro_bars": 0}
    ).plan
    names = [b.name for b in plan.blocks]
    assert "Hook Intro" not in names and "Hook Outro" not in names
    assert names[0] == "Drums Intro" and names[-1] == "Drums Outro"


def test_hook_runway_degrades_softly_without_a_chorus():
    """No chorus to lift → the hook runway vanishes, the drums runway stands alone, and NO
    warning banner fires (soft=True emits a note, since the drums already cover the space)."""
    analysis = make_analysis(
        layout=[("intro", 8), ("verse", 16), ("verse", 16), ("outro", 8)]
    )
    result = build_arrangement(analysis, "Intro-Outro")
    names = [b.name for b in result.plan.blocks]
    assert "Hook Intro" not in names and "Hook Outro" not in names
    assert names[0] == "Drums Intro" and names[-1] == "Drums Outro"
    assert not any(w.code == "short_section" for w in result.warnings)
