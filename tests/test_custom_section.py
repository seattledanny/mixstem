"""Tests for the Custom Section Builder's arrangement-layer surface.

The panel (mockup §2–§5) lets a DJ hand-build a section from a track's six stems: a source
region, a length in bars, and a per-stem ``{on, level_db, pitch_st}`` map plus a whole-section
pitch nudge. This file covers the *arrangement* half of that — no audio — proving:

* a :class:`CustomSectionSpec` resolves to a ``Block`` with the right stem levels, per-stem
  pitch, whole-section pitch and a phrase-snapped length;
* the :class:`CustomSection` *directive* round-trips through JSON (nested per-stem map restored
  to a hashable form, exactly as ``skip_occurrences`` is) and resolves against a record;
* inserting a custom block into a live plan lands at the requested index, grows ``total_bars``,
  and re-derives the seam list;
* the timeline payload dash-outlines the custom block (``is_custom``) and draws all six lanes;
* the whole path degrades gracefully to the four legacy stems.

No audio is touched — the arrangement layer is pure data, which is what makes this testable
without fixtures.
"""

from __future__ import annotations

import json

import pytest

from mixstem.arrangement import builder as B
from mixstem.arrangement import model, templates as T
from mixstem.arrangement.templates import CustomSection, Template, directive_from_dict
from mixstem.contracts import (
    STEM_NAMES,
    Block,
    CustomSectionSpec,
    StemLayer,
    db_to_gain,
)

# Reuse the mockup fixture ("No Diggity", 90 BPM, 8 sections) from the arrangement tests.
from tests.test_arrangement import (  # noqa: E402
    NO_DIGGITY_LAYOUT,
    SECONDS_PER_BAR,
    make_analysis,
)

# Section starts in NO_DIGGITY_LAYOUT: intro@0 V1@8 C1@24 V2@40 C2@56 bridge@72 C3@80 outro@96
LAST_CHORUS_START = 80


# ─────────────────────────────────────────────────────────────────────────────
# spec → block mapping
# ─────────────────────────────────────────────────────────────────────────────


def _screwed_spec(*, length_bars: int = 16, src_start_bar: int = 40) -> CustomSectionSpec:
    """Chorus with vocals down −6 dB and −5 st, kick + bass full, a −2 st whole-section nudge."""
    return CustomSectionSpec(
        name="Chorus (screwed)",
        length_bars=length_bars,
        src_start_bar=src_start_bar,
        source_label="chorus",
        layers={
            "drums": StemLayer(on=True, level_db=0.0),
            "bass": StemLayer(on=True, level_db=0.0),
            "vocals": StemLayer(on=True, level_db=-6.0, pitch_st=-5.0),
        },
        section_pitch_st=-2.0,
    )


def test_spec_to_block_maps_levels_pitch_and_length():
    block = _screwed_spec().to_block()

    assert block.source == "generated"
    assert block.src_start_bar == 40
    assert block.length_bars == 16

    # Kept stems carry their dB→linear gain; off stems are muted; the extra stems back-fill.
    assert block.level("drums") == pytest.approx(1.0)
    assert block.level("bass") == pytest.approx(1.0)
    assert block.level("vocals") == pytest.approx(db_to_gain(-6.0))
    assert block.level("other") == 0.0
    assert block.level("guitar") == 0.0  # back-filled off, never a hole
    assert block.level("piano") == 0.0

    # Per-stem pitch is separate from the whole-section nudge until the renderer sums them.
    assert block.pitch("vocals") == pytest.approx(-5.0)
    assert block.section_pitch == pytest.approx(-2.0)
    assert block.effective_pitch("vocals") == pytest.approx(-7.0)
    assert block.effective_pitch("drums") == pytest.approx(-2.0)  # section nudge only

    # Every one of the six lanes is present (contract back-fill), so the timeline never holes.
    assert set(block.stem_levels) == set(STEM_NAMES)
    assert set(block.stem_pitch) == set(STEM_NAMES)


def test_custom_section_block_snaps_length_to_a_phrase():
    block, notes = B.custom_section_block(_screwed_spec(length_bars=15))
    assert block.length_bars == 12  # 15 → snapped down to a 4-bar phrase
    assert any("Snapped" in n and "12 bars" in n for n in notes)
    # A phrase-aligned length is passed through untouched, with no note.
    block2, notes2 = B.custom_section_block(_screwed_spec(length_bars=16))
    assert block2.length_bars == 16
    assert notes2 == []


# ─────────────────────────────────────────────────────────────────────────────
# CustomSection directive — serialisation + hashability
# ─────────────────────────────────────────────────────────────────────────────


def _screwed_directive() -> CustomSection:
    return CustomSection(
        name="Chorus (screwed)",
        length_bars=16,
        src_start_bar=None,
        section="chorus",
        which="last",
        layers=(
            ("drums", True, 0.0, 0.0),
            ("bass", True, 0.0, 0.0),
            ("vocals", True, -6.0, -5.0),
        ),
        section_pitch_st=-2.0,
    )


def test_custom_section_directive_round_trips_through_json():
    d = _screwed_directive()
    restored = directive_from_dict(json.loads(json.dumps(d.to_dict())))
    assert restored == d
    # Hashable — a frozen directive lives inside a shared, hashed Template (the trap the
    # tuple-of-pairs form avoids, exactly like skip_occurrences).
    assert hash(restored) == hash(d)
    assert isinstance(restored.layers, tuple)


def test_custom_section_layers_restore_in_canonical_order():
    # Author out of canonical order; to_dict/from_dict must normalise so equality holds.
    d = CustomSection(
        name="X",
        length_bars=8,
        layers=(("vocals", True, -6.0, -5.0), ("drums", True, 0.0, 0.0)),
    )
    restored = directive_from_dict(d.to_dict())
    assert [row[0] for row in restored.layers] == ["drums", "vocals"]


def test_custom_section_survives_a_full_template_round_trip():
    tpl = Template(
        name="Screwed Preset",
        description="test",
        params={},
        directives=(_screwed_directive(),),
    )
    revived = T.template_from_dict(json.loads(json.dumps(tpl.to_dict())))
    assert revived.directives == tpl.directives


def test_from_spec_preserves_pinned_start_and_layers():
    spec = _screwed_spec(src_start_bar=88)
    d = CustomSection.from_spec(spec, section="chorus", which="last")
    assert d.src_start_bar == 88
    assert d.section == "chorus"
    # Round-trips back to an equivalent spec block.
    block = d.to_spec(src_start_bar=88, length_bars=16).to_block()
    assert block.level("vocals") == pytest.approx(db_to_gain(-6.0))
    assert block.pitch("vocals") == pytest.approx(-5.0)
    assert block.section_pitch == pytest.approx(-2.0)


# ─────────────────────────────────────────────────────────────────────────────
# Directive resolution against a record (generalises InstrumentalOf)
# ─────────────────────────────────────────────────────────────────────────────


def test_custom_section_directive_resolves_section_label():
    analysis = make_analysis()
    tpl = Template(
        name="Just A Screwed Chorus",
        description="test",
        params={},
        directives=(_screwed_directive(),),  # section="chorus", which="last"
    )
    plan = B.build_arrangement(analysis, tpl).plan
    assert len(plan.blocks) == 1
    block = plan.blocks[0]
    assert block.name == "Chorus (screwed)"
    assert block.src_start_bar == LAST_CHORUS_START  # last chorus
    assert block.length_bars == 16
    assert block.pitch("vocals") == pytest.approx(-5.0)
    assert model.is_custom_block(block)


def test_custom_section_directive_honours_a_pinned_start_over_label():
    analysis = make_analysis()
    d = CustomSection(
        name="Bar-precise",
        length_bars=8,
        src_start_bar=56,  # pinned; wins over the label
        section="chorus",
        which="last",
        layers=(("drums", True, 0.0, 0.0), ("vocals", True, -3.0, 0.0)),
    )
    plan = B.build_arrangement(
        analysis, Template(name="P", description="", params={}, directives=(d,))
    ).plan
    assert plan.blocks[0].src_start_bar == 56


def test_custom_section_directive_degrades_when_section_absent():
    # A layout with no bridge — the named region cannot be found.
    layout = [(lbl, bars) for lbl, bars in NO_DIGGITY_LAYOUT if lbl != "bridge"]
    d = CustomSection(
        name="Screwed Bridge",
        length_bars=8,
        section="bridge",
        which="last",
        layers=(("bass", True, 0.0, 0.0),),
    )
    result = B.build_arrangement(
        make_analysis(layout), Template(name="P", description="", params={}, directives=(d,))
    )
    assert result.plan.blocks == []  # skipped, not crashed
    assert any(w.code == "short_section" for w in result.warnings)
    assert not result.is_blocked


def test_custom_section_directive_snaps_off_phrase_length():
    d = CustomSection(
        name="Odd", length_bars=14, src_start_bar=24, layers=(("drums", True, 0.0, 0.0),)
    )
    result = B.build_arrangement(
        make_analysis(), Template(name="P", description="", params={}, directives=(d,))
    )
    assert result.plan.blocks[0].length_bars == 12
    assert any("Snapped" in n for n in result.notes)


# ─────────────────────────────────────────────────────────────────────────────
# Insert into a live plan
# ─────────────────────────────────────────────────────────────────────────────


def test_insert_lands_at_index_and_updates_total_bars():
    plan = B.build_arrangement(make_analysis(), "Wedding Extended").plan
    original_blocks = len(plan.blocks)
    original_bars = plan.total_bars

    block = _screwed_spec(length_bars=16).to_block()
    result = B.insert_block(plan, block, 4, seconds_per_bar=SECONDS_PER_BAR)

    assert result.index == 4
    assert result.plan.blocks[4] is block
    assert len(result.plan.blocks) == original_blocks + 1
    assert result.plan.total_bars == original_bars + 16
    # Stored total stays in sync with the block list (build_plan invariant).
    assert result.plan.total_bars == result.plan.computed_total_bars
    assert model.validate_plan(result.plan) == []
    # Seams re-derived across the new block list: one per adjacent pair.
    assert len(result.splices) == len(result.plan.blocks) - 1
    # The estimate grew with the bars.
    assert result.plan.estimated_seconds == pytest.approx(
        result.plan.total_bars * SECONDS_PER_BAR
    )


def test_insert_does_not_mutate_the_original_plan():
    plan = B.build_arrangement(make_analysis(), "Wedding Extended").plan
    before = len(plan.blocks)
    B.insert_block(plan, _screwed_spec().to_block(), 2, seconds_per_bar=SECONDS_PER_BAR)
    assert len(plan.blocks) == before  # caller's plan untouched


def test_insert_index_is_clamped_not_fatal():
    plan = B.build_arrangement(make_analysis(), "Wedding Extended").plan
    n = len(plan.blocks)
    result = B.insert_block(plan, _screwed_spec().to_block(), 999, seconds_per_bar=SECONDS_PER_BAR)
    assert result.index == n  # appended at the end
    assert result.plan.blocks[-1].name == "Chorus (screwed)"
    assert any("clamped" in note for note in result.notes)


def test_insert_defaults_seconds_per_bar_to_the_plan_scale():
    plan = B.build_arrangement(make_analysis(), "Wedding Extended").plan
    spb = plan.seconds_per_bar()
    result = B.insert_block(plan, _screwed_spec().to_block(), 0)  # no seconds_per_bar given
    assert result.plan.estimated_seconds == pytest.approx(result.plan.total_bars * spb)


def test_insert_custom_section_is_one_call_from_the_spec():
    plan = B.build_arrangement(make_analysis(), "Wedding Extended").plan
    result = B.insert_custom_section(
        plan, _screwed_spec(length_bars=15), 3, seconds_per_bar=SECONDS_PER_BAR
    )
    # Length snapped by custom_section_block on the way in, and the note is surfaced.
    assert result.plan.blocks[3].length_bars == 12
    assert any("Snapped" in n for n in result.notes)
    assert result.plan.total_bars == B.build_arrangement(
        make_analysis(), "Wedding Extended"
    ).plan.total_bars + 12


# ─────────────────────────────────────────────────────────────────────────────
# Timeline serialisation — six lanes + custom marking
# ─────────────────────────────────────────────────────────────────────────────


def test_timeline_marks_the_custom_block_and_draws_six_lanes():
    plan = B.build_arrangement(make_analysis(), "Wedding Extended").plan
    result = B.insert_block(
        plan, _screwed_spec(length_bars=16).to_block(), 4, seconds_per_bar=SECONDS_PER_BAR
    )
    tl = model.timeline_json(result.plan, splices=result.splices)

    # Six lanes, in canonical order, one cell per block.
    assert [lane["stem"] for lane in tl["lanes"]] == list(STEM_NAMES)
    assert all(len(lane["cells"]) == len(result.plan.blocks) for lane in tl["lanes"])

    # Only the inserted block is custom; every preset block is not.
    flags = [b["is_custom"] for b in tl["blocks"]]
    assert flags[4] is True
    assert sum(flags) == 1

    # The custom block still reports its lane states + per-cell effective pitch.
    lanes = {lane["stem"]: lane["cells"] for lane in tl["lanes"]}
    assert lanes["drums"][4]["state"] == "on"
    assert lanes["other"][4]["state"] == "off"
    assert lanes["vocals"][4]["state"] in ("on", "half")  # −6 dB → attenuated
    assert lanes["vocals"][4]["pitch"] == pytest.approx(-7.0)  # −5 st stem + −2 st section
    assert lanes["drums"][4]["pitch"] == pytest.approx(-2.0)


def test_timeline_custom_indices_override_the_heuristic():
    plan = B.build_arrangement(make_analysis(), "Wedding Extended").plan
    # Force block 0 (a plain drums intro) to be marked custom despite the heuristic.
    tl = model.timeline_json(plan, custom_indices=[0])
    assert tl["blocks"][0]["is_custom"] is True
    assert all(b["is_custom"] is False for b in tl["blocks"][1:])


def test_timeline_is_json_safe_with_a_custom_block():
    plan = B.build_arrangement(make_analysis(), "Wedding Extended").plan
    result = B.insert_custom_section(
        plan, _screwed_spec(), 4, seconds_per_bar=SECONDS_PER_BAR
    )
    text = json.dumps(result.to_dict())
    assert "NaN" not in text and "Infinity" not in text


# ─────────────────────────────────────────────────────────────────────────────
# is_custom_block heuristic
# ─────────────────────────────────────────────────────────────────────────────


def test_preset_blocks_are_never_custom():
    plan = B.build_arrangement(make_analysis(), "Wedding Extended").plan
    assert not any(model.is_custom_block(b) for b in plan.blocks)


def test_is_custom_block_detects_pitch_and_level_rides():
    # A pitched section (chopped & screwed) — detected via pitch.
    pitched = CustomSectionSpec(
        name="p", length_bars=8, src_start_bar=0,
        layers={"vocals": StemLayer(on=True, level_db=0.0, pitch_st=-5.0)},
    ).to_block()
    assert model.is_custom_block(pitched)

    # A level ride with no pitch (−6 dB is not a standard texture level) — detected via level.
    ride = CustomSectionSpec(
        name="r", length_bars=8, src_start_bar=0,
        layers={"other": StemLayer(on=True, level_db=-6.0)},
    ).to_block()
    assert model.is_custom_block(ride)


def test_is_custom_block_false_for_source_blocks():
    plan = B.build_arrangement(make_analysis(), "Intro-Outro").plan
    source = [b for b in plan.blocks if not b.is_generated]
    assert source and not any(model.is_custom_block(b) for b in source)


# ─────────────────────────────────────────────────────────────────────────────
# 4-stem degradation
# ─────────────────────────────────────────────────────────────────────────────


def test_four_stem_spec_backfills_guitar_and_piano_off():
    # A spec that only names the legacy four stems (a 4-stem track).
    spec = CustomSectionSpec(
        name="4-stem",
        length_bars=8,
        src_start_bar=0,
        layers={
            "drums": StemLayer(on=True, level_db=0.0),
            "bass": StemLayer(on=True, level_db=0.0),
            "other": StemLayer(on=True, level_db=0.0),
            "vocals": StemLayer(on=False),
        },
    )
    assert spec.kept_stems == ["drums", "bass", "other"]  # guitar/piano off, not present
    block = spec.to_block()
    # The extra lanes exist and are muted — the timeline draws them empty, never a hole.
    assert block.level("guitar") == 0.0
    assert block.level("piano") == 0.0
    assert block.lane_state("guitar") == "off"
    assert block.lane_state("piano") == "off"

    plan = B.build_arrangement(make_analysis(), "Wedding Extended").plan
    result = B.insert_block(plan, block, 1, seconds_per_bar=SECONDS_PER_BAR)
    tl = model.timeline_json(result.plan, splices=result.splices)
    lanes = {lane["stem"]: lane["cells"] for lane in tl["lanes"]}
    assert lanes["guitar"][1]["state"] == "off"
    assert lanes["piano"][1]["state"] == "off"
