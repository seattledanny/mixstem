"""Native prep (master + Serato annotate) — the pure-logic pieces.

The PN-Match DSP and ffmpeg loudnorm need real audio + ffmpeg, so they're exercised by the
gig smoke path, not here. These cover the cue mapping and the Markers2 entry assembly, which
are pure and must stay exactly Serato-shaped.
"""
from __future__ import annotations

from mixstem.prep import serato_annotate as sa


def test_cues_from_points_assigns_slots_and_labels() -> None:
    pts = [{"t": 0.0, "label": "Start"}, {"t": 9.9, "label": "Hook"}, {"t": 20.0, "label": "Verse"}]
    cues = sa.cues_from_points(pts)
    assert [c["slot"] for c in cues] == [1, 2, 3]
    assert [c["label"] for c in cues] == ["Start", "Hook", "Verse"]
    assert [round(c["position_s"], 1) for c in cues] == [0.0, 9.9, 20.0]


def test_cues_from_points_caps_at_eight_slots() -> None:
    pts = [{"t": float(i), "label": f"C{i}"} for i in range(12)]
    assert len(sa.cues_from_points(pts)) == sa.MAX_CUES == 8


def test_cues_from_points_snaps_to_bar_grid_when_given() -> None:
    # A cue a hair off the grid snaps to the nearest bar line (what Serato will lock to).
    bar_times = [0.0, 2.0, 4.0, 6.0, 8.0]
    cues = sa.cues_from_points([{"t": 4.3, "label": "Hook"}], bar_times=bar_times)
    assert cues[0]["position_s"] == 4.0


def test_cues_from_points_skips_missing_time() -> None:
    cues = sa.cues_from_points([{"label": "no time"}, {"t": 1.0, "label": "ok"}])
    assert [c["label"] for c in cues] == ["ok"]
    assert cues[0]["slot"] == 2  # slot tracks original order/index


def test_build_markers2_entries_order_and_bpmlock() -> None:
    from serato_tools.track_cues_v2 import TrackCuesV2

    placement = {"cues": sa.cues_from_points([{"t": 0.0, "label": "Start"}, {"t": 5.0, "label": "Hook"}])}
    entries = sa.build_markers2_entries(placement, bpmlock=True)
    kinds = [type(e).__name__ for e in entries]
    # Serato's canonical order: color first, then cues, then the bpm-lock last.
    assert kinds[0] == "ColorEntry"
    assert kinds.count("CueEntry") == 2
    assert kinds[-1] == "BpmLockEntry"
    # position stored in ms, big-endian
    cue0 = next(e for e in entries if isinstance(e, TrackCuesV2.CueEntry))
    assert cue0.name == "Start"


def test_build_markers2_entries_no_lock_when_disabled() -> None:
    entries = sa.build_markers2_entries({"cues": []}, bpmlock=False)
    assert not any(type(e).__name__ == "BpmLockEntry" for e in entries)
