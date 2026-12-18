"""Phase 1 — manual beatgrid via tap-tempo: the runner override + the API endpoint.

The load-bearing behaviour is the **re-key**: when the DJ taps a new tempo, a section's
wall-clock span is fixed but its bar *index* is not, so `apply_manual_grid` must re-map the
indices onto the new grid while preserving the seconds. See
`Groovix MixStem - Spec - Manual Beatgrid.md` §3.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mixstem.arrangement import model as arrangement_model
from mixstem.contracts import (
    AnalysisResult,
    Beatgrid,
    Block,
    Job,
    Section,
    SectionMap,
    TrackInfo,
)
from mixstem.web.app import create_app
from mixstem.web.jobs import JobRecord, JobRunner


def _record(runner: JobRunner) -> JobRecord:
    """A completed 120-BPM analysis (spb=2.0) with five labelled sections on wall-clock."""
    track = TrackInfo(path=Path("/tmp/x.wav"), title="Test", duration_sec=80.0)
    grid = Beatgrid(bpm=120.0, downbeat_sec=0.0, confidence=0.9)  # spb = 2.0 s
    sections = SectionMap(
        sections=[
            Section("intro", 0, 4, 0.0, 8.0, 0.9),
            Section("verse", 4, 12, 8.0, 24.0, 0.9),
            Section("chorus", 12, 20, 24.0, 40.0, 0.9),
            Section("verse", 20, 28, 40.0, 56.0, 0.9),
            Section("chorus", 28, 36, 56.0, 72.0, 0.9),
        ]
    )
    analysis = AnalysisResult(track=track, beatgrid=grid, sections=sections, warnings=[])
    plan = arrangement_model.build_plan(
        [Block(name="Verse", source="source", length_bars=8, src_start_bar=4)],
        template_name="Test",
        source_track=track,
        seconds_per_bar=grid.seconds_per_bar,
    )
    job = Job(id="analysis1", track_path=track.path, template_name="Test", state="done")
    rec = JobRecord(job=job, kind="analyse", analysis=analysis, plan=plan)
    runner._register(rec)
    return rec


def _client(runner: JobRunner):
    app = create_app(runner=runner, debug=True)
    app.config["RUNNER"] = runner
    return app.test_client()


def test_apply_manual_grid_swaps_tempo_and_marks_manual():
    """Tapping 60 BPM halves the tempo and stamps provenance onto the cached analysis."""
    runner = JobRunner(auto_download_model=False)
    _record(runner)
    # Five taps 1.0 s apart = 60 BPM, downbeat on the first.
    rec = runner.apply_manual_grid("analysis1", [0.0, 1.0, 2.0, 3.0, 4.0])
    g = rec.analysis.beatgrid
    assert abs(g.bpm - 60.0) < 0.5
    assert abs(g.seconds_per_bar - 4.0) < 1e-6
    assert g.source == "manual" and g.locked is True


def test_apply_manual_grid_remaps_sections_by_time():
    """A section keeps its wall-clock span but its bar indices move to the new grid.

    The verse sits at 8–24 s. At 120 BPM (spb 2.0) that was bars 4–12; at the tapped
    60 BPM (spb 4.0) the SAME seconds are bars 2–6. Strategy A: seconds fixed, indices
    re-derived.
    """
    runner = JobRunner(auto_download_model=False)
    _record(runner)
    rec = runner.apply_manual_grid("analysis1", [0.0, 1.0, 2.0, 3.0, 4.0])
    verse = rec.analysis.sections.sections[1]
    assert verse.label == "verse"
    # seconds preserved…
    assert verse.start_sec == pytest.approx(8.0, abs=0.05)
    assert verse.end_sec == pytest.approx(24.0, abs=0.05)
    # …bar indices re-keyed to the slower grid.
    assert verse.start_bar == 2 and verse.end_bar == 6


def test_beatgrid_manual_endpoint_returns_plan_and_grid():
    """POST /api/beatgrid/manual returns the /api/plan envelope plus the new beatgrid."""
    runner = JobRunner(auto_download_model=False)
    _record(runner)
    client = _client(runner)
    resp = client.post(
        "/api/beatgrid/manual",
        json={"analysis_id": "analysis1", "taps": [0.0, 1.0, 2.0, 3.0, 4.0], "template": "Test"},
    )
    assert resp.status_code == 200
    body = resp.get_json()
    assert "plan" in body and "timeline" in body           # /api/plan envelope
    assert body["analysis_id"] == "analysis1"
    assert body["beatgrid"]["source"] == "manual"
    assert abs(body["beatgrid"]["bpm"] - 60.0) < 0.5
    assert body["beatgrid"]["locked"] is True


def test_beatgrid_manual_endpoint_rejects_too_few_taps():
    runner = JobRunner(auto_download_model=False)
    _record(runner)
    client = _client(runner)
    resp = client.post("/api/beatgrid/manual", json={"analysis_id": "analysis1", "taps": [1.0]})
    assert resp.status_code == 422
    assert resp.get_json()["error"]["code"] == "bad_taps"


def test_beatgrid_manual_endpoint_missing_taps():
    runner = JobRunner(auto_download_model=False)
    _record(runner)
    client = _client(runner)
    resp = client.post("/api/beatgrid/manual", json={"analysis_id": "analysis1"})
    assert resp.status_code == 422
