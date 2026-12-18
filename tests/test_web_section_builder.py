"""Web-layer tests for the Custom Section Builder endpoints (app.py + jobs.py).

These exercise the four API-contract routes plus prepare/clear WITHOUT running Demucs: a
synthetic analysis record and hand-written stem WAVs stand in for a separated track, so the
section preview drives a real `render_custom_section` from real (silent) stems on disk while
the ~1 GB model download never happens. What is under test here is the wiring the surface
agent owns — path→analysis resolution, the spec round-trip, the kept-stems gate, the insert
plan math and the clip serving — not the DSP, which has its own tests.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from mixstem.contracts import (
    STEM_NAMES,
    AnalysisResult,
    Beatgrid,
    Block,
    CustomSectionSpec,
    Section,
    SectionMap,
    StemLayer,
    StemSet,
    TrackInfo,
)
from mixstem.arrangement import model as arrangement_model
from mixstem.web import jobs as jobs_mod
from mixstem.web.app import create_app
from mixstem.web.jobs import JobRecord, JobRunner
from mixstem.contracts import Job


SR = 44100
BPM = 120.0  # → 2.0 s/bar


def _write_wav(path: Path, seconds: float = 12.0) -> Path:
    frames = int(seconds * SR)
    # Low-level noise so the stems are non-silent (loudness/peak code has real input) but
    # nothing here listens — the point is bytes on disk the renderer can decode.
    data = (np.random.default_rng(0).standard_normal((frames, 2)) * 0.01).astype(np.float32)
    sf.write(str(path), data, SR, subtype="FLOAT", format="WAV")
    return path


def _fixture(tmp_path: Path, *, six: bool = True) -> tuple[Path, JobRunner, JobRecord]:
    """A source file, a runner, and a registered analysis record with kept stems."""
    source = _write_wav(tmp_path / "source.wav")
    source = source.resolve()

    stems_dir = tmp_path / "stems"
    stems_dir.mkdir()
    names = STEM_NAMES if six else STEM_NAMES[:4]
    paths = {n: _write_wav(stems_dir / f"{n}.wav") for n in names}
    stems = StemSet(
        source_path=source,
        drums=paths.get("drums"),
        bass=paths.get("bass"),
        other=paths.get("other"),
        vocals=paths.get("vocals"),
        guitar=paths.get("guitar"),
        piano=paths.get("piano"),
        sample_rate=SR,
        is_ephemeral=False,
    )

    grid = Beatgrid(bpm=BPM, downbeat_sec=0.0, confidence=0.9)
    sections = SectionMap(
        sections=[
            Section("intro", 0, 4, 0.0, 8.0, 0.9),
            Section("verse", 4, 12, 8.0, 24.0, 0.9),
            Section("chorus", 12, 20, 24.0, 40.0, 0.9),
            Section("verse", 20, 28, 40.0, 56.0, 0.9),
            Section("chorus", 28, 36, 56.0, 72.0, 0.9),
        ]
    )
    track = TrackInfo(path=source, title="Test", artist="Tester", duration_sec=12.0, sample_rate=SR)
    analysis = AnalysisResult(track=track, beatgrid=grid, sections=sections, warnings=[])

    plan = arrangement_model.build_plan(
        [Block(name="Verse", source="source", length_bars=8, src_start_bar=4)],
        template_name="Test",
        source_track=track,
        seconds_per_bar=grid.seconds_per_bar,
    )

    runner = JobRunner(auto_download_model=False)
    job = Job(id="analysis1", track_path=source, template_name="Test", state="done")
    rec = JobRecord(job=job, kind="analyse", analysis=analysis, plan=plan)
    runner._register(rec)  # test-only: seed a completed analysis
    runner._session_stems[runner._session_key(source)] = stems
    return source, runner, rec


def _client(runner: JobRunner):
    app = create_app(runner=runner, debug=True)
    app.config["RUNNER"] = runner  # create_app clears stale session stems but keeps our runner
    return app.test_client()


def _spec_dict(length_bars: int = 4, *, keep=("drums", "bass", "vocals")) -> dict:
    layers = {n: StemLayer(on=(n in keep), level_db=0.0, pitch_st=0.0).to_dict() for n in STEM_NAMES}
    layers["vocals"] = StemLayer(on=True, level_db=-3.0, pitch_st=-5.0).to_dict()
    return CustomSectionSpec(
        name="Chorus (screwed)",
        length_bars=length_bars,
        src_start_bar=12,
        source_label="chorus",
        layers={n: StemLayer.from_dict(layers[n]) for n in STEM_NAMES},
        section_pitch_st=-2.0,
    ).to_dict()


def test_section_sources_numbers_repeated_labels(tmp_path):
    source, runner, _ = _fixture(tmp_path)
    body = _client(runner).get(f"/api/section/sources?path={source}").get_json()
    names = [s["name"] for s in body["sections"]]
    assert names == ["Intro", "Verse 1", "Chorus 1", "Verse 2", "Chorus 2"]
    assert body["total_bars"] == 36
    assert body["seconds_per_bar"] == 2.0
    assert body["analysis_id"] == "analysis1"


def test_stems_status_ready_when_six_kept(tmp_path):
    source, runner, _ = _fixture(tmp_path, six=True)
    body = _client(runner).get(f"/api/stems/status?path={source}").get_json()
    assert body["ready"] is True
    assert body["six_stem"] is True
    assert body["count"] == 6
    assert "ready" in body["message"].lower()


def test_stems_status_not_ready_without_kept_stems(tmp_path):
    source, runner, _ = _fixture(tmp_path)
    runner._session_stems.clear()
    body = _client(runner).get(f"/api/stems/status?path={source}").get_json()
    assert body["ready"] is False
    assert body["six_stem"] is False
    assert body["count"] == 0


def test_section_preview_renders_from_kept_stems(tmp_path):
    source, runner, _ = _fixture(tmp_path)
    client = _client(runner)
    resp = client.post("/api/section/preview", json={"path": str(source), "spec": _spec_dict(4)})
    assert resp.status_code == 200, resp.get_json()
    clip = resp.get_json()["clip"]
    assert clip["source"] == "stems"
    assert clip["bars"] == 4
    assert clip["has_six_stems"] is True
    assert clip["duration_sec"] > 0
    # The clip is really on disk and served with range support.
    audio = client.get(clip["url"])
    assert audio.status_code == 200
    assert audio.data  # bytes came back


def test_section_preview_prompts_prepare_when_no_stems(tmp_path):
    source, runner, _ = _fixture(tmp_path)
    runner._session_stems.clear()
    resp = _client(runner).post(
        "/api/section/preview", json={"path": str(source), "spec": _spec_dict()}
    )
    assert resp.status_code == 409
    err = resp.get_json()["error"]
    assert err["code"] == "no_stems"
    assert any(f["action"] == "stems.prepare" for f in err["fallbacks"])


def test_section_insert_grows_plan_and_marks_custom(tmp_path):
    source, runner, _ = _fixture(tmp_path)
    resp = _client(runner).post(
        "/api/section/insert",
        json={"path": str(source), "spec": _spec_dict(8), "at_index": 1},
    )
    assert resp.status_code == 200, resp.get_json()
    body = resp.get_json()
    assert body["index"] == 1
    # The base plan had one 8-bar block; the inserted section adds 8 more.
    assert body["plan"]["total_bars"] == 16
    assert len(body["plan"]["blocks"]) == 2
    inserted = body["plan"]["blocks"][1]
    assert inserted["source"] == "generated"
    assert inserted["section_pitch"] == -2.0
    assert inserted["stem_pitch"]["vocals"] == -5.0
    # The timeline classifies the pitched generated block as custom (dash-outlined).
    assert body["timeline"]["blocks"][1]["is_custom"] is True
    assert body["analysis_id"] == "analysis1"


def test_section_insert_uses_client_plan_when_present(tmp_path):
    source, runner, rec = _fixture(tmp_path)
    # A two-block client plan the ARRANGE screen is currently showing.
    client_plan = {
        "template_name": "Edited",
        "blocks": [
            {"name": "A", "source": "source", "length_bars": 8, "src_start_bar": 0},
            {"name": "B", "source": "source", "length_bars": 8, "src_start_bar": 8},
        ],
    }
    resp = _client(runner).post(
        "/api/section/insert",
        json={"path": str(source), "spec": _spec_dict(4), "plan": client_plan},
    )
    body = resp.get_json()
    assert resp.status_code == 200, body
    # Appended (no at_index) → 3 blocks, custom section last.
    assert len(body["plan"]["blocks"]) == 3
    assert body["index"] == 2
    assert body["plan"]["blocks"][2]["source"] == "generated"


def test_stems_clear_drops_the_session_set(tmp_path):
    source, runner, _ = _fixture(tmp_path)
    assert runner.session_stems(source) is not None
    resp = _client(runner).post("/api/stems/clear", json={"path": str(source)})
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["cleared"] is True
    assert runner.session_stems(source) is None
    assert body["status"]["ready"] is False


def test_plan_wants_six_stems_only_on_guitar_or_piano(tmp_path):
    # A 4-stem preset (no guitar/piano) must NOT trigger the 6-stem render path.
    plan_four = arrangement_model.build_plan(
        [Block(name="V", source="source", length_bars=8, src_start_bar=0)],
        template_name="T",
        source_track=TrackInfo(path=Path("x.wav")),
        seconds_per_bar=2.0,
    )
    assert jobs_mod._plan_wants_six_stems(plan_four) is False

    spec = CustomSectionSpec(
        name="C",
        length_bars=8,
        src_start_bar=0,
        layers={"guitar": StemLayer(on=True)},
    )
    plan_six = arrangement_model.build_plan(
        [spec.to_block()],
        template_name="T",
        source_track=TrackInfo(path=Path("x.wav")),
        seconds_per_bar=2.0,
    )
    assert jobs_mod._plan_wants_six_stems(plan_six) is True
