"""Tests for :mod:`mixstem.audio.allin1_sections`.

These exercise the pure, cross-interpreter-boundary logic — label mapping, seconds→bars
snapping onto MixStem's own grid, the degenerate-map heuristic, and the analyzer's
graceful fallback — WITHOUT ever launching the real allin1 sidecar (its py3.11/torch stack
is not importable here). The subprocess is mocked; the segment JSON is synthetic.

The load-bearing assertions are numeric and structural: allin1's PIMP-shaped input must
come back as bar-indexed verse/chorus alternation on the supplied grid, and a missing
sidecar must yield the librosa map unchanged.
"""

from __future__ import annotations

import numpy as np
import pytest

from mixstem.audio import allin1_sections as A1
from mixstem.contracts import (
    AnalysisResult,
    Beatgrid,
    Section,
    SectionMap,
    TrackInfo,
)


def _grid(bpm: float = 86.0, bars: int = 88, downbeat: float = 0.0) -> Beatgrid:
    """A synthetic, exact Beatgrid — geometry only, matching PIMP's shape (86 BPM, 88 bars)."""
    spb = 4 * 60.0 / bpm
    bar_times = downbeat + np.arange(bars) * spb
    beat_times = downbeat + np.arange(bars * 4) * (60.0 / bpm)
    return Beatgrid(
        bpm=bpm,
        downbeat_sec=downbeat,
        beat_times=[float(t) for t in beat_times],
        bars=[float(t) for t in bar_times],
        confidence=0.9,
    )


# The bake-off's canonical allin1 PIMP payload (12 segments, seconds).
_PIMP_SEGMENTS = [
    {"label": "chorus", "start": 0.0, "end": 1.94},
    {"label": "chorus", "start": 1.94, "end": 24.48},
    {"label": "verse", "start": 24.48, "end": 38.56},
    {"label": "verse", "start": 38.56, "end": 68.16},
    {"label": "chorus", "start": 68.16, "end": 92.10},
    {"label": "verse", "start": 92.10, "end": 137.18},
    {"label": "chorus", "start": 137.18, "end": 159.73},
    {"label": "verse", "start": 159.73, "end": 182.26},
    {"label": "verse", "start": 182.26, "end": 204.81},
    {"label": "chorus", "start": 204.81, "end": 227.35},
    {"label": "chorus", "start": 227.35, "end": 241.44},
    {"label": "outro", "start": 241.44, "end": 249.53},
]


# ─────────────────────────────────────────────────────────────────────────────
# Label mapping (design §1)
# ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "allin1_label,expected",
    [
        ("intro", "intro"),
        ("verse", "verse"),
        ("chorus", "chorus"),
        ("bridge", "bridge"),
        ("outro", "outro"),
        ("break", "breakdown"),  # semantic match
        ("inst", "verse"),  # no instrumental label → neutral body
        ("solo", "bridge"),  # nearest one-off-feature concept
        ("CHORUS", "chorus"),  # case-insensitive
        (" verse ", "verse"),  # whitespace-tolerant
    ],
)
def test_known_labels_map(allin1_label: str, expected: str) -> None:
    assert A1.map_allin1_label(allin1_label) == expected


@pytest.mark.parametrize("token", ["start", "end", "START", "End"])
def test_boundary_tokens_are_dropped(token: str) -> None:
    """The zero-length start/end tokens map to None (drop), not a section."""
    assert A1.map_allin1_label(token) is None


def test_unknown_label_falls_back_to_verse() -> None:
    """An unrecognised label never crashes — it becomes a neutral verse."""
    assert A1.map_allin1_label("prechorus-2b") == "verse"


# ─────────────────────────────────────────────────────────────────────────────
# Seconds → bars snapping (design §2)
# ─────────────────────────────────────────────────────────────────────────────


def test_pimp_payload_recovers_verse_chorus_alternation() -> None:
    """The PIMP allin1 map becomes proper bar-indexed verse/chorus alternation.

    The whole point of the integration: NOT the 3-section collapse the librosa detector
    produced (one 66-bar 'intro'), but real alternation ending on an outro.
    """
    grid = _grid()
    smap = A1.sections_from_allin1({"segments": _PIMP_SEGMENTS}, grid)

    labels = [s.label for s in smap]
    assert len(smap) >= 6
    # Real structure: repeated verse/chorus alternation (NOT one giant 'intro').
    assert labels.count("verse") >= 3 and labels.count("chorus") >= 3
    assert "intro" not in labels  # the collapse mislabelled the whole track 'intro'
    # No single section swallows the track (the collapse signature: one 66-of-88-bar block).
    longest = max(s.length_bars for s in smap)
    assert longest / grid.bar_count < 0.40


def test_sections_are_contiguous_and_bar_indexed() -> None:
    """Half-open, gap-free, ascending — the SectionMap contract the pipeline expects."""
    grid = _grid()
    smap = A1.sections_from_allin1({"segments": _PIMP_SEGMENTS}, grid)
    secs = list(smap)
    assert secs[0].start_bar == 0
    assert secs[-1].end_bar == grid.bar_count
    for prev, cur in zip(secs[:-1], secs[1:]):
        assert cur.start_bar == prev.end_bar  # contiguous, no gaps/overlaps
        assert cur.start_bar > prev.start_bar  # ascending
    # start_sec / end_sec mirror the grid exactly.
    for s in secs:
        assert s.start_sec == pytest.approx(grid.bar_time(s.start_bar))
        assert s.end_sec == pytest.approx(grid.bar_time(s.end_bar))


def test_boundaries_land_on_bar_lines() -> None:
    """Every allin1 boundary second is snapped to a real bar index (never mid-bar)."""
    grid = _grid()
    smap = A1.sections_from_allin1({"segments": _PIMP_SEGMENTS}, grid)
    for s in smap:
        assert int(s.start_bar) == s.start_bar
        assert 0 <= s.start_bar < s.end_bar <= grid.bar_count


def test_start_end_tokens_are_dropped_from_the_map() -> None:
    """A payload carrying zero-length start/end tokens (the easy-track shape) drops them."""
    grid = _grid(bpm=120.0, bars=64)
    spb = grid.seconds_per_bar
    segments = [
        {"label": "start", "start": 0.0, "end": 0.0},
        {"label": "intro", "start": 0.0, "end": 8 * spb},
        {"label": "verse", "start": 8 * spb, "end": 24 * spb},
        {"label": "chorus", "start": 24 * spb, "end": 40 * spb},
        {"label": "outro", "start": 40 * spb, "end": 64 * spb},
        {"label": "end", "start": 64 * spb, "end": 64 * spb},
    ]
    smap = A1.sections_from_allin1({"segments": segments}, grid)
    labels = [s.label for s in smap]
    assert labels == ["intro", "verse", "chorus", "outro"]


def test_adjacent_same_label_runs_are_merged() -> None:
    """allin1's over-split adjacent same-label halves fold into one section (Like a G6)."""
    grid = _grid(bpm=120.0, bars=64)
    spb = grid.seconds_per_bar
    segments = [
        {"label": "chorus", "start": 0.0, "end": 8 * spb},
        {"label": "chorus", "start": 8 * spb, "end": 16 * spb},  # split half of one chorus
        {"label": "verse", "start": 16 * spb, "end": 32 * spb},
        {"label": "chorus", "start": 32 * spb, "end": 64 * spb},
    ]
    smap = A1.sections_from_allin1({"segments": segments}, grid)
    labels = [s.label for s in smap]
    assert labels == ["chorus", "verse", "chorus"]
    # The merged opening chorus spans the full 16 bars, not a 8-bar fragment.
    assert smap.sections[0].start_bar == 0 and smap.sections[0].end_bar == 16


def test_slivers_are_merged_away() -> None:
    """A sub-min_section_bars segment is absorbed, not emitted as its own section."""
    grid = _grid(bpm=120.0, bars=64)
    spb = grid.seconds_per_bar
    segments = [
        {"label": "intro", "start": 0.0, "end": 16 * spb},
        {"label": "bridge", "start": 16 * spb, "end": 18 * spb},  # 2-bar sliver (< 4)
        {"label": "chorus", "start": 18 * spb, "end": 64 * spb},
    ]
    smap = A1.sections_from_allin1({"segments": segments}, grid, min_section_bars=4)
    assert all(s.length_bars >= 4 for s in smap)


def test_empty_or_unusable_input_returns_empty_map() -> None:
    """No segments, or a degenerate grid, yields an empty map (caller falls back)."""
    grid = _grid()
    assert len(A1.sections_from_allin1({"segments": []}, grid)) == 0
    assert len(A1.sections_from_allin1({"segments": _PIMP_SEGMENTS}, Beatgrid(bpm=0.0, downbeat_sec=0.0))) == 0


def test_allin1_bpm_and_downbeats_are_ignored() -> None:
    """MixStem's grid is authoritative — allin1's bpm/downbeats never move a boundary."""
    grid = _grid(bpm=86.0, bars=88)
    payload = {"bpm": 172, "downbeats": [0.1, 0.2, 0.3], "segments": _PIMP_SEGMENTS}
    smap = A1.sections_from_allin1(payload, grid)
    # Boundaries are on THIS grid's bar times, regardless of allin1's (doubled) bpm.
    for s in smap:
        assert s.start_sec == pytest.approx(grid.bar_time(s.start_bar))


# ─────────────────────────────────────────────────────────────────────────────
# Degenerate-map heuristic (hybrid trigger, design §3)
# ─────────────────────────────────────────────────────────────────────────────


def _map(labels_and_lengths: list[tuple[str, int]]) -> SectionMap:
    secs: list[Section] = []
    cursor = 0
    for label, length in labels_and_lengths:
        secs.append(Section(label, cursor, cursor + length, float(cursor), float(cursor + length), 0.9))
        cursor += length
    return SectionMap(sections=secs)


def test_pimp_collapse_is_degenerate() -> None:
    """PIMP's librosa map (one 66-of-88-bar 'intro') trips the hybrid trigger."""
    grid = _grid(bpm=85.15, bars=88)
    grid.confidence = 0.386
    smap = _map([("intro", 66), ("chorus", 16), ("outro", 6)])
    assert A1.is_degenerate_map(smap, grid) is True


def test_healthy_maps_are_not_degenerate() -> None:
    """The easy tracks (many balanced sections, decent confidence) do NOT trip."""
    # disco: 8 sections, max 18%, conf 0.88
    disco = _map([("intro", 8), ("bridge", 8), ("chorus", 16), ("verse", 12),
                  ("chorus", 16), ("verse", 12), ("chorus", 10), ("outro", 5)])
    grid = _grid(bpm=97.0, bars=87)
    grid.confidence = 0.882
    assert A1.is_degenerate_map(disco, grid) is False


def test_candyshop_low_confidence_still_not_degenerate() -> None:
    """Candy Shop reads conf 0.40 — above the 0.35 floor — so it must NOT trip."""
    grid = _grid(bpm=122.8, bars=108)
    grid.confidence = 0.40
    smap = _map([("intro", 12), ("verse", 22), ("chorus", 20), ("verse", 18),
                 ("bridge", 20), ("outro", 16)])
    assert A1.is_degenerate_map(smap, grid) is False


def test_too_few_sections_is_degenerate() -> None:
    grid = _grid(bpm=120.0, bars=64)
    assert A1.is_degenerate_map(_map([("verse", 64)]), grid) is True
    assert A1.is_degenerate_map(_map([("intro", 32), ("outro", 32)]), grid) is True


def test_low_confidence_grid_is_degenerate() -> None:
    grid = _grid(bpm=120.0, bars=64)
    grid.confidence = 0.20
    assert A1.is_degenerate_map(_map([("intro", 16), ("verse", 24), ("chorus", 24)]), grid) is True


# ─────────────────────────────────────────────────────────────────────────────
# run_sidecar — subprocess boundary, mocked (no real allin1)
# ─────────────────────────────────────────────────────────────────────────────


class _FakeCompleted:
    def __init__(self, returncode: int, stderr: str = "") -> None:
        self.returncode = returncode
        self.stdout = ""
        self.stderr = stderr


def test_run_sidecar_parses_the_json_it_writes(tmp_path, monkeypatch) -> None:
    """run_sidecar reads the --out file the sidecar writes (not stdout, which allin1 pollutes)."""
    fake_py = tmp_path / "python"
    fake_py.write_text("#!/bin/sh\n")
    fake_script = tmp_path / "sidecar.py"
    fake_script.write_text("# fake\n")
    payload = {"bpm": 86, "downbeats": [0.0], "segments": _PIMP_SEGMENTS}

    def fake_run(cmd, **kwargs):
        # The sidecar's job: write JSON to the --out path.
        out = cmd[cmd.index("--out") + 1]
        __import__("pathlib").Path(out).write_text(__import__("json").dumps(payload))
        return _FakeCompleted(0)

    monkeypatch.setattr(A1.subprocess, "run", fake_run)
    got = A1.run_sidecar("track.mp3", python=fake_py, script=fake_script)
    assert got["bpm"] == 86
    assert len(got["segments"]) == 12


def test_run_sidecar_missing_interpreter_raises() -> None:
    with pytest.raises(A1.AllIn1SidecarError):
        A1.run_sidecar("track.mp3", python="/no/such/python", script="/no/such/script.py")


def test_run_sidecar_nonzero_exit_raises(tmp_path, monkeypatch) -> None:
    fake_py = tmp_path / "python"; fake_py.write_text("x")
    fake_script = tmp_path / "s.py"; fake_script.write_text("x")
    monkeypatch.setattr(A1.subprocess, "run", lambda *a, **k: _FakeCompleted(1, "boom"))
    with pytest.raises(A1.AllIn1SidecarError, match="exited 1"):
        A1.run_sidecar("track.mp3", python=fake_py, script=fake_script)


def test_run_sidecar_timeout_raises(tmp_path, monkeypatch) -> None:
    fake_py = tmp_path / "python"; fake_py.write_text("x")
    fake_script = tmp_path / "s.py"; fake_script.write_text("x")

    def boom(*a, **k):
        raise A1.subprocess.TimeoutExpired(cmd="x", timeout=1.0)

    monkeypatch.setattr(A1.subprocess, "run", boom)
    with pytest.raises(A1.AllIn1SidecarError, match="timed out"):
        A1.run_sidecar("track.mp3", python=fake_py, script=fake_script, timeout=1.0)


# ─────────────────────────────────────────────────────────────────────────────
# AllInOneAnalyzer — composition + graceful fallback
# ─────────────────────────────────────────────────────────────────────────────


class _FakeBase:
    """A stand-in LibrosaAnalyzer that returns a fixed AnalysisResult."""

    def __init__(self, sections: SectionMap, *, confidence: float = 0.386, bars: int = 88) -> None:
        self._result = AnalysisResult(
            track=TrackInfo(path="/tmp/pimp.mp3", duration_sec=249.0),
            beatgrid=_grid(bpm=86.0, bars=bars, downbeat=0.0),
            sections=sections,
            warnings=[],
        )
        self._result.beatgrid.confidence = confidence

    def analyze(self, path, *, progress=None):
        return self._result


def test_allin1_mode_replaces_sections_with_allin1(monkeypatch) -> None:
    """mode='allin1' always swaps in the allin1 map, keeping the librosa beatgrid."""
    librosa_map = _map([("intro", 66), ("chorus", 16), ("outro", 6)])
    base = _FakeBase(librosa_map)
    az = A1.AllInOneAnalyzer(mode="allin1", base=base)
    monkeypatch.setattr(
        A1, "run_sidecar", lambda *a, **k: {"bpm": 86, "downbeats": [], "segments": _PIMP_SEGMENTS}
    )

    result = az.analyze("/tmp/pimp.mp3")
    labels = [s.label for s in result.sections]
    assert len(result.sections) > 3  # not the collapse
    assert "verse" in labels and "chorus" in labels and "intro" not in labels
    # Beatgrid is the librosa one, untouched.
    assert result.beatgrid.bpm == pytest.approx(86.0)
    assert result.beatgrid is base._result.beatgrid


def test_hybrid_keeps_healthy_librosa_map_without_calling_allin1(monkeypatch) -> None:
    """A healthy librosa map short-circuits: allin1 is never invoked."""
    healthy = _map([("intro", 8), ("verse", 16), ("chorus", 16), ("verse", 16),
                    ("chorus", 16), ("outro", 8)])
    base = _FakeBase(healthy, confidence=0.88)

    def _should_not_run(*a, **k):
        raise AssertionError("allin1 must not be called for a healthy hybrid map")

    monkeypatch.setattr(A1, "run_sidecar", _should_not_run)
    az = A1.AllInOneAnalyzer(mode="hybrid", base=base)
    result = az.analyze("/tmp/track.mp3")
    assert list(result.sections) == list(healthy)


def test_hybrid_invokes_allin1_on_degenerate_map(monkeypatch) -> None:
    """A degenerate librosa map (PIMP) triggers allin1 under hybrid."""
    librosa_map = _map([("intro", 66), ("chorus", 16), ("outro", 6)])
    base = _FakeBase(librosa_map, confidence=0.386)
    monkeypatch.setattr(
        A1, "run_sidecar", lambda *a, **k: {"bpm": 86, "downbeats": [], "segments": _PIMP_SEGMENTS}
    )
    az = A1.AllInOneAnalyzer(mode="hybrid", base=base)
    result = az.analyze("/tmp/pimp.mp3")
    assert len(result.sections) > 3
    assert "verse" in [s.label for s in result.sections]


def test_sidecar_failure_falls_back_to_librosa_map(monkeypatch) -> None:
    """A missing/broken sidecar returns the librosa result unchanged — never breaks."""
    librosa_map = _map([("intro", 66), ("chorus", 16), ("outro", 6)])
    base = _FakeBase(librosa_map)

    def boom(*a, **k):
        raise A1.AllIn1SidecarError("sidecar not installed (Windows)")

    monkeypatch.setattr(A1, "run_sidecar", boom)
    az = A1.AllInOneAnalyzer(mode="allin1", base=base)
    result = az.analyze("/tmp/pimp.mp3")
    assert list(result.sections) == list(librosa_map)  # librosa map preserved


def test_allin1_empty_result_falls_back_to_librosa_map(monkeypatch) -> None:
    """allin1 returning nothing usable keeps the librosa map rather than emptying it."""
    librosa_map = _map([("intro", 66), ("chorus", 16), ("outro", 6)])
    base = _FakeBase(librosa_map)
    monkeypatch.setattr(A1, "run_sidecar", lambda *a, **k: {"bpm": 86, "downbeats": [], "segments": []})
    az = A1.AllInOneAnalyzer(mode="allin1", base=base)
    result = az.analyze("/tmp/pimp.mp3")
    assert list(result.sections) == list(librosa_map)


def test_bad_mode_rejected() -> None:
    with pytest.raises(ValueError):
        A1.AllInOneAnalyzer(mode="nonsense")


# ─────────────────────────────────────────────────────────────────────────────
# Deferred stem-sharing (Stage 2 — no double separation)
# ─────────────────────────────────────────────────────────────────────────────


def test_defer_to_stems_returns_librosa_base_without_calling_sidecar(monkeypatch) -> None:
    """defer_to_stems short-circuits analyze(): the sidecar is NOT run here — the job
    pipeline calls sections_with_stems() after its own separation instead."""
    librosa_map = _map([("intro", 66), ("chorus", 16), ("outro", 6)])
    base = _FakeBase(librosa_map)

    def _should_not_run(*a, **k):
        raise AssertionError("deferred analyze() must not launch the sidecar")

    monkeypatch.setattr(A1, "run_sidecar", _should_not_run)
    az = A1.AllInOneAnalyzer(mode="allin1", base=base, defer_to_stems=True)
    result = az.analyze("/tmp/pimp.mp3")
    assert list(result.sections) == list(librosa_map)


def _write_wav(path, seconds=0.1, sr=44100) -> None:
    import soundfile as sf

    n = int(seconds * sr)
    sf.write(str(path), np.zeros((n, 2), dtype="float32"), sr, subtype="FLOAT", format="WAV")


def test_sections_with_stems_seeds_demix_and_uses_allin1(tmp_path, monkeypatch) -> None:
    """sections_with_stems copies MixStem's 4 stems into allin1's demix layout (so Demucs
    does not run twice) and returns the allin1 map."""
    stem_dir = tmp_path / "stems"
    stem_dir.mkdir()
    stem_files = {}
    for name in ("drums", "bass", "other", "vocals"):
        p = stem_dir / f"{name}.wav"
        _write_wav(p)
        stem_files[name] = p

    class _StemSet:
        @property
        def paths(self):
            return dict(stem_files)

    demix_dir = tmp_path / "demix"
    az = A1.AllInOneAnalyzer(
        mode="allin1", base=_FakeBase(_map([("intro", 66), ("chorus", 16), ("outro", 6)])),
        demix_dir=demix_dir, spec_dir=tmp_path / "spec", defer_to_stems=True,
    )

    monkeypatch.setattr(
        A1, "run_sidecar",
        lambda *a, **k: {"bpm": 86, "downbeats": [], "segments": _PIMP_SEGMENTS},
    )

    base_result = az.base.analyze("/tmp/pimp.mp3")
    refined = az.sections_with_stems("/tmp/pimp.mp3", base_result, _StemSet())

    # allin1 sections replaced the librosa collapse.
    assert len(refined.sections) > 3
    assert "verse" in [s.label for s in refined.sections]
    # The demix was seeded in the exact layout allin1 reuses → no second Demucs.
    seeded = demix_dir / "htdemucs" / "pimp"
    for name in ("drums", "bass", "other", "vocals"):
        assert (seeded / f"{name}.wav").is_file()


def test_sections_with_stems_incomplete_stems_still_runs(tmp_path, monkeypatch) -> None:
    """A missing stem is not fatal: seeding is skipped (sidecar self-separates) and the
    allin1 map is still produced — a stem-copy problem never breaks the job."""
    class _StemSet:
        @property
        def paths(self):
            return {"drums": None, "bass": None, "other": None, "vocals": None}

    az = A1.AllInOneAnalyzer(
        mode="allin1", base=_FakeBase(_map([("intro", 66), ("chorus", 16), ("outro", 6)])),
        demix_dir=tmp_path / "demix", spec_dir=tmp_path / "spec", defer_to_stems=True,
    )
    monkeypatch.setattr(
        A1, "run_sidecar",
        lambda *a, **k: {"bpm": 86, "downbeats": [], "segments": _PIMP_SEGMENTS},
    )
    base_result = az.base.analyze("/tmp/pimp.mp3")
    refined = az.sections_with_stems("/tmp/pimp.mp3", base_result, _StemSet())
    assert len(refined.sections) > 3  # ran anyway


def test_hybrid_sections_with_stems_keeps_healthy_map(monkeypatch) -> None:
    """Under hybrid, a healthy librosa map means sections_with_stems is a no-op (no sidecar)."""
    healthy = _map([("intro", 8), ("verse", 16), ("chorus", 16), ("verse", 16),
                    ("chorus", 16), ("outro", 8)])
    base = _FakeBase(healthy, confidence=0.88)

    def _should_not_run(*a, **k):
        raise AssertionError("healthy hybrid map must not call the sidecar")

    monkeypatch.setattr(A1, "run_sidecar", _should_not_run)
    az = A1.AllInOneAnalyzer(mode="hybrid", base=base, defer_to_stems=True)
    base_result = base.analyze("/tmp/track.mp3")
    refined = az.sections_with_stems("/tmp/track.mp3", base_result, object())
    assert list(refined.sections) == list(healthy)


def test_run_sidecar_frozen_exe_omits_script(tmp_path, monkeypatch) -> None:
    """With script=None (a frozen bundle) run_sidecar invokes the exe directly, no script
    argument — the exe embeds the sidecar code."""
    import subprocess

    fake_exe = tmp_path / "allin1-sidecar"
    fake_exe.write_text("")
    fake_exe.chmod(0o755)

    captured = {}

    def _fake_run(cmd, **k):
        captured["cmd"] = cmd
        out = cmd[cmd.index("--out") + 1]
        from pathlib import Path

        Path(out).write_text('{"bpm": 86, "downbeats": [], "segments": []}')

        class _P:
            returncode = 0
            stderr = ""

        return _P()

    monkeypatch.setattr(subprocess, "run", _fake_run)
    A1.run_sidecar("track.mp3", python=fake_exe, script=None)
    assert captured["cmd"][0] == str(fake_exe)
    assert captured["cmd"][1] == "--audio"
