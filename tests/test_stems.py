"""Unit tests for :mod:`mixstem.audio.stems`.

Nothing here downloads model weights or runs Demucs — that is a gigabyte and several
minutes, and it is a decision the *user* makes, not the test suite. What is covered is
everything around the model: availability reporting, device resolution, the cache key and
manifest, progress mapping, stem writing, and the delete paths (which are the ones that
can destroy a user's files if they are wrong).

``GROOVIX_HOME`` is redirected before ``mixstem.config`` is imported so no test can touch
the real Application Support directory.
"""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def isolated_groovix_home(tmp_path, monkeypatch):
    """Point every module-level path constant at a throwaway directory.

    ``config`` reads ``GROOVIX_HOME`` at import time, so the constants are patched
    directly rather than relying on re-import ordering across the whole session.
    """
    from mixstem import config

    root = tmp_path / "groovix"
    monkeypatch.setenv("GROOVIX_HOME", str(root))
    monkeypatch.setattr(config, "GROOVIX_DIR", root)
    monkeypatch.setattr(config, "STATE_DIR", root / "MixStem" / "state")
    monkeypatch.setattr(config, "CACHE_DIR", root / "MixStem" / "cache")
    monkeypatch.setattr(config, "STEMS_DIR", root / "MixStem" / "cache" / "stems")
    monkeypatch.setattr(config, "LOG_DIR", root / "MixStem" / "logs")
    monkeypatch.setattr(config, "SETTINGS_PATH", root / "MixStem" / "state" / "settings.json")
    monkeypatch.setattr(config, "TAGDECK_DIR", root / "TagDeck")
    monkeypatch.setattr(
        config, "DRIVE_REGISTRY_PATH", root / "TagDeck" / "state" / "drives.json"
    )
    config.ensure_dirs()
    yield root


from mixstem.audio import stems as S  # noqa: E402 - must follow the env fixture import
from mixstem.contracts import STEM_NAMES, StemSeparator, StemSet  # noqa: E402


# ─────────────────────────────────────────────────────────────────────────────
# Protocol + device
# ─────────────────────────────────────────────────────────────────────────────


def test_separator_satisfies_the_contract_protocol():
    assert isinstance(S.DemucsSeparator(), StemSeparator)


def test_resolve_device_never_raises_and_honours_cpu():
    assert S.resolve_device("cpu") == "cpu"
    assert S.resolve_device("auto") in ("mps", "cpu")
    assert S.resolve_device("") in ("mps", "cpu")
    assert S.resolve_device("nonsense-backend") in ("mps", "cpu")


def test_explicit_mps_degrades_rather_than_raising():
    """A stale settings file asking for a backend this machine lacks must still boot."""
    assert S.resolve_device("mps") in ("mps", "cpu")


# ─────────────────────────────────────────────────────────────────────────────
# Availability states — the "is it downloading or is it hung" question
# ─────────────────────────────────────────────────────────────────────────────


def test_status_reports_weights_missing_as_its_own_state(monkeypatch):
    monkeypatch.setattr(S, "_weights_cached", lambda name: False)
    st = S.DemucsSeparator().status()
    assert st.state == "weights_missing"
    assert st.needs_download and not st.is_ready
    assert st.approx_download_mb == S.APPROX_WEIGHTS_MB
    assert "once" in st.message  # the copy must promise it is a one-time cost


def test_status_reports_ready_when_weights_are_cached(monkeypatch):
    monkeypatch.setattr(S, "_weights_cached", lambda name: True)
    sep = S.DemucsSeparator()
    st = sep.status()
    assert st.state == "ready"
    assert st.is_ready and sep.is_available()
    assert st.approx_download_mb is None


def test_status_reports_unavailable_when_demucs_cannot_be_imported(monkeypatch):
    sep = S.DemucsSeparator()
    monkeypatch.setattr(sep, "_probe_backend", lambda: ("", "boom"))
    st = sep.status()
    assert st.state == "unavailable"
    assert not st.is_ready and not st.needs_download
    assert st.detail == "boom"
    assert st.to_dict()["state"] == "unavailable"


def test_separate_refuses_to_download_without_permission(monkeypatch, tmp_path):
    """A job must not silently pull a gigabyte; the UI asks first."""
    monkeypatch.setattr(S, "_weights_cached", lambda name: False)
    src = tmp_path / "track.mp3"
    src.write_bytes(b"not really audio")
    with pytest.raises(S.ModelWeightsMissing):
        S.DemucsSeparator().separate(src, tmp_path / "out")


def test_separate_raises_file_not_found_for_a_missing_source(tmp_path):
    with pytest.raises(FileNotFoundError):
        S.DemucsSeparator().separate(tmp_path / "nope.mp3", tmp_path / "out")


def test_ensure_model_is_a_noop_when_already_ready(monkeypatch):
    monkeypatch.setattr(S, "_weights_cached", lambda name: True)
    seen: list[tuple[float, str]] = []
    st = S.DemucsSeparator().ensure_model(progress=lambda f, m: seen.append((f, m)))
    assert st.state == "ready"
    assert seen and seen[-1][0] == 1.0


# ─────────────────────────────────────────────────────────────────────────────
# Cache keys + manifest
# ─────────────────────────────────────────────────────────────────────────────


def test_cache_key_is_stable_and_model_specific(tmp_path):
    src = tmp_path / "track.mp3"
    src.write_bytes(b"x" * 128)
    a = S.stem_cache_key(src, "htdemucs")
    assert a == S.stem_cache_key(src, "htdemucs")
    assert a != S.stem_cache_key(src, "htdemucs_ft")
    assert len(a) == 16


def test_cache_key_changes_when_the_file_is_re_encoded(tmp_path):
    """Content identity, not name: a re-encode can shift the audio by a frame."""
    src = tmp_path / "track.mp3"
    src.write_bytes(b"x" * 128)
    before = S.stem_cache_key(src)
    src.write_bytes(b"y" * 256)
    os.utime(src, (1, 1))
    assert S.stem_cache_key(src) != before


def test_cache_key_survives_a_missing_file(tmp_path):
    """A status query on an unmounted drive must return a key, not raise."""
    assert len(S.stem_cache_key(tmp_path / "gone.mp3")) == 16


def test_cache_dir_lives_under_the_stems_cache(tmp_path):
    from mixstem import config

    src = tmp_path / "track.mp3"
    src.write_bytes(b"x")
    assert Path(config.STEMS_DIR) in S.cache_dir_for(src).parents


def _fake_stem_set(out: Path, src: Path, *, complete: bool = True) -> StemSet:
    """Create plausible stem files on disk and return the matching StemSet."""
    out.mkdir(parents=True, exist_ok=True)
    names = STEM_NAMES if complete else STEM_NAMES[:2]
    for name in names:
        (out / f"{name}.wav").write_bytes(b"\0" * 1024)
    return S._stemset_from_dir(out, src, ephemeral=True)


def test_manifest_round_trips_and_validates_the_source(tmp_path):
    src = tmp_path / "track.mp3"
    src.write_bytes(b"audio")
    out = tmp_path / "stems"
    stems = _fake_stem_set(out, src)

    S._write_manifest(out, stems, "htdemucs", src)
    manifest = S.read_manifest(out)

    assert manifest is not None
    assert manifest["model"] == "htdemucs"
    assert manifest["version"] == S.MANIFEST_VERSION
    assert S._manifest_matches(manifest, src, "htdemucs")
    assert not S._manifest_matches(manifest, src, "htdemucs_ft")

    # Touch the source: the cached stems no longer describe it.
    src.write_bytes(b"different audio entirely")
    assert not S._manifest_matches(manifest, src, "htdemucs")


def test_unreadable_manifest_is_a_cache_miss_not_a_crash(tmp_path):
    out = tmp_path / "stems"
    out.mkdir()
    assert S.read_manifest(out) is None  # absent
    (out / S.MANIFEST_NAME).write_text("{not json", encoding="utf-8")
    assert S.read_manifest(out) is None  # malformed
    (out / S.MANIFEST_NAME).write_text(json.dumps({"version": 999}), encoding="utf-8")
    assert S.read_manifest(out) is None  # from a future build


def test_reuse_skips_separation_when_the_manifest_matches(tmp_path, monkeypatch):
    monkeypatch.setattr(S, "_weights_cached", lambda name: True)
    src = tmp_path / "track.mp3"
    src.write_bytes(b"audio")
    out = tmp_path / "stems"
    stems = _fake_stem_set(out, src)
    S._write_manifest(out, stems, "htdemucs", src)

    sep = S.DemucsSeparator()

    def explode(*a, **k):  # pragma: no cover - must never be reached
        raise AssertionError("separation ran despite a valid cache")

    monkeypatch.setattr(sep, "_separate_via_api", explode)
    monkeypatch.setattr(sep, "_separate_via_cli", explode)

    got = sep.separate(src, out)
    assert got.is_complete
    assert {n: Path(p).name for n, p in got.paths.items() if p} == {
        n: f"{n}.wav" for n in STEM_NAMES
    }


def test_incomplete_cached_stems_are_not_reused(tmp_path):
    src = tmp_path / "track.mp3"
    src.write_bytes(b"audio")
    out = tmp_path / "stems"
    stems = _fake_stem_set(out, src, complete=False)
    S._write_manifest(out, stems, "htdemucs", src)
    assert S.DemucsSeparator()._reuse_cached(out, src, keep=False) is None


def test_stemset_bytes_ignores_missing_files(tmp_path):
    src = tmp_path / "track.mp3"
    src.write_bytes(b"audio")
    stems = _fake_stem_set(tmp_path / "stems", src)
    assert S.stemset_bytes(stems) == len(STEM_NAMES) * 1024
    Path(stems.drums).unlink()
    assert S.stemset_bytes(stems) == (len(STEM_NAMES) - 1) * 1024


# ─────────────────────────────────────────────────────────────────────────────
# Progress
# ─────────────────────────────────────────────────────────────────────────────


def test_progress_never_goes_backwards():
    """Demucs restarts its chunk offsets per submodel; a bar that rewinds reads as a bug."""
    seen: list[float] = []
    emit = S._MonotonicProgress(lambda f, m: seen.append(f))
    for f in (0.0, 0.4, 0.9, 0.2, 0.95, 1.0):
        emit(f, "x")
    assert seen == sorted(seen)
    assert seen[-1] == 1.0


def test_progress_clamps_and_survives_garbage():
    seen: list[float] = []
    emit = S._MonotonicProgress(lambda f, m: seen.append(f))
    emit(-3.0, "x")
    emit(float("nan"), "x")
    emit(17.0, "x")
    assert seen == [0.0, 0.0, 1.0]


def test_progress_tolerates_a_callback_that_raises():
    """A broken progress sink must not take down a ten-minute separation."""
    def boom(f, m):
        raise RuntimeError("UI went away")

    emit = S._MonotonicProgress(boom)
    emit(0.5, "x")  # must not raise
    S._MonotonicProgress(None)(0.5, "x")


def test_demucs_callback_maps_chunk_offsets_onto_a_fraction():
    seen: list[float] = []
    sep = S.DemucsSeparator()
    cb = sep._make_demucs_callback(S._MonotonicProgress(lambda f, m: seen.append(f)), "x")

    cb({"models": 1, "model_idx_in_bag": 0, "shift_idx": 0, "audio_length": 1000,
        "segment_offset": 0, "state": "start"})
    cb({"models": 1, "model_idx_in_bag": 0, "shift_idx": 0, "audio_length": 1000,
        "segment_offset": 500, "state": "start"})
    cb({"models": 1, "model_idx_in_bag": 0, "shift_idx": 0, "audio_length": 1000,
        "segment_offset": 1000, "state": "end"})

    assert seen == pytest.approx([0.0, 0.5, 1.0])


def test_demucs_callback_spreads_a_bag_of_models_across_the_bar():
    """htdemucs_ft is four models; the second must start at the halfway mark."""
    seen: list[float] = []
    sep = S.DemucsSeparator()
    cb = sep._make_demucs_callback(S._MonotonicProgress(lambda f, m: seen.append(f)), "x")
    cb({"models": 4, "model_idx_in_bag": 2, "shift_idx": 0, "audio_length": 100,
        "segment_offset": 0})
    assert seen[-1] == pytest.approx(0.5)


def test_demucs_callback_ignores_a_malformed_dict():
    sep = S.DemucsSeparator()
    cb = sep._make_demucs_callback(S._MonotonicProgress(None), "x")
    cb({})
    cb({"models": "banana", "audio_length": 0})  # must not raise


# ─────────────────────────────────────────────────────────────────────────────
# Stem writing
# ─────────────────────────────────────────────────────────────────────────────


class _FakeTensor:
    """Minimal stand-in for a torch tensor, so these tests need not import torch."""

    def __init__(self, array: np.ndarray) -> None:
        self._array = array

    def detach(self):
        return self

    def to(self, _device):
        return self

    def numpy(self):
        return self._array


def test_write_stems_produces_one_float_wav_per_stem(tmp_path):
    sf = pytest.importorskip("soundfile")
    out = tmp_path / "stems"
    out.mkdir()
    sources = {
        name: _FakeTensor(np.tile(np.linspace(-1.5, 1.5, 4410, dtype=np.float32), (2, 1)))
        for name in STEM_NAMES
    }
    S.DemucsSeparator()._write_stems(sources, out, 44100)

    for name in STEM_NAMES:
        p = out / f"{name}.wav"
        assert p.is_file()
        data, sr = sf.read(str(p), dtype="float32", always_2d=True)
        assert sr == 44100
        assert data.shape == (4410, 2)  # transposed to (samples, channels)
        # Float output must NOT have been rescaled to fit +/-1.0: the renderer needs the
        # model's real levels to gain-stage the stems against each other.
        assert data.max() > 1.4
    # No partial files left behind, and none of them can be mistaken for a stem.
    assert sorted(p.name for p in out.iterdir()) == [f"{n}.wav" for n in sorted(STEM_NAMES)]


def test_write_stems_keeps_six_lanes_and_drops_only_unknown_sources(tmp_path):
    """htdemucs_6s emits guitar/piano; STEM_NAMES now covers all six, so they are kept.

    Only a genuinely unknown source name (e.g. a future model's extra stem) is dropped.
    """
    pytest.importorskip("soundfile")
    out = tmp_path / "stems"
    out.mkdir()
    sources = {
        "drums": _FakeTensor(np.zeros((2, 4410), dtype=np.float32)),
        "guitar": _FakeTensor(np.zeros((2, 4410), dtype=np.float32)),
        "piano": _FakeTensor(np.zeros((2, 4410), dtype=np.float32)),
        "kazoo": _FakeTensor(np.zeros((2, 4410), dtype=np.float32)),  # unknown → dropped
    }
    S.DemucsSeparator()._write_stems(sources, out, 44100)
    assert (out / "drums.wav").is_file()
    assert (out / "guitar.wav").is_file()
    assert (out / "piano.wav").is_file()
    assert not (out / "kazoo.wav").exists()


# ─────────────────────────────────────────────────────────────────────────────
# Deletion paths — the ones that can hurt
# ─────────────────────────────────────────────────────────────────────────────


def test_cleanup_refuses_to_delete_persistent_stems(tmp_path):
    src = tmp_path / "track.mp3"
    src.write_bytes(b"audio")
    stems = _fake_stem_set(tmp_path / "stems", src)
    stems.is_ephemeral = False

    assert S.cleanup_stems(stems) == 0
    assert Path(stems.drums).is_file()

    assert S.cleanup_stems(stems, force=True) == len(STEM_NAMES)
    assert not Path(stems.drums).exists()


def test_cleanup_deletes_ephemeral_stems_and_the_cache_directory(tmp_path):
    from mixstem import config

    src = tmp_path / "track.mp3"
    src.write_bytes(b"audio")
    out = S.cache_dir_for(src)
    stems = _fake_stem_set(out, src)
    S._write_manifest(out, stems, "htdemucs", src)

    assert S.cleanup_stems(stems) == len(STEM_NAMES)
    assert not out.exists()
    assert Path(config.STEMS_DIR).is_dir()  # the cache root itself survives


def test_cleanup_never_removes_a_directory_outside_the_stems_cache(tmp_path):
    """out_dir is caller supplied. A bug there must cost four wav files, never a tree."""
    src = tmp_path / "track.mp3"
    src.write_bytes(b"audio")
    music = tmp_path / "Music"
    stems = _fake_stem_set(music, src)
    (music / "irreplaceable.aiff").write_bytes(b"the user's actual record")

    S.cleanup_stems(stems)

    assert music.is_dir()
    assert (music / "irreplaceable.aiff").is_file()


def test_cleanup_survives_already_deleted_files(tmp_path):
    src = tmp_path / "track.mp3"
    src.write_bytes(b"audio")
    stems = _fake_stem_set(tmp_path / "stems", src)
    S.cleanup_stems(stems)
    S.cleanup_stems(stems)  # idempotent: must not raise


def test_purge_and_cache_accounting_round_trip(tmp_path):
    from mixstem import db

    src = tmp_path / "track.mp3"
    src.write_bytes(b"audio")
    out = S.cache_dir_for(src)
    stems = _fake_stem_set(out, src)
    S._write_manifest(out, stems, "htdemucs", src)

    conn = db.connect()
    try:
        S.DemucsSeparator()._record(stems, keep=True, conn=conn)
        assert db.stems_cache_bytes(conn) == len(STEM_NAMES) * 1024
        row = db.get_stems(conn, src)
        assert row is not None and row["persistent"] is True

        assert S.purge_stems(src, conn=conn) == len(STEM_NAMES)
        assert db.get_stems(conn, src) is None
        assert db.stems_cache_bytes(conn) == 0
    finally:
        conn.close()
    assert not out.exists()


def test_enforce_cache_limit_evicts_least_recently_used(tmp_path):
    from mixstem import db

    conn = db.connect()
    try:
        made = []
        for i in range(3):
            src = tmp_path / f"track{i}.mp3"
            src.write_bytes(b"audio" + bytes([i]))
            out = S.cache_dir_for(src)
            stems = _fake_stem_set(out, src)
            S._write_manifest(out, stems, "htdemucs", src)
            S.DemucsSeparator()._record(stems, keep=True, conn=conn)
            # Force a distinct, ascending last_used so LRU order is deterministic.
            conn.execute(
                "UPDATE stems_cache SET last_used = ? WHERE source_path = ?",
                (1000 + i, str(src)),
            )
            conn.commit()
            made.append((src, out))

        per_set = len(STEM_NAMES) * 1024
        total = db.stems_cache_bytes(conn)
        assert total == 3 * per_set

        # Allow room for two of the three sets.
        evicted = S.enforce_cache_limit((2 * per_set) / 1024**3, conn=conn)
        assert evicted == 1
        assert db.get_stems(conn, made[0][0]) is None  # the oldest went
        assert db.get_stems(conn, made[2][0]) is not None
    finally:
        conn.close()


def test_cached_stems_finds_a_complete_set_and_ignores_a_stale_one(tmp_path):
    src = tmp_path / "track.mp3"
    src.write_bytes(b"audio")
    out = S.cache_dir_for(src)
    stems = _fake_stem_set(out, src)
    S._write_manifest(out, stems, "htdemucs", src)

    hit = S.cached_stems(src)
    assert hit is not None and hit.is_complete
    assert hit.is_ephemeral

    Path(hit.drums).unlink()
    assert S.cached_stems(src) is None


def test_recording_stems_never_fails_a_job(tmp_path, monkeypatch):
    """Bookkeeping is not the job. A broken DB must not lose a ten-minute separation."""
    from mixstem import db as db_module

    def boom(*a, **k):
        raise RuntimeError("disk is on fire")

    monkeypatch.setattr(db_module, "connect", boom)
    src = tmp_path / "track.mp3"
    src.write_bytes(b"audio")
    stems = _fake_stem_set(tmp_path / "stems", src)
    S.DemucsSeparator()._record(stems, keep=False, conn=None)  # must not raise


def test_module_imports_without_torch_or_demucs():
    """The Flask process imports this to answer a status call; it must stay cheap."""
    module = importlib.import_module("mixstem.audio.stems")
    source = Path(module.__file__).read_text(encoding="utf-8")
    header = source.split("class SeparationError", 1)[0]
    for heavy in ("import torch", "import demucs", "import soundfile", "import librosa"):
        assert f"\n{heavy}" not in header, f"{heavy} must be deferred, not module-level"
