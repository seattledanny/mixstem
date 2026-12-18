"""6-stem + session-kept-stems tests for :mod:`mixstem.audio.stems`.

Everything here exercises the path/cache/keep logic WITHOUT a real Demucs run: separation is
either short-circuited by a pre-seeded cache (manifest + fake stem files) or replaced with a
fake ``_run_separation`` that writes plausible files. That keeps the suite fast and offline
while still covering the parts most likely to break:

* the 4-vs-6 completeness rule that decides whether a cached set is reused or re-separated
  (the back-compat linchpin — a 4-stem cache must NOT be re-separated just because
  ``StemSet.is_complete`` now means "all six");
* session-kept stems: where they land, that they are marked persistent, and that
  ``clear_session_stems`` reclaims exactly one track's folder and nothing outside the root;
* the 6-stem→4-stem fallback.

``GROOVIX_HOME`` and every path constant (including ``SESSION_STEMS_DIR``) are redirected to
a throwaway dir before ``mixstem.audio.stems`` is imported, so no test can touch the real
cache.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolated_groovix_home(tmp_path, monkeypatch):
    """Point every module-level path constant at a throwaway directory.

    Mirrors the fixture in ``test_stems.py`` but ALSO patches ``SESSION_STEMS_DIR`` and the
    ``session_stems_dir`` root, since those are what the Custom Section Builder's kept stems
    hang off of.
    """
    from mixstem import config

    root = tmp_path / "groovix"
    cache = root / "MixStem" / "cache"
    monkeypatch.setenv("GROOVIX_HOME", str(root))
    monkeypatch.setattr(config, "GROOVIX_DIR", root)
    monkeypatch.setattr(config, "STATE_DIR", root / "MixStem" / "state")
    monkeypatch.setattr(config, "CACHE_DIR", cache)
    monkeypatch.setattr(config, "STEMS_DIR", cache / "stems")
    monkeypatch.setattr(config, "SESSION_STEMS_DIR", cache / "session-stems")
    monkeypatch.setattr(config, "LOG_DIR", root / "MixStem" / "logs")
    monkeypatch.setattr(config, "SETTINGS_PATH", root / "MixStem" / "state" / "settings.json")
    monkeypatch.setattr(config, "TAGDECK_DIR", root / "TagDeck")
    monkeypatch.setattr(
        config, "DRIVE_REGISTRY_PATH", root / "TagDeck" / "state" / "drives.json"
    )
    config.ensure_dirs()
    yield root


from mixstem import config  # noqa: E402 - must follow the env fixture import
from mixstem.audio import stems as S  # noqa: E402
from mixstem.contracts import (  # noqa: E402
    EXTRA_STEM_NAMES,
    FOUR_STEM_NAMES,
    STEM_NAMES,
    StemSet,
)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────


def _seed_stems(out: Path, src: Path, names, *, model: str) -> StemSet:
    """Create fake stem files for ``names`` in ``out`` plus a matching manifest.

    Returns the :class:`StemSet` the separator would have produced. Byte sizes differ per
    stem so accounting bugs surface.
    """
    out.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(names):
        (out / f"{name}{S._STEM_EXT}").write_bytes(b"\0" * (1024 + i))
    stems = S._stemset_from_dir(out, src, ephemeral=True)
    S._write_manifest(out, stems, model, src)
    return stems


def _make_src(tmp_path: Path, name: str = "track.mp3") -> Path:
    src = tmp_path / name
    src.write_bytes(b"audio-bytes")
    return src


# ─────────────────────────────────────────────────────────────────────────────
# Model → stem palette
# ─────────────────────────────────────────────────────────────────────────────


def test_is_six_stem_model_recognises_the_6s_suffix():
    assert S.is_six_stem_model("htdemucs_6s")
    assert not S.is_six_stem_model("htdemucs")
    assert not S.is_six_stem_model("htdemucs_ft")
    assert not S.is_six_stem_model("")
    assert not S.is_six_stem_model(None)


def test_expected_stems_for_model_is_four_or_six():
    assert S.expected_stems_for_model("htdemucs") == FOUR_STEM_NAMES
    assert S.expected_stems_for_model("htdemucs_ft") == FOUR_STEM_NAMES
    assert S.expected_stems_for_model("htdemucs_6s") == STEM_NAMES
    assert len(S.expected_stems_for_model("htdemucs_6s")) == 6


# ─────────────────────────────────────────────────────────────────────────────
# _stemset_from_dir now fills guitar/piano
# ─────────────────────────────────────────────────────────────────────────────


def test_stemset_from_dir_populates_guitar_and_piano_when_present(tmp_path):
    src = _make_src(tmp_path)
    out = tmp_path / "stems"
    _seed_stems(out, src, STEM_NAMES, model="htdemucs_6s")
    stems = S._stemset_from_dir(out, src, ephemeral=True)
    assert stems.guitar is not None and Path(stems.guitar).is_file()
    assert stems.piano is not None and Path(stems.piano).is_file()
    assert stems.has_six_stems
    assert stems.is_four_stem_complete
    assert set(stems.available) == set(STEM_NAMES)


def test_stemset_from_dir_leaves_guitar_piano_none_for_a_four_stem_dir(tmp_path):
    src = _make_src(tmp_path)
    out = tmp_path / "stems"
    _seed_stems(out, src, FOUR_STEM_NAMES, model="htdemucs")
    stems = S._stemset_from_dir(out, src, ephemeral=True)
    assert stems.guitar is None and stems.piano is None
    assert stems.is_four_stem_complete
    assert not stems.has_six_stems
    assert not stems.is_complete  # "complete" now means all six


# ─────────────────────────────────────────────────────────────────────────────
# session_cache_dir_for
# ─────────────────────────────────────────────────────────────────────────────


def test_session_cache_dir_lives_under_session_root_and_is_model_scoped(tmp_path):
    src = _make_src(tmp_path)
    four = S.session_cache_dir_for(src, "htdemucs")
    six = S.session_cache_dir_for(src, "htdemucs_6s")
    assert Path(config.SESSION_STEMS_DIR) in four.parents
    assert Path(config.SESSION_STEMS_DIR) in six.parents
    # Same track, different model → different folder, shared per-track parent.
    assert four != six
    assert four.parent == six.parent == config.session_stems_dir(src)
    assert four.name == "htdemucs" and six.name == "htdemucs_6s"


def test_session_cache_dir_is_not_under_the_render_scratch_cache(tmp_path):
    """The two roots must be physically separate so per-render cleanup can't wipe them."""
    src = _make_src(tmp_path)
    session = S.session_cache_dir_for(src, "htdemucs_6s")
    assert Path(config.STEMS_DIR) not in session.parents


# ─────────────────────────────────────────────────────────────────────────────
# Model-aware reuse — the back-compat linchpin
# ─────────────────────────────────────────────────────────────────────────────


def test_four_stem_cache_is_reused_by_a_four_stem_separator(tmp_path):
    """A cached htdemucs set must be reused even though is_complete (all six) is False."""
    src = _make_src(tmp_path)
    out = S.cache_dir_for(src, "htdemucs")
    _seed_stems(out, src, FOUR_STEM_NAMES, model="htdemucs")
    sep = S.DemucsSeparator("htdemucs")
    reused = sep._reuse_cached(out, src, keep=False)
    assert reused is not None
    assert reused.is_four_stem_complete
    assert not reused.has_six_stems


def test_four_stem_cache_is_not_enough_for_a_six_stem_separator(tmp_path):
    """A 6-stem separator must NOT accept a 4-stem cache — it re-separates for guitar/piano."""
    src = _make_src(tmp_path)
    out = S.session_cache_dir_for(src, "htdemucs_6s")
    _seed_stems(out, src, FOUR_STEM_NAMES, model="htdemucs_6s")
    sep = S.DemucsSeparator("htdemucs_6s")
    assert sep._reuse_cached(out, src, keep=True) is None


def test_six_stem_cache_is_reused_by_a_six_stem_separator(tmp_path):
    src = _make_src(tmp_path)
    out = S.session_cache_dir_for(src, "htdemucs_6s")
    _seed_stems(out, src, STEM_NAMES, model="htdemucs_6s")
    sep = S.DemucsSeparator("htdemucs_6s")
    reused = sep._reuse_cached(out, src, keep=True)
    assert reused is not None and reused.has_six_stems


def test_cached_stems_is_model_aware(tmp_path):
    src = _make_src(tmp_path)
    # A 4-stem cache under the 4-stem model's dir is a hit for htdemucs...
    four_dir = S.cache_dir_for(src, "htdemucs")
    _seed_stems(four_dir, src, FOUR_STEM_NAMES, model="htdemucs")
    hit4 = S.cached_stems(src, "htdemucs")
    assert hit4 is not None and hit4.is_four_stem_complete and not hit4.has_six_stems
    # ...and a miss for htdemucs_6s (its dir/model differ), which forces a 6-stem run.
    assert S.cached_stems(src, "htdemucs_6s") is None


def test_separate_reuses_a_four_stem_cache_without_running_demucs(tmp_path, monkeypatch):
    """End-to-end regression guard: separate() returns the cache and never separates."""
    src = _make_src(tmp_path)
    out = S.cache_dir_for(src, "htdemucs")
    _seed_stems(out, src, FOUR_STEM_NAMES, model="htdemucs")
    sep = S.DemucsSeparator("htdemucs")

    def explode(*a, **k):  # pragma: no cover - must not be reached
        raise AssertionError("separation ran despite a valid 4-stem cache")

    monkeypatch.setattr(sep, "_run_separation", explode)
    got = sep.separate(src, out)
    assert got.is_four_stem_complete


# ─────────────────────────────────────────────────────────────────────────────
# Constructor model selection
# ─────────────────────────────────────────────────────────────────────────────


def test_constructor_six_stem_flag_picks_the_6s_model():
    assert S.DemucsSeparator(six_stem=True).model_name == "htdemucs_6s"
    assert S.DemucsSeparator(six_stem=True).is_six_stem
    assert S.DemucsSeparator(six_stem=False).model_name == "htdemucs"
    assert not S.DemucsSeparator(six_stem=False).is_six_stem
    # An explicit model always wins over the flag.
    assert S.DemucsSeparator("htdemucs", six_stem=True).model_name == "htdemucs"


def test_constructor_honours_the_six_stem_setting_when_no_preference(monkeypatch):
    cfg = config.Settings(six_stem=True)
    assert S.DemucsSeparator(settings=cfg).model_name == "htdemucs_6s"
    cfg2 = config.Settings(six_stem=False)
    assert S.DemucsSeparator(settings=cfg2).model_name == "htdemucs"


# ─────────────────────────────────────────────────────────────────────────────
# Session separation — kept, persistent, recorded
# ─────────────────────────────────────────────────────────────────────────────


def test_separate_session_reuses_kept_stems_and_marks_them_persistent(tmp_path):
    from mixstem import db

    src = _make_src(tmp_path)
    out = S.session_cache_dir_for(src, "htdemucs_6s")
    _seed_stems(out, src, STEM_NAMES, model="htdemucs_6s")

    sep = S.DemucsSeparator("htdemucs_6s")
    conn = db.connect()
    try:
        stems = sep.separate_session(src, conn=conn)
        # Reused from the session dir, kept (not ephemeral), full 6-stem palette.
        assert Path(config.SESSION_STEMS_DIR) in Path(stems.drums).parents
        assert stems.is_ephemeral is False
        assert stems.has_six_stems
        # Recorded as persistent so cleanup_stems / eviction treat it as kept.
        row = db.get_stems(conn, src)
        assert row is not None and row["persistent"] is True
    finally:
        conn.close()


def test_separate_session_writes_into_the_session_dir(tmp_path, monkeypatch):
    """With no cache, separate_session runs the model INTO the per-track session folder."""
    src = _make_src(tmp_path)
    expected_out = S.session_cache_dir_for(src, "htdemucs_6s")
    sep = S.DemucsSeparator("htdemucs_6s")

    captured = {}

    def fake_run(src_arg, out_arg, emit, *, keep, conn):
        captured["out"] = Path(out_arg)
        captured["keep"] = keep
        return _seed_stems(Path(out_arg), src_arg, STEM_NAMES, model="htdemucs_6s")

    monkeypatch.setattr(sep, "_run_separation", fake_run)
    stems = sep.separate_session(src)
    assert captured["out"] == expected_out
    assert captured["keep"] is True  # session stems are always kept
    assert stems.has_six_stems


# ─────────────────────────────────────────────────────────────────────────────
# 6-stem → 4-stem fallback
# ─────────────────────────────────────────────────────────────────────────────


def test_six_stem_failure_falls_back_to_four_stems(tmp_path, monkeypatch):
    src = _make_src(tmp_path)
    out = tmp_path / "stems"
    sep = S.DemucsSeparator("htdemucs_6s")
    assert sep._fallback_model_name == "htdemucs"

    calls: list[str] = []

    def fake_run(src_arg, out_arg, emit, *, keep, conn):
        calls.append(sep.model_name)
        if sep.is_six_stem:
            raise S.ModelWeightsMissing("6s weights not downloaded")
        # Fallback (4-stem) run succeeds.
        return _seed_stems(Path(out_arg), src_arg, FOUR_STEM_NAMES, model="htdemucs")

    monkeypatch.setattr(sep, "_run_separation", fake_run)
    stems = sep.separate(src, out, fallback=True)

    assert calls == ["htdemucs_6s", "htdemucs"]  # tried 6s, then fell back
    assert sep.model_name == "htdemucs"  # separator switched
    assert stems.is_four_stem_complete
    assert not stems.has_six_stems  # guitar/piano flagged absent


def test_fallback_is_off_by_default_so_the_error_propagates(tmp_path, monkeypatch):
    src = _make_src(tmp_path)
    out = tmp_path / "stems"
    sep = S.DemucsSeparator("htdemucs_6s")

    def fake_run(*a, **k):
        raise S.ModelWeightsMissing("6s weights not downloaded")

    monkeypatch.setattr(sep, "_run_separation", fake_run)
    with pytest.raises(S.ModelWeightsMissing):
        sep.separate(src, out)  # fallback defaults to False


def test_a_four_stem_separator_does_not_fall_back(tmp_path, monkeypatch):
    """Fallback only applies to a 6-stem separator; a 4-stem failure is terminal."""
    src = _make_src(tmp_path)
    out = tmp_path / "stems"
    sep = S.DemucsSeparator("htdemucs")

    def fake_run(*a, **k):
        raise S.SeparationError("boom")

    monkeypatch.setattr(sep, "_run_separation", fake_run)
    with pytest.raises(S.SeparationError):
        sep.separate(src, out, fallback=True)


# ─────────────────────────────────────────────────────────────────────────────
# clear_session_stems — reclaim on unload, guarded
# ─────────────────────────────────────────────────────────────────────────────


def test_clear_session_stems_removes_the_track_folder_and_forgets_the_row(tmp_path):
    from mixstem import db

    src = _make_src(tmp_path)
    out = S.session_cache_dir_for(src, "htdemucs_6s")
    _seed_stems(out, src, STEM_NAMES, model="htdemucs_6s")
    parent = config.session_stems_dir(src)
    assert parent.is_dir()

    conn = db.connect()
    try:
        S.DemucsSeparator("htdemucs_6s")._record(
            S._stemset_from_dir(out, src, ephemeral=False), keep=True, conn=conn
        )
        assert db.get_stems(conn, src) is not None
        freed = S.clear_session_stems(src, conn=conn)
        assert freed > 0
        assert not parent.exists()  # the whole per-track folder is gone
        assert db.get_stems(conn, src) is None  # DB row forgotten
    finally:
        conn.close()


def test_clear_session_stems_removes_every_model_for_the_track(tmp_path):
    src = _make_src(tmp_path)
    four = S.session_cache_dir_for(src, "htdemucs")
    six = S.session_cache_dir_for(src, "htdemucs_6s")
    _seed_stems(four, src, FOUR_STEM_NAMES, model="htdemucs")
    _seed_stems(six, src, STEM_NAMES, model="htdemucs_6s")
    S.clear_session_stems(src)
    assert not four.exists() and not six.exists()
    assert not config.session_stems_dir(src).exists()


def test_clear_session_stems_is_a_noop_when_nothing_was_kept(tmp_path):
    src = _make_src(tmp_path)
    assert S.clear_session_stems(src) == 0


def test_clear_session_stems_only_touches_this_track(tmp_path):
    a = _make_src(tmp_path, "a.mp3")
    b = _make_src(tmp_path, "b.mp3")
    out_a = S.session_cache_dir_for(a, "htdemucs_6s")
    out_b = S.session_cache_dir_for(b, "htdemucs_6s")
    _seed_stems(out_a, a, STEM_NAMES, model="htdemucs_6s")
    _seed_stems(out_b, b, STEM_NAMES, model="htdemucs_6s")
    S.clear_session_stems(a)
    assert not config.session_stems_dir(a).exists()
    assert config.session_stems_dir(b).is_dir()  # the other track survives


def test_rmtree_if_under_refuses_paths_outside_the_root(tmp_path):
    """The containment guard is what keeps a bad key from deleting the user's files."""
    outside = tmp_path / "precious"
    outside.mkdir()
    (outside / "record.aiff").write_bytes(b"irreplaceable")
    freed = S._rmtree_if_under(outside, config.SESSION_STEMS_DIR)
    assert freed == 0
    assert outside.is_dir() and (outside / "record.aiff").is_file()


def test_clear_all_session_stems_wipes_the_whole_root(tmp_path):
    a = _make_src(tmp_path, "a.mp3")
    b = _make_src(tmp_path, "b.mp3")
    _seed_stems(S.session_cache_dir_for(a, "htdemucs_6s"), a, STEM_NAMES, model="htdemucs_6s")
    _seed_stems(S.session_cache_dir_for(b, "htdemucs"), b, FOUR_STEM_NAMES, model="htdemucs")
    freed = S.clear_all_session_stems()
    assert freed > 0
    assert not config.session_stems_dir(a).exists()
    assert not config.session_stems_dir(b).exists()
    assert Path(config.SESSION_STEMS_DIR).is_dir()  # the root itself survives


def test_session_stems_survive_ordinary_cleanup(tmp_path):
    """cleanup_stems must never delete a persistent (session) set — that's clear's job."""
    src = _make_src(tmp_path)
    out = S.session_cache_dir_for(src, "htdemucs_6s")
    _seed_stems(out, src, STEM_NAMES, model="htdemucs_6s")
    stems = S._stemset_from_dir(out, src, ephemeral=False)  # kept = persistent
    assert S.cleanup_stems(stems) == 0
    assert out.is_dir() and stems.has_six_stems
