"""Tests for the allin1 settings-ization in :mod:`mixstem.config` (Stage 1).

Covers the section-detector default, the interpreter/script resolution (explicit override
vs frozen bundle vs dev proto venv), and the frozen-sidecar detection helper. The frozen
lookup is monkeypatched so the presence or absence of a built ``dist/allin1-sidecar`` on
the dev machine never makes these flaky.
"""

from __future__ import annotations

import sys
from pathlib import Path

from mixstem import config


def test_default_section_detector_matches_platform() -> None:
    """macOS defaults to allin1 (owner decision); other platforms to librosa."""
    expected = "allin1" if sys.platform == "darwin" else "librosa"
    assert config.DEFAULT_SECTION_DETECTOR == expected
    assert config.Settings().section_detector == expected


def test_explicit_allin1_paths_win(tmp_path) -> None:
    """An explicit interpreter/script in settings overrides all resolution."""
    py = tmp_path / "py"
    scr = tmp_path / "sidecar.py"
    s = config.Settings(allin1_python=str(py), allin1_sidecar_script=str(scr))
    assert s.resolved_allin1_python() == py
    assert s.resolved_allin1_sidecar_script() == scr


def test_dev_default_uses_proto_venv_when_no_frozen(monkeypatch) -> None:
    """With no frozen bundle and no override, resolution points at the dev proto venv +
    the repo sidecar script."""
    monkeypatch.setattr(config, "frozen_allin1_sidecar", lambda: None)
    s = config.Settings()
    assert s.resolved_allin1_python() == config.ALLIN1_PROTO_PYTHON
    assert s.resolved_allin1_sidecar_script() == config.ALLIN1_SIDECAR_SCRIPT


def test_frozen_bundle_used_when_present(monkeypatch, tmp_path) -> None:
    """When a frozen sidecar exists and nothing is overridden, the interpreter resolves to
    the frozen executable and the script resolves to None (embedded)."""
    fake_exe = tmp_path / "allin1-sidecar"
    fake_exe.write_text("")
    monkeypatch.setattr(config, "frozen_allin1_sidecar", lambda: fake_exe)
    s = config.Settings()
    assert s.resolved_allin1_python() == fake_exe
    assert s.resolved_allin1_sidecar_script() is None


def test_settings_roundtrip_includes_allin1_fields() -> None:
    """The new fields survive to_dict/from_dict so they persist in settings.json."""
    s = config.Settings(allin1_python="/x/py", allin1_sidecar_script="/x/s.py",
                         section_detector="hybrid")
    back = config.Settings.from_dict(s.to_dict())
    assert back.allin1_python == "/x/py"
    assert back.allin1_sidecar_script == "/x/s.py"
    assert back.section_detector == "hybrid"


def test_frozen_allin1_sidecar_returns_none_without_build(monkeypatch) -> None:
    """The detection helper returns None when neither a frozen backend nor a dist build is
    present — pointed at an empty repo root so a real dist/ build on this machine can't leak
    in."""
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    monkeypatch.setattr(config, "_REPO_ROOT", Path("/no/such/repo/root"))
    assert config.frozen_allin1_sidecar() is None
