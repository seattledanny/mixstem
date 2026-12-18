"""Paths and user settings for MixStem.

Two responsibilities, kept in one small module so nothing else in the codebase has to
know where anything lives:

1. **Path resolution.** Where MixStem's own state goes, and how to find TagDeck's shared
   ``library.db`` (ARCHITECTURE §4/§5). Nothing here hardcodes ``/Volumes/...`` —
   the drive is always resolved through TagDeck's registry, so a volume rename or an
   unmounted drive degrades to "drive not mounted" instead of a stack trace.

2. **Settings.** A single JSON file the user's preferences round-trip through.

Nothing in this module imports torch, demucs or any audio library — it must stay cheap so
the Flask process can resolve paths at import time.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Literal

log = logging.getLogger(__name__)

__all__ = [
    "APP_NAME",
    "PACKAGE_NAME",
    "GROOVIX_DIR",
    "STATE_DIR",
    "CACHE_DIR",
    "STEMS_DIR",
    "SESSION_STEMS_DIR",
    "LOG_DIR",
    "SETTINGS_PATH",
    "TAGDECK_DIR",
    "DRIVE_REGISTRY_PATH",
    "Device",
    "OutputFormat",
    "SectionDetector",
    "DEFAULT_SECTION_DETECTOR",
    "ALLIN1_PROTO_PYTHON",
    "ALLIN1_SIDECAR_SCRIPT",
    "frozen_allin1_sidecar",
    "Settings",
    "ensure_dirs",
    "active_drive_id",
    "active_drive_folder",
    "library_db_path",
    "mixstem_db_path",
    "readyset_db_path",
    "default_output_dir",
    "session_stems_dir",
    "load_settings",
    "save_settings",
]

APP_NAME = "MixStem"
PACKAGE_NAME = "mixstem"

# ─────────────────────────────────────────────────────────────────────────────
# Base directories
# ─────────────────────────────────────────────────────────────────────────────

#: Suite root. Overridable via ``GROOVIX_HOME`` so tests never touch the real one.
GROOVIX_DIR = Path(
    os.environ.get(
        "GROOVIX_HOME",
        Path.home() / "Library" / "Application Support" / "Groovix",
    )
)

#: This product's private, writeable state (ARCHITECTURE §4).
STATE_DIR = GROOVIX_DIR / APP_NAME / "state"

#: Scratch space. Stems land here by default and are deleted after render unless the
#: user opted into keeping them ("ephemeral stems, persistent edits").
CACHE_DIR = GROOVIX_DIR / APP_NAME / "cache"
STEMS_DIR = CACHE_DIR / "stems"

#: Kept-for-the-session stems for the loaded track (the Custom Section Builder).
#: Separate from ``STEMS_DIR`` on purpose: render scratch under ``STEMS_DIR`` is deleted
#: per-render, whereas these persist while a track is loaded so auditioning layers is
#: instant, then are cleared on unload. Keeping the two roots apart means a render's
#: ephemeral cleanup can never wipe the session's kept stems, and vice-versa.
SESSION_STEMS_DIR = CACHE_DIR / "session-stems"
LOG_DIR = GROOVIX_DIR / APP_NAME / "logs"

SETTINGS_PATH = STATE_DIR / "settings.json"

#: TagDeck owns the shared library. We only ever read from here.
TAGDECK_DIR = GROOVIX_DIR / "TagDeck"
DRIVE_REGISTRY_PATH = TAGDECK_DIR / "state" / "drives.json"

Device = Literal["mps", "cpu", "auto"]
OutputFormat = Literal["aiff", "wav", "mp3"]
SectionDetector = Literal["librosa", "allin1", "hybrid"]


# ─────────────────────────────────────────────────────────────────────────────
# allin1 section-detection sidecar location
# ─────────────────────────────────────────────────────────────────────────────
#
# allin1 runs as an isolated subprocess (Python 3.11 + torch 2.2.2 + natten + madmom)
# because its stack cannot share MixStem's 3.13 interpreter. Where that subprocess lives
# depends on how MixStem is deployed:
#
#   * FROZEN (the shipped .app): a self-contained PyInstaller bundle built from
#     ``packaging/allin1-sidecar.spec``. Its entry executable is invoked directly with the
#     sidecar CLI args — there is no separate ``.py`` script to pass.
#   * DEV: the proto venv's python running ``packaging/allin1_sidecar.py`` from this repo.
#
# :func:`frozen_allin1_sidecar` finds the bundle when it exists; otherwise the dev proto
# venv is used. A missing/failed sidecar always degrades to the librosa map (never fatal).

#: The dev proto venv interpreter — the only one that can import allin1 from source.
ALLIN1_PROTO_PYTHON: Path = Path.home() / "groovix-allin1-proto" / ".venv" / "bin" / "python"

_REPO_ROOT: Path = Path(__file__).resolve().parents[1]

#: The sidecar script shipped in this repo, run by :data:`ALLIN1_PROTO_PYTHON` in dev.
ALLIN1_SIDECAR_SCRIPT: Path = _REPO_ROOT / "packaging" / "allin1_sidecar.py"

#: Basenames the frozen allin1 sidecar entry executable can have.
_FROZEN_ALLIN1_NAMES = ("allin1-sidecar", "allin1-sidecar.exe")

#: macOS gets allin1 as the default section source (best-in-class); other platforms have no
#: allin1 sidecar yet, so they default to the always-available librosa segmenter. A missing
#: sidecar falls back to librosa regardless, so this only sets the *preferred* source.
DEFAULT_SECTION_DETECTOR: SectionDetector = "allin1" if sys.platform == "darwin" else "librosa"


def frozen_allin1_sidecar() -> Path | None:
    """Locate the frozen allin1 sidecar executable, or ``None`` when only dev sources exist.

    Searches, in order: next to a frozen MixStem backend (the shipped layout, where both
    onedir bundles are co-located as app resources), then this repo's ``dist/allin1-sidecar/``
    (a dev build). Returns the first executable that exists. Kept cheap (no imports beyond
    ``sys``/``pathlib``) so it is safe to call at settings-resolution time.
    """
    candidates: list[Path] = []
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        for base in (exe_dir, exe_dir.parent, exe_dir / "allin1-sidecar", exe_dir.parent / "allin1-sidecar"):
            for name in _FROZEN_ALLIN1_NAMES:
                candidates.append(base / name)
    dist_dir = _REPO_ROOT / "dist" / "allin1-sidecar"
    for name in _FROZEN_ALLIN1_NAMES:
        candidates.append(dist_dir / name)
    for c in candidates:
        try:
            if c.is_file():
                return c
        except OSError:
            continue
    return None


def ensure_dirs() -> None:
    """Create every directory MixStem writes to.

    Idempotent and safe to call at import time in the app entry point. Deliberately does
    NOT create anything under ``TAGDECK_DIR`` — other products' state is not ours to
    materialise.
    """
    for d in (STATE_DIR, CACHE_DIR, STEMS_DIR, SESSION_STEMS_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Drive / shared-DB resolution
# ─────────────────────────────────────────────────────────────────────────────


def active_drive_id() -> str | None:
    """The active drive's id from TagDeck's registry, or ``None``.

    Returns ``None`` — never raises — when TagDeck is not installed, the registry is
    missing, or the JSON is malformed. MixStem must run standalone: no drive simply means
    no library browser, not a broken app.
    """
    try:
        raw = DRIVE_REGISTRY_PATH.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    try:
        reg = json.loads(raw)
    except json.JSONDecodeError:
        log.warning("TagDeck drive registry at %s is not valid JSON", DRIVE_REGISTRY_PATH)
        return None
    if not isinstance(reg, dict):
        return None
    drive_id = reg.get("active_drive_id")
    return str(drive_id) if drive_id else None


def active_drive_folder() -> Path | None:
    """TagDeck's per-drive folder for the active drive, if it exists on disk.

    This is the folder that holds ``library.db`` and, per the scoping doc, is where
    MixStem co-locates its own per-drive ``mixstem.db``.
    """
    drive_id = active_drive_id()
    if not drive_id:
        return None
    folder = TAGDECK_DIR / "drives" / drive_id
    return folder if folder.is_dir() else None


def library_db_path() -> Path | None:
    """Absolute path to TagDeck's ``library.db``, or ``None`` if unavailable.

    Two layouts are checked, in order:

    1. ``TagDeck/drives/{drive_id}/library.db`` — the layout ARCHITECTURE §4 specifies.
    2. ``TagDeck/cache/<hash>/library.db`` — the layout observed on this machine as of
       2026-07, where the caches are keyed by a hash rather than by drive UUID.

    WHY both: the registry-based path is the documented contract and will win once
    TagDeck settles, but shipping only that would leave MixStem with no library on a real
    installed machine today. The hashed-cache branch picks the most recently modified
    candidate, which is the drive the user last scanned.

    Returns ``None`` when no candidate exists — callers must treat that as the ordinary
    "drive not mounted" state and keep working with drag-and-dropped files.
    """
    folder = active_drive_folder()
    if folder:
        candidate = folder / "library.db"
        if candidate.is_file():
            return candidate

    cache_root = TAGDECK_DIR / "cache"
    if cache_root.is_dir():
        candidates = sorted(
            (p for p in cache_root.glob("*/library.db") if p.is_file()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            return candidates[0]

    return None


def readyset_db_path() -> Path | None:
    """Absolute path to ReadySet's ``readyset.db``, or ``None``.

    ReadySet caches beatgrids and structural maps; when present MixStem reuses them and
    marks those analysis steps *reused* in the UI. As of 2026-07 this file does not exist
    on any machine, so every caller must handle ``None`` and fall back to running
    MixStem's own analysis.
    """
    folder = active_drive_folder()
    if folder:
        candidate = folder / "readyset.db"
        if candidate.is_file():
            return candidate
    candidate = GROOVIX_DIR / "ReadySet" / "state" / "readyset.db"
    return candidate if candidate.is_file() else None


def mixstem_db_path() -> Path:
    """Where MixStem's own database lives.

    Co-located with TagDeck's ``library.db`` in the per-drive folder when a drive is
    known (so edits follow the drive they were made from), otherwise in MixStem's state
    directory. Unlike the read-only helpers this always returns a path — MixStem must be
    able to record its work with or without TagDeck.
    """
    folder = active_drive_folder()
    if folder:
        return folder / "mixstem.db"
    return STATE_DIR / "mixstem.db"


def default_output_dir() -> Path:
    """Fallback destination for rendered edits when the user has not chosen one.

    ``~/Music/MixStem Edits``: outside the library so a render never overwrites a source
    file, and somewhere a DJ will actually find it.
    """
    return Path.home() / "Music" / "MixStem Edits"


def session_stems_dir(source_path: Path | str) -> Path:
    """Per-track folder under :data:`SESSION_STEMS_DIR` for the loaded track's kept stems.

    The Custom Section Builder needs the six stems of the *currently loaded* track to
    persist for the session so auditioning layers is instant. Each track gets its own
    subfolder keyed by a stable hash of its absolute path, so loading a second track never
    collides with the first and "clear on unload" is a single ``rmtree`` of one folder.

    WHY a path hash and not the filename: two crates can hold a ``track.mp3`` each, and the
    filename alone would make them share (and clobber) one stem folder. The absolute path
    is the canonical track key across the Groovix suite, so hashing it keeps this helper in
    step with the rest of the app while staying filesystem-safe.

    Does not create the directory — callers (the separator, cleanup) decide when to
    materialise or remove it. Pure function, no I/O.
    """
    import hashlib

    key = str(Path(source_path).expanduser().resolve(strict=False))
    digest = hashlib.sha1(key.encode("utf-8", "surrogatepass")).hexdigest()[:16]
    return SESSION_STEMS_DIR / digest


# ─────────────────────────────────────────────────────────────────────────────
# Settings
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(slots=True)
class Settings:
    """User-tunable settings, persisted as JSON at :data:`SETTINGS_PATH`.

    Attributes:
        output_dir: Where rendered edits go. ``None`` means :func:`default_output_dir`.
        keep_stems: When False (the default) stems are deleted after each render —
            the locked "ephemeral stems, persistent edits" policy. 4 stems x 30K tracks
            would be ~600 GB, which no DJ drive has spare.
        demucs_model: Demucs v4 model name for the DEFAULT (4-stem) path. ``htdemucs`` is
            the quality/speed default; ``htdemucs_ft`` is slower and marginally cleaner.
            This stays the model for presets, batch renders and everything that only needs
            drums/bass/other/vocals.
        six_stem: When True, separation requests the 6-stem model
            (:attr:`stem_model_6s`) so guitar and piano are split out of ``other`` — the
            palette the Custom Section Builder needs. Off by default because the 6-stem
            model is ~4x slower; the builder flips it on (or a per-track re-separation
            requests six) without changing the global 4-stem default. See
            :meth:`resolved_stem_model`.
        stem_model_6s: The 6-stem model name used when ``six_stem`` is True. Its own field
            (rather than overloading ``demucs_model``) so the user's 4-stem model choice is
            preserved when they toggle six stems on and back off.
        keep_session_stems: When True (the default) the loaded track's separated stems are
            kept for the session under :data:`SESSION_STEMS_DIR` so the Custom Section
            Builder can audition layers instantly; they are cleared on unload. This is
            distinct from :attr:`keep_stems`, which governs the long-term persistent cache
            across many tracks. Turning this off makes the builder re-separate on demand.
        device: ``"mps"`` (Apple GPU), ``"cpu"``, or ``"auto"`` to probe for MPS and fall
            back. ``"auto"`` is correct for almost everyone; the explicit options exist
            because MPS occasionally regresses between torch releases.
        crossfade_ms: Equal-power crossfade at every splice. 12 ms is inaudible on
            transients; above ~40 ms the seam smears and the TUNE helper says so.
        loop_variation: 0.0-1.0. How aggressively the record's own drum fills are
            stitched into looped blocks. 0.62 matches the mockup's default slider
            position ("fill every 8").
        output_format: Container for rendered edits. AIFF by convention.
        target_lufs: Integrated loudness target, or ``None`` to leave levels alone.
        default_template: Preset selected on launch.
        keep_stems_max_gb: Ceiling for the persistent stem cache; the oldest entries are
            evicted past this. Only meaningful when ``keep_stems`` is True.
        theme: ``"dark"`` or ``"light"`` — the Groovix theme, not the product accent.
            The MixStem coral accent is fixed across themes (MASTER-SPEC §3).
        section_detector: Which structural section detector to use. Default is
            :data:`DEFAULT_SECTION_DETECTOR`: ``"allin1"`` on macOS, ``"librosa"`` elsewhere.
            ``"librosa"`` is the built-in McFee–Ellis segmenter — always available, no extra
            dependencies. ``"allin1"`` sources sections from the allin1 deep-model sidecar
            (best-in-class; the owner's chosen default so it is applied consistently rather
            than gated). ``"hybrid"`` runs librosa first and only invokes allin1 when the
            librosa map looks degenerate (a collapse like PIMP's single 66-bar "intro").
            allin1 needs its sidecar (frozen bundle or the proto venv) — a missing/failed
            sidecar (e.g. on Windows) falls back to the librosa map regardless of this
            setting, so it is always safe: a broken sidecar degrades, never crashes.
        allin1_python: Path to the interpreter (or the frozen sidecar executable) that runs
            allin1. ``None`` (default) resolves to the frozen bundle when present
            (:func:`frozen_allin1_sidecar`), else the dev proto venv
            (:data:`ALLIN1_PROTO_PYTHON`). See :meth:`resolved_allin1_python`.
        allin1_sidecar_script: Path to ``packaging/allin1_sidecar.py``. ``None`` (default)
            resolves to the repo script in dev, and to ``None`` when a frozen sidecar exe is
            used (the exe embeds the script and takes no script argument). See
            :meth:`resolved_allin1_sidecar_script`.
    """

    output_dir: str | None = None
    keep_stems: bool = False
    demucs_model: str = "htdemucs"
    six_stem: bool = False
    stem_model_6s: str = "htdemucs_6s"
    keep_session_stems: bool = True
    device: Device = "auto"
    crossfade_ms: int = 12
    loop_variation: float = 0.62
    output_format: OutputFormat = "aiff"
    target_lufs: float | None = -14.0
    default_template: str = "Wedding Extended"
    keep_stems_max_gb: float = 20.0
    theme: Literal["dark", "light"] = "dark"
    section_detector: SectionDetector = DEFAULT_SECTION_DETECTOR
    allin1_python: str | None = None
    allin1_sidecar_script: str | None = None

    def resolved_output_dir(self) -> Path:
        """``output_dir`` as a Path, falling back to :func:`default_output_dir`."""
        if self.output_dir:
            return Path(self.output_dir).expanduser()
        return default_output_dir()

    def resolved_stem_model(self) -> str:
        """The Demucs model to actually run: :attr:`stem_model_6s` when :attr:`six_stem`
        is set, else :attr:`demucs_model`.

        The single place the 4-vs-6 decision collapses into one model name, so the
        separator and the UI status line ("Demucs · htdemucs_6s") never disagree.
        """
        return self.stem_model_6s if self.six_stem else self.demucs_model

    def resolved_allin1_python(self) -> Path:
        """The interpreter/executable that runs the allin1 sidecar.

        An explicit :attr:`allin1_python` wins; otherwise the frozen sidecar bundle
        (:func:`frozen_allin1_sidecar`) if it exists, otherwise the dev proto venv
        (:data:`ALLIN1_PROTO_PYTHON`). Always returns a path — existence is checked by the
        caller, which falls back to the librosa map when it is missing.
        """
        if self.allin1_python:
            return Path(self.allin1_python).expanduser()
        frozen = frozen_allin1_sidecar()
        if frozen is not None:
            return frozen
        return ALLIN1_PROTO_PYTHON

    def resolved_allin1_sidecar_script(self) -> Path | None:
        """The sidecar ``.py`` script, or ``None`` when a frozen exe is in use.

        An explicit :attr:`allin1_sidecar_script` wins. Otherwise: when no explicit
        interpreter is set and a frozen sidecar bundle exists, returns ``None`` (the frozen
        executable embeds the script and is invoked with the CLI args alone); in dev,
        returns the repo's :data:`ALLIN1_SIDECAR_SCRIPT`.
        """
        if self.allin1_sidecar_script:
            return Path(self.allin1_sidecar_script).expanduser()
        if not self.allin1_python and frozen_allin1_sidecar() is not None:
            return None
        return ALLIN1_SIDECAR_SCRIPT

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form. Keys are exactly the field names above."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Settings":
        """Build from a dict, ignoring unknown keys and keeping defaults for missing ones.

        WHY tolerant: a settings file written by a newer build must not brick an older
        one, and a hand-edited file with a typo should lose one setting, not all of them.
        """
        known = {f.name for f in fields(cls)}
        clean = {k: v for k, v in data.items() if k in known}
        return cls(**clean)  # type: ignore[arg-type]

    def clamped(self) -> "Settings":
        """Return a copy with out-of-range values pulled back into legal bounds.

        Applied on load so a corrupt or hand-edited file cannot push a negative crossfade
        or a 500 % loop-variation into the audio path.
        """
        out = Settings(**asdict(self))  # type: ignore[arg-type]
        out.crossfade_ms = max(0, min(200, int(out.crossfade_ms)))
        out.loop_variation = max(0.0, min(1.0, float(out.loop_variation)))
        out.keep_stems_max_gb = max(1.0, float(out.keep_stems_max_gb))
        out.six_stem = bool(out.six_stem)
        out.keep_session_stems = bool(out.keep_session_stems)
        # A blank model name would make Demucs fall over deep in a job; fall back rather
        # than ship an empty string into the separator.
        if not str(out.stem_model_6s).strip():
            out.stem_model_6s = "htdemucs_6s"
        if out.device not in ("mps", "cpu", "auto"):
            out.device = "auto"
        if out.output_format not in ("aiff", "wav", "mp3"):
            out.output_format = "aiff"
        if out.theme not in ("dark", "light"):
            out.theme = "dark"
        if out.section_detector not in ("librosa", "allin1", "hybrid"):
            out.section_detector = "librosa"
        if out.target_lufs is not None:
            out.target_lufs = max(-40.0, min(0.0, float(out.target_lufs)))
        return out


def load_settings(path: Path | None = None) -> Settings:
    """Load settings from ``path`` (default :data:`SETTINGS_PATH`).

    Never raises. A missing, unreadable or malformed file yields defaults — settings are
    a convenience, and refusing to launch over a bad JSON comma would be absurd.
    """
    p = path or SETTINGS_PATH
    try:
        raw = p.read_text(encoding="utf-8")
    except OSError:
        return Settings()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        log.warning("settings at %s are not valid JSON; using defaults", p)
        return Settings()
    if not isinstance(data, dict):
        return Settings()
    return Settings.from_dict(data).clamped()


def save_settings(settings: Settings, path: Path | None = None) -> None:
    """Write ``settings`` to ``path`` atomically.

    Temp-file-then-replace so a crash mid-write cannot leave a truncated settings file
    that would silently reset every preference on next launch.
    """
    p = path or SETTINGS_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(settings.to_dict(), indent=2) + "\n", encoding="utf-8")
    tmp.replace(p)
