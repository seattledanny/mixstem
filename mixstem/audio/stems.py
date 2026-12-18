"""Demucs v4 stem separation — the :class:`~mixstem.contracts.StemSeparator` implementation.

Splits a record into drums / bass / other / vocals with ``htdemucs`` (four stems, the
default for presets and batch renders), or into those same four PLUS guitar and piano with
``htdemucs_6s`` (six stems, the palette the Custom Section Builder needs). MPS is preferred
on Apple silicon with a CPU fallback. Stems are ephemeral by default per the locked storage
policy: the caller renders from them and then calls :func:`cleanup_stems`.

Two storage lifetimes live here, kept in physically separate roots so one can never delete
the other (see :data:`config.STEMS_DIR` vs :data:`config.SESSION_STEMS_DIR`):

* **Ephemeral render cache** (``STEMS_DIR``) — the batch/preset path. Written under a
  content-keyed dir by :func:`cache_dir_for`, reused within a run, deleted after render by
  :func:`cleanup_stems` unless the user opted into ``keep_stems``.
* **Session-kept stems** (``SESSION_STEMS_DIR``) — the loaded track's stems, written by
  :meth:`DemucsSeparator.separate_session` into a per-track / per-model folder and left in
  place so the builder can re-audition layers with no re-separation. They are marked
  persistent (never touched by ``cleanup_stems``) and cleared as a single ``rmtree`` on
  track unload by :func:`clear_session_stems`.

**4-vs-6 stem back-compat (locked):** a 4-stem set (guitar/piano ``None``) is fully valid.
Completeness and the "missing stems" log are judged against
:func:`expected_stems_for_model` — the four legacy stems for ``htdemucs``, all six for
``htdemucs_6s`` — so a cached 4-stem set is reused (not needlessly re-separated) even though
:pyattr:`StemSet.is_complete` now means "all six". When a 6-stem separation fails or its
weights are unavailable, :meth:`DemucsSeparator.separate` can fall back to the 4-stem model
(``fallback=True``); the result simply has guitar/piano absent and the builder degrades to
the four available layers.

Three things in here are load-bearing and easy to get wrong, so they are called out:

**1. "Weights not downloaded" is a state, not a hang.**
``htdemucs`` is roughly a gigabyte of safetensors fetched from the HuggingFace hub on
first use. :meth:`DemucsSeparator.status` distinguishes ``ready`` / ``weights_missing`` /
``unavailable`` *without* triggering a download, so the UI can put up a "first run
downloads about 1 GB" prompt instead of a progress bar that sits at 0 % for ten minutes.
:meth:`DemucsSeparator.ensure_model` is the explicit, user-consented download.

**2. Progress is real.** The Demucs Python API emits a per-chunk callback carrying
``segment_offset`` / ``audio_length`` / ``model_idx_in_bag`` / ``models``; that is mapped
to a monotonic 0..1 fraction. The shell-out fallback scrapes tqdm's percentage off
stderr — coarser, but still derived from actual work done.

**3. Stems are cached by content identity, not by name.** The cache key is a hash of
(resolved source path, mtime, size, model name), so re-encoding a file invalidates its
stems. Every cache directory carries a manifest and every cache entry is registered in
``stems_cache`` with its byte count, which is what makes a future "free up space" surface
possible.

Nothing here imports torch or demucs at module scope — importing torch costs several
seconds and the Flask process must be able to import this module to answer a status
request.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

from .. import config, db
from ..contracts import (
    FOUR_STEM_NAMES,
    SIX_STEM_NAMES,
    STEM_NAMES,
    ProgressCallback,
    StemName,
    StemSet,
)

log = logging.getLogger(__name__)

__all__ = [
    "SeparationError",
    "SeparatorUnavailable",
    "ModelWeightsMissing",
    "SeparatorState",
    "SeparatorStatus",
    "DemucsSeparator",
    "resolve_device",
    "stem_cache_key",
    "cache_dir_for",
    "session_cache_dir_for",
    "cached_stems",
    "clear_session_stems",
    "clear_all_session_stems",
    "read_manifest",
    "stemset_bytes",
    "cleanup_stems",
    "purge_stems",
    "enforce_cache_limit",
    "is_six_stem_model",
    "expected_stems_for_model",
    "MANIFEST_NAME",
    "MANIFEST_VERSION",
    "DEFAULT_MODEL",
    "SIX_STEM_MODEL",
    "APPROX_WEIGHTS_MB",
]

#: Demucs v4 Hybrid Transformer. The quality/speed default; ``htdemucs_ft`` is ~4x slower
#: for a marginal SDR gain that does not survive being looped into a drum intro. This is the
#: 4-stem model — drums/bass/other/vocals — and stays the default for presets and batches.
DEFAULT_MODEL = "htdemucs"

#: Demucs v4's six-source model: the legacy four PLUS guitar and piano, split out of the
#: ``other`` grab-bag. Slower than :data:`DEFAULT_MODEL` (roughly 4x — an extra pair of
#: sources to demix), so it is opted into by the Custom Section Builder, never the default.
SIX_STEM_MODEL = "htdemucs_6s"

#: Rough download size of the default model, for the first-run prompt copy. Approximate on
#: purpose — the UI says "about 1 GB", not a byte count it would have to keep true.
APPROX_WEIGHTS_MB = 1000

#: Written into every cache directory so a stem set can be validated without the DB.
MANIFEST_NAME = ".mixstem-stems.json"
MANIFEST_VERSION = 1

#: Demucs always emits 44.1 kHz stereo regardless of the source rate.
_DEMUCS_SAMPLE_RATE = 44100

#: WAV float32. WHY not 16/24-bit PCM: Demucs output routinely exceeds +/-1.0 and the CLI's
#: default clip strategy *rescales the whole stem* to fit, which silently changes the
#: relative level of the drums against the bass. Float32 cannot clip, so the renderer sees
#: exactly what the model produced and does its own gain staging.
_STEM_SUBTYPE = "FLOAT"
_STEM_EXT = ".wav"


# ─────────────────────────────────────────────────────────────────────────────
# Model → stem palette
# ─────────────────────────────────────────────────────────────────────────────


def is_six_stem_model(model_name: str | None) -> bool:
    """True when ``model_name`` produces the 6-stem palette (guitar + piano).

    Demucs names the six-source model ``htdemucs_6s``; the ``_6s`` suffix is the only
    signal, so any future six-source variant that keeps the convention is recognised
    without a hardcoded list. ``None``/blank is treated as the 4-stem default.
    """
    return str(model_name or "").strip().endswith("_6s")


def expected_stems_for_model(model_name: str | None) -> tuple[StemName, ...]:
    """The stems ``model_name`` is expected to produce, in canonical order.

    This is the back-compat linchpin: completeness and the "missing stems" check are made
    against *this*, not against all six :data:`STEM_NAMES`. A ``htdemucs`` set is therefore
    "complete" with only drums/bass/other/vocals present — so it is reused from cache rather
    than re-separated — even though :pyattr:`StemSet.is_complete` now means all six.
    """
    return SIX_STEM_NAMES if is_six_stem_model(model_name) else FOUR_STEM_NAMES


def _stems_complete_for_model(stems: StemSet, model_name: str | None) -> bool:
    """True when every stem ``model_name`` should have produced exists on disk."""
    have = set(stems.available)
    return all(name in have for name in expected_stems_for_model(model_name))


# ─────────────────────────────────────────────────────────────────────────────
# Errors
# ─────────────────────────────────────────────────────────────────────────────


class SeparationError(RuntimeError):
    """Separation produced nothing usable. Fatal for the job, not for the app."""


class SeparatorUnavailable(SeparationError):
    """Demucs or torch could not be imported — the install is broken or incomplete."""


class ModelWeightsMissing(SeparationError):
    """Model weights are not in the cache and no download was authorised.

    Raised instead of blocking on a gigabyte-scale fetch, so the UI can ask first. Call
    :meth:`DemucsSeparator.ensure_model` (or construct with ``allow_download=True``) once
    the user has agreed.
    """


# ─────────────────────────────────────────────────────────────────────────────
# Availability
# ─────────────────────────────────────────────────────────────────────────────

SeparatorState = Literal["ready", "weights_missing", "unavailable"]
"""``ready`` — separate now. ``weights_missing`` — importable but needs a large one-time
download (a distinct, actionable state; never render it as a spinner). ``unavailable`` —
the backend cannot run at all."""


@dataclass(slots=True)
class SeparatorStatus:
    """Why the separator can or cannot run right now, in terms the UI can display.

    Attributes:
        state: See :data:`SeparatorState`.
        model_name: Model this status refers to.
        device: Device that would actually be used ("mps" / "cpu").
        message: One sentence in product voice, safe to put straight into a banner.
        weights_cached: True when the model weights are already on disk.
        backend: ``"api"`` (``demucs.api``), ``"cli"`` (``python -m demucs``) or ``""``.
        detail: Import/probe error text for the log. Not for the banner.
        approx_download_mb: Size to quote in the first-run prompt, or ``None``.
    """

    state: SeparatorState
    model_name: str
    device: str
    message: str
    weights_cached: bool = False
    backend: str = ""
    detail: str = ""
    approx_download_mb: int | None = None

    @property
    def is_ready(self) -> bool:
        """True when :meth:`DemucsSeparator.separate` can run without user consent."""
        return self.state == "ready"

    @property
    def needs_download(self) -> bool:
        """True when the only thing missing is the model weights."""
        return self.state == "weights_missing"

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form. Keys: state, model_name, device, message, weights_cached,
        backend, detail, approx_download_mb, is_ready, needs_download."""
        return {
            "state": self.state,
            "model_name": self.model_name,
            "device": self.device,
            "message": self.message,
            "weights_cached": bool(self.weights_cached),
            "backend": self.backend,
            "detail": self.detail,
            "approx_download_mb": self.approx_download_mb,
            "is_ready": self.is_ready,
            "needs_download": self.needs_download,
        }


def resolve_device(preference: str = "auto") -> str:
    """Return the torch device string Demucs should actually run on.

    ``"auto"`` probes for Apple's Metal backend and falls back to CPU. An explicit
    ``"mps"`` on a machine without Metal degrades to CPU rather than raising — a stale
    settings file must not make the app unusable.

    Never raises: a torch import failure yields ``"cpu"``, and the caller finds out the
    real problem from :meth:`DemucsSeparator.status`.
    """
    pref = (preference or "auto").lower()
    if pref == "cpu":
        return "cpu"
    try:
        import torch  # noqa: PLC0415 - deliberately lazy; importing torch costs seconds
    except Exception as exc:  # pragma: no cover - depends on install health
        log.debug("torch unavailable while resolving device: %s", exc)
        return "cpu"
    try:
        if torch.backends.mps.is_available() and torch.backends.mps.is_built():
            return "mps"
    except Exception as exc:  # pragma: no cover - torch version dependent
        log.debug("MPS probe failed, using CPU: %s", exc)
    if pref == "mps":
        log.info("device 'mps' requested but Metal is unavailable; using CPU")
    return "cpu"


def _hf_repo_id(model_name: str) -> str | None:
    """HuggingFace repo id Demucs would fetch ``model_name`` from, or ``None``.

    Mirrors ``demucs.hf.hf_repo_name`` without importing demucs, so a status check stays
    cheap. Returns ``None`` for ``hf://`` / namespaced names we should not second-guess.
    """
    if not model_name or "/" in model_name:
        return None
    if model_name == "htdemucs":
        short = "HTDemucs"
    elif model_name.startswith("htdemucs_"):
        short = "HTDemucs-" + model_name[len("htdemucs_") :]
    else:
        short = "Demucs-" + model_name
    return f"adefossez/{short}"


def _weights_cached(model_name: str) -> bool:
    """True when ``model_name``'s weights are already on disk.

    Checks both places Demucs v4 looks, in the order it looks:

    1. The HuggingFace hub cache (the modern path — a bag YAML plus one safetensors file
       per signature in the bag).
    2. ``torch.hub``'s ``checkpoints`` directory (the legacy AWS repo path).

    Returns ``False`` on any error. A false negative costs a redundant "downloading…"
    message; a false positive costs a ten-minute silent stall, so the bias is deliberate.
    """
    if _hf_weights_cached(model_name):
        return True
    return _torch_hub_weights_cached(model_name)


def _hf_weights_cached(model_name: str) -> bool:
    """True when the HuggingFace cache holds the bag YAML *and* every model in the bag."""
    repo_id = _hf_repo_id(model_name)
    if repo_id is None:
        return False
    try:
        import yaml  # noqa: PLC0415
        from huggingface_hub import try_to_load_from_cache  # noqa: PLC0415
    except Exception as exc:
        log.debug("huggingface_hub/yaml unavailable for weight probe: %s", exc)
        return False

    def cached(filename: str) -> Path | None:
        try:
            hit = try_to_load_from_cache(repo_id, filename)
        except Exception:  # pragma: no cover - hub internals
            return None
        # try_to_load_from_cache returns a str path, or a sentinel object meaning "known
        # not to exist". Only a real string that still resolves to a file is a hit.
        return Path(hit) if isinstance(hit, str) and Path(hit).is_file() else None

    yaml_path = cached(f"{model_name}.yaml")
    if yaml_path is None:
        return False
    try:
        bag = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        sigs = list(bag.get("models") or [])
    except Exception as exc:
        log.debug("could not parse cached bag yaml %s: %s", yaml_path, exc)
        return False
    if not sigs:
        return False
    return all(cached(f"{sig}.safetensors") is not None for sig in sigs)


def _torch_hub_weights_cached(model_name: str) -> bool:
    """True when every signature in the model's bag has a ``.th`` in torch's hub cache."""
    try:
        import torch  # noqa: PLC0415
        import yaml  # noqa: PLC0415
    except Exception:
        return False
    try:
        import demucs  # noqa: PLC0415

        remote_root = Path(demucs.__file__).parent / "remote"
    except Exception:
        return False
    bag_yaml = remote_root / f"{model_name}.yaml"
    if not bag_yaml.is_file():
        return False
    try:
        parsed = yaml.safe_load(bag_yaml.read_text(encoding="utf-8")) or {}
        sigs = list(parsed.get("models") or [])
        checkpoints = Path(torch.hub.get_dir()) / "checkpoints"
    except Exception:
        return False
    if not sigs or not checkpoints.is_dir():
        return False
    have = {p.stem.split("-", 1)[0] for p in checkpoints.glob("*.th")}
    return all(sig in have for sig in sigs)


# ─────────────────────────────────────────────────────────────────────────────
# Cache keys + manifests
# ─────────────────────────────────────────────────────────────────────────────


def stem_cache_key(path: Path | str, model_name: str = DEFAULT_MODEL) -> str:
    """Stable 16-hex-char cache key for (source file identity, model).

    Identity is (resolved absolute path, mtime_ns, size, model). WHY mtime and size and
    not a content hash: hashing 40 MB per track before every job costs more than it saves,
    while a re-encode or a tag rewrite — the two things that actually shift audio offsets —
    always moves both mtime and size.

    Falls back to path-only hashing when the file cannot be stat'd, so a status query on a
    missing file returns a key rather than raising.
    """
    p = Path(path)
    try:
        resolved = str(p.resolve())
    except OSError:
        resolved = str(p)
    try:
        st = p.stat()
        ident = f"{resolved}|{st.st_mtime_ns}|{st.st_size}|{model_name}"
    except OSError:
        ident = f"{resolved}|missing|{model_name}"
    return hashlib.sha256(ident.encode("utf-8")).hexdigest()[:16]


def cache_dir_for(path: Path | str, model_name: str = DEFAULT_MODEL) -> Path:
    """Canonical stems directory for a source file under :data:`config.STEMS_DIR`.

    Not created here — :meth:`DemucsSeparator.separate` creates it. Callers that want the
    caching behaviour should pass this as ``out_dir``; the protocol keeps ``out_dir``
    explicit so a caller can also separate into a scratch directory it owns.
    """
    return config.STEMS_DIR / stem_cache_key(path, model_name)


def _model_slug(model_name: str) -> str:
    """Filesystem-safe folder name for ``model_name`` (``hf://a/b`` → ``hf__a_b``)."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", str(model_name or DEFAULT_MODEL).strip())
    return slug or DEFAULT_MODEL


def session_cache_dir_for(path: Path | str, model_name: str = DEFAULT_MODEL) -> Path:
    """Canonical *session-kept* stems directory for a source file, under
    :data:`config.SESSION_STEMS_DIR`.

    Layout is ``SESSION_STEMS_DIR/<path-hash>/<model>``: one parent folder per loaded track
    (so "clear on unload" is a single ``rmtree`` of :func:`config.session_stems_dir`), with a
    per-model subfolder beneath it so re-separating the same track at a different stem count
    (4 → 6) does not clobber the first. Keyed by (path, model); the source file's mtime is
    validated by the manifest written inside, giving the full (path, mtime, model) identity.

    Not created here — :meth:`DemucsSeparator.separate_session` creates it. Pure, no I/O.
    """
    return config.session_stems_dir(path) / _model_slug(model_name)


def _manifest_path(out_dir: Path | str) -> Path:
    """Where the stems manifest lives inside a stem directory."""
    return Path(out_dir) / MANIFEST_NAME


def read_manifest(out_dir: Path | str) -> dict[str, Any] | None:
    """Read a stems manifest, or ``None`` if absent/unreadable/wrong version.

    Never raises. A manifest we cannot understand is treated as a cache miss, which costs
    a re-separation — always preferable to handing the renderer stems from a different
    version of the file.
    """
    p = _manifest_path(out_dir)
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(data, dict) or data.get("version") != MANIFEST_VERSION:
        return None
    return data


def _write_manifest(out_dir: Path, stems: StemSet, model_name: str, source: Path) -> None:
    """Write the manifest atomically. A failure here is logged, never fatal."""
    try:
        st = source.stat()
        mtime_ns, size = st.st_mtime_ns, st.st_size
    except OSError:
        mtime_ns, size = 0, 0
    payload = {
        "version": MANIFEST_VERSION,
        "source_path": str(source),
        "source_mtime_ns": mtime_ns,
        "source_size": size,
        "model": model_name,
        "sample_rate": stems.sample_rate,
        "stems": {n: (str(p) if p else None) for n, p in stems.paths.items()},
        "created_at": int(time.time()),
    }
    p = _manifest_path(out_dir)
    tmp = p.with_suffix(p.suffix + ".tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(p)
    except OSError as exc:  # pragma: no cover - disk full / permissions
        log.warning("could not write stems manifest at %s: %s", p, exc)


def _manifest_matches(manifest: dict[str, Any], source: Path, model_name: str) -> bool:
    """True when a manifest describes *this* file at *this* mtime with *this* model."""
    if manifest.get("model") != model_name:
        return False
    try:
        st = source.stat()
    except OSError:
        return False
    try:
        return (
            int(manifest.get("source_mtime_ns") or -1) == st.st_mtime_ns
            and int(manifest.get("source_size") or -1) == st.st_size
        )
    except (TypeError, ValueError):
        return False


def _stemset_from_dir(out_dir: Path | str, source: Path, *, ephemeral: bool) -> StemSet:
    """Build a :class:`StemSet` from whichever stem files exist in ``out_dir``.

    Missing stems become ``None`` rather than an error — a partial separation is a valid
    result per the contract, and the renderer degrades on ``StemSet.available``.
    """
    found: dict[str, Path | None] = {}
    for name in STEM_NAMES:
        candidate = Path(out_dir) / f"{name}{_STEM_EXT}"
        found[name] = candidate if candidate.is_file() else None
    return StemSet(
        source_path=Path(source),
        drums=found["drums"],
        bass=found["bass"],
        other=found["other"],
        vocals=found["vocals"],
        # guitar/piano are present only for a 6-stem (``htdemucs_6s``) separation; on a
        # 4-stem dir these files never exist and stay ``None`` — the back-compat state.
        guitar=found["guitar"],
        piano=found["piano"],
        sample_rate=_DEMUCS_SAMPLE_RATE,
        is_ephemeral=ephemeral,
    )


def stemset_bytes(stems: StemSet) -> int:
    """Total on-disk size of the stem files, in bytes. Missing files count as zero."""
    total = 0
    for p in stems.paths.values():
        if p is None:
            continue
        try:
            total += Path(p).stat().st_size
        except OSError:
            continue
    return total


# ─────────────────────────────────────────────────────────────────────────────
# Progress plumbing
# ─────────────────────────────────────────────────────────────────────────────


class _MonotonicProgress:
    """Wraps a :data:`ProgressCallback` so it can never go backwards or raise.

    WHY: Demucs's callback fires once per (submodel, shift, chunk) and the chunk offsets
    restart for each submodel; a naive mapping makes the bar jump backwards, which reads
    as a bug. And per the contract, a stage must never die because a progress sink threw.
    """

    __slots__ = ("_cb", "_last")

    def __init__(self, cb: ProgressCallback | None) -> None:
        self._cb = cb
        self._last = 0.0

    def __call__(self, fraction: float, message: str) -> None:
        """Forward ``(fraction, message)``, clamped to [0, 1] and never decreasing."""
        try:
            f = float(fraction)
        except (TypeError, ValueError):
            f = self._last
        if f != f:  # NaN
            f = self._last
        f = max(0.0, min(1.0, f))
        if f < self._last:
            f = self._last
        self._last = f
        if self._cb is None:
            return
        try:
            self._cb(f, message)
        except Exception:  # pragma: no cover - a bad sink must not kill the job
            log.debug("progress callback raised; ignoring", exc_info=True)


# ─────────────────────────────────────────────────────────────────────────────
# The separator
# ─────────────────────────────────────────────────────────────────────────────


class DemucsSeparator:
    """Demucs v4 implementation of the :class:`~mixstem.contracts.StemSeparator` protocol.

    Prefers ``demucs.api.Separator`` (in-process, real progress, no temp-file shuffling)
    and shells out to ``python -m demucs`` only when the Python API cannot be imported.

    The model is loaded lazily and held for the lifetime of the instance — loading
    htdemucs costs several seconds, so a batch of 40 tracks should share one separator.
    The instance is **not** thread-safe; give each worker thread its own, or serialise
    separation (which the job runner does anyway, since separation saturates the machine).

    Args:
        model_name: Demucs model. Defaults to the user's setting, then ``htdemucs``.
        device: ``"auto"`` / ``"mps"`` / ``"cpu"``. Defaults to the user's setting.
        settings: Pre-loaded settings, to avoid re-reading the JSON per instance.
        shifts: Demucs shift-averaging passes. 0 (the default here, unlike Demucs's own 1)
            because each extra shift is a full extra pass for ~0.2 dB SDR that is
            inaudible once the stem is looped under a mix.
        overlap: Chunk overlap. Demucs's default.
        jobs: Demucs worker processes. 0 keeps everything in-process, which is right on
            MPS (one GPU) and avoids fork-safety problems inside the Flask/pywebview app.
        allow_download: When True, :meth:`separate` may fetch missing weights inline.
            Default False so the UI, not the audio thread, owns that decision.
        six_stem: Selects the stem palette when ``model_name`` is not given explicitly.
            ``True`` → the 6-stem model (:attr:`config.Settings.stem_model_6s`), ``False`` →
            the 4-stem model (:attr:`config.Settings.demucs_model`), ``None`` (default) →
            honour the ``six_stem`` setting via ``Settings.resolved_stem_model()``. An
            explicit ``model_name`` always wins, so existing 4-stem callers are unaffected.
    """

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        *,
        settings: config.Settings | None = None,
        shifts: int = 0,
        overlap: float = 0.25,
        jobs: int = 0,
        allow_download: bool = False,
        six_stem: bool | None = None,
    ) -> None:
        cfg = settings if settings is not None else config.load_settings()
        if model_name:
            self._model_name = model_name
        elif six_stem is True:
            self._model_name = cfg.stem_model_6s or SIX_STEM_MODEL
        elif six_stem is False:
            self._model_name = cfg.demucs_model or DEFAULT_MODEL
        else:  # honour the setting when the caller expresses no preference
            self._model_name = cfg.resolved_stem_model() or DEFAULT_MODEL
        #: The 4-stem model to drop to when a 6-stem separation cannot run and the caller
        #: asked for ``fallback``. Captured at construction so a settings change mid-session
        #: cannot move the target out from under a running job.
        self._fallback_model_name = cfg.demucs_model or DEFAULT_MODEL
        self._device_pref = device or cfg.device or "auto"
        self._device = resolve_device(self._device_pref)
        self._shifts = max(0, int(shifts))
        self._overlap = float(overlap)
        self._jobs = max(0, int(jobs))
        self._allow_download = bool(allow_download)
        self._keep_stems_default = bool(cfg.keep_stems)
        self._separator: Any | None = None  # demucs.api.Separator, loaded lazily

    # ── protocol surface ────────────────────────────────────────────────────

    @property
    def model_name(self) -> str:
        """Model identifier for the log and the UI ("htdemucs" / "htdemucs_6s")."""
        return self._model_name

    @property
    def is_six_stem(self) -> bool:
        """True when this separator is configured for the 6-stem palette."""
        return is_six_stem_model(self._model_name)

    @property
    def device(self) -> str:
        """Device this instance resolved to ("mps" or "cpu")."""
        return self._device

    def is_available(self) -> bool:
        """True when weights are present and the backend can run.

        Cheap: probes caches and importability, never downloads and never loads the model.
        """
        return self.status().is_ready

    def status(self) -> SeparatorStatus:
        """Full, displayable availability verdict. See :class:`SeparatorStatus`.

        This is the call the UI should make before enqueuing a batch, because it is the
        only thing that distinguishes "needs a large download" from "broken install".
        """
        backend, detail = self._probe_backend()
        if backend == "":
            return SeparatorStatus(
                state="unavailable",
                model_name=self._model_name,
                device=self._device,
                message=(
                    "Stem separation is unavailable — Demucs could not be loaded. "
                    "Reinstall MixStem's dependencies."
                ),
                weights_cached=False,
                backend="",
                detail=detail,
            )
        cached = _weights_cached(self._model_name)
        if not cached:
            return SeparatorStatus(
                state="weights_missing",
                model_name=self._model_name,
                device=self._device,
                message=(
                    f"First run downloads the {self._model_name} model, about "
                    f"{APPROX_WEIGHTS_MB} MB. It is kept afterwards, so this happens once."
                ),
                weights_cached=False,
                backend=backend,
                detail=detail,
                approx_download_mb=APPROX_WEIGHTS_MB,
            )
        return SeparatorStatus(
            state="ready",
            model_name=self._model_name,
            device=self._device,
            message=f"Demucs v4 {self._model_name} on {self._device.upper()}",
            weights_cached=True,
            backend=backend,
            detail=detail,
        )

    def separate(
        self,
        path: Path,
        out_dir: Path,
        *,
        progress: ProgressCallback | None = None,
        conn: sqlite3.Connection | None = None,
        persistent: bool | None = None,
        force: bool = False,
        fallback: bool = False,
    ) -> StemSet:
        """Separate ``path`` into ``out_dir`` and return the resulting :class:`StemSet`.

        Reuses an existing stem set in ``out_dir`` when its manifest matches this source
        file and model *and* it holds every stem the model should produce
        (:func:`expected_stems_for_model` — four for ``htdemucs``, six for ``htdemucs_6s``),
        unless ``force``. A partial result is returned rather than raised; only "nothing
        usable" raises.

        Extra keyword arguments beyond the protocol are optional and defaulted, so this
        still satisfies :class:`~mixstem.contracts.StemSeparator`:

        Args:
            conn: An open ``mixstem.db`` connection to record the cache entry in. When
                ``None`` one is opened and closed around the write; pass your own inside a
                batch so 40 tracks do not open 40 connections.
            persistent: Overrides the ``keep_stems`` setting for this one call. Sets
                ``StemSet.is_ephemeral`` and the ``stems_cache.persistent`` flag.
            force: Ignore any cached stems in ``out_dir`` and re-separate.
            fallback: When True and this is a 6-stem separator, a failure to run the 6-stem
                model — missing weights with no download consent, an unavailable backend, or
                a mid-run separation error — drops to the 4-stem :attr:`_fallback_model_name`
                and separates again into the same ``out_dir``. The returned set then has
                guitar/piano absent (``has_six_stems`` False) and the builder degrades to the
                four available layers. Off by default so the batch path keeps its explicit
                "download the model first" surface.

        Raises:
            FileNotFoundError: ``path`` does not exist.
            ModelWeightsMissing: weights absent and ``allow_download`` is False (and no
                usable fallback).
            SeparatorUnavailable: neither the Demucs API nor the CLI can run (and no
                usable fallback).
            SeparationError: separation ran but produced no usable stem.
        """
        src = Path(path)
        if not src.is_file():
            raise FileNotFoundError(f"source track does not exist: {src}")
        out = Path(out_dir)
        keep = self._keep_stems_default if persistent is None else bool(persistent)
        emit = _MonotonicProgress(progress)

        cached = self._reuse_if_cached(out, src, keep, conn, emit, force)
        if cached is not None:
            return cached

        try:
            return self._run_separation(src, out, emit, keep=keep, conn=conn)
        except (ModelWeightsMissing, SeparatorUnavailable, SeparationError) as exc:
            if not self._can_fall_back(fallback):
                raise
            failed_model = self._switch_to_fallback_model()
            log.warning(
                "6-stem separation with %s failed (%s); falling back to %s (4 stems)",
                failed_model,
                exc,
                self._model_name,
            )
            emit(
                0.0,
                f"6-stem separation unavailable — falling back to {self._model_name} "
                "(4 stems). Guitar and piano will not be available.",
            )
            # A prior 4-stem separation of this track may already sit in out_dir.
            cached = self._reuse_if_cached(out, src, keep, conn, emit, force)
            if cached is not None:
                return cached
            return self._run_separation(src, out, emit, keep=keep, conn=conn)

    def separate_session(
        self,
        path: Path,
        *,
        progress: ProgressCallback | None = None,
        conn: sqlite3.Connection | None = None,
        force: bool = False,
        fallback: bool = True,
    ) -> StemSet:
        """Separate ``path`` into its *session-kept* directory and keep the stems.

        This is the Custom Section Builder's entry point. Unlike :meth:`separate`, the stems
        land under :data:`config.SESSION_STEMS_DIR` (via :func:`session_cache_dir_for`), are
        marked persistent (``is_ephemeral=False`` — :func:`cleanup_stems` never touches
        them), and stay on disk until :func:`clear_session_stems` is called on track unload,
        so re-auditioning layers never re-separates.

        ``fallback`` defaults to True here: the builder would rather show the four available
        layers than fail outright when ``htdemucs_6s`` cannot run.
        """
        out = session_cache_dir_for(path, self._model_name)
        return self.separate(
            path,
            out,
            progress=progress,
            conn=conn,
            persistent=True,
            force=force,
            fallback=fallback,
        )

    def _reuse_if_cached(
        self,
        out: Path,
        src: Path,
        keep: bool,
        conn: sqlite3.Connection | None,
        emit: _MonotonicProgress,
        force: bool,
    ) -> StemSet | None:
        """Return (and re-register) a valid cached stem set in ``out``, or ``None``."""
        if force:
            return None
        reused = self._reuse_cached(out, src, keep)
        if reused is None:
            return None
        emit(1.0, f"Reusing separated stems · {self._model_name}")
        self._record(reused, keep=keep, conn=conn, touch_only=True)
        return reused

    def _run_separation(
        self,
        src: Path,
        out: Path,
        emit: _MonotonicProgress,
        *,
        keep: bool,
        conn: sqlite3.Connection | None,
    ) -> StemSet:
        """Actually run the current model over ``src`` into ``out`` and register it.

        Split out of :meth:`separate` so the 6-stem→4-stem fallback can re-invoke it after
        swapping the model, without duplicating the manifest/record/telemetry tail.
        """
        out.mkdir(parents=True, exist_ok=True)
        emit(
            0.0,
            f"Separating {src.name} · Demucs v4 {self._model_name} · {self._device.upper()}",
        )

        backend, detail = self._probe_backend()
        if backend == "":
            raise SeparatorUnavailable(f"Demucs could not be loaded: {detail}")
        if not self._allow_download and not _weights_cached(self._model_name):
            raise ModelWeightsMissing(
                f"The {self._model_name} model is not downloaded yet "
                f"(about {APPROX_WEIGHTS_MB} MB). Download it before separating."
            )

        started = time.monotonic()
        if backend == "api":
            stems = self._separate_via_api(src, out, emit)
        else:
            stems = self._separate_via_cli(src, out, emit)

        if not stems.available:
            raise SeparationError(
                f"Demucs produced no usable stems for {src.name}. "
                "The file may be truncated or in an unsupported format."
            )
        stems.is_ephemeral = not keep
        _write_manifest(out, stems, self._model_name, src)
        self._record(stems, keep=keep, conn=conn)

        # Judge "missing" against what THIS model owes, not all six names — otherwise a
        # correct 4-stem run always logs guitar/piano as missing.
        expected = expected_stems_for_model(self._model_name)
        missing = [n for n in expected if n not in stems.available]
        if missing:
            log.warning("separation of %s is missing stems: %s", src.name, ", ".join(missing))
        log.info(
            "separated %s in %.1fs on %s", src.name, time.monotonic() - started, self._device
        )
        emit(1.0, "Stems ready · " + " ".join(f"{n} ✓" for n in stems.available))
        return stems

    def _can_fall_back(self, fallback: bool) -> bool:
        """True when a 6-stem failure should drop to the 4-stem model."""
        return (
            bool(fallback)
            and self.is_six_stem
            and not is_six_stem_model(self._fallback_model_name)
            and self._fallback_model_name != self._model_name
        )

    def _switch_to_fallback_model(self) -> str:
        """Point this separator at its 4-stem fallback model. Returns the old model name.

        Drops the memoised ``demucs.api.Separator`` so the next run loads the new weights.
        """
        old = self._model_name
        self._model_name = self._fallback_model_name
        self._separator = None
        return old

    # ── explicit weight download ────────────────────────────────────────────

    def ensure_model(self, *, progress: ProgressCallback | None = None) -> SeparatorStatus:
        """Download the model weights if they are missing, then return the new status.

        Blocking and slow. Call it from the job/background thread *after* the user has
        agreed, never speculatively at launch — an app that quietly eats a gigabyte of
        someone's tethered connection is an app they uninstall.

        Progress is coarse (start / done): the HuggingFace downloader does not expose a
        byte callback we can rely on across versions, so rather than fake a bar the
        message says what is happening and the fraction moves once.
        """
        emit = _MonotonicProgress(progress)
        status = self.status()
        if status.state != "weights_missing":
            emit(1.0, status.message)
            return status
        emit(
            0.02,
            f"Downloading the {self._model_name} model, about {APPROX_WEIGHTS_MB} MB. "
            "This happens once.",
        )
        try:
            self._load_api_separator(allow_download=True)
        except SeparationError:
            raise
        except Exception as exc:
            raise SeparationError(
                f"Could not download the {self._model_name} model: {exc}"
            ) from exc
        emit(1.0, "Model ready")
        return self.status()

    # ── internals ───────────────────────────────────────────────────────────

    def _probe_backend(self) -> tuple[str, str]:
        """Return ``(backend, detail)`` — ``"api"``, ``"cli"`` or ``""`` plus an error."""
        try:
            import demucs.api  # noqa: F401, PLC0415

            return "api", ""
        except Exception as exc:
            api_err = f"demucs.api import failed: {exc}"
        try:
            import demucs  # noqa: F401, PLC0415

            return "cli", api_err
        except Exception as exc:
            return "", f"{api_err}; demucs import failed: {exc}"

    def _load_api_separator(self, *, allow_download: bool) -> Any:
        """Load and memoise ``demucs.api.Separator``.

        Args:
            allow_download: When False and the weights are absent, raises
                :class:`ModelWeightsMissing` *before* touching the network.
        """
        if self._separator is not None:
            return self._separator
        if not allow_download and not _weights_cached(self._model_name):
            raise ModelWeightsMissing(
                f"The {self._model_name} model is not downloaded yet "
                f"(about {APPROX_WEIGHTS_MB} MB)."
            )
        try:
            import demucs.api as demucs_api  # noqa: PLC0415
        except Exception as exc:
            raise SeparatorUnavailable(f"demucs.api could not be imported: {exc}") from exc
        try:
            self._separator = demucs_api.Separator(
                model=self._model_name,
                device=self._device,
                shifts=self._shifts,
                overlap=self._overlap,
                split=True,
                jobs=self._jobs,
                progress=False,
            )
        except Exception as exc:
            raise SeparationError(
                f"Could not load the {self._model_name} model: {exc}"
            ) from exc
        return self._separator

    def _make_demucs_callback(
        self, emit: _MonotonicProgress, label: str
    ) -> Callable[[dict], None]:
        """Map Demucs's per-chunk callback dict onto a 0..1 stage fraction.

        The dict carries ``model_idx_in_bag`` / ``models`` (htdemucs is a bag of one,
        htdemucs_ft a bag of four), ``shift_idx``, and ``segment_offset`` against
        ``audio_length`` in samples. Total work is ``models x max(1, shifts)`` passes over
        the audio, so the fraction is (completed passes + current pass fraction) / total.
        """
        passes = max(1, self._shifts)

        def cb(info: dict) -> None:
            try:
                models = max(1, int(info.get("models", 1) or 1))
                midx = max(0, int(info.get("model_idx_in_bag", 0) or 0))
                sidx = max(0, int(info.get("shift_idx", 0) or 0))
                length = float(info.get("audio_length", 0) or 0.0)
                offset = float(info.get("segment_offset", 0) or 0.0)
                within = min(1.0, offset / length) if length > 0 else 0.0
                done = midx * passes + min(sidx, passes - 1) + within
                emit(done / float(models * passes), label)
            except Exception:  # pragma: no cover - never let telemetry break a render
                log.debug("demucs progress callback mapping failed", exc_info=True)

        return cb

    def _separate_via_api(self, src: Path, out: Path, emit: _MonotonicProgress) -> StemSet:
        """In-process separation. Retries once on CPU if the GPU path fails.

        WHY the retry: MPS support for the transformer ops in htdemucs has regressed
        between torch releases before, and it fails with an op-not-implemented error
        partway through rather than at load time. Losing ten minutes of work to that when
        a CPU pass would have finished is unacceptable, so we fall back and say so.
        """
        label = f"Demucs v4 {self._model_name} · {self._device.upper()}"
        separator = self._load_api_separator(allow_download=self._allow_download)
        separator.update_parameter(callback=self._make_demucs_callback(emit, label))
        try:
            _origin, sources = separator.separate_audio_file(src)
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            if self._device == "cpu":
                raise SeparationError(f"Demucs failed on {src.name}: {exc}") from exc
            log.warning("Demucs failed on %s; retrying on CPU: %s", self._device, exc)
            emit(0.0, "GPU separation failed — retrying on CPU (slower)")
            self._device = "cpu"
            self._separator = None
            separator = self._load_api_separator(allow_download=self._allow_download)
            separator.update_parameter(
                callback=self._make_demucs_callback(
                    emit, f"Demucs v4 {self._model_name} · CPU"
                )
            )
            try:
                _origin, sources = separator.separate_audio_file(src)
            except Exception as exc2:
                raise SeparationError(f"Demucs failed on {src.name}: {exc2}") from exc2

        try:
            sample_rate = int(getattr(separator, "samplerate", _DEMUCS_SAMPLE_RATE))
        except (TypeError, ValueError):  # pragma: no cover - defensive
            sample_rate = _DEMUCS_SAMPLE_RATE
        self._write_stems(sources, out, sample_rate)
        stems = _stemset_from_dir(out, src, ephemeral=True)
        stems.sample_rate = sample_rate
        return stems

    def _write_stems(self, sources: dict, out: Path, sample_rate: int) -> None:
        """Write each separated tensor to ``out/<stem>.wav`` as 32-bit float.

        Uses soundfile directly rather than ``demucs.api.save_audio`` so no clip-rescaling
        is applied — see :data:`_STEM_SUBTYPE`. Writes are atomic per stem so a crash
        cannot leave a half-written stem that later passes the manifest check.
        """
        try:
            import soundfile as sf  # noqa: PLC0415
        except Exception as exc:  # pragma: no cover - install health
            raise SeparationError(f"soundfile is required to write stems: {exc}") from exc

        for name, tensor in sources.items():
            if name not in STEM_NAMES:
                # STEM_NAMES now covers all six sources, so htdemucs_6s's guitar/piano are
                # written like any other stem. Only a genuinely unknown source name (a
                # future model) is dropped here rather than silently mixed in.
                log.debug("ignoring unknown stem %r from model %s", name, self._model_name)
                continue
            dest = Path(out) / f"{name}{_STEM_EXT}"
            # Keep the extension on the temp name: soundfile infers the container from it,
            # and a bare ".tmp" makes the write fail. The leading dot hides the partial
            # file, and `_stemset_from_dir` matches "<stem>.wav" exactly so a half-written
            # file can never be mistaken for a finished stem.
            tmp = dest.with_name(f".{dest.stem}.part{dest.suffix}")
            try:
                # Demucs hands back (channels, samples); soundfile wants (samples, channels).
                data = tensor.detach().to("cpu").numpy().T
                sf.write(str(tmp), data, sample_rate, subtype=_STEM_SUBTYPE, format="WAV")
                tmp.replace(dest)
            except Exception as exc:
                log.error("could not write %s stem to %s: %s", name, dest, exc)
                tmp.unlink(missing_ok=True)

    def _separate_via_cli(self, src: Path, out: Path, emit: _MonotonicProgress) -> StemSet:
        """Fallback path: ``python -m demucs``.

        Only used when ``demucs.api`` cannot be imported but the package can. Demucs's CLI
        writes to ``<out>/<model>/<filename>``, so we point it at a scratch subdirectory
        and move the four stems up into ``out``. Progress is scraped from tqdm's stderr
        percentage — coarse, but derived from real work rather than a timer.
        """
        scratch = Path(out) / "_cli"
        if scratch.exists():
            shutil.rmtree(scratch, ignore_errors=True)
        scratch.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "-m",
            "demucs",
            "-n",
            self._model_name,
            "-d",
            self._device,
            "--shifts",
            str(self._shifts),
            "--overlap",
            str(self._overlap),
            "--float32",
            "--clip-mode",
            "none",
            "-o",
            str(scratch),
            "--filename",
            "{stem}.{ext}",
            str(src),
        ]
        label = f"Demucs v4 {self._model_name} · {self._device.upper()}"
        log.info("running demucs CLI: %s", " ".join(cmd))
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
            )
        except OSError as exc:
            shutil.rmtree(scratch, ignore_errors=True)
            raise SeparatorUnavailable(f"could not launch the Demucs CLI: {exc}") from exc

        tail = _drain_percentages(proc, emit, label)
        rc = proc.wait()
        if rc != 0:
            shutil.rmtree(scratch, ignore_errors=True)
            raise SeparationError(
                f"Demucs exited with status {rc} on {src.name}. {tail.strip()[-400:]}"
            )

        produced = scratch / self._model_name.replace("hf://", "").replace("/", "_")
        moved = 0
        for name in STEM_NAMES:
            candidate = produced / f"{name}{_STEM_EXT}"
            if not candidate.is_file():
                continue
            try:
                shutil.move(str(candidate), str(Path(out) / f"{name}{_STEM_EXT}"))
                moved += 1
            except OSError as exc:
                log.error("could not move %s stem out of the CLI scratch dir: %s", name, exc)
        shutil.rmtree(scratch, ignore_errors=True)
        if moved == 0:
            raise SeparationError(
                f"The Demucs CLI produced no stems for {src.name}; expected files under "
                f"{produced}."
            )
        return _stemset_from_dir(out, src, ephemeral=True)

    def _reuse_cached(self, out: Path, src: Path, keep: bool) -> StemSet | None:
        """Return a complete, still-valid cached stem set in ``out``, or ``None``."""
        manifest = read_manifest(out)
        if manifest is None or not _manifest_matches(manifest, src, self._model_name):
            return None
        stems = _stemset_from_dir(out, src, ephemeral=not keep)
        try:
            stems.sample_rate = int(manifest.get("sample_rate") or _DEMUCS_SAMPLE_RATE)
        except (TypeError, ValueError):
            stems.sample_rate = _DEMUCS_SAMPLE_RATE
        # Model-aware completeness: a 4-stem cache is complete with four stems even though
        # StemSet.is_complete now means all six. Judging against the model is what keeps a
        # cached htdemucs set from being re-separated on every load.
        if not _stems_complete_for_model(stems, self._model_name):
            return None
        log.info("reusing cached stems for %s at %s", src.name, out)
        return stems

    def _record(
        self,
        stems: StemSet,
        *,
        keep: bool,
        conn: sqlite3.Connection | None,
        touch_only: bool = False,
    ) -> None:
        """Register the stem set in ``stems_cache``. Never fatal.

        The row exists even for ephemeral stems so the queue screen can report live cache
        size mid-batch, and so a future "free up space" surface has byte counts and LRU
        timestamps to work with.
        """
        owned = conn is None
        c = conn
        try:
            if c is None:
                c = db.connect()
            if touch_only and db.get_stems(c, stems.source_path) is not None:
                db.touch_stems(c, stems.source_path)
                return
            db.record_stems(
                c,
                source_path=stems.source_path,
                stem_paths={n: (str(p) if p else None) for n, p in stems.paths.items()},
                model=self._model_name,
                sample_rate=stems.sample_rate,
                total_bytes=stemset_bytes(stems),
                persistent=keep,
            )
        except sqlite3.Error as exc:
            log.warning("could not record stems for %s: %s", stems.source_path, exc)
        except Exception as exc:  # pragma: no cover - bookkeeping must not fail the job
            log.warning("unexpected error recording stems: %s", exc)
        finally:
            if owned and c is not None:
                try:
                    c.close()
                except sqlite3.Error:
                    pass


def _drain_percentages(proc: subprocess.Popen, emit: _MonotonicProgress, label: str) -> str:
    r"""Read the CLI's stderr, forwarding tqdm percentages to ``emit``.

    tqdm rewrites its bar with ``\r`` and no newline, so line-oriented reads block until
    the process exits. Reading raw fixed-size chunks is what makes the progress live.

    Returns:
        The tail of stderr, for the error message if the process fails.
    """
    pattern = re.compile(rb"(\d{1,3})%")
    tail = bytearray()
    if proc.stderr is None:  # pragma: no cover - we always request a pipe
        return ""
    while True:
        chunk = proc.stderr.read(256)
        if not chunk:
            break
        tail.extend(chunk)
        del tail[:-4096]
        matches = pattern.findall(chunk)
        if matches:
            try:
                emit(int(matches[-1]) / 100.0, label)
            except (TypeError, ValueError):  # pragma: no cover - regex guarantees digits
                pass
    return tail.decode("utf-8", errors="replace")


# ─────────────────────────────────────────────────────────────────────────────
# Cache lookup + maintenance
# ─────────────────────────────────────────────────────────────────────────────


def cached_stems(
    source_path: Path | str,
    model_name: str = DEFAULT_MODEL,
    *,
    conn: sqlite3.Connection | None = None,
) -> StemSet | None:
    """Return a complete cached :class:`StemSet` for ``source_path``, or ``None``.

    "Complete" is judged for ``model_name`` (:func:`expected_stems_for_model`): a cached
    4-stem ``htdemucs`` set is a hit with its four stems, a 6-stem set needs all six. Checks
    the canonical cache directory's manifest rather than the DB, because the DB can outlive
    the files (ephemeral cleanup, a wiped cache directory, a restored backup). ``conn`` is
    accepted only to refresh the LRU timestamp on a hit.
    """
    src = Path(source_path)
    out = cache_dir_for(src, model_name)
    manifest = read_manifest(out)
    if manifest is None or not _manifest_matches(manifest, src, model_name):
        return None
    stems = _stemset_from_dir(out, src, ephemeral=True)
    if not _stems_complete_for_model(stems, model_name):
        return None
    try:
        stems.sample_rate = int(manifest.get("sample_rate") or _DEMUCS_SAMPLE_RATE)
    except (TypeError, ValueError):
        stems.sample_rate = _DEMUCS_SAMPLE_RATE
    if conn is not None:
        try:
            db.touch_stems(conn, src)
        except sqlite3.Error:
            pass
    return stems


def clear_session_stems(
    source_path: Path | str, *, conn: sqlite3.Connection | None = None
) -> int:
    """Remove the loaded track's session-kept stems (every model) and forget the DB row.

    The counterpart to :meth:`DemucsSeparator.separate_session`: call it on track unload.
    Removes the whole per-track folder under :data:`config.SESSION_STEMS_DIR` in one
    ``rmtree`` — all model subfolders, their stems and manifests — so nothing lingers when
    the next track loads. Session stems are marked persistent, which is exactly why
    :func:`cleanup_stems` will not touch them; this is the sanctioned way to reclaim them.

    Guarded on :data:`config.SESSION_STEMS_DIR` containment: a caller that somehow resolves
    to a path outside the session root deletes nothing rather than a stray tree.

    Returns:
        Bytes reclaimed from disk (0 when nothing was kept for this track).
    """
    folder = config.session_stems_dir(source_path)
    freed = _rmtree_if_under(folder, config.SESSION_STEMS_DIR)
    _forget(source_path, conn)
    return freed


def clear_all_session_stems() -> int:
    """Remove every track's session-kept stems under :data:`config.SESSION_STEMS_DIR`.

    A blunt reset for app launch/shutdown: session stems are, by definition, only useful
    while their track is loaded, so a lingering :data:`config.SESSION_STEMS_DIR` from a
    previous run is pure waste. Does not touch the ``stems_cache`` DB rows (they are keyed by
    source path and re-registered on the next separation); this only reclaims disk.

    Returns:
        Bytes reclaimed from disk.
    """
    root = config.SESSION_STEMS_DIR
    freed = 0
    try:
        if not Path(root).is_dir():
            return 0
        for child in Path(root).iterdir():
            freed += _rmtree_if_under(child, root)
    except OSError as exc:  # pragma: no cover - disk dependent
        log.warning("could not clear session stems under %s: %s", root, exc)
    return freed


def _dir_bytes(directory: Path) -> int:
    """Total size of the files under ``directory``, in bytes. Never raises."""
    total = 0
    try:
        for p in Path(directory).rglob("*"):
            try:
                if p.is_file():
                    total += p.stat().st_size
            except OSError:
                continue
    except OSError:
        return total
    return total


def _rmtree_if_under(target: Path, root: Path) -> int:
    """``rmtree(target)`` only when it genuinely sits inside ``root``; return bytes freed.

    The containment check resolves both paths so a symlink or ``..`` cannot smuggle the
    deletion outside the session cache. A missing ``target`` is a no-op returning 0.
    """
    try:
        t = Path(target).resolve()
        r = Path(root).resolve()
    except OSError:
        return 0
    if t == r or r not in t.parents:
        log.debug("refusing to rmtree %s: not inside session root %s", t, r)
        return 0
    if not t.exists():
        return 0
    freed = _dir_bytes(t)
    shutil.rmtree(t, ignore_errors=True)
    return freed


def cleanup_stems(
    stems: StemSet, *, conn: sqlite3.Connection | None = None, force: bool = False
) -> int:
    """Delete an ephemeral stem set from disk and forget it in the DB.

    This is the other half of "ephemeral stems, persistent edits" — the renderer's caller
    calls it once the edit is written. Refuses to touch a set marked persistent unless
    ``force``, so the "keep stems" setting cannot be defeated by a stray cleanup call.

    The containing directory is removed only when it sits inside :data:`config.STEMS_DIR`.
    WHY: ``out_dir`` is caller supplied, and a bug that passes ``~/Music`` must delete four
    wav files at worst, never a tree.

    Returns:
        Number of files deleted.
    """
    if not stems.is_ephemeral and not force:
        log.debug("cleanup_stems skipped: %s is marked persistent", stems.source_path)
        return 0
    removed = 0
    parents: set[Path] = set()
    for p in stems.paths.values():
        if p is None:
            continue
        path = Path(p)
        parents.add(path.parent)
        try:
            path.unlink(missing_ok=True)
            removed += 1
        except OSError as exc:
            log.warning("could not delete stem %s: %s", path, exc)
    for parent in parents:
        _remove_cache_dir_if_safe(parent)
    _forget(stems.source_path, conn)
    return removed


def purge_stems(source_path: Path | str, *, conn: sqlite3.Connection | None = None) -> int:
    """Delete a cached stem set by source path, persistent or not.

    Backs the "free up space" surface: the caller lists ``stems_cache`` rows, the user
    picks, this removes them.

    Returns:
        Number of files deleted.
    """
    owned = conn is None
    c = conn
    removed = 0
    try:
        if c is None:
            c = db.connect()
        row = db.get_stems(c, source_path)
        if row is None:
            return 0
        parents: set[Path] = set()
        for value in (row.get("stem_paths") or {}).values():
            if not value:
                continue
            path = Path(str(value))
            parents.add(path.parent)
            try:
                path.unlink(missing_ok=True)
                removed += 1
            except OSError as exc:
                log.warning("could not delete stem %s: %s", path, exc)
        for parent in parents:
            _remove_cache_dir_if_safe(parent)
        db.delete_stems(c, source_path)
    except sqlite3.Error as exc:
        log.warning("could not purge stems for %s: %s", source_path, exc)
    finally:
        if owned and c is not None:
            try:
                c.close()
            except sqlite3.Error:
                pass
    return removed


def enforce_cache_limit(
    max_gb: float | None = None, *, conn: sqlite3.Connection | None = None
) -> int:
    """Evict least-recently-used stem sets until the cache fits under ``max_gb``.

    Only meaningful when the user opted into keeping stems; ephemeral sets are deleted by
    :func:`cleanup_stems` long before this matters. Defaults to the ``keep_stems_max_gb``
    setting.

    Returns:
        Number of stem *sets* evicted.
    """
    limit_gb = max_gb if max_gb is not None else config.load_settings().keep_stems_max_gb
    limit_bytes = int(max(0.0, float(limit_gb)) * 1024**3)
    owned = conn is None
    c = conn
    evicted = 0
    try:
        if c is None:
            c = db.connect()
        total = db.stems_cache_bytes(c)
        if total <= limit_bytes:
            return 0
        rows = c.execute(
            "SELECT source_path, bytes FROM stems_cache ORDER BY last_used ASC"
        ).fetchall()
        for row in rows:
            if total <= limit_bytes:
                break
            purge_stems(row["source_path"], conn=c)
            total -= int(row["bytes"] or 0)
            evicted += 1
    except sqlite3.Error as exc:
        log.warning("could not enforce the stem cache limit: %s", exc)
    finally:
        if owned and c is not None:
            try:
                c.close()
            except sqlite3.Error:
                pass
    return evicted


def _remove_cache_dir_if_safe(directory: Path) -> None:
    """Remove ``directory`` only when it is an empty-ish dir inside the stems cache.

    Deletes a leftover manifest first, then rmdir. Guarded on ``STEMS_DIR`` containment so
    a caller-supplied ``out_dir`` outside the cache is never removed.
    """
    try:
        d = Path(directory).resolve()
        root = Path(config.STEMS_DIR).resolve()
    except OSError:
        return
    if d == root or root not in d.parents:
        return
    manifest = d / MANIFEST_NAME
    try:
        manifest.unlink(missing_ok=True)
        d.rmdir()
    except OSError:
        # Non-empty (the user put something there, or a stem failed to unlink) — leave it.
        pass


def _forget(source_path: Path | str, conn: sqlite3.Connection | None) -> None:
    """Drop the ``stems_cache`` row for ``source_path``. Never fatal."""
    owned = conn is None
    c = conn
    try:
        if c is None:
            c = db.connect()
        db.delete_stems(c, source_path)
    except sqlite3.Error as exc:
        log.warning("could not forget stems for %s: %s", source_path, exc)
    finally:
        if owned and c is not None:
            try:
                c.close()
            except sqlite3.Error:
                pass
