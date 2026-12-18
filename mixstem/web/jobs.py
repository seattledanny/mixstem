"""Background job runner for the analysis + render queue.

Owned by the web agent. Drives :class:`~mixstem.contracts.Job` through
``queued → analysing → separating → arranging → rendering → done``/``failed``.

Concurrency model (this is the load-bearing decision in this module)
--------------------------------------------------------------------
Stem separation saturates the machine — Demucs pins every core (or the GPU) for 30–60 s
per track — so **exactly one separation runs at a time**, guarded by
:attr:`JobRunner._sep_gate`. Everything else pipelines: while track 2 is separating,
track 3 can be decoded and beat-tracked and track 1 can be rendering. That is enforced
with two independent pools rather than one shared pool plus a lock, because a shared pool
would let a batch of analysis jobs blocked on the separation gate starve a render job that
needs no separation at all::

    analyse pool (2 threads) ─┐
                              ├─► separation gate (1 permit) ─► Demucs
    render pool  (2 threads) ─┘

Progress honesty
----------------
``Job.progress`` is whole-job 0.0–1.0. Each stage owns a fixed slice of that bar
(:data:`ANALYSE_STAGE_SPANS` / :data:`RENDER_STAGE_SPANS`) and the stage's own
``ProgressCallback`` fraction is mapped into its slice — so the number moves because work
actually happened, never on a timer. ``eta_sec`` is extrapolated from *measured* progress
and is withheld (``None``) until there is enough of it to believe. Queued jobs report no
ETA at all rather than a guess.

Cancellation
------------
Every job carries a ``threading.Event``. It is checked between stages and inside every
progress callback, so a cancel lands within one Demucs progress tick rather than at the
end of the stage. ``JobState`` has no ``"cancelled"`` member (see the note in the module
docstring of :mod:`mixstem.contracts`), so a cancelled job terminates as ``"failed"`` with
``error="Cancelled"`` and ``JobRecord.cancelled`` set — the API surfaces that as a
separate ``cancelled`` key so the UI can style it as neutral rather than as a failure.
"""

from __future__ import annotations

import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, Mapping, Sequence

from .. import config
from .. import db as dbmod
from ..contracts import (
    AnalysisResult,
    AnalysisWarning,
    ArrangementPlan,
    Beatgrid,
    Job,
    JobState,
    LoopCandidate,
    ProgressCallback,
    ReDrumSpec,
    RenderRequest,
    RenderResult,
    Section,
    StemSet,
)

log = logging.getLogger(__name__)

__all__ = [
    "JobKind",
    "JobCancelled",
    "JobStep",
    "JobRecord",
    "JobRunner",
    "ANALYSE_STAGE_SPANS",
    "RENDER_STAGE_SPANS",
    "output_path_for",
    "get_runner",
    "set_runner",
    "shutdown_runner",
]

JobKind = Literal["analyse", "render", "stems"]

StepState = Literal["queued", "running", "done", "reused", "skipped", "failed"]

#: (state, lo, hi) — the slice of the whole-job bar each stage of an analysis job owns.
#: Separation gets the widest slice because it is the widest slice of the wall clock.
ANALYSE_STAGE_SPANS: dict[str, tuple[float, float]] = {
    "analysing": (0.02, 0.22),
    "separating": (0.22, 0.86),
    "arranging": (0.86, 1.00),
}

#: Same for a render job. ``separating`` is only entered when the stem cache was evicted
#: between analysis and render (the default "ephemeral stems" policy makes that normal).
RENDER_STAGE_SPANS: dict[str, tuple[float, float]] = {
    "separating": (0.02, 0.55),
    "arranging": (0.55, 0.60),
    "rendering": (0.60, 1.00),
}

#: Spans used when the stems were still cached, so no separation happens.
RENDER_STAGE_SPANS_CACHED: dict[str, tuple[float, float]] = {
    "arranging": (0.02, 0.08),
    "rendering": (0.08, 1.00),
}

#: How long a terminal job stays in the registry. The queue screen is a session view; the
#: durable record of an edit is the ``edits`` table.
MAX_TERMINAL_RECORDS = 300

#: Below this fraction an ETA extrapolated from elapsed time is noise, so we emit none.
ETA_MIN_PROGRESS = 0.06
ETA_MIN_ELAPSED_SEC = 4.0


class JobCancelled(Exception):
    """Raised out of a progress callback to unwind a stage the user cancelled.

    WHY an exception rather than a polled flag: the expensive stages (Demucs, the
    renderer's block assembly) are library calls we do not control. The only place we get
    the CPU back often enough to react is the progress callback they already invoke, so
    that is where the interrupt has to originate.
    """


# ─────────────────────────────────────────────────────────────────────────────
# Step list (mockup §2)
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(slots=True)
class JobStep:
    """One row of the analysis step table in mockup §2.

    Exists so the wait reads as work rather than a hang. ``detail`` is only ever filled
    with something measured — never a plausible-looking placeholder.
    """

    key: str
    label: str
    state: StepState = "queued"
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form. Keys: key, label, state, detail."""
        return {
            "key": self.key,
            "label": self.label,
            "state": self.state,
            "detail": self.detail,
        }


def _analysis_steps() -> list[JobStep]:
    """The five steps an analysis job walks, in mockup §2 order."""
    return [
        JobStep("decode", "Decode + resample"),
        JobStep("beatgrid", "Beatgrid"),
        JobStep("sections", "Section map"),
        JobStep("stems", "Stem separation"),
        JobStep("loops", "Loop-candidate scan"),
    ]


def _render_steps() -> list[JobStep]:
    """The steps a render job walks."""
    return [
        JobStep("stems", "Stems"),
        JobStep("arrange", "Arrangement"),
        JobStep("render", "Splice + assemble"),
        JobStep("write", "Normalise + write"),
    ]


def _section_stems_steps() -> list[JobStep]:
    """The steps a Custom Section Builder "prepare stems" job walks.

    A stems job is separation-only: it splits the loaded track into the six-stem palette
    the builder needs and keeps the result for the session. There is no arrangement and no
    render, so it carries just the separation row plus the "kept for the session" marker.
    """
    return [
        JobStep("stems", "6-stem separation"),
        JobStep("keep", "Keep for the session"),
    ]


def _plan_wants_six_stems(plan: ArrangementPlan) -> bool:
    """True when a *generated* block in ``plan`` actually uses the guitar or piano stem.

    Only a Custom Section (a generated block) ever layers guitar/piano at a non-zero level,
    and only that needs the slow 6-stem separation at render time. The check is restricted
    to generated blocks on purpose: a source passthrough keeps every stem at unity by
    default — its guitar/piano levels are 1.0 — but it reads from the original mixdown and
    needs no separate guitar stem, so counting it would wrongly force the 6-stem path on
    plain 4-stem presets. Preset-generated blocks (loops, breakdowns) mute guitar/piano, so
    this returns False for every built-in template and the 4-stem render path is unchanged.
    """
    return any(
        b.is_generated and (b.level("guitar") > 0.0 or b.level("piano") > 0.0)
        for b in plan.blocks
    )


# ─────────────────────────────────────────────────────────────────────────────
# Record
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(slots=True)
class JobRecord:
    """Everything the runner knows about one job.

    :class:`~mixstem.contracts.Job` is the wire shape and stays exactly as the contract
    defines it; this is the server-side companion holding the products (analysis, stems,
    loops, plan) that later requests reference by job id. Analysis job ids double as
    *analysis ids* — ``POST /api/plan`` and ``POST /api/render`` take one and find the
    cached :class:`AnalysisResult` here rather than re-analysing.
    """

    job: Job
    kind: JobKind
    cancel: threading.Event = field(default_factory=threading.Event)
    steps: list[JobStep] = field(default_factory=list)

    # Products, filled in as the pipeline advances.
    analysis: AnalysisResult | None = None
    stems: StemSet | None = None
    loop_candidates: list[LoopCandidate] = field(default_factory=list)
    loops_json: dict[str, Any] | None = None
    plan: ArrangementPlan | None = None
    build_json: dict[str, Any] | None = None
    warnings: list[AnalysisWarning] = field(default_factory=list)

    # Render inputs.
    analysis_id: str | None = None
    output_path: Path | None = None
    render_options: dict[str, Any] = field(default_factory=dict)

    # Bookkeeping.
    cancelled: bool = False
    started_at: float = 0.0
    finished_at: float = 0.0
    submitted_options: dict[str, Any] = field(default_factory=dict)

    def step(self, key: str) -> JobStep | None:
        """The step with ``key``, or ``None`` when this job kind has no such step."""
        for s in self.steps:
            if s.key == key:
                return s
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Output naming
# ─────────────────────────────────────────────────────────────────────────────


# The bracket label a rendered edit carries in its filename, per template. DJ edit-shop
# convention labels the *kind* of edit, not the tool — a Quick Hit filed as "[Extended Mix]"
# is wrong in a crate. Unknown/user templates fall back to the template's own name.
_SUFFIX_BY_TEMPLATE: dict[str, str] = {
    "Wedding Extended": "Extended Mix",
    "Club Extended": "Extended Mix",
    "Open Format": "Extended Mix",
    "Intro Only": "Intro Edit",
    "Quick Hit": "Quick Hit",
    "Short Edit": "Short Edit",
    "Intro-Outro": "Intro-Outro",
}


def suffix_label_for(template_name: str | None) -> str:
    """The filename bracket label for a template ("Extended Mix", "Quick Hit", …)."""
    if not template_name:
        return "Extended Mix"
    return _SUFFIX_BY_TEMPLATE.get(template_name, template_name)


def output_path_for(
    source: Path | str,
    *,
    output_dir: Path | str | None = None,
    suffix_label: str = "Extended Mix",
    output_format: str = "aiff",
    avoid_collisions: bool = True,
) -> Path:
    """Destination for an edit of ``source``.

    ``"<track> [Extended Mix].aiff"`` — the bracket-suffix DJ edit-shop convention, so
    edits sort next to the ones the user already owns. Collisions get ``" 2"``, ``" 3"``
    inside the bracket rather than overwriting: an edit is a rendered artefact the user
    may have already loaded into Serato, and silently replacing it under a running DJ app
    is the kind of thing that ends a set.
    """
    src = Path(source)
    directory = Path(output_dir) if output_dir else config.default_output_dir()
    directory = directory.expanduser()
    ext = str(output_format or "aiff").lstrip(".").lower()
    base = src.stem

    candidate = directory / f"{base} [{suffix_label}].{ext}"
    if not avoid_collisions:
        return candidate
    n = 2
    while candidate.exists() and n < 100:
        candidate = directory / f"{base} [{suffix_label} {n}].{ext}"
        n += 1
    return candidate


# ─────────────────────────────────────────────────────────────────────────────
# Runner
# ─────────────────────────────────────────────────────────────────────────────


class JobRunner:
    """Thread-safe registry + worker pools for analysis and render jobs.

    One instance per process; the Flask app holds it in ``app.config["RUNNER"]``. All
    mutation of :class:`~mixstem.contracts.Job` state goes through :meth:`_update` under a
    single re-entrant lock, so a poll of ``/api/job/<id>`` can never observe a half-written
    job (progress from one stage with the message from another).

    Args:
        settings: Snapshot of user settings. Re-read per job so a change in the settings
            screen affects the next job without a restart.
        analyse_workers: Concurrent analysis pipelines. 2 is right on a 10-core M1 Pro:
            one is usually parked on the separation gate while the other decodes.
        render_workers: Concurrent renders. Rendering is memory-bandwidth bound, not
            core-bound, so more than 2 buys little.
        analyzer: Injectable :class:`~mixstem.contracts.Analyzer` (tests pass a fake).
        separator: Injectable :class:`~mixstem.contracts.StemSeparator`.
        auto_download_model: When True a job whose model weights are missing downloads
            them inline (with an honest message) instead of failing. The UI should still
            call ``/api/separator/status`` first so the ~500 MB is not a surprise.
    """

    def __init__(
        self,
        *,
        settings: config.Settings | None = None,
        analyse_workers: int = 2,
        render_workers: int = 2,
        analyzer: Any | None = None,
        separator: Any | None = None,
        auto_download_model: bool = True,
    ) -> None:
        self._settings = settings or config.load_settings()
        self._lock = threading.RLock()
        self._records: dict[str, JobRecord] = {}
        self._order: list[str] = []

        #: The Custom Section Builder's kept stems, keyed by resolved source path. Set when a
        #: "prepare stems" job finishes and read by the section preview/insert endpoints and
        #: the final render (which prefers these six stems for a plan that layered guitar or
        #: piano). Cleared on track unload via :meth:`clear_session_stems`. In-memory on
        #: purpose: session stems are wiped on app launch (see
        #: :func:`mixstem.audio.stems.clear_all_session_stems`), so a fresh process starts
        #: with both this map and the on-disk cache empty and consistent.
        self._session_stems: dict[str, StemSet] = {}

        self._analyse_pool = ThreadPoolExecutor(
            max_workers=max(1, int(analyse_workers)), thread_name_prefix="mixstem-analyse"
        )
        self._render_pool = ThreadPoolExecutor(
            max_workers=max(1, int(render_workers)), thread_name_prefix="mixstem-render"
        )
        #: One permit. This IS the "separation is serialised" rule.
        self._sep_gate = threading.BoundedSemaphore(1)
        self._paused = threading.Event()
        self._closed = threading.Event()

        self._analyzer = analyzer
        self._separator = separator
        self._auto_download_model = bool(auto_download_model)

        # Rolling averages, used only for queue-level estimates the UI labels as such.
        self._avg_analyse_sec: float | None = None
        self._avg_render_sec: float | None = None

        self._model_download: dict[str, Any] = {
            "active": False,
            "fraction": 0.0,
            "message": "",
            "error": None,
        }

    # ── settings ────────────────────────────────────────────────────────────

    @property
    def settings(self) -> config.Settings:
        """Current settings snapshot."""
        with self._lock:
            return self._settings

    def update_settings(self, settings: config.Settings) -> None:
        """Swap in new settings. Applies to jobs submitted from now on."""
        with self._lock:
            self._settings = settings

    # ── submission ──────────────────────────────────────────────────────────

    def submit_analysis(
        self,
        path: Path | str,
        *,
        template_name: str | None = None,
        overrides: Mapping[str, Any] | None = None,
    ) -> Job:
        """Queue a full analysis: decode → beatgrid → sections → stems → loops → plan.

        The returned job's id is also the *analysis id* the plan and render endpoints
        take. Raises ``FileNotFoundError`` for a path that is not a readable file — that
        is a caller bug (or a drive that vanished), not a musical failure, and must not be
        buried in a job state the user has to go hunting for.
        """
        src = Path(path).expanduser()
        if not src.is_file():
            raise FileNotFoundError(f"no such audio file: {src}")

        settings = self.settings
        job = Job(
            id=uuid.uuid4().hex,
            track_path=src,
            template_name=template_name or settings.default_template,
            state="queued",
            progress=0.0,
            message="Queued",
            created_at=time.time(),
            updated_at=time.time(),
        )
        rec = JobRecord(
            job=job,
            kind="analyse",
            steps=_analysis_steps(),
            submitted_options={"overrides": dict(overrides or {})},
        )
        self._register(rec)
        self._analyse_pool.submit(self._guard, rec, self._run_analysis)
        return job

    def apply_manual_grid(
        self,
        analysis_id: str,
        taps: Sequence[float],
        *,
        downbeat_index: int = 0,
    ) -> JobRecord:
        """Swap a DJ-tapped :class:`Beatgrid` onto a cached analysis and re-key its sections.

        Synchronous: pure arithmetic over an analysis that already exists (like
        ``/api/plan``), so no decode/separate/detect. Builds the manual grid from ``taps``
        (:func:`~mixstem.audio.analysis.beatgrid_from_taps`), then **time-remaps** every
        section onto the new grid — a section's wall-clock span is fixed, but which bar
        *index* that span is stops being valid the moment the tempo changes, so each
        ``start_bar``/``end_bar`` is recomputed from the section's seconds against the new
        ``downbeat_sec``/``seconds_per_bar`` and its ``start_sec``/``end_sec`` refreshed via
        ``bar_time`` (spec §3.1 strategy A). Stems and loop candidates are grid-agnostic and
        left untouched. Mutates ``rec.analysis`` in place (the established pattern — cf. the
        vocal-gap refinement) and returns the record; the caller rebuilds the plan.

        Raises:
            KeyError: unknown/incomplete analysis id.
            ValueError: fewer than two taps (propagated from ``beatgrid_from_taps``).
        """
        from ..audio import analysis as analysis_mod

        rec = self.record(analysis_id)
        if rec is None or rec.analysis is None:
            raise KeyError(f"unknown or incomplete analysis {analysis_id!r}")

        old_grid = rec.analysis.beatgrid
        # Duration: the track's own length, falling back to the analysed grid's extent (or
        # the last tap) so the manual grid's beat/bar lists still reach the end of the song.
        duration = float(getattr(rec.analysis.track, "duration_sec", 0.0) or 0.0)
        if duration <= 0.0:
            grid_end = (old_grid.beat_times[-1] if old_grid.beat_times else old_grid.downbeat_sec)
            duration = max(float(grid_end or 0.0), float(max(taps) if taps else 0.0))

        grid = analysis_mod.beatgrid_from_taps(
            taps, duration_sec=duration, downbeat_index=downbeat_index,
        )

        # Time-remap the sections onto the new grid (strategy A).
        spb = grid.seconds_per_bar
        remapped: list[Section] = []
        if spb > 0:
            for s in rec.analysis.sections.sections:
                start_bar = max(0, round((s.start_sec - grid.downbeat_sec) / spb))
                end_bar = max(start_bar + 1, round((s.end_sec - grid.downbeat_sec) / spb))
                remapped.append(
                    Section(
                        label=s.label,
                        start_bar=start_bar,
                        end_bar=end_bar,
                        start_sec=grid.bar_time(start_bar),
                        end_sec=grid.bar_time(end_bar),
                        confidence=s.confidence,
                    )
                )
        # Swap grid + sections in place (mirrors the vocal-gap refinement pattern).
        rec.analysis.beatgrid = grid
        if remapped:
            rec.analysis.sections.sections[:] = remapped
        return rec

    def submit_render(
        self,
        *,
        analysis_id: str,
        plan: ArrangementPlan,
        template_name: str | None = None,
        output_path: Path | str | None = None,
        crossfade_ms: int | None = None,
        loop_variation: float | None = None,
        target_lufs: float | None = ...,  # type: ignore[assignment]
        output_format: str | None = None,
        keep_stems: bool | None = None,
        redrum: list | None = None,
        preview: bool = False,
    ) -> Job:
        """Queue a render of ``plan`` against the stems of analysis ``analysis_id``.

        ``preview`` renders the same edit but to a throwaway WAV in the cache (one file per
        analysis, overwritten each time), keeps the stems so the next preview is instant,
        and does NOT persist the result as a library edit — it is the "hear this edit,
        including re-drum, before committing to a real render" audition.

        ``target_lufs`` uses an ellipsis sentinel because ``None`` is a *meaningful*
        value there — "leave the render at the source's level" — and must be
        distinguishable from "not specified, use the setting".

        Raises:
            KeyError: When ``analysis_id`` is unknown (the session was restarted, or the
                id came from a stale page). The API turns that into a banner offering
                re-analysis rather than a 500.
        """
        source = self.record(analysis_id)
        if source is None or source.analysis is None:
            raise KeyError(f"unknown or incomplete analysis {analysis_id!r}")

        settings = self.settings
        # A preview is always a fast lossless WAV in the cache, one per analysis so repeated
        # previews overwrite rather than pile up; a real render honours the user's format.
        fmt = "wav" if preview else str(output_format or settings.output_format)
        track_path = Path(source.analysis.track.path)
        if preview:
            preview_dir = config.CACHE_DIR / "previews"
            preview_dir.mkdir(parents=True, exist_ok=True)
            out = preview_dir / f"edit-{analysis_id}.wav"
            keep_stems = True  # so the next preview skips separation
        else:
            out = (
                Path(output_path).expanduser()
                if output_path
                else output_path_for(
                    track_path,
                    output_dir=settings.resolved_output_dir(),
                    suffix_label=suffix_label_for(template_name or plan.template_name),
                    output_format=fmt,
                )
            )

        job = Job(
            id=uuid.uuid4().hex,
            track_path=track_path,
            template_name=template_name or plan.template_name,
            state="queued",
            progress=0.0,
            message="Queued",
            created_at=time.time(),
            updated_at=time.time(),
        )
        rec = JobRecord(
            job=job,
            kind="render",
            steps=_render_steps(),
            analysis=source.analysis,
            stems=source.stems,
            loop_candidates=list(source.loop_candidates),
            plan=plan,
            analysis_id=analysis_id,
            output_path=out,
            render_options={
                "crossfade_ms": int(
                    settings.crossfade_ms if crossfade_ms is None else crossfade_ms
                ),
                "loop_variation": float(
                    settings.loop_variation if loop_variation is None else loop_variation
                ),
                "target_lufs": (
                    settings.target_lufs if target_lufs is ... else target_lufs
                ),
                "output_format": fmt,
                "keep_stems": bool(
                    settings.keep_stems if keep_stems is None else keep_stems
                ),
                # Store the re-drum specs as their JSON dicts; _run_render rebuilds
                # ReDrumSpec objects when it constructs the RenderRequest.
                "redrum": list(redrum or []),
                "preview": bool(preview),
            },
        )
        self._register(rec)
        self._render_pool.submit(self._guard, rec, self._run_render)
        return job

    def submit_section_stems(self, analysis_id: str) -> Job:
        """Queue a 6-stem "prepare stems" job for the Custom Section Builder.

        Separation-only: it splits the analysed track into the six-stem palette
        (``htdemucs_6s``) and keeps the result for the session so the builder can audition
        layers instantly. Runs on the analyse pool and holds the single separation permit
        exactly like the analysis stage — a 6-stem separation is ~4x slower than 4-stem, so
        it must not run alongside another separation, and its progress is real.

        The result is stored in :attr:`_session_stems` (and on disk under
        :data:`config.SESSION_STEMS_DIR`) on success. When ``htdemucs_6s`` cannot run the
        separator falls back to the 4-stem model, so the builder degrades to the four
        available layers rather than failing.

        Raises:
            KeyError: ``analysis_id`` is unknown or its analysis is gone.
        """
        source = self.record(analysis_id)
        if source is None or source.analysis is None:
            raise KeyError(f"unknown or incomplete analysis {analysis_id!r}")

        track_path = Path(source.analysis.track.path)
        job = Job(
            id=uuid.uuid4().hex,
            track_path=track_path,
            template_name=source.job.template_name,
            state="queued",
            progress=0.0,
            message="Queued",
            created_at=time.time(),
            updated_at=time.time(),
        )
        rec = JobRecord(
            job=job,
            kind="stems",
            steps=_section_stems_steps(),
            analysis=source.analysis,
            analysis_id=analysis_id,
        )
        self._register(rec)
        self._analyse_pool.submit(self._guard, rec, self._run_section_stems)
        return job

    # ── session-kept stems (Custom Section Builder) ──────────────────────────

    @staticmethod
    def _session_key(path: Path | str) -> str:
        """Canonical map key for a track's session stems — its resolved absolute path.

        Matches the identity :func:`mixstem.config.session_stems_dir` hashes, so the
        in-memory map and the on-disk folder always agree on which track a set belongs to.
        """
        try:
            return str(Path(path).expanduser().resolve(strict=False))
        except OSError:
            return str(Path(path).expanduser())

    def session_stems(self, path: Path | str) -> StemSet | None:
        """The loaded track's kept stems, or ``None`` when none are separated on disk.

        Returns the set only when its files are actually present (``StemSet.available``):
        session stems are cleared on unload, and a stale map entry pointing at a wiped
        folder must read as "not ready", not as a set the renderer would find empty.
        """
        key = self._session_key(path)
        with self._lock:
            st = self._session_stems.get(key)
        if st is not None and st.available:
            return st
        return None

    def clear_session_stems(self, path: Path | str) -> int:
        """Drop the loaded track's kept stems from memory and disk. Returns bytes freed.

        The counterpart to :meth:`submit_section_stems`, called on track unload / closing
        the builder. Delegates the disk removal to
        :func:`mixstem.audio.stems.clear_session_stems` (one guarded ``rmtree`` of the
        per-track session folder plus a DB forget); never fatal.
        """
        from ..audio import stems as stems_mod

        key = self._session_key(path)
        with self._lock:
            self._session_stems.pop(key, None)
        freed = 0
        try:
            with self._db() as conn:
                freed = stems_mod.clear_session_stems(path, conn=conn)
        except Exception as exc:  # pragma: no cover - disk dependent
            log.warning("could not clear session stems for %s: %s", path, exc)
        return freed

    def section_stems_status(self, path: Path | str) -> dict[str, Any]:
        """Readiness of the six-stem palette for ``path``, for the builder panel.

        Shape (the ``/api/stems/status`` contract): ``ready``, ``count``, ``model``,
        ``six_stem``, ``message`` — plus ``has_six``, ``preparing`` and, when a prepare job
        is in flight, ``job_id`` / ``progress`` so the panel can poll it and show a real
        progress state instead of a spinner. Never raises.
        """
        settings = self.settings
        six_model = settings.stem_model_6s
        key = self._session_key(path)

        preparing = False
        job_id: str | None = None
        progress: float | None = None
        with self._lock:
            recs = [self._records[i] for i in self._order if i in self._records]
        for r in recs:
            if (
                r.kind == "stems"
                and not r.job.is_terminal
                and self._session_key(r.job.track_path) == key
            ):
                preparing = True
                job_id = r.job.id
                progress = r.job.progress
                break

        st = self.session_stems(path)
        if st is not None and st.available:
            six = st.has_six_stems
            return {
                "ready": True,
                "count": len(st.available),
                "model": six_model if six else settings.demucs_model,
                "six_stem": six,
                "has_six": six,
                "preparing": preparing,
                "job_id": job_id,
                "progress": progress,
                "message": (
                    "Six stems ready ✓"
                    if six
                    else f"{len(st.available)} stems ready — guitar and piano were not "
                    "available, so those layers are muted."
                ),
            }

        return {
            "ready": False,
            "count": 0,
            "model": six_model,
            "six_stem": False,
            "has_six": False,
            "preparing": preparing,
            "job_id": job_id,
            "progress": progress,
            "message": (
                "Separating the six stems…"
                if preparing
                else "Prepare the six-stem separation to build custom sections from this "
                "track."
            ),
        }

    def retry(self, job_id: str) -> Job | None:
        """Re-submit a failed job with its original inputs, or ``None`` if not retryable.

        Analysis jobs re-run from the file. Render jobs need their analysis record to
        still be in the registry; when it has been pruned the caller must re-analyse,
        which the API says out loud rather than silently doing something different.
        """
        rec = self.record(job_id)
        if rec is None:
            return None
        if rec.kind == "analyse":
            return self.submit_analysis(
                rec.job.track_path,
                template_name=rec.job.template_name,
                overrides=rec.submitted_options.get("overrides"),
            )
        if rec.kind == "stems":
            # A prepare-stems job re-runs from its analysis id (which still holds the
            # track path + grid); nothing else is needed to separate again.
            return self.submit_section_stems(rec.analysis_id) if rec.analysis_id else None
        if rec.plan is None or rec.analysis_id is None:
            return None
        opts = dict(rec.render_options)
        return self.submit_render(
            analysis_id=rec.analysis_id,
            plan=rec.plan,
            template_name=rec.job.template_name,
            output_path=rec.output_path,
            crossfade_ms=opts.get("crossfade_ms"),
            loop_variation=opts.get("loop_variation"),
            target_lufs=opts.get("target_lufs", ...),
            output_format=opts.get("output_format"),
            keep_stems=opts.get("keep_stems"),
        )

    # ── registry access ─────────────────────────────────────────────────────

    def record(self, job_id: str) -> JobRecord | None:
        """The :class:`JobRecord` for ``job_id``, or ``None``."""
        with self._lock:
            return self._records.get(job_id)

    def job(self, job_id: str) -> Job | None:
        """The :class:`~mixstem.contracts.Job` for ``job_id``, or ``None``."""
        rec = self.record(job_id)
        return rec.job if rec else None

    def snapshot(self, job_id: str) -> dict[str, Any] | None:
        """Wire form of one job: ``Job.to_dict()`` plus runner-only keys.

        Additive keys only (the contract permits adding, never renaming): ``kind``,
        ``cancelled``, ``steps``, ``analysis_id``, ``output_path``, ``has_analysis``,
        ``elapsed_sec``.
        """
        with self._lock:
            rec = self._records.get(job_id)
            if rec is None:
                return None
            return self._snapshot_locked(rec)

    def list_snapshots(self, *, limit: int | None = None) -> list[dict[str, Any]]:
        """Every job, newest first, in wire form."""
        with self._lock:
            ids = list(reversed(self._order))
            if limit:
                ids = ids[: int(limit)]
            return [self._snapshot_locked(self._records[i]) for i in ids if i in self._records]

    def queue_stats(self) -> dict[str, Any]:
        """The §6 queue stat row: counts, averages, live ETA, stem-cache size.

        ``eta_sec`` sums the running jobs' believed ETAs and adds the queued jobs at the
        rolling average for their kind. When there is no average yet (first run) the
        queued portion is omitted and ``eta_is_partial`` says so, rather than inventing a
        per-track time.
        """
        with self._lock:
            recs = [self._records[i] for i in self._order if i in self._records]
            avg_analyse = self._avg_analyse_sec
            avg_render = self._avg_render_sec

        done = sum(1 for r in recs if r.job.state == "done")
        failed = sum(1 for r in recs if r.job.state == "failed" and not r.cancelled)
        cancelled = sum(1 for r in recs if r.cancelled)
        running = [r for r in recs if not r.job.is_terminal and r.job.state != "queued"]
        queued = [r for r in recs if r.job.state == "queued"]

        eta = 0.0
        partial = False
        for r in running:
            if r.job.eta_sec is not None:
                eta += float(r.job.eta_sec)
            else:
                partial = True
        for r in queued:
            avg = avg_render if r.kind == "render" else avg_analyse
            if avg:
                eta += float(avg)
            else:
                partial = True

        # The §6 "Rendered" tile counts finished *edits*, not finished analyses — an
        # analysis with no render behind it has produced no file the user can play.
        rendered = [r for r in recs if r.kind == "render" and r.job.state == "done"]
        avg_per_track = self._avg_render_sec if rendered else None

        return {
            "total": len(recs),
            "done": done,
            "rendered": len(rendered),
            "analysed": sum(
                1 for r in recs if r.kind == "analyse" and r.job.state == "done"
            ),
            "failed": failed,
            "cancelled": cancelled,
            "running": len(running),
            "queued": len(queued),
            "remaining": len(running) + len(queued),
            "paused": self.is_paused,
            "avg_seconds_per_track": avg_per_track,
            "eta_sec": (eta if (running or queued) else None),
            "eta_is_partial": partial,
            "stem_cache_bytes": self._stem_cache_bytes(),
            "stems_are_ephemeral": not self.settings.keep_stems,
        }

    # ── control ─────────────────────────────────────────────────────────────

    def cancel(self, job_id: str) -> bool:
        """Ask ``job_id`` to stop. Returns False for unknown or already-finished jobs.

        A queued job terminates immediately; a running one unwinds at its next progress
        tick. Either way it lands in ``state="failed"`` with ``error="Cancelled"`` —
        ``JobState`` has no cancelled member, so the distinction travels in the additive
        ``cancelled`` key.
        """
        with self._lock:
            rec = self._records.get(job_id)
            if rec is None or rec.job.is_terminal:
                return False
            rec.cancel.set()
            rec.cancelled = True
            if rec.job.state == "queued":
                self._finish_locked(rec, error="Cancelled", message="Cancelled")
            else:
                rec.job.message = "Cancelling…"
                rec.job.updated_at = time.time()
            return True

    def pause(self) -> None:
        """Stop starting new jobs. Running stages finish — killing Demucs mid-model would
        waste the minute already spent, and the user asked to pause, not to lose work."""
        self._paused.set()

    def resume(self) -> None:
        """Resume starting queued jobs."""
        self._paused.clear()

    @property
    def is_paused(self) -> bool:
        """True when the queue is paused."""
        return self._paused.is_set()

    def shutdown(self, *, wait: bool = False, timeout: float = 5.0) -> None:
        """Cancel everything in flight and stop the pools.

        Called from the pywebview launcher's window-closed hook. ``wait=False`` is the
        right default for app teardown: the OS reclaims a half-written temp file, and the
        renderer's atomic write means nothing partial reaches the user's music folder.
        """
        self._closed.set()
        with self._lock:
            for rec in self._records.values():
                if not rec.job.is_terminal:
                    rec.cancel.set()
                    rec.cancelled = True
        deadline = time.monotonic() + max(0.0, timeout)
        self._analyse_pool.shutdown(wait=wait, cancel_futures=True)
        self._render_pool.shutdown(wait=wait, cancel_futures=True)
        if wait:
            while time.monotonic() < deadline:
                if not any(
                    not r.job.is_terminal for r in self.list_records()
                ):
                    break
                time.sleep(0.05)

    def list_records(self) -> list[JobRecord]:
        """Snapshot of the record list (the records themselves are shared, not copied)."""
        with self._lock:
            return [self._records[i] for i in self._order if i in self._records]

    # ── separator / model ───────────────────────────────────────────────────

    def separator(self) -> Any:
        """The shared :class:`~mixstem.contracts.StemSeparator`, built on first use.

        Lazy because constructing it imports torch (~3 s) and the app must paint its
        window well before that.
        """
        with self._lock:
            if self._separator is not None:
                return self._separator
        from ..audio.stems import DemucsSeparator  # local import: pulls in torch

        settings = self.settings
        sep = DemucsSeparator(
            settings.demucs_model,
            settings.device,
            settings=settings,
            allow_download=self._auto_download_model,
        )
        with self._lock:
            if self._separator is None:
                self._separator = sep
            return self._separator

    def _six_separator(self) -> Any:
        """A separator configured for the 6-stem palette (``htdemucs_6s``).

        Built fresh per prepare-stems job rather than memoised: these jobs are rare, a full
        6-stem separation dwarfs the few seconds of model load, and a fresh instance keeps
        the 6-stem model out of the shared 4-stem :meth:`separator` the rest of the queue
        uses. ``allow_download`` mirrors the runner's auto-download policy so the ~1 GB
        ``htdemucs_6s`` weights can be fetched inline with real progress (see
        :meth:`_separate_session_stage`).
        """
        from ..audio.stems import DemucsSeparator  # local import: pulls in torch

        settings = self.settings
        return DemucsSeparator(
            settings.stem_model_6s,
            settings.device,
            settings=settings,
            allow_download=self._auto_download_model,
        )

    def separator_status(self) -> dict[str, Any]:
        """Availability verdict for the UI, plus any in-flight model download.

        Never raises: a broken torch install must render as a banner, not a 500 on the
        first page load.
        """
        try:
            status = self.separator().status().to_dict()
        except Exception as exc:  # pragma: no cover - depends on the install
            log.warning("separator status failed: %s", exc)
            status = {
                "state": "unavailable",
                "model_name": self.settings.demucs_model,
                "device": self.settings.device,
                "message": "Stem separation is unavailable — Demucs could not be loaded.",
                "weights_cached": False,
                "backend": "",
                "detail": str(exc),
                "approx_download_mb": None,
            }
        with self._lock:
            status["download"] = dict(self._model_download)
        return status

    def ensure_model_async(self) -> bool:
        """Start the one-time model download in the background. False if already running.

        Separate from the job queue on purpose: it is not a track, it has no output file,
        and modelling it as a :class:`Job` would put a row with no music in it into the
        render queue.
        """
        with self._lock:
            if self._model_download["active"]:
                return False
            self._model_download = {
                "active": True,
                "fraction": 0.0,
                "message": "Starting download…",
                "error": None,
            }

        def _run() -> None:
            try:
                self.separator().ensure_model(progress=self._model_progress)
                with self._lock:
                    self._model_download.update(
                        {"active": False, "fraction": 1.0, "message": "Model ready"}
                    )
            except Exception as exc:
                log.exception("model download failed")
                with self._lock:
                    self._model_download.update(
                        {"active": False, "message": "Download failed", "error": str(exc)}
                    )

        threading.Thread(target=_run, name="mixstem-model-dl", daemon=True).start()
        return True

    def _model_progress(self, fraction: float, message: str) -> None:
        """Progress sink for the model download."""
        with self._lock:
            self._model_download["fraction"] = max(0.0, min(1.0, float(fraction)))
            self._model_download["message"] = str(message)

    # ─────────────────────────────────────────────────────────────────────────
    # Internals
    # ─────────────────────────────────────────────────────────────────────────

    def _register(self, rec: JobRecord) -> None:
        """Add a record and prune old terminal ones."""
        with self._lock:
            self._records[rec.job.id] = rec
            self._order.append(rec.job.id)
            self._prune_locked()

    def _prune_locked(self) -> None:
        """Drop the oldest terminal records past :data:`MAX_TERMINAL_RECORDS`."""
        terminal = [i for i in self._order if self._records[i].job.is_terminal]
        excess = len(terminal) - MAX_TERMINAL_RECORDS
        for job_id in terminal[: max(0, excess)]:
            self._records.pop(job_id, None)
            self._order.remove(job_id)

    def _snapshot_locked(self, rec: JobRecord) -> dict[str, Any]:
        """Build one job's wire form. Caller holds the lock."""
        payload = rec.job.to_dict()
        elapsed = (
            (rec.finished_at or time.time()) - rec.started_at if rec.started_at else 0.0
        )
        payload.update(
            {
                "kind": rec.kind,
                "cancelled": rec.cancelled,
                "steps": [s.to_dict() for s in rec.steps],
                "analysis_id": rec.analysis_id or (rec.job.id if rec.kind == "analyse" else None),
                "output_path": str(rec.output_path) if rec.output_path else None,
                "has_analysis": rec.analysis is not None,
                "has_stems": bool(rec.stems and rec.stems.available),
                "elapsed_sec": round(max(0.0, elapsed), 2),
            }
        )
        return payload

    def _guard(self, rec: JobRecord, fn: Callable[[JobRecord], None]) -> None:
        """Run a pipeline so that *nothing* can leave a job stuck mid-state.

        Every exit path — success, cancellation, a library blowing up, a full disk — ends
        with the job in a terminal state carrying a sentence a DJ can act on. A worker
        thread that dies silently would leave the queue spinning forever.
        """
        if self._closed.is_set() or rec.cancel.is_set():
            with self._lock:
                if not rec.job.is_terminal:
                    self._finish_locked(rec, error="Cancelled", message="Cancelled")
            return
        try:
            self._wait_while_paused(rec)
            with self._lock:
                rec.started_at = time.time()
            fn(rec)
        except JobCancelled:
            with self._lock:
                rec.cancelled = True
                self._finish_locked(rec, error="Cancelled", message="Cancelled")
        except FileNotFoundError as exc:
            self._fail(rec, f"File not found: {exc}")
        except MemoryError:
            self._fail(
                rec,
                "Ran out of memory. Close other apps, or render one track at a time.",
            )
        except Exception as exc:
            log.exception("job %s failed", rec.job.id)
            self._fail(rec, self._user_error(exc))
        finally:
            with self._lock:
                if not rec.job.is_terminal:
                    # Defensive: a pipeline that returned without finishing is a bug, but
                    # a stuck row in the queue is worse than an honest failure.
                    self._finish_locked(
                        rec, error="Stopped unexpectedly", message="Stopped"
                    )

    @staticmethod
    def _user_error(exc: BaseException) -> str:
        """A one-line, user-facing rendering of ``exc``.

        Keeps the exception type out of the UI unless the message is empty — "RuntimeError"
        tells a DJ nothing, but a bare blank tells them less.
        """
        text = str(exc).strip()
        if not text:
            return f"{type(exc).__name__} during processing"
        return text if len(text) <= 300 else text[:297] + "…"

    def _wait_while_paused(self, rec: JobRecord) -> None:
        """Block a queued job while the queue is paused, staying honest in the UI."""
        announced = False
        while self._paused.is_set() and not rec.cancel.is_set() and not self._closed.is_set():
            if not announced:
                self._update(rec, message="Paused")
                announced = True
            time.sleep(0.15)
        if rec.cancel.is_set():
            raise JobCancelled()

    # ── state mutation ──────────────────────────────────────────────────────

    def _update(
        self,
        rec: JobRecord,
        *,
        state: JobState | None = None,
        progress: float | None = None,
        message: str | None = None,
    ) -> None:
        """Mutate a job under the lock, keeping ``progress`` monotonic.

        Monotonic because the queue's progress bars read as broken the instant one goes
        backwards, and stage boundaries would otherwise do exactly that.
        """
        with self._lock:
            job = rec.job
            if state is not None:
                job.state = state
            if progress is not None:
                job.progress = max(job.progress, max(0.0, min(1.0, float(progress))))
            if message is not None:
                job.message = message
            job.updated_at = time.time()
            self._recompute_eta_locked(rec)

    def _recompute_eta_locked(self, rec: JobRecord) -> None:
        """Extrapolate ``eta_sec`` from measured progress, or leave it ``None``."""
        job = rec.job
        if job.is_terminal or not rec.started_at:
            job.eta_sec = None
            return
        elapsed = time.time() - rec.started_at
        if job.progress < ETA_MIN_PROGRESS or elapsed < ETA_MIN_ELAPSED_SEC:
            job.eta_sec = None
            return
        remaining = elapsed * (1.0 - job.progress) / job.progress
        # Light smoothing: a Demucs progress tick lands in bursts, and an ETA that jitters
        # by 20 s every second reads as a lie even when the mean is right.
        if job.eta_sec is None:
            job.eta_sec = remaining
        else:
            job.eta_sec = 0.6 * float(job.eta_sec) + 0.4 * remaining
        job.eta_sec = max(0.0, float(job.eta_sec))

    def _set_step(
        self,
        rec: JobRecord,
        key: str,
        *,
        state: StepState | None = None,
        detail: str | None = None,
    ) -> None:
        """Update one row of the §2 step table."""
        with self._lock:
            step = rec.step(key)
            if step is None:
                return
            if state is not None:
                step.state = state
            if detail is not None:
                step.detail = detail
            rec.job.updated_at = time.time()

    def _finish_locked(
        self,
        rec: JobRecord,
        *,
        result: RenderResult | None = None,
        error: str | None = None,
        message: str | None = None,
    ) -> None:
        """Terminal transition. Caller holds the lock."""
        job = rec.job
        job.state = "failed" if error else "done"
        job.error = error
        job.result = result
        job.progress = 1.0 if not error else job.progress
        if message is not None:
            job.message = message
        job.eta_sec = None
        job.updated_at = time.time()
        rec.finished_at = time.time()
        if not error and rec.started_at:
            self._record_duration_locked(rec, rec.finished_at - rec.started_at)

    def _record_duration_locked(self, rec: JobRecord, seconds: float) -> None:
        """Fold a completed job into the rolling average used for queue estimates."""
        if seconds <= 0:
            return
        if rec.kind == "stems":
            # A "prepare stems" job is a ~4x-slower 6-stem separation with no output file;
            # folding it into the analyse/render averages would poison the queue ETA. It is
            # a rare, user-triggered background task, so it simply does not contribute one.
            return
        if rec.kind == "render":
            prev = self._avg_render_sec
            self._avg_render_sec = seconds if prev is None else 0.7 * prev + 0.3 * seconds
        else:
            prev = self._avg_analyse_sec
            self._avg_analyse_sec = seconds if prev is None else 0.7 * prev + 0.3 * seconds

    def _fail(self, rec: JobRecord, error: str) -> None:
        """Terminal failure with a user-facing sentence."""
        with self._lock:
            for step in rec.steps:
                if step.state == "running":
                    step.state = "failed"
            self._finish_locked(rec, error=error, message=error)

    # ── progress plumbing ───────────────────────────────────────────────────

    def _stage(
        self,
        rec: JobRecord,
        state: JobState,
        span: tuple[float, float],
        *,
        step_key: str | None = None,
        prefix: str = "",
    ) -> ProgressCallback:
        """A :class:`~mixstem.contracts.ProgressCallback` bound to one stage's slice.

        The returned callable is the *only* thing the audio layer knows about jobs, and it
        is also where cancellation is detected — see :class:`JobCancelled`.
        """
        lo, hi = span

        def cb(fraction: float, message: str) -> None:
            if rec.cancel.is_set() or self._closed.is_set():
                raise JobCancelled()
            f = max(0.0, min(1.0, float(fraction)))
            text = f"{prefix}{message}" if prefix else str(message)
            self._update(rec, state=state, progress=lo + (hi - lo) * f, message=text)
            if step_key:
                self._set_step(rec, step_key, detail=str(message))

        return cb

    # ── db helper ───────────────────────────────────────────────────────────

    @contextmanager
    def _db(self) -> Iterator[Any]:
        """Per-thread SQLite connection.

        sqlite3 connections are not shareable across threads, and the worker pools are
        threads, so every job opens (and closes) its own. Yields ``None`` if the database
        cannot be opened — recording an edit is bookkeeping, and losing it must never lose
        the render itself.
        """
        conn = None
        try:
            conn = dbmod.connect()
        except Exception as exc:  # pragma: no cover - disk/permissions dependent
            # Only *opening* is tolerated here. Catching around the yield as well would
            # swallow whatever the caller's body raised and re-yield, which turns a real
            # render failure into "generator didn't stop after throw()".
            log.warning("mixstem.db unavailable: %s", exc)
            conn = None
        try:
            yield conn
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def _stem_cache_bytes(self) -> int:
        """Bytes tracked in the stem cache, 0 when the database is unavailable."""
        try:
            with self._db() as conn:
                if conn is None:
                    return 0
                return int(dbmod.stems_cache_bytes(conn))
        except Exception:
            return 0

    # ─────────────────────────────────────────────────────────────────────────
    # Pipelines
    # ─────────────────────────────────────────────────────────────────────────

    def _run_analysis(self, rec: JobRecord) -> None:
        """queued → analysing → separating → arranging → done."""
        from ..arrangement.builder import build_arrangement
        from ..arrangement.model import attach_best_loop
        from ..audio import analysis as analysis_mod

        path = Path(rec.job.track_path)

        # The section detector is a user setting: librosa, allin1, or hybrid. Build the
        # analyzer once here so the (possibly deferred) allin1 section pass in step 2a can
        # reuse the SAME instance — and its stem-sharing — after separation. ``defer_allin1``
        # asks an allin1/hybrid analyzer to produce ONLY the librosa grid now and hold the
        # allin1 section detection until MixStem's stems exist (avoiding a second Demucs run).
        analyzer = self._analyzer or analysis_mod.analyzer_for(
            self.settings, defer_allin1=True
        )

        # ── 1. analysis ────────────────────────────────────────────────────
        self._update(rec, state="analysing", progress=0.02, message=f"Reading {path.name}")
        self._set_step(rec, "decode", state="running")

        analysis = self._analyse_stage(rec, analysis_mod, path, analyzer)
        rec.analysis = analysis
        rec.warnings = list(analysis.warnings)

        # ── 2. separation (serialised) ─────────────────────────────────────
        stems = self._separate_stage(
            rec, path, span=ANALYSE_STAGE_SPANS["separating"], step_key="stems"
        )
        rec.stems = stems

        # ── 2a. deferred allin1 section pass (reuses the stems above) ───────
        # When the detector is allin1/hybrid, run allin1 NOW — after separation — feeding
        # MixStem's freshly-separated stems into allin1's demix so Demucs does not run a
        # second time. A missing/failed/timed-out sidecar returns the librosa map unchanged.
        analysis = self._allin1_stage(rec, analyzer, path, analysis, stems)
        rec.analysis = analysis
        rec.warnings = list(analysis.warnings)

        # ── 2b. vocal-informed hook refinement ─────────────────────────────
        # The full-mix segmenter (§1) runs before stems exist. Now that the vocal stem is
        # separated, tighten chorus boundaries against it — a hook is a continuous sung
        # phrase, and the vocal stem shows where it actually starts and stops (a bar of
        # near-silence between phrases), which the constant-beat mix hides. Conservative:
        # only moves a chorus-touching boundary into a clear nearby vocal gap, never
        # overrides a confident boundary, and never fails the job.
        try:
            vocals = getattr(stems, "vocals", None) if stems is not None else None
            if vocals is not None:
                refined = analysis_mod.refine_sections_with_vocals(
                    analysis.sections.sections, vocals, analysis.beatgrid
                )
                if refined:
                    analysis.sections.sections[:] = refined
        except Exception:  # noqa: BLE001 — a refinement slip must not sink the analysis
            log.warning("vocal-gap section refinement skipped", exc_info=True)

        # ── 3. loop scan + first plan ──────────────────────────────────────
        self._check_cancelled(rec)
        lo, hi = ANALYSE_STAGE_SPANS["arranging"]
        self._update(
            rec,
            state="arranging",
            progress=lo,
            message="Scanning for clean drum cycles",
        )
        self._set_step(rec, "loops", state="running")
        search = self._loop_stage(rec, stems, analysis)

        self._update(rec, progress=lo + (hi - lo) * 0.6, message="Building the arrangement")
        overrides = dict(rec.submitted_options.get("overrides") or {})
        try:
            build = build_arrangement(analysis, rec.job.template_name, overrides)
            # The builder never fills `loop_from` — loop candidates come from the stems,
            # which it does not see. Attach the best one HERE, before the plan is stored
            # or serialised, so `rec.plan` is renderable for every consumer (render,
            # seam preview, timeline). Attaching only in the API handlers left the stored
            # plan unrenderable and crashed the seam preview.
            attach_best_loop(build.plan, rec.loop_candidates)
            rec.plan = build.plan
            rec.build_json = build.to_dict()
            for warning in build.warnings:
                rec.warnings.append(warning)
        except Exception as exc:
            # A template that cannot be applied to this record is a real, reportable
            # condition — but the analysis itself is still worth keeping, so the job
            # succeeds with a note and the plan endpoint reports the problem.
            log.warning("preview plan failed for %s: %s", path.name, exc)
            rec.build_json = None

        summary = self._analysis_summary(analysis, search)
        with self._lock:
            self._finish_locked(rec, message=summary)

    def _analyse_stage(
        self, rec: JobRecord, analysis_mod: Any, path: Path, analyzer: Any
    ) -> AnalysisResult:
        """Run the analyzer, driving the §2 step rows off its real progress messages."""
        lo, hi = ANALYSE_STAGE_SPANS["analysing"]
        reused = {"value": False}

        def cb(fraction: float, message: str) -> None:
            if rec.cancel.is_set() or self._closed.is_set():
                raise JobCancelled()
            f = max(0.0, min(1.0, float(fraction)))
            self._update(
                rec, state="analysing", progress=lo + (hi - lo) * f, message=str(message)
            )
            # The analyzer's own fractions mark its internal phase boundaries: it emits
            # 0.10 when the beatgrid starts and 0.55 when section mapping does. Keying the
            # step table off those (rather than a timer) keeps the list truthful.
            if "Reused" in str(message):
                reused["value"] = True
                for key in ("decode", "beatgrid", "sections"):
                    self._set_step(rec, key, state="reused", detail=str(message))
                return
            if f >= 0.10:
                self._set_step(rec, "decode", state="done")
                self._set_step(rec, "beatgrid", state="running", detail=str(message))
            if f >= 0.55:
                self._set_step(rec, "beatgrid", state="done")
                self._set_step(rec, "sections", state="running", detail=str(message))

        # The analyzer is built once by the caller (so a deferred allin1 pass can reuse it
        # after separation). An injected analyzer (tests) always wins; otherwise the runner's
        # current settings pick it, so flipping the flag in Settings changes the next job
        # without a restart. A missing/failed allin1 sidecar degrades to librosa inside it.
        result = analyzer.analyze(path, progress=cb)

        grid = result.beatgrid
        if not reused["value"]:
            self._set_step(
                rec,
                "decode",
                state="done",
                detail=f"{result.track.sample_rate/1000:.1f} kHz · "
                f"{result.track.duration_sec:.0f}s",
            )
            self._set_step(
                rec,
                "beatgrid",
                state="done",
                detail=f"{grid.bpm:.2f} BPM · downbeat @ {grid.downbeat_sec:.3f}s · "
                f"{grid.bar_count} bars",
            )
            labels = " / ".join(s.label for s in result.sections)
            self._set_step(
                rec,
                "sections",
                state="done",
                detail=f"{len(result.sections)} sections · {labels}" if labels else "none found",
            )
        return result

    def _allin1_stage(
        self,
        rec: JobRecord,
        analyzer: Any,
        path: Path,
        analysis: AnalysisResult,
        stems: StemSet,
    ) -> AnalysisResult:
        """Deferred allin1 section detection that reuses the just-separated ``stems``.

        A no-op unless ``analyzer`` is a deferring
        :class:`~mixstem.audio.allin1_sections.AllInOneAnalyzer` (i.e. the detector is
        ``allin1`` or ``hybrid``). This is the load-bearing half of "no double separation":
        the librosa grid was computed in step 1 WITHOUT running allin1; now that MixStem has
        separated the track once, allin1's demix is seeded from that
        :class:`~mixstem.contracts.StemSet` and the sidecar reuses it rather than running
        Demucs again. Returns allin1's :class:`AnalysisResult` when it produced a usable map,
        otherwise the unchanged librosa ``analysis``. Never fatal — a sidecar that is missing,
        errors, or times out simply leaves the librosa map in place.
        """
        try:
            from ..audio.allin1_sections import AllInOneAnalyzer  # local: heavy-ish import
        except Exception:  # pragma: no cover - the module always imports in this repo
            return analysis
        if not isinstance(analyzer, AllInOneAnalyzer) or not getattr(
            analyzer, "defer_to_stems", False
        ):
            return analysis
        if not analyzer.wants_allin1(analysis):
            # hybrid mode, healthy librosa map — keep it, no sidecar call at all.
            return analysis

        self._check_cancelled(rec)
        # Report against the tail of the separation slice — the grid/stems are done and this
        # is the last thing before arranging. Keeps the bar honest without inventing a stage.
        self._update(
            rec,
            state="separating",
            progress=ANALYSE_STAGE_SPANS["separating"][1],
            message="Detecting sections with allin1",
        )
        self._set_step(rec, "sections", state="running", detail="allin1 (reusing stems)…")

        try:
            refined = analyzer.sections_with_stems(path, analysis, stems)
        except Exception:  # noqa: BLE001 — the deferred pass must never sink a job
            log.warning(
                "allin1 deferred section pass failed for %s; keeping the librosa map",
                path.name,
                exc_info=True,
            )
            refined = analysis

        changed = refined is not analysis
        labels = " / ".join(s.label for s in refined.sections)
        if changed and labels:
            detail = f"allin1 · {len(refined.sections)} sections · {labels}"
        elif labels:
            detail = f"{len(refined.sections)} sections · {labels}"
        else:
            detail = "none found"
        self._set_step(rec, "sections", state="done", detail=detail)
        return refined

    def _separate_stage(
        self,
        rec: JobRecord,
        path: Path,
        *,
        span: tuple[float, float],
        step_key: str,
    ) -> StemSet:
        """Separate ``path`` into stems, holding the single separation permit.

        The gate is acquired with a timeout in a loop rather than blocking outright so a
        cancel while queued behind another separation is honoured immediately — otherwise
        "cancel" would appear to do nothing for the 40 s the other track takes.
        """
        from ..audio import stems as stems_mod

        lo, hi = span
        settings = self.settings
        separator = self._separator or self.separator()

        self._update(
            rec, state="separating", progress=lo, message="Waiting for the separator"
        )
        self._set_step(rec, step_key, state="running", detail="Waiting for the separator")

        acquired = False
        while not acquired:
            self._check_cancelled(rec)
            acquired = self._sep_gate.acquire(timeout=0.25)
        try:
            self._check_cancelled(rec)

            status = separator.status() if hasattr(separator, "status") else None
            if status is not None and status.state == "weights_missing":
                if not self._auto_download_model:
                    raise RuntimeError(status.message)
                self._update(
                    rec,
                    state="separating",
                    progress=lo,
                    message=status.message,
                )
                separator.ensure_model(
                    progress=self._stage(
                        rec,
                        "separating",
                        (lo, lo + (hi - lo) * 0.15),
                        step_key=step_key,
                    )
                )
                gate = lo + (hi - lo) * 0.15
            else:
                gate = lo

            out_dir = stems_mod.cache_dir_for(path, getattr(separator, "model_name", "htdemucs"))
            with self._db() as conn:
                stems = separator.separate(
                    path,
                    out_dir,
                    progress=self._stage(
                        rec, "separating", (gate, hi), step_key=step_key
                    ),
                    conn=conn,
                    persistent=settings.keep_stems,
                )
        finally:
            self._sep_gate.release()

        if not stems.available:
            raise RuntimeError(
                "Stem separation produced no usable audio for this file. "
                "Try converting it to WAV and running it again."
            )
        missing = [n for n in ("drums", "bass", "other", "vocals") if n not in stems.available]
        detail = "Stems ready · " + " ".join(f"{n} ✓" for n in stems.available)
        if missing:
            detail += " · missing " + " ".join(missing)
        self._set_step(rec, step_key, state="done", detail=detail)
        return stems

    def _separate_session_stage(
        self,
        rec: JobRecord,
        path: Path,
        *,
        span: tuple[float, float],
        step_key: str,
    ) -> StemSet:
        """Separate ``path`` into six *session-kept* stems, holding the single permit.

        The 6-stem sibling of :meth:`_separate_stage`. Same serialised-gate discipline (a
        cancel while queued behind another separation is honoured within a quarter second)
        and the same weights-missing handling, but it targets the ``htdemucs_6s`` separator
        and lands the stems in :data:`config.SESSION_STEMS_DIR` via
        :meth:`DemucsSeparator.separate_session`. ``fallback=True`` there means a track
        whose 6-stem model cannot run comes back as a valid 4-stem set instead of failing.
        """
        lo, hi = span
        separator = self._six_separator()

        self._update(
            rec, state="separating", progress=lo, message="Waiting for the separator"
        )
        self._set_step(rec, step_key, state="running", detail="Waiting for the separator")

        acquired = False
        while not acquired:
            self._check_cancelled(rec)
            acquired = self._sep_gate.acquire(timeout=0.25)
        try:
            self._check_cancelled(rec)

            status = separator.status() if hasattr(separator, "status") else None
            if status is not None and status.state == "weights_missing":
                if self._auto_download_model:
                    self._update(rec, state="separating", progress=lo, message=status.message)
                    separator.ensure_model(
                        progress=self._stage(
                            rec,
                            "separating",
                            (lo, lo + (hi - lo) * 0.15),
                            step_key=step_key,
                        )
                    )
                    gate = lo + (hi - lo) * 0.15
                else:
                    # No download consent: separate_session(fallback=True) drops to the
                    # 4-stem model, whose weights the analysis stage already fetched.
                    gate = lo
            else:
                gate = lo

            with self._db() as conn:
                stems = separator.separate_session(
                    path,
                    progress=self._stage(rec, "separating", (gate, hi), step_key=step_key),
                    conn=conn,
                    fallback=True,
                )
        finally:
            self._sep_gate.release()

        if not stems.available:
            raise RuntimeError(
                "Six-stem separation produced no usable audio for this file. "
                "Try converting it to WAV and preparing the stems again."
            )
        return stems

    def _loop_stage(self, rec: JobRecord, stems: StemSet, analysis: AnalysisResult) -> Any:
        """Scan for loopable drum cycles; never fatal — a failure degrades to no loops."""
        from ..audio import loops as loops_mod

        try:
            finder = loops_mod.DrumLoopFinder()
            search = finder.search(
                stems, analysis.beatgrid, sections=analysis.sections
            )

            flat: list[LoopCandidate] = []
            for length in sorted(search.by_length, reverse=True):
                flat.extend(search.by_length[length][:4])
            flat.sort(key=lambda c: c.score, reverse=True)
            rec.loop_candidates = flat[:12]
            rec.loops_json = search.to_dict()
            rec.warnings.extend(search.warnings)
        except Exception as exc:
            # A record MixStem cannot find a loop in still has a usable analysis and can
            # still be rendered from its own sections, so this degrades rather than fails.
            log.warning("loop scan failed for %s: %s", rec.job.track_path, exc)
            self._set_step(rec, "loops", state="failed", detail=str(exc))
            rec.loop_candidates = []
            rec.loops_json = None
            return None

        best = search.best
        if best is None:
            self._set_step(
                rec, "loops", state="failed", detail="No clean drum cycle found"
            )
        else:
            self._set_step(
                rec,
                "loops",
                state="done",
                detail=f"{len(rec.loop_candidates)} candidates · best "
                f"{best.length_bars}-bar @ bar {best.start_bar}",
            )
        return search

    @staticmethod
    def _analysis_summary(analysis: AnalysisResult, search: Any) -> str:
        """One honest line for the queue row when analysis finishes."""
        grid = analysis.beatgrid
        bits = [f"{grid.bpm:.1f} BPM", f"{len(analysis.sections)} sections"]
        best = search.best if search is not None else None
        if best is not None:
            bits.append(f"{best.length_bars}-bar loop")
        else:
            bits.append("no clean loop")
        return " · ".join(bits)

    def _run_section_stems(self, rec: JobRecord) -> None:
        """queued → separating → done — the builder's "prepare stems" job.

        Separation-only: split the loaded track into the six-stem palette, keep it for the
        session, and store it in :attr:`_session_stems` for the preview/insert endpoints and
        the final render to find. No arrangement, no render.
        """
        path = Path(rec.job.track_path)
        self._update(
            rec,
            state="separating",
            progress=0.02,
            message=f"Separating six stems for {path.name}",
        )
        self._set_step(rec, "stems", state="running")

        stems = self._separate_session_stage(
            rec, path, span=(0.02, 0.98), step_key="stems"
        )

        with self._lock:
            self._session_stems[self._session_key(path)] = stems
        rec.stems = stems

        six = stems.has_six_stems
        self._set_step(
            rec,
            "stems",
            state="done",
            detail=(
                ("6 stems · " if six else "4 stems (fell back from 6) · ")
                + " ".join(f"{n} ✓" for n in stems.available)
            ),
        )
        self._set_step(
            rec, "keep", state="done", detail="Kept for the session — cleared on unload"
        )
        summary = "Six stems ready ✓" if six else "Four stems ready (6-stem fell back)"
        with self._lock:
            self._finish_locked(rec, message=summary)

    def _run_render(self, rec: JobRecord) -> None:
        """queued → (separating) → arranging → rendering → done."""
        from ..arrangement import model as arrangement_model
        from ..audio import stems as stems_mod
        from ..audio.render import StemRenderer

        if rec.plan is None or rec.analysis is None:
            raise RuntimeError("render job is missing its plan or analysis")

        # A generated block with neither a loop nor a source span has no material behind
        # it. The renderer would raise 40 s from now; say it in product language instead.
        unfilled = [
            b.name
            for b in rec.plan.blocks
            if b.is_generated and b.loop_from is None and b.src_start_bar is None
        ]
        if unfilled and not rec.loop_candidates:
            raise RuntimeError(
                "No isolatable drum cycle in this record, so "
                f"{unfilled[0]!r} has nothing to be built from. Use a preset that keeps "
                "the record's own intro, or skip this track."
            )

        opts = rec.render_options
        settings = self.settings
        path = Path(rec.job.track_path)

        # ── stems: prefer kept 6-stem, reuse, re-read the cache, or separate ─
        # A plan that layered a Custom Section's guitar or piano must render from the kept
        # 6-stem session set — the ordinary 4-stem cache has no guitar/piano and those
        # lanes would come out silent. For every 4-stem preset `_plan_wants_six_stems` is
        # False, so this whole branch is skipped and the existing path is unchanged.
        stems = None
        wants_six = _plan_wants_six_stems(rec.plan)
        if wants_six:
            session = self.session_stems(path)
            if session is not None and session.available:
                stems = session
        if stems is None or not stems.available:
            stems = rec.stems
        if stems is None or not stems.available:
            # Look the cache up by the *configured* model name rather than asking the
            # separator — constructing one imports torch, and a cache hit means we never
            # need torch at all for this job.
            with self._db() as conn:
                stems = stems_mod.cached_stems(path, settings.demucs_model, conn=conn)
        if stems is None or not stems.available:
            spans = RENDER_STAGE_SPANS
            stems = self._separate_stage(
                rec, path, span=spans["separating"], step_key="stems"
            )
        else:
            spans = RENDER_STAGE_SPANS_CACHED
            reused_six = wants_six and stems.has_six_stems
            self._set_step(
                rec,
                "stems",
                state="reused",
                detail=(
                    ("Reusing kept 6-stem session stems · " if reused_six
                     else "Reusing cached stems · ")
                    + " ".join(stems.available)
                ),
            )
        rec.stems = stems

        # ── arrange: derive the seams we are about to cut ──────────────────
        self._check_cancelled(rec)
        lo, hi = spans["arranging"]
        self._update(rec, state="arranging", progress=lo, message="Checking the seams")
        self._set_step(rec, "arrange", state="running")
        spb = rec.plan.seconds_per_bar() or rec.analysis.beatgrid.seconds_per_bar
        predicted = arrangement_model.derive_splice_points(
            rec.plan, spb, drift_bpm=rec.analysis.beatgrid.drift_bpm
        )
        self._set_step(
            rec,
            "arrange",
            state="done",
            detail=f"{rec.plan.total_bars} bars · {len(rec.plan.blocks)} blocks · "
            f"{len(predicted)} seams",
        )

        # ── render ─────────────────────────────────────────────────────────
        out = rec.output_path or output_path_for(
            path,
            output_dir=settings.resolved_output_dir(),
            output_format=str(opts.get("output_format", settings.output_format)),
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        rec.output_path = out

        request = RenderRequest(
            plan=rec.plan,
            stems=stems,
            output_path=out,
            crossfade_ms=int(opts.get("crossfade_ms", settings.crossfade_ms)),
            loop_variation=float(opts.get("loop_variation", settings.loop_variation)),
            target_lufs=opts.get("target_lufs", settings.target_lufs),
            output_format=str(opts.get("output_format", settings.output_format)),  # type: ignore[arg-type]
            sample_rate=int(rec.analysis.track.sample_rate or 44100),
            keep_stems=bool(opts.get("keep_stems", settings.keep_stems)),
            redrum=[
                s if isinstance(s, ReDrumSpec) else ReDrumSpec.from_dict(s)
                for s in (opts.get("redrum") or [])
            ],
        )

        lo, hi = spans["rendering"]
        self._update(rec, state="rendering", progress=lo, message="Assembling blocks")
        self._set_step(rec, "render", state="running")
        renderer = StemRenderer(
            rec.analysis.beatgrid, loop_candidates=rec.loop_candidates or None
        )
        result = renderer.render(
            request,
            progress=self._stage(rec, "rendering", (lo, hi), step_key="render"),
            beatgrid=rec.analysis.beatgrid,
        )
        self._set_step(
            rec,
            "render",
            state="done",
            detail=f"{len(result.splices)} splices · "
            f"{sum(1 for s in result.splices if s.confidence != 'good')} flagged",
        )
        self._set_step(
            rec,
            "write",
            state="done",
            detail=self._render_detail(result),
        )

        # ── persist + tidy ─────────────────────────────────────────────────
        # A preview is a throwaway audition — never file it in the edits library.
        if not opts.get("preview"):
            self._persist_edit(rec, result)
        if not request.keep_stems:
            self._cleanup_stems(rec, stems)

        with self._lock:
            self._finish_locked(rec, result=result, message=self._render_detail(result))

    @staticmethod
    def _render_detail(result: RenderResult) -> str:
        """Measured, not predicted — the numbers come off the finished file."""
        mins, secs = divmod(int(result.duration_sec), 60)
        bits = [f"{mins}:{secs:02d}"]
        if result.lufs is not None:
            bits.append(f"{result.lufs:.1f} LUFS")
        if result.peak_dbfs is not None:
            bits.append(f"peak {result.peak_dbfs:.1f} dBFS")
        return " · ".join(bits)

    def _persist_edit(self, rec: JobRecord, result: RenderResult) -> None:
        """Record the finished edit. Never fatal: the file on disk is the deliverable."""
        try:
            with self._db() as conn:
                if conn is None or rec.plan is None:
                    return
                dbmod.record_edit(
                    conn,
                    output_path=result.output_path,
                    source_path=rec.job.track_path,
                    template=rec.plan.template_name,
                    plan=rec.plan.to_dict(),
                    render_log=result.render_log,
                    duration_sec=result.duration_sec,
                    lufs=result.lufs,
                    peak_dbfs=result.peak_dbfs,
                )
        except Exception as exc:  # pragma: no cover - disk dependent
            log.warning("could not record edit for %s: %s", result.output_path, exc)

    def _cleanup_stems(self, rec: JobRecord, stems: StemSet) -> None:
        """Delete ephemeral stems — the locked "ephemeral stems, persistent edits" policy."""
        from ..audio import stems as stems_mod

        try:
            with self._db() as conn:
                freed = stems_mod.cleanup_stems(stems, conn=conn)
            if freed:
                log.info("freed %d bytes of ephemeral stems for %s", freed, rec.job.track_path)
                rec.stems = None
        except Exception as exc:  # pragma: no cover - disk dependent
            log.warning("stem cleanup failed: %s", exc)

    def _check_cancelled(self, rec: JobRecord) -> None:
        """Raise :class:`JobCancelled` if this job (or the app) is shutting down."""
        if rec.cancel.is_set() or self._closed.is_set():
            raise JobCancelled()


# ─────────────────────────────────────────────────────────────────────────────
# Process-wide runner
# ─────────────────────────────────────────────────────────────────────────────

_RUNNER: JobRunner | None = None
_RUNNER_LOCK = threading.Lock()


def get_runner(**kwargs: Any) -> JobRunner:
    """The process-wide runner, created on first call.

    A module singleton rather than a Flask extension because the pywebview launcher needs
    to reach it at shutdown, outside any request context.
    """
    global _RUNNER
    with _RUNNER_LOCK:
        if _RUNNER is None:
            _RUNNER = JobRunner(**kwargs)
        return _RUNNER


def set_runner(runner: JobRunner | None) -> None:
    """Install (or clear) the process-wide runner. Tests use this to inject fakes."""
    global _RUNNER
    with _RUNNER_LOCK:
        _RUNNER = runner


def shutdown_runner(*, wait: bool = False) -> None:
    """Shut down and clear the process-wide runner, if any."""
    global _RUNNER
    with _RUNNER_LOCK:
        runner, _RUNNER = _RUNNER, None
    if runner is not None:
        runner.shutdown(wait=wait)
