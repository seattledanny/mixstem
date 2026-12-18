"""Flask application and JSON API behind the pywebview shell.

Owned by the web agent. Serialises :mod:`mixstem.contracts` dataclasses verbatim through
their ``to_dict()``; **those key names are the frontend contract** and are never renamed
here. Anything this layer adds is additive and documented on the route that adds it.

Shape of the API
----------------
Three kinds of route, deliberately distinct:

* **Background work** — ``POST /api/analyse`` and ``POST /api/render`` return a
  :class:`~mixstem.contracts.Job` immediately (HTTP 202) and the frontend polls
  ``GET /api/job/<id>``. Nothing that takes longer than a page-paint blocks a request.
* **Synchronous, cheap** — ``POST /api/plan`` rebuilds the arrangement from the cached
  analysis. It is pure arithmetic over an already-computed beatgrid (single-digit
  milliseconds), which is what lets the TUNE tier re-plan on every keystroke.
* **Read-only lookups** — settings, presets, library, edits.

Errors
------
Every failure — expected or not — comes back as the §11 banner shape::

    {"error": {"title": "...", "body": "...", "code": "...", "severity": "error",
               "fallbacks": [{"label": "Use per-section grids", "action": "..."}]}}

``action`` is a stable string the frontend maps to a handler; the vocabulary is
:data:`FALLBACK_ACTIONS`. A banner with no fallback is a dead end, so every error this
module raises names at least one thing the user can do next.
"""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import re
import shutil
import sqlite3
import subprocess
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence

from flask import Flask, Response, jsonify, request, send_file
from jinja2 import TemplateError
from werkzeug.exceptions import HTTPException

from .. import __version__, config
from .. import db as dbmod
from ..contracts import (
    STEM_NAMES,
    ArrangementPlan,
    Block,
    CustomSectionSpec,
    LoopCandidate,
    ReDrumSpec,
    TrackInfo,
)
from . import jobs as jobs_mod
from .jobs import JobRunner

log = logging.getLogger(__name__)

__all__ = [
    "ApiError",
    "FALLBACK_ACTIONS",
    "AUDIO_EXTENSIONS",
    "create_app",
    "error_payload",
]

HERE = Path(__file__).resolve().parent
STATIC_DIR = HERE / "static"
TEMPLATE_DIR = HERE / "templates"

#: Extensions the analyse endpoint will accept. Everything here decodes through ffmpeg;
#: the list exists to give a useful message on a dropped .txt rather than a decode error
#: 200 ms later.
AUDIO_EXTENSIONS = frozenset(
    {".mp3", ".wav", ".aif", ".aiff", ".flac", ".m4a", ".mp4", ".ogg", ".opus", ".wma"}
)

#: Stable vocabulary for banner buttons. The frontend switches on these strings; adding a
#: value is safe, renaming one silently breaks a button, so they live here and not inline.
FALLBACK_ACTIONS: dict[str, str] = {
    "choose.track": "Open the file picker",
    "library.pick": "Open the library browser",
    "analysis.rerun": "Analyse the track again",
    "job.retry": "Retry this job",
    "job.dismiss": "Dismiss",
    "render.first": "Render the edit first",
    "separator.download": "Download the stem model",
    "stems.prepare": "Prepare the six-stem separation",
    "settings.open": "Open settings",
    "template.reset": "Reset to the default preset",
    "queue.resume": "Resume the queue",
}

#: How much audio a seam audition plays either side of the splice.
PREVIEW_BARS_DEFAULT = 4
PREVIEW_BARS_MAX = 16
#: Ceiling on cached seam clips. They are scratch; the edit is the artefact.
PREVIEW_CACHE_KEEP = 40
#: One seam render at a time — each loads four full stem files into memory.
_PREVIEW_GATE = threading.BoundedSemaphore(1)


# ─────────────────────────────────────────────────────────────────────────────
# Errors
# ─────────────────────────────────────────────────────────────────────────────


class ApiError(Exception):
    """An error the UI can render as a §11 banner.

    Args:
        title: Banner headline. A statement of what happened, in product voice, no jargon
            ("Tempo drifts 4.1 BPM across this record").
        body: The explanation plus what MixStem will do about it.
        status: HTTP status. 4xx for "the caller or the world is wrong", 5xx for "we are".
        code: Machine-readable code. Reuses ``WarningCode`` values where one fits so the
            frontend can share banner styling with analysis warnings.
        fallbacks: ``[{"label", "action"}]`` — at least one, always. See
            :data:`FALLBACK_ACTIONS`.
        severity: ``"error"`` (rose, blocks) or ``"warn"`` (amber, proceeds).
        detail: Developer-facing detail; only surfaced when the app runs in debug.
    """

    def __init__(
        self,
        title: str,
        body: str = "",
        *,
        status: int = 400,
        code: str = "bad_request",
        fallbacks: Sequence[Mapping[str, str]] | None = None,
        severity: str = "error",
        detail: str | None = None,
    ) -> None:
        super().__init__(title)
        self.title = title
        self.body = body
        self.status = int(status)
        self.code = code
        self.fallbacks = [dict(f) for f in (fallbacks or [])]
        self.severity = severity
        self.detail = detail

    def to_dict(self, *, include_detail: bool = False) -> dict[str, Any]:
        """The banner payload."""
        payload: dict[str, Any] = {
            "title": self.title,
            "body": self.body,
            "code": self.code,
            "severity": self.severity,
            "fallbacks": self.fallbacks,
        }
        if include_detail and self.detail:
            payload["detail"] = self.detail
        return payload


def error_payload(err: ApiError, *, include_detail: bool = False) -> dict[str, Any]:
    """Wrap ``err`` in the ``{"error": {...}}`` envelope the frontend unwraps."""
    return {"error": err.to_dict(include_detail=include_detail)}


def _fb(action: str, label: str | None = None) -> dict[str, str]:
    """One banner button. Unknown actions raise — a dead button is worse than no button."""
    if action not in FALLBACK_ACTIONS:
        raise KeyError(f"unknown fallback action {action!r}")
    return {"action": action, "label": label or FALLBACK_ACTIONS[action]}


# ─────────────────────────────────────────────────────────────────────────────
# Request helpers
# ─────────────────────────────────────────────────────────────────────────────


def _body() -> dict[str, Any]:
    """The request's JSON body as a dict, tolerating an empty or form-encoded body."""
    data = request.get_json(silent=True)
    if isinstance(data, dict):
        return data
    if request.form:
        return {k: v for k, v in request.form.items()}
    return {}


def _require_str(data: Mapping[str, Any], key: str, *, what: str) -> str:
    """Pull a non-empty string out of a request body or raise a banner."""
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ApiError(
            f"Missing {what}",
            f"The request needs a {key!r} value and did not have one.",
            status=400,
            code="bad_request",
            fallbacks=[_fb("choose.track")],
        )
    return value.strip()


def _as_float(value: Any, default: float | None) -> float | None:
    """Coerce a JSON number, falling back to ``default`` on anything unusable."""
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_int(value: Any, default: int | None) -> int | None:
    """Coerce a JSON integer, falling back to ``default``."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _resolve_audio_path(raw: str) -> Path:
    """Validate a user-supplied audio path.

    Raises a banner (never a 500) for the three things that actually happen: a path that
    is gone because the drive unmounted, a directory, and a file that is not audio.
    """
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = path.resolve()
    if path.is_dir():
        raise ApiError(
            "That is a folder, not a track",
            f"{path.name} is a folder. Drop a single audio file — batch folders are not "
            "supported in v0.1.",
            status=400,
            code="bad_request",
            fallbacks=[_fb("choose.track")],
        )
    if not path.exists():
        raise ApiError(
            "Can't find that file",
            f"{path} is not there any more. If it lives on your music drive, check the "
            "drive is still mounted.",
            status=404,
            code="missing_file",
            fallbacks=[_fb("choose.track"), _fb("library.pick")],
        )
    if path.suffix.lower() not in AUDIO_EXTENSIONS:
        raise ApiError(
            "That file isn't audio MixStem can read",
            f"{path.name} has the extension {path.suffix or '(none)'}. Supported: "
            + ", ".join(sorted(e.lstrip('.') for e in AUDIO_EXTENSIONS)),
            status=415,
            code="bad_request",
            fallbacks=[_fb("choose.track")],
        )
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Custom Section Builder helpers
# ─────────────────────────────────────────────────────────────────────────────


def _record_for_path(runner: JobRunner, path: Path) -> Any:
    """The newest completed *analysis* record for ``path``, or ``None``.

    The builder endpoints key by track path (the loaded track), but the beatgrid, section
    map and loop candidates the builder needs live on an analysis :class:`JobRecord` keyed
    by job id. This resolves one to the other: analysis records only (render records copy
    the analysis but not the loop scorecard), newest wins (``list_records`` is oldest-first,
    so the last match is the freshest re-analysis).
    """
    target = Path(path)
    best: Any = None
    for rec in runner.list_records():
        if rec.kind != "analyse" or rec.analysis is None:
            continue
        try:
            if Path(rec.analysis.track.path) != target:
                continue
        except (TypeError, ValueError):
            continue
        best = rec
    return best


def _spec_from_body(data: Mapping[str, Any]) -> CustomSectionSpec:
    """Rebuild the :class:`CustomSectionSpec` the panel POSTs, or raise a banner.

    The panel sends ``{path, spec, …}`` where ``spec`` is ``CustomSectionSpec.to_dict()``.
    ``from_dict`` is tolerant (missing stems back-fill to off, unknown stem names drop), so
    the only failures here are a non-positive length or a negative start bar, which the
    dataclass rejects — surfaced as a §11 banner rather than a 500.
    """
    raw = data.get("spec")
    if not isinstance(raw, Mapping):
        raise ApiError(
            "Missing section spec",
            "The request needs a 'spec' object describing the custom section — its length, "
            "source region and per-stem layers.",
            status=400,
            code="bad_request",
            fallbacks=[_fb("job.dismiss")],
        )
    try:
        return CustomSectionSpec.from_dict(dict(raw))
    except (TypeError, ValueError) as exc:
        raise ApiError(
            "That section can't be built",
            str(exc),
            status=422,
            code="bad_plan",
            fallbacks=[_fb("template.reset")],
        ) from exc


def _section_source_list(rec: Any) -> list[dict[str, Any]]:
    """The detected sections of ``rec``'s track, shaped for the source navigator.

    One entry per :class:`~mixstem.contracts.Section` with a display ``name`` that numbers
    repeated labels ("Chorus 1", "Chorus 2") so the picker never shows three identical
    "Chorus" rows the DJ cannot tell apart.
    """
    sections = list(rec.analysis.sections)
    seen: dict[str, int] = {}
    totals: dict[str, int] = {}
    for s in sections:
        totals[s.label] = totals.get(s.label, 0) + 1
    out: list[dict[str, Any]] = []
    for s in sections:
        seen[s.label] = seen.get(s.label, 0) + 1
        label_title = s.label.capitalize()
        name = f"{label_title} {seen[s.label]}" if totals[s.label] > 1 else label_title
        out.append(
            {
                "label": s.label,
                "name": name,
                "start_bar": int(s.start_bar),
                "end_bar": int(s.end_bar),
                "start_sec": s.start_sec,
                "end_sec": s.end_sec,
                "length_bars": int(s.length_bars),
            }
        )
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Plan (de)serialisation
# ─────────────────────────────────────────────────────────────────────────────


def _loop_from_json(data: Any) -> LoopCandidate | None:
    """Rebuild a :class:`LoopCandidate` from its ``to_dict()`` form, or ``None``."""
    if not isinstance(data, Mapping):
        return None
    try:
        return LoopCandidate(
            start_bar=int(data.get("start_bar", 0)),
            length_bars=int(data.get("length_bars", 4)),
            cleanliness=float(data.get("cleanliness", 0.0) or 0.0),
            has_fill=bool(data.get("has_fill", False)),
            rms=float(data.get("rms", 0.0) or 0.0),
        )
    except (TypeError, ValueError):
        return None


def _block_from_json(data: Mapping[str, Any], index: int) -> Block:
    """Rebuild one :class:`Block` from the wire form the ARRANGE screen edits.

    The ARRANGE tier lets a user move and resize blocks, so the client's plan — not a
    server-side rebuild from the template — is authoritative on render. That means this
    function is a trust boundary: everything is coerced and range-checked here so a
    hand-edited request cannot reach the renderer with a negative length or an unknown
    stem name.
    """
    name = str(data.get("name") or f"Block {index + 1}")
    source = data.get("source")
    if source not in ("generated", "source"):
        raise ApiError(
            "That arrangement can't be read",
            f"Block {index + 1} ({name}) has source {source!r}; expected 'generated' or "
            "'source'.",
            status=400,
            code="bad_plan",
            fallbacks=[_fb("template.reset")],
        )
    length = _as_int(data.get("length_bars"), 0) or 0
    if length <= 0:
        raise ApiError(
            "That arrangement can't be read",
            f"Block {index + 1} ({name}) is {length} bars long. Every block needs at "
            "least one bar.",
            status=400,
            code="bad_plan",
            fallbacks=[_fb("template.reset")],
        )

    levels_in = data.get("stem_levels")
    levels: dict[str, float] = {}
    if isinstance(levels_in, Mapping):
        for stem in STEM_NAMES:
            levels[stem] = max(0.0, min(2.0, _as_float(levels_in.get(stem), 0.0) or 0.0))
    else:
        levels = {stem: 1.0 for stem in STEM_NAMES}

    fade = data.get("fade")
    if fade in ("none", None, ""):
        fade = None
    elif fade not in ("in", "out"):
        fade = None

    return Block(
        name=name,
        source=source,  # type: ignore[arg-type]
        length_bars=int(length),
        stem_levels=levels,  # type: ignore[arg-type]
        src_start_bar=_as_int(data.get("src_start_bar"), None),
        loop_from=_loop_from_json(data.get("loop_from")),
        fade=fade,  # type: ignore[arg-type]
    )


def _plan_from_json(
    data: Mapping[str, Any], *, track: TrackInfo, seconds_per_bar: float
) -> ArrangementPlan:
    """Rebuild an :class:`ArrangementPlan` from the client's edited timeline.

    ``total_bars`` and ``estimated_seconds`` are recomputed rather than trusted: the
    contract stores them, but a client that resized a block and forgot to update the total
    would otherwise render an edit whose timeline and audio disagree.
    """
    from ..arrangement import model as arrangement_model

    raw_blocks = data.get("blocks")
    if not isinstance(raw_blocks, list) or not raw_blocks:
        raise ApiError(
            "That arrangement is empty",
            "The plan came through with no blocks in it.",
            status=400,
            code="bad_plan",
            fallbacks=[_fb("template.reset")],
        )
    blocks = [
        _block_from_json(b, i) for i, b in enumerate(raw_blocks) if isinstance(b, Mapping)
    ]
    return arrangement_model.build_plan(
        blocks,
        template_name=str(data.get("template_name") or "Custom"),
        source_track=track,
        seconds_per_bar=seconds_per_bar,
    )


def _record_warnings(rec: Any) -> list[Any]:
    """Every warning attached to an analysis record, deduplicated.

    The analyzer's warnings (tempo drift, low confidence) and the loop search's
    (``no_clean_loop``) arrive from different stages but land in the same banner stack, so
    they are merged once here rather than in three call sites.
    """
    seen: set[tuple[str, str]] = set()
    out: list[Any] = []
    for warning in list(rec.warnings or []):
        key = (warning.code, warning.message)
        if key in seen:
            continue
        seen.add(key)
        out.append(warning)
    return out


def _plan_needs_loops(plan: ArrangementPlan) -> bool:
    """True when the plan has a generated block with no material assigned to it yet.

    Such a block can only be filled from a drum-loop candidate; if there are none the
    render cannot be built and must say so up front rather than failing 40 seconds in.
    """
    return any(
        b.is_generated and b.loop_from is None and b.src_start_bar is None
        for b in plan.blocks
    )


def _plan_digest(plan: ArrangementPlan) -> str:
    """Stable hash of a plan's audible content, used to reuse rendered seam previews."""
    payload = json.dumps(
        [b.to_dict() for b in plan.blocks], sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


# ─────────────────────────────────────────────────────────────────────────────
# Library (TagDeck's library.db — read-only)
# ─────────────────────────────────────────────────────────────────────────────


def _volume_of(path: str) -> str | None:
    """The ``/Volumes/<name>`` component of a path, if it has one."""
    m = re.match(r"^/Volumes/([^/]+)/", path or "")
    return m.group(1) if m else None


def _library_status() -> dict[str, Any]:
    """Drive chip payload: is there a library, is its drive mounted, how many tracks.

    Never raises. "No library" is an ordinary state — MixStem works fine on files dragged
    in from anywhere — so every failure here degrades to ``available: False`` with a
    sentence rather than an error.
    """
    db_path = config.library_db_path()
    payload: dict[str, Any] = {
        "available": False,
        "mounted": False,
        "track_count": 0,
        "drive_name": None,
        "drive_id": config.active_drive_id(),
        "db_path": str(db_path) if db_path else None,
        "message": "No TagDeck library found. Drag a track in to get started.",
    }
    if db_path is None:
        return payload

    conn = dbmod.open_library_db(db_path)
    if conn is None:
        payload["message"] = "Found a TagDeck library but could not open it."
        return payload
    try:
        payload["available"] = True
        payload["track_count"] = dbmod.library_track_count(conn)
        sample = None
        try:
            row = conn.execute("SELECT path FROM tracks LIMIT 1").fetchone()
            sample = row[0] if row else None
        except sqlite3.Error:
            sample = None
        if sample:
            volume = _volume_of(sample)
            payload["drive_name"] = volume or Path(sample).parent.name
            # "Mounted" is about the *audio*, not the database: the library.db lives in
            # Application Support and is always readable, while the files it points at
            # live on a drive that is usually unplugged.
            payload["mounted"] = (
                Path(f"/Volumes/{volume}").is_dir() if volume else Path(sample).parent.is_dir()
            )
        else:
            payload["mounted"] = False
        if payload["mounted"]:
            payload["message"] = (
                f"{payload['drive_name']} · {payload['track_count']:,} tracks"
            )
        else:
            payload["message"] = (
                f"{payload['drive_name'] or 'Music drive'} isn't mounted — "
                f"{payload['track_count']:,} tracks are listed but their files are not "
                "reachable."
            )
    finally:
        conn.close()
    return payload


def _fts_query(q: str) -> str:
    """Turn a user's words into a safe FTS5 prefix query.

    Quoting each token defuses FTS5's own operators (``NEAR``, ``*``, ``-``, ``"``), which
    a DJ typing ``AC/DC - Back in Black`` will otherwise trip over.
    """
    tokens = [t for t in re.split(r"[^\w']+", q) if t]
    if not tokens:
        return ""
    return " AND ".join(f'"{t}"*' for t in tokens)


_LIBRARY_COLUMNS = (
    "path", "filename", "artist", "title", "album", "bpm", "key", "duration",
    "genre", "year", "energy",
)


def _library_search(q: str, limit: int) -> list[dict[str, Any]]:
    """Search TagDeck's library, FTS5 first, LIKE as the fallback.

    The LIKE branch exists because ``tracks_fts`` is a virtual table that can be missing
    or corrupt on an older library, and a search box that returns "database error" is a
    dead product feature.
    """
    conn = dbmod.open_library_db()
    if conn is None:
        return []
    cols = ", ".join(f"t.{c}" for c in _LIBRARY_COLUMNS)
    try:
        if not q:
            sql = (
                f"SELECT {cols} FROM tracks t "
                "ORDER BY COALESCE(t.first_seen_at, 0) DESC LIMIT ?"
            )
            rows = conn.execute(sql, (limit,)).fetchall()
        else:
            match = _fts_query(q)
            # ``None`` means "FTS could not answer"; an empty list means "FTS answered,
            # and the answer is nothing". Only the first case earns a LIKE scan of 30k
            # rows — otherwise every no-match search would cost two full queries.
            rows: list[Any] | None = None
            if match:
                try:
                    sql = (
                        f"SELECT {cols} FROM tracks_fts f "
                        "JOIN tracks t ON t.rowid = f.rowid "
                        "WHERE tracks_fts MATCH ? ORDER BY rank LIMIT ?"
                    )
                    rows = conn.execute(sql, (match, limit)).fetchall()
                except sqlite3.Error as exc:
                    log.info("FTS search unavailable, falling back to LIKE: %s", exc)
                    rows = None
            if rows is None:
                like = f"%{q}%"
                sql = (
                    f"SELECT {cols} FROM tracks t "
                    "WHERE t.artist LIKE ? OR t.title LIKE ? OR t.album LIKE ? "
                    "OR t.filename LIKE ? ORDER BY t.artist, t.title LIMIT ?"
                )
                rows = conn.execute(sql, (like, like, like, like, limit)).fetchall()
    except sqlite3.Error as exc:
        log.warning("library search failed: %s", exc)
        return []
    finally:
        conn.close()

    out: list[dict[str, Any]] = []
    for row in rows:
        item = {c: row[c] for c in _LIBRARY_COLUMNS}
        # The drive is usually unmounted, so say per row whether this one can actually be
        # loaded rather than letting the user click into a 404.
        item["exists"] = bool(item["path"]) and Path(item["path"]).exists()
        out.append(item)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Presets
# ─────────────────────────────────────────────────────────────────────────────


def _load_user_presets() -> None:
    """Register saved presets from the database into the template registry.

    Called on startup and after every save so ``get_template(name)`` resolves a user
    preset the same way it resolves a built-in one.
    """
    from ..arrangement import templates as tpl

    try:
        conn = dbmod.connect()
    except Exception as exc:  # pragma: no cover - disk dependent
        log.warning("cannot read saved presets: %s", exc)
        return
    try:
        rows = dbmod.list_arrangements(conn)
    finally:
        conn.close()
    for template in tpl.load_saved_templates(rows):
        try:
            tpl.register_template(template)
        except Exception as exc:
            log.warning("skipping unusable saved preset %r: %s", template.name, exc)


def _presets_payload() -> dict[str, Any]:
    """Every template the picker shows, plus the TUNE tier's parameter metadata."""
    from ..arrangement import templates as tpl

    templates = tpl.list_templates(include_user=True)
    builtin_names = set(tpl.BUILTIN_TEMPLATES)
    return {
        "templates": [
            {**t.to_dict(), "is_builtin": t.name in builtin_names} for t in templates
        ],
        "default": tpl.DEFAULT_TEMPLATE_NAME,
        "params": [spec.to_dict() for spec in tpl.PARAM_SPECS.values()],
    }


# ─────────────────────────────────────────────────────────────────────────────
# Seam previews
# ─────────────────────────────────────────────────────────────────────────────


def _preview_dir() -> Path:
    """Scratch directory for auditioned seams."""
    d = config.CACHE_DIR / "previews"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _prune_previews() -> None:
    """Keep the newest :data:`PREVIEW_CACHE_KEEP` clips; drop the rest."""
    try:
        clips = sorted(
            _preview_dir().glob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True
        )
        for stale in clips[PREVIEW_CACHE_KEEP:]:
            stale.unlink(missing_ok=True)
    except OSError:  # pragma: no cover - best effort
        pass


def _trim_block_tail(block: Block, keep_bars: int) -> Block:
    """A copy of ``block`` holding only its last ``keep_bars`` bars.

    Source blocks advance ``src_start_bar`` so the *tail* of the original span is what
    plays into the seam. Generated loop blocks keep their cycle phase by trimming to a
    whole number of loop cycles where one fits — otherwise the preview would demonstrate a
    seam the real render never makes.
    """
    keep = max(1, min(int(keep_bars), block.length_bars))
    loop_len = block.loop_from.length_bars if block.loop_from else 0
    if block.is_generated and loop_len > 0 and keep >= loop_len:
        keep = (keep // loop_len) * loop_len
    dropped = block.length_bars - keep
    src = block.src_start_bar
    if src is not None and not block.is_generated:
        src = int(src) + dropped
    return Block(
        name=block.name,
        source=block.source,
        length_bars=keep,
        stem_levels=dict(block.stem_levels),
        src_start_bar=src,
        loop_from=block.loop_from,
        fade=None,  # block-length fades are meaningless on a 4-bar excerpt
    )


def _trim_block_head(block: Block, keep_bars: int) -> Block:
    """A copy of ``block`` holding only its first ``keep_bars`` bars."""
    keep = max(1, min(int(keep_bars), block.length_bars))
    loop_len = block.loop_from.length_bars if block.loop_from else 0
    if block.is_generated and loop_len > 0 and keep >= loop_len:
        keep = (keep // loop_len) * loop_len
    return Block(
        name=block.name,
        source=block.source,
        length_bars=keep,
        stem_levels=dict(block.stem_levels),
        src_start_bar=block.src_start_bar,
        loop_from=block.loop_from,
        fade=None,
    )


def _find_rendered_output(
    runner: JobRunner, track_path: Path, digest: str
) -> Path | None:
    """A finished render of exactly this plan, if this session produced one.

    Slicing the real output is strictly better than re-rendering the seam: it is what the
    user will actually hear, including normalisation, and it costs a decode instead of a
    render.
    """
    for rec in reversed(runner.list_records()):
        if rec.kind != "render" or rec.job.state != "done" or rec.plan is None:
            continue
        if Path(rec.job.track_path) != track_path:
            continue
        if _plan_digest(rec.plan) != digest:
            continue
        if rec.output_path and Path(rec.output_path).exists():
            return Path(rec.output_path)
    return None


# ─────────────────────────────────────────────────────────────────────────────
# App factory
# ─────────────────────────────────────────────────────────────────────────────


def create_app(
    *,
    runner: JobRunner | None = None,
    settings: config.Settings | None = None,
    debug: bool = False,
) -> Flask:
    """Build the Flask app.

    Args:
        runner: Injectable job runner. Defaults to the process-wide singleton so the
            pywebview launcher can reach it at shutdown.
        settings: Starting settings. Defaults to the user's saved settings.
        debug: Adds ``detail`` to error payloads and disables static caching.

    Returns:
        A configured :class:`flask.Flask`. Nothing heavy is imported at construction
        time — torch, librosa and soundfile all load lazily inside jobs — so the window
        can paint in well under a second.
    """
    config.ensure_dirs()
    app = Flask(
        __name__,
        static_folder=str(STATIC_DIR),
        static_url_path="/static",
        template_folder=str(TEMPLATE_DIR),
    )
    app.config["MAX_CONTENT_LENGTH"] = 512 * 1024 * 1024  # a 10-minute WAV is ~100 MB
    app.json.sort_keys = False  # key order in the API mirrors the contract's docstrings
    app.config["MIXSTEM_DEBUG"] = bool(debug)
    if debug:
        app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
    #: Set by the pywebview launcher to a callable returning a chosen path (or None).
    #: Absent in browser mode, where the UI falls back to drag-and-drop or upload.
    app.config.setdefault("FILE_DIALOG", None)
    app.config["SETTINGS"] = (settings or config.load_settings()).clamped()
    app.config["RUNNER"] = runner or jobs_mod.get_runner(settings=app.config["SETTINGS"])

    _load_user_presets()

    # Session-kept stems (the Custom Section Builder) are only useful while their track is
    # loaded, so a folder left over from a previous run is pure waste. Wipe it on launch so
    # the runner's in-memory map and the on-disk cache start empty and consistent. Cheap and
    # torch-free (a guarded rmtree under SESSION_STEMS_DIR); never fatal.
    try:
        from ..audio import stems as _stems_mod

        _stems_mod.clear_all_session_stems()
    except Exception as exc:  # pragma: no cover - disk dependent
        log.warning("could not clear stale session stems on launch: %s", exc)

    def current_runner() -> JobRunner:
        return app.config["RUNNER"]

    def current_settings() -> config.Settings:
        return app.config["SETTINGS"]

    def require_record(analysis_id: str) -> Any:
        """The analysis record for ``analysis_id``, or a banner offering re-analysis."""
        rec = current_runner().record(analysis_id)
        if rec is None or rec.analysis is None:
            raise ApiError(
                "That analysis is gone",
                "MixStem keeps analyses for the session only. Analyse the track again "
                "and the arrangement will come straight back.",
                status=404,
                code="missing_analysis",
                fallbacks=[_fb("analysis.rerun"), _fb("choose.track")],
            )
        return rec

    def require_section_record(path: Path) -> Any:
        """The analysis record for a loaded track, or a banner telling the user to analyse.

        The Custom Section Builder needs the track's beatgrid, section map and loop
        candidates. Those come from an analysis, so a builder request for a track that was
        never analysed (or whose analysis was pruned) is a real, recoverable state, not a
        500.
        """
        rec = _record_for_path(current_runner(), path)
        if rec is None or rec.analysis is None:
            raise ApiError(
                "Analyse this track first",
                "The Custom Section Builder needs the track's beatgrid and section map. "
                "Analyse it, then open the builder.",
                status=404,
                code="missing_analysis",
                fallbacks=[_fb("analysis.rerun"), _fb("choose.track")],
            )
        return rec

    # ── error handling ──────────────────────────────────────────────────────

    @app.errorhandler(ApiError)
    def _handle_api_error(err: ApiError) -> Response:
        payload = error_payload(err, include_detail=app.config["MIXSTEM_DEBUG"])
        response = jsonify(payload)
        response.status_code = err.status
        return response

    @app.errorhandler(HTTPException)
    def _handle_http_error(err: HTTPException) -> Response:
        if not request.path.startswith("/api/"):
            return err  # type: ignore[return-value]
        wrapped = ApiError(
            err.name or "Something went wrong",
            err.description or "",
            status=err.code or 500,
            code="http_error",
            fallbacks=[_fb("job.dismiss")],
        )
        response = jsonify(error_payload(wrapped))
        response.status_code = wrapped.status
        return response

    @app.errorhandler(Exception)
    def _handle_unexpected(err: Exception) -> Response:
        log.exception("unhandled error on %s", request.path)
        wrapped = ApiError(
            "MixStem hit an unexpected problem",
            "The step failed and nothing was written. The log has the details.",
            status=500,
            code="internal_error",
            fallbacks=[_fb("job.retry"), _fb("job.dismiss")],
            detail=f"{type(err).__name__}: {err}",
        )
        response = jsonify(
            error_payload(wrapped, include_detail=app.config["MIXSTEM_DEBUG"])
        )
        response.status_code = 500
        return response

    @app.after_request
    def _no_store(response: Response) -> Response:
        """API responses are live state; caching them makes the queue lie."""
        if request.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response

    # ── frontend ────────────────────────────────────────────────────────────

    @app.get("/")
    def index() -> Response:
        """Serve the single-page frontend.

        Prefers ``templates/index.html`` (rendered, so the page can inline a bootstrap
        payload and skip a round-trip on first paint) and falls back to
        ``static/index.html``. When neither exists — the API is up before the frontend
        lands — it says so plainly instead of returning a confusing 404.
        """
        from flask import render_template

        template_index = TEMPLATE_DIR / "index.html"
        if template_index.is_file():
            try:
                return Response(
                    render_template("index.html", bootstrap=_bootstrap()),
                    mimetype="text/html",
                )
            except TemplateError:
                # A hand-written page full of JS template literals is not a Jinja
                # template. Serve it verbatim rather than failing.
                return send_file(template_index)
        static_index = STATIC_DIR / "index.html"
        if static_index.is_file():
            return send_file(static_index)
        return Response(
            "<!-- MixStem API is running; the frontend has not been built yet. -->\n"
            "<h1>MixStem</h1><p>API is up. Try <code>/api/status</code>.</p>",
            mimetype="text/html",
            status=200,
        )

    def _bootstrap() -> dict[str, Any]:
        """First-paint payload: everything the shell needs before its first fetch."""
        return {
            "version": __version__,
            "settings": current_settings().to_dict(),
            "library": _library_status(),
            "presets": _presets_payload(),
            "output_dir": str(current_settings().resolved_output_dir()),
        }

    @app.get("/api/health")
    def health() -> Response:
        """Liveness probe. The launcher polls this before opening the window."""
        return jsonify({"ok": True, "version": __version__})

    @app.get("/api/status")
    def status() -> Response:
        """Everything the shell needs on load, in one request."""
        payload = _bootstrap()
        payload["queue"] = current_runner().queue_stats()
        payload["dialog_available"] = app.config.get("FILE_DIALOG") is not None
        payload["platform"] = platform.platform()
        return jsonify(payload)

    # ── analysis ────────────────────────────────────────────────────────────

    @app.post("/api/analyse")
    def analyse() -> Response:
        """Queue an analysis. Body: ``{path, template?, overrides?}``.

        Returns 202 with ``{"job": Job.to_dict()}``. The job id is also the analysis id.
        """
        data = _body()
        path = _resolve_audio_path(_require_str(data, "path", what="track path"))
        template = data.get("template") or data.get("template_name")
        overrides = data.get("overrides") if isinstance(data.get("overrides"), Mapping) else None

        runner = current_runner()
        job = runner.submit_analysis(
            path,
            template_name=str(template) if template else None,
            overrides=overrides,
        )
        return jsonify({"job": runner.snapshot(job.id)}), 202  # type: ignore[return-value]

    @app.post("/api/upload")
    def upload() -> Response:
        """Accept a file upload and return the path it landed on.

        Needed for browser-only development (``run.py --web``), where the page has a
        ``File`` object but no filesystem path. In the packaged app the native drop and
        the file dialog both give real paths and this route is unused.
        """
        file = request.files.get("file")
        if file is None or not file.filename:
            raise ApiError(
                "No file in that upload",
                "The request had no file attached.",
                status=400,
                code="bad_request",
                fallbacks=[_fb("choose.track")],
            )
        name = Path(file.filename).name
        if Path(name).suffix.lower() not in AUDIO_EXTENSIONS:
            raise ApiError(
                "That file isn't audio MixStem can read",
                f"{name} is not one of: "
                + ", ".join(sorted(e.lstrip('.') for e in AUDIO_EXTENSIONS)),
                status=415,
                code="bad_request",
                fallbacks=[_fb("choose.track")],
            )
        dest_dir = config.CACHE_DIR / "uploads"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / f"{uuid.uuid4().hex[:8]} {name}"
        file.save(dest)
        return jsonify({"path": str(dest), "filename": name})

    @app.get("/api/analysis/<job_id>")
    def analysis(job_id: str) -> Response:
        """The :class:`AnalysisResult` for ``job_id``.

        Top level is ``AnalysisResult.to_dict()`` verbatim. Additive keys: ``id``,
        ``stems``, ``loops`` (the loop search scorecard), ``plan`` (the preview plan built
        with the job's template) and ``state``.
        """
        rec = require_record(job_id)
        payload = rec.analysis.to_dict()
        warnings = _record_warnings(rec)
        # ``warnings`` carries the loop-search and builder warnings alongside the
        # analyzer's — same shape, same banner stack. ``analysis_warnings`` keeps the
        # analyzer's own subset for anything that needs to tell them apart.
        payload["analysis_warnings"] = [w.to_dict() for w in rec.analysis.warnings]
        payload["warnings"] = [w.to_dict() for w in warnings]
        payload["is_blocked"] = any(w.is_blocking for w in warnings)
        payload["id"] = job_id
        payload["state"] = rec.job.state
        payload["stems"] = rec.stems.to_dict() if rec.stems else None
        payload["loops"] = rec.loops_json
        payload["plan"] = rec.build_json
        payload["template_name"] = rec.job.template_name
        return jsonify(payload)

    # ── planning (synchronous) ──────────────────────────────────────────────

    @app.post("/api/plan")
    def plan() -> Response:
        """Rebuild the arrangement. Body: ``{analysis_id, template?, overrides?}``.

        Synchronous by design — this is what the TUNE tier calls on every edit, and it is
        arithmetic over an analysis that already exists. Returns
        ``BuildResult.to_dict()``: ``plan``, ``timeline`` (the ARRANGE payload),
        ``splices``, ``warnings``, ``template``, ``ignored_overrides``, ``notes``,
        ``seconds_per_bar``, ``crossfade_ms``, ``loop_variation``, ``is_blocked``,
        ``problems`` — plus ``analysis_id``.
        """
        from ..arrangement.builder import build_arrangement

        data = _body()
        analysis_id = _require_str(data, "analysis_id", what="analysis id")
        rec = require_record(analysis_id)
        template = data.get("template") or data.get("template_name") or rec.job.template_name
        overrides = data.get("overrides")
        if overrides is not None and not isinstance(overrides, Mapping):
            overrides = None

        started = time.perf_counter()
        try:
            build = build_arrangement(rec.analysis, str(template), overrides)
        except KeyError as exc:
            raise ApiError(
                "That preset no longer exists",
                f"{exc}. Pick another preset, or reset to the default.",
                status=404,
                code="missing_template",
                fallbacks=[_fb("template.reset")],
            ) from exc
        except ValueError as exc:
            raise ApiError(
                "This record won't take that arrangement",
                str(exc),
                status=422,
                code="bad_plan",
                fallbacks=[_fb("template.reset")],
            ) from exc

        # Attach the best drum cycle so the timeline can say "loops the 4-bar cycle @ 1:12"
        # without the frontend re-deriving it.
        from ..arrangement.model import attach_best_loop

        attach_best_loop(build.plan, rec.loop_candidates)

        payload = build.to_dict()
        payload["analysis_id"] = analysis_id
        payload["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 2)
        return jsonify(payload)

    @app.post("/api/beatgrid/manual")
    def beatgrid_manual() -> Response:
        """Apply a DJ-tapped beatgrid and return the re-keyed arrangement.

        Body: ``{analysis_id, taps: [sec, …], downbeat_index?, template?, overrides?}``.
        Synchronous — swaps the manual grid onto the cached analysis, re-maps sections, and
        rebuilds the plan exactly as ``/api/plan`` does. Returns the same ``BuildResult``
        envelope **plus** a top-level ``beatgrid`` (the new ``Beatgrid.to_dict()``) so the
        ruler and any waveform overlay redraw against the DJ's grid. ``< 2 taps`` → 422.
        """
        from ..arrangement.builder import build_arrangement
        from ..arrangement.model import attach_best_loop

        data = _body()
        analysis_id = _require_str(data, "analysis_id", what="analysis id")
        require_record(analysis_id)  # 404s with the re-analyse banner if it's gone

        raw_taps = data.get("taps")
        if not isinstance(raw_taps, list):
            raise ApiError(
                "No taps received",
                "Tap at least two beats on the downbeat, then apply.",
                status=422,
                code="bad_taps",
            )
        try:
            taps = [float(t) for t in raw_taps]
        except (TypeError, ValueError) as exc:
            raise ApiError(
                "Those taps aren't valid",
                "Tap timestamps must be numbers (seconds).",
                status=422,
                code="bad_taps",
            ) from exc
        downbeat_index = _as_int(data.get("downbeat_index"), 0) or 0

        started = time.perf_counter()
        try:
            rec = current_runner().apply_manual_grid(
                analysis_id, taps, downbeat_index=downbeat_index,
            )
        except ValueError as exc:
            raise ApiError(
                "Not enough taps to set a tempo",
                f"{exc}. Tap at least two beats.",
                status=422,
                code="bad_taps",
            ) from exc

        template = data.get("template") or data.get("template_name") or rec.job.template_name
        overrides = data.get("overrides")
        if overrides is not None and not isinstance(overrides, Mapping):
            overrides = None
        build = build_arrangement(rec.analysis, str(template), overrides)
        attach_best_loop(build.plan, rec.loop_candidates)

        payload = build.to_dict()
        payload["analysis_id"] = analysis_id
        payload["beatgrid"] = rec.analysis.beatgrid.to_dict()
        payload["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 2)
        return jsonify(payload)

    # ── render ──────────────────────────────────────────────────────────────

    @app.post("/api/render")
    def render() -> Response:
        """Queue a render. Body: ``{analysis_id, plan?, template?, overrides?, …}``.

        When ``plan`` is present it wins — that is the ARRANGE tier's edited timeline, and
        rebuilding it from the template would silently discard the user's block edits.
        Otherwise the plan is rebuilt from ``template`` + ``overrides``.

        Optional tuning: ``output_path``, ``crossfade_ms``, ``loop_variation``,
        ``target_lufs`` (``null`` means "leave levels alone"), ``output_format``,
        ``keep_stems``. Returns 202 with ``{"job": …}``.
        """
        from ..arrangement.builder import build_arrangement

        data = _body()
        analysis_id = _require_str(data, "analysis_id", what="analysis id")
        rec = require_record(analysis_id)

        spb = rec.analysis.beatgrid.seconds_per_bar
        plan_json = data.get("plan")
        if isinstance(plan_json, Mapping) and plan_json.get("blocks"):
            plan_obj = _plan_from_json(
                plan_json, track=rec.analysis.track, seconds_per_bar=spb
            )
            template_name = plan_obj.template_name
        else:
            template_name = str(
                data.get("template") or data.get("template_name") or rec.job.template_name
            )
            overrides = data.get("overrides")
            build = build_arrangement(
                rec.analysis,
                template_name,
                overrides if isinstance(overrides, Mapping) else None,
            )
            plan_obj = build.plan
            from ..arrangement.model import attach_best_loop

            attach_best_loop(plan_obj, rec.loop_candidates)

        # Two different blocks on the render, in order of how absolute they are.
        if _plan_needs_loops(plan_obj) and not rec.loop_candidates:
            # Not overridable: generated blocks are literally made of drum-loop audio, and
            # there is none. Forcing this would produce silence where the intro should be.
            raise ApiError(
                "No isolatable drum cycle in this record",
                "Every candidate loop has vocal, horn or bass bleed at every length "
                "MixStem tried, so there is nothing clean to build the intro and outro "
                "from. Use a preset that keeps the record's own intro, or skip this one.",
                status=409,
                code="no_clean_loop",
                severity="error",
                fallbacks=[
                    _fb("template.reset", "Pick a different preset"),
                    _fb("job.dismiss", "Skip track"),
                ],
            )

        blocking = [w for w in _record_warnings(rec) if w.is_blocking]
        if blocking and not data.get("force"):
            first = blocking[0]
            raise ApiError(
                first.message,
                (first.suggested_fallback or "")
                + " Send force=true to render anyway with that fallback.",
                status=409,
                code=first.code,
                severity="error",
                fallbacks=[_fb("job.retry", "Render anyway"), _fb("job.dismiss", "Skip track")],
            )

        # Re-drum specs (optional): validate at the boundary so a malformed pattern is a
        # clear 400 now, not a failed render job later. Stored as normalised dicts.
        redrum: list | None = None
        if isinstance(data.get("redrum"), list):
            try:
                redrum = [
                    ReDrumSpec.from_dict(s).to_dict()
                    for s in data["redrum"]
                    if isinstance(s, Mapping)
                ]
            except (ValueError, TypeError) as exc:
                raise ApiError(
                    "That re-drum pattern is not valid",
                    str(exc),
                    status=400,
                    code="low_confidence",
                    severity="error",
                ) from exc

        output_path = data.get("output_path")
        job = current_runner().submit_render(
            analysis_id=analysis_id,
            plan=plan_obj,
            template_name=template_name,
            output_path=str(output_path) if output_path else None,
            crossfade_ms=_as_int(data.get("crossfade_ms"), None),
            loop_variation=_as_float(data.get("loop_variation"), None),
            target_lufs=(
                _as_float(data.get("target_lufs"), None)
                if "target_lufs" in data
                else ...  # type: ignore[arg-type]
            ),
            output_format=(str(data["output_format"]) if data.get("output_format") else None),
            keep_stems=(
                bool(data["keep_stems"]) if "keep_stems" in data else None
            ),
            redrum=redrum,
            preview=bool(data.get("preview")),
        )
        return jsonify({"job": current_runner().snapshot(job.id)}), 202  # type: ignore[return-value]

    # ── jobs ────────────────────────────────────────────────────────────────

    @app.get("/api/job/<job_id>")
    def job(job_id: str) -> Response:
        """One job. ``Job.to_dict()`` plus ``kind``, ``cancelled``, ``steps``,
        ``analysis_id``, ``output_path``, ``has_analysis``, ``has_stems``,
        ``elapsed_sec``. This is the endpoint the frontend polls."""
        snap = current_runner().snapshot(job_id)
        if snap is None:
            raise ApiError(
                "No such job",
                "That job is not in this session's queue any more.",
                status=404,
                code="missing_job",
                fallbacks=[_fb("job.dismiss")],
            )
        return jsonify(snap)

    @app.get("/api/jobs")
    def job_list() -> Response:
        """The whole queue plus the §6 stat row."""
        runner = current_runner()
        limit = _as_int(request.args.get("limit"), None)
        return jsonify(
            {
                "jobs": runner.list_snapshots(limit=limit),
                "stats": runner.queue_stats(),
            }
        )

    @app.post("/api/job/<job_id>/cancel")
    def cancel_job(job_id: str) -> Response:
        """Cancel a queued or running job."""
        runner = current_runner()
        ok = runner.cancel(job_id)
        snap = runner.snapshot(job_id)
        if snap is None:
            raise ApiError(
                "No such job",
                "That job is not in this session's queue any more.",
                status=404,
                code="missing_job",
                fallbacks=[_fb("job.dismiss")],
            )
        return jsonify({"cancelled": ok, "job": snap})

    @app.post("/api/job/<job_id>/retry")
    def retry_job(job_id: str) -> Response:
        """Re-submit a failed job with its original inputs."""
        runner = current_runner()
        new_job = runner.retry(job_id)
        if new_job is None:
            raise ApiError(
                "This one can't be retried",
                "Its analysis is no longer in memory. Analyse the track again and it "
                "will render from there.",
                status=409,
                code="missing_analysis",
                fallbacks=[_fb("analysis.rerun")],
            )
        return jsonify({"job": runner.snapshot(new_job.id)}), 202  # type: ignore[return-value]

    @app.post("/api/queue/<action>")
    def queue_control(action: str) -> Response:
        """``pause`` or ``resume`` the queue (mockup §6's Pause button)."""
        runner = current_runner()
        if action == "pause":
            runner.pause()
        elif action == "resume":
            runner.resume()
        else:
            raise ApiError(
                "Unknown queue action",
                f"{action!r} is not one of: pause, resume.",
                status=400,
                code="bad_request",
                fallbacks=[_fb("job.dismiss")],
            )
        return jsonify({"paused": runner.is_paused, "stats": runner.queue_stats()})

    # ── presets ─────────────────────────────────────────────────────────────

    @app.get("/api/presets")
    def presets() -> Response:
        """The four built-in templates plus the user's saved ones, and the TUNE params."""
        return jsonify(_presets_payload())

    @app.post("/api/presets")
    def save_preset() -> Response:
        """Save a user preset. Body: ``{name, based_on?, params?, plan?}``.

        A ``plan`` in the body saves the ARRANGE tier's edited block list, not just the
        numbers, so a preset made by dragging blocks round-trips.
        """
        from ..arrangement import templates as tpl

        data = _body()
        name = _require_str(data, "name", what="preset name")
        based_on = data.get("based_on") or data.get("template") or tpl.DEFAULT_TEMPLATE_NAME
        params = data.get("params") if isinstance(data.get("params"), Mapping) else {}

        try:
            base = tpl.resolve_template(str(based_on))
            template = base.with_params(params, name=name)
        except Exception as exc:
            raise ApiError(
                "That preset can't be saved",
                str(exc),
                status=400,
                code="bad_plan",
                fallbacks=[_fb("template.reset")],
            ) from exc

        payload = tpl.saved_row_payload(template)
        try:
            conn = dbmod.connect()
            try:
                dbmod.save_arrangement(
                    conn,
                    name=payload["name"],
                    params=payload["params"],
                    based_on=payload["based_on"],
                )
            finally:
                conn.close()
        except Exception as exc:
            raise ApiError(
                "Couldn't save that preset",
                "MixStem could not write to its database. The preset is still applied to "
                "this track.",
                status=500,
                code="internal_error",
                fallbacks=[_fb("job.dismiss")],
                detail=str(exc),
            ) from exc

        tpl.register_template(template)
        return jsonify({"template": template.to_dict(), "presets": _presets_payload()}), 201  # type: ignore[return-value]

    @app.delete("/api/presets/<path:name>")
    def delete_preset(name: str) -> Response:
        """Delete a user preset. Built-ins cannot be deleted."""
        from ..arrangement import templates as tpl

        if name in tpl.BUILTIN_TEMPLATES:
            raise ApiError(
                "Built-in presets can't be deleted",
                f"{name} ships with MixStem. Save your own version under a new name "
                "instead.",
                status=403,
                code="bad_request",
                fallbacks=[_fb("job.dismiss")],
            )
        try:
            conn = dbmod.connect()
            try:
                dbmod.delete_arrangement(conn, name)
            finally:
                conn.close()
        except Exception as exc:  # pragma: no cover - disk dependent
            log.warning("could not delete preset %r: %s", name, exc)
        tpl.unregister_template(name)
        return jsonify({"deleted": name, "presets": _presets_payload()})

    # ── library ─────────────────────────────────────────────────────────────

    @app.get("/api/library/status")
    def library_status() -> Response:
        """Drive chip payload — ``{available, mounted, track_count, drive_name, …}``."""
        return jsonify(_library_status())

    @app.get("/api/library/search")
    def library_search() -> Response:
        """Search the library. ``?q=`` (empty = most recently added), ``?limit=``."""
        q = (request.args.get("q") or "").strip()
        limit = max(1, min(200, _as_int(request.args.get("limit"), 50) or 50))
        status_payload = _library_status()
        results = _library_search(q, limit) if status_payload["available"] else []
        return jsonify(
            {
                "query": q,
                "count": len(results),
                "tracks": results,
                "mounted": status_payload["mounted"],
                "available": status_payload["available"],
                "message": status_payload["message"],
            }
        )

    @app.get("/api/edits")
    def edits() -> Response:
        """Edits MixStem has rendered, newest first, with an ``exists`` flag per row."""
        limit = max(1, min(500, _as_int(request.args.get("limit"), 100) or 100))
        try:
            conn = dbmod.connect()
            try:
                rows = dbmod.list_edits(conn, limit)
            finally:
                conn.close()
        except Exception as exc:  # pragma: no cover - disk dependent
            log.warning("could not list edits: %s", exc)
            rows = []
        for row in rows:
            row.pop("plan_json", None)
            row["exists"] = bool(row.get("output_path")) and Path(row["output_path"]).exists()
        return jsonify({"edits": rows, "count": len(rows)})

    # ── seam preview ────────────────────────────────────────────────────────

    @app.post("/api/preview/splice")
    def preview_splice() -> Response:
        """Audition one seam. Body: ``{analysis_id, splice_index, plan?, template?,
        overrides?, bars?}``.

        Two paths, in order of fidelity:

        1. **Slice the finished render** when this session already rendered exactly this
           plan — that is literally what the user will hear.
        2. **Render a micro-arrangement** of the two blocks either side of the seam from
           the stems. The seam itself is cut exactly as the full render cuts it; the only
           approximation is that block-length fades are dropped (``fades_omitted``).

        Returns ``{clip: {url, duration_sec, seam_offset_sec, bars, source}, splice: …}``.
        The audio itself is fetched from the returned ``url``.
        """
        from ..arrangement import model as arrangement_model
        from ..arrangement.builder import build_arrangement

        data = _body()
        analysis_id = _require_str(data, "analysis_id", what="analysis id")
        rec = require_record(analysis_id)
        settings = current_settings()
        index = _as_int(data.get("splice_index"), None)
        if index is None or index < 0:
            raise ApiError(
                "Which seam?",
                "The request needs a 'splice_index'.",
                status=400,
                code="bad_request",
                fallbacks=[_fb("job.dismiss")],
            )
        bars = max(1, min(PREVIEW_BARS_MAX, _as_int(data.get("bars"), PREVIEW_BARS_DEFAULT) or PREVIEW_BARS_DEFAULT))

        # 1. Resolve the plan exactly as /api/render would.
        spb = rec.analysis.beatgrid.seconds_per_bar
        plan_json = data.get("plan")
        if isinstance(plan_json, Mapping) and plan_json.get("blocks"):
            plan_obj = _plan_from_json(plan_json, track=rec.analysis.track, seconds_per_bar=spb)
        elif rec.plan is not None and not data.get("template"):
            plan_obj = rec.plan
        else:
            template_name = str(data.get("template") or rec.job.template_name)
            overrides = data.get("overrides")
            plan_obj = build_arrangement(
                rec.analysis, template_name,
                overrides if isinstance(overrides, Mapping) else None,
            ).plan

        # A freshly built plan — and a plan round-tripped through JSON by an ARRANGE edit —
        # has no `loop_from` on its generated blocks, and the renderer refuses those. The
        # render path attaches before queueing; this one must too, or auditioning a seam
        # 500s on exactly the records the seam preview exists to inspect.
        from ..arrangement.model import attach_best_loop

        attach_best_loop(plan_obj, rec.loop_candidates)

        plan_spb = plan_obj.seconds_per_bar() or spb
        splices = arrangement_model.derive_splice_points(
            plan_obj, plan_spb, drift_bpm=rec.analysis.beatgrid.drift_bpm
        )
        if index >= len(splices):
            raise ApiError(
                "That seam isn't in this arrangement",
                f"Seam {index} was requested but the plan has {len(splices)}.",
                status=404,
                code="bad_plan",
                fallbacks=[_fb("template.reset")],
            )
        splice = splices[index]

        digest = _plan_digest(plan_obj)
        clip_id = hashlib.sha1(
            f"{rec.analysis.track.path}|{digest}|{index}|{bars}|"
            f"{settings.crossfade_ms}".encode("utf-8")
        ).hexdigest()[:20]
        clip_path = _preview_dir() / f"{clip_id}.wav"

        seam_offset = 0.0
        source_kind = "render"
        fades_omitted = False

        if not clip_path.exists():
            rendered = _find_rendered_output(
                current_runner(), Path(rec.analysis.track.path), digest
            )
            if rendered is not None:
                seam_offset = _slice_from_render(
                    rendered, splice.at_sec, bars * plan_spb, clip_path
                )
            else:
                source_kind = "stems"
                fades_omitted = True
                seam_offset = _render_seam_from_stems(
                    rec=rec,
                    plan=plan_obj,
                    splice_at_bar=splice.at_bar,
                    bars=bars,
                    spb=plan_spb,
                    settings=settings,
                    dest=clip_path,
                )
            _prune_previews()
        else:
            # A cached clip is always centred on the seam by construction.
            seam_offset = min(bars * plan_spb, _clip_duration(clip_path) / 2.0)

        return jsonify(
            {
                "clip": {
                    "id": clip_id,
                    "url": f"/api/preview/{clip_id}.wav",
                    "duration_sec": _clip_duration(clip_path),
                    "seam_offset_sec": round(seam_offset, 3),
                    "bars": bars,
                    "source": source_kind,
                    "fades_omitted": fades_omitted,
                },
                "splice": splice.to_dict(),
                "splice_count": len(splices),
            }
        )

    @app.get("/api/preview/<clip_id>.wav")
    def preview_clip(clip_id: str) -> Response:
        """Serve a cached seam clip. Supports range requests so ``<audio>`` can seek."""
        if not re.fullmatch(r"[0-9a-f]{8,40}", clip_id):
            raise ApiError(
                "No such clip",
                "That preview id is not one MixStem made.",
                status=404,
                code="missing_file",
                fallbacks=[_fb("job.dismiss")],
            )
        clip = _preview_dir() / f"{clip_id}.wav"
        if not clip.is_file():
            raise ApiError(
                "That preview has expired",
                "Seam previews are scratch files and get cleaned up. Hit play again to "
                "rebuild it.",
                status=404,
                code="missing_file",
                fallbacks=[_fb("job.retry", "Rebuild the preview")],
            )
        return send_file(clip, mimetype="audio/wav", conditional=True)

    # ── Custom Section Builder ──────────────────────────────────────────────

    @app.get("/api/section/sources")
    def section_sources() -> Response:
        """Detected sections of the loaded track, for the builder's source navigator.

        ``?path=`` the loaded track. Returns
        ``{sections:[{label, name, start_bar, end_bar, start_sec, end_sec, length_bars}],
        total_bars, bar_count, seconds_per_bar, analysis_id}``. ``bar_count`` /
        ``seconds_per_bar`` let the panel offer a bar-precise start alongside the labelled
        regions (a custom section can start on any bar, not only a detected boundary).
        """
        path = _resolve_audio_path(request.args.get("path") or "")
        rec = require_section_record(path)
        grid = rec.analysis.beatgrid
        return jsonify(
            {
                "sections": _section_source_list(rec),
                "total_bars": rec.analysis.sections.total_bars,
                "bar_count": grid.bar_count,
                "seconds_per_bar": grid.seconds_per_bar,
                # Current tempo/phase + provenance, so the tap panel can show the live grid
                # and whether it's been overridden by the DJ.
                "bpm": grid.bpm,
                "downbeat_sec": grid.downbeat_sec,
                "source": grid.source,
                "analysis_id": rec.job.id,
            }
        )

    @app.get("/api/stems/status")
    def stems_status() -> Response:
        """Six-stem readiness for the loaded track (``?path=``).

        ``{ready, count, model, six_stem, message, has_six, preparing, job_id, progress}``.
        The panel shows "Six stems ready ✓" when ``ready`` and ``six_stem``, otherwise a
        prepare prompt (POST ``/api/stems/prepare``) — or, while ``preparing``, polls
        ``job_id`` for real progress.
        """
        raw = request.args.get("path") or ""
        return jsonify(current_runner().section_stems_status(str(Path(raw).expanduser())))

    @app.post("/api/stems/prepare")
    def stems_prepare() -> Response:
        """Start the 6-stem separation for the loaded track. Body: ``{path}``.

        Returns 202 with ``{"job": Job.to_dict()}`` — a separation-only job that keeps its
        stems for the session. The panel polls ``/api/job/<id>`` and re-checks
        ``/api/stems/status`` when it finishes. A 6-stem separation is ~4x slower than a
        4-stem one, so this is a real job with real progress, never a synchronous call.
        """
        data = _body()
        path = _resolve_audio_path(_require_str(data, "path", what="track path"))
        rec = require_section_record(path)
        job = current_runner().submit_section_stems(rec.job.id)
        return jsonify({"job": current_runner().snapshot(job.id)}), 202  # type: ignore[return-value]

    @app.post("/api/stems/clear")
    def stems_clear() -> Response:
        """Clear the loaded track's kept stems. Body: ``{path}``.

        Called on track unload / closing the builder — the sanctioned way to reclaim the
        session stems (they are marked persistent, so ordinary render cleanup never touches
        them). Returns ``{cleared, bytes_freed, status}``.
        """
        data = _body()
        raw = _require_str(data, "path", what="track path")
        path = Path(raw).expanduser()
        freed = current_runner().clear_session_stems(path)
        return jsonify(
            {
                "cleared": True,
                "bytes_freed": int(freed),
                "status": current_runner().section_stems_status(str(path)),
            }
        )

    @app.post("/api/section/preview")
    def section_preview() -> Response:
        """Audition one hand-built section. Body: ``{path, spec}``.

        Renders ONLY the section — the chosen source region, read/looped to
        ``length_bars``, each kept stem at its dB level and semitone offset with the
        whole-section nudge folded in — straight from the kept stems, in memory, no
        full-track work. Same ``{clip:{url, duration_sec, …}}`` shape as
        ``/api/preview/splice``; the audio is fetched from ``clip.url``.

        Requires the stems to be kept already (``/api/stems/prepare``): a 6-stem
        separation is minutes of work and must not block a preview request.
        """
        data = _body()
        path = _resolve_audio_path(_require_str(data, "path", what="track path"))
        rec = require_section_record(path)
        settings = current_settings()
        spec = _spec_from_body(data)

        stems = current_runner().session_stems(path)
        if stems is None or not stems.available:
            raise ApiError(
                "Prepare the stems first",
                "The Custom Section Builder auditions from this track's kept stems, and "
                "they have not been separated yet. Prepare the six-stem separation and the "
                "preview becomes instant.",
                status=409,
                code="no_stems",
                fallbacks=[_fb("stems.prepare"), _fb("job.dismiss")],
            )

        sr = int(rec.analysis.track.sample_rate or 44100)
        clip_id = hashlib.sha1(
            (
                f"{rec.analysis.track.path}|section|{sr}|{settings.crossfade_ms}|"
                f"{settings.loop_variation}|"
                + json.dumps(spec.to_dict(), sort_keys=True, separators=(",", ":"))
            ).encode("utf-8")
        ).hexdigest()[:20]
        clip_path = _preview_dir() / f"{clip_id}.wav"

        if not clip_path.exists():
            _render_section_clip(rec=rec, spec=spec, stems=stems, settings=settings, dest=clip_path)
            _prune_previews()

        return jsonify(
            {
                "clip": {
                    "id": clip_id,
                    "url": f"/api/preview/{clip_id}.wav",
                    "duration_sec": _clip_duration(clip_path),
                    "seam_offset_sec": 0.0,
                    "bars": int(spec.length_bars),
                    "source": "stems",
                    "fades_omitted": False,
                    # The stems actually IN this audition (on-layers), not the whole
                    # separated palette — a preview with `other` muted must not report it
                    # as kept. Intersect with what is on disk so a 4-stem track never
                    # claims a guitar/piano layer it could not have rendered.
                    "kept_stems": [
                        s for s in spec.kept_stems if s in set(stems.available)
                    ],
                    "has_six_stems": stems.has_six_stems,
                },
                "spec": spec.to_dict(),
            }
        )

    @app.post("/api/section/insert")
    def section_insert() -> Response:
        """Insert a custom section into the arrangement. Body: ``{path, spec, at_index?,
        plan?}``.

        Structural and synchronous (no audio) — it resolves the spec to a generated block,
        drops it into the arrangement at ``at_index`` (default: appended), and re-derives
        the timeline and seams. Returns the same ``plan`` / ``timeline`` / ``splices`` shape
        ``/api/plan`` does, plus ``index`` (where the block landed) and ``notes`` (e.g. a
        phrase-snapped length).

        ``plan`` is the ARRANGE tier's current edited timeline; when present it wins, so an
        insert lands in what the user is actually looking at rather than a rebuilt template.
        Absent, the analysis record's stored plan is used, then a fresh template build.
        """
        from ..arrangement.builder import build_arrangement, insert_custom_section
        from ..arrangement.model import attach_best_loop

        data = _body()
        path = _resolve_audio_path(_require_str(data, "path", what="track path"))
        rec = require_section_record(path)
        spec = _spec_from_body(data)

        spb = rec.analysis.beatgrid.seconds_per_bar
        plan_json = data.get("plan")
        if isinstance(plan_json, Mapping) and plan_json.get("blocks"):
            plan_obj = _plan_from_json(plan_json, track=rec.analysis.track, seconds_per_bar=spb)
        elif rec.plan is not None:
            plan_obj = rec.plan
        else:
            plan_obj = build_arrangement(rec.analysis, rec.job.template_name, None).plan
        # Generated blocks need a loop attached or the renderer rejects them later; do it
        # here so the plan this insert returns is renderable as-is.
        attach_best_loop(plan_obj, rec.loop_candidates)

        at_index = _as_int(data.get("at_index"), None)
        if at_index is None:
            at_index = len(plan_obj.blocks)  # append by default

        grid = rec.analysis.beatgrid
        result = insert_custom_section(
            plan_obj,
            spec,
            int(at_index),
            seconds_per_bar=plan_obj.seconds_per_bar() or spb,
            drift_bpm=grid.drift_bpm if grid.is_drifting else 0.0,
        )
        payload = result.to_dict()
        payload["analysis_id"] = rec.job.id
        return jsonify(payload)

    # ── audio passthrough for the track card's play button ──────────────────

    @app.get("/api/audio")
    def audio() -> Response:
        """Stream a source file the user already pointed us at (``?path=``).

        Restricted to files that are the subject of a job in this session, or that live
        under the output directory. WHY: the frontend is a local web page, and a bare
        "send me any path" route in a process that can read the whole disk is not a thing
        to ship even on localhost.
        """
        raw = request.args.get("path") or ""
        path = Path(raw).expanduser()
        allowed = {Path(r.job.track_path) for r in current_runner().list_records()}
        allowed |= {
            Path(r.output_path) for r in current_runner().list_records() if r.output_path
        }
        out_dir = current_settings().resolved_output_dir()
        in_output_dir = out_dir in path.parents if path.is_absolute() else False
        if path not in allowed and not in_output_dir:
            raise ApiError(
                "Not allowed",
                "MixStem only streams files you have loaded in this session.",
                status=403,
                code="bad_request",
                fallbacks=[_fb("choose.track")],
            )
        if not path.is_file():
            raise ApiError(
                "Can't find that file",
                f"{path.name} is not there any more.",
                status=404,
                code="missing_file",
                fallbacks=[_fb("choose.track")],
            )
        return send_file(path, conditional=True)

    # ── separator ───────────────────────────────────────────────────────────

    @app.get("/api/separator/status")
    def separator_status() -> Response:
        """Is Demucs usable, and are the weights on disk?

        The UI calls this before enqueuing a batch so the ~500 MB first-run download is a
        prompt rather than a mysterious 90-second pause inside job one.
        """
        return jsonify(current_runner().separator_status())

    @app.post("/api/separator/download")
    def separator_download() -> Response:
        """Start the one-time model download in the background."""
        started = current_runner().ensure_model_async()
        return jsonify({"started": started, "status": current_runner().separator_status()})

    # ── settings ────────────────────────────────────────────────────────────

    @app.get("/api/settings")
    def get_settings() -> Response:
        """Current settings plus the resolved output directory."""
        settings = current_settings()
        return jsonify(
            {
                "settings": settings.to_dict(),
                "output_dir": str(settings.resolved_output_dir()),
                "defaults": config.Settings().to_dict(),
                "paths": {
                    "state": str(config.STATE_DIR),
                    "cache": str(config.CACHE_DIR),
                    "stems": str(config.STEMS_DIR),
                    "database": str(config.mixstem_db_path()),
                    "library": str(config.library_db_path() or ""),
                },
            }
        )

    @app.post("/api/settings")
    def post_settings() -> Response:
        """Merge a partial settings patch, clamp it, persist it, apply it to the runner.

        A patch rather than a replace so the UI can send one field, and clamped on the way
        in so a hand-crafted request cannot put a negative crossfade into the audio path.
        """
        data = _body()
        merged = {**current_settings().to_dict(), **{k: v for k, v in data.items()}}
        settings = config.Settings.from_dict(merged).clamped()
        try:
            config.save_settings(settings)
        except OSError as exc:
            raise ApiError(
                "Couldn't save your settings",
                "MixStem could not write to its settings file. The change applies to this "
                "session only.",
                status=500,
                code="internal_error",
                fallbacks=[_fb("job.dismiss")],
                detail=str(exc),
            ) from exc
        app.config["SETTINGS"] = settings
        current_runner().update_settings(settings)
        return jsonify(
            {"settings": settings.to_dict(), "output_dir": str(settings.resolved_output_dir())}
        )

    # ── OS integration ──────────────────────────────────────────────────────

    @app.post("/api/dialog/open-file")
    def dialog_open_file() -> Response:
        """Open the native file picker (pywebview only).

        The launcher installs the callable in ``app.config["FILE_DIALOG"]``; in browser
        mode there is none and the UI must fall back to drag-and-drop or ``/api/upload``.
        """
        dialog = app.config.get("FILE_DIALOG")
        if dialog is None:
            raise ApiError(
                "No native file picker here",
                "You're running MixStem in a browser. Drag a track onto the window "
                "instead.",
                status=501,
                code="bad_request",
                fallbacks=[_fb("library.pick")],
            )
        try:
            chosen = dialog()
        except Exception as exc:  # pragma: no cover - GUI dependent
            raise ApiError(
                "The file picker didn't open",
                "Something went wrong talking to macOS. Drag the track in instead.",
                status=500,
                code="internal_error",
                fallbacks=[_fb("library.pick")],
                detail=str(exc),
            ) from exc
        if not chosen:
            return jsonify({"cancelled": True, "paths": []})
        paths = [str(p) for p in (chosen if isinstance(chosen, (list, tuple)) else [chosen])]
        return jsonify({"cancelled": False, "paths": paths})

    @app.post("/api/reveal")
    def reveal() -> Response:
        """Reveal a rendered edit in Finder (mockup §6's Reveal button)."""
        data = _body()
        raw = _require_str(data, "path", what="file path")
        path = Path(raw).expanduser()
        if not path.exists():
            raise ApiError(
                "That file isn't there",
                f"{path.name} has been moved or deleted since it was rendered.",
                status=404,
                code="missing_file",
                fallbacks=[_fb("job.dismiss")],
            )
        try:
            if platform.system() == "Darwin":
                subprocess.run(["open", "-R", str(path)], check=False, timeout=10)
            elif shutil.which("xdg-open"):
                subprocess.run(["xdg-open", str(path.parent)], check=False, timeout=10)
            else:
                raise ApiError(
                    "Can't open a file browser here",
                    f"The file is at {path}.",
                    status=501,
                    code="bad_request",
                    fallbacks=[_fb("job.dismiss")],
                )
        except (OSError, subprocess.SubprocessError) as exc:  # pragma: no cover - OS dependent
            raise ApiError(
                "Couldn't open Finder",
                f"The file is at {path}.",
                status=500,
                code="internal_error",
                fallbacks=[_fb("job.dismiss")],
                detail=str(exc),
            ) from exc
        return jsonify({"revealed": str(path)})

    # ── Gig mode — the one-drop pipeline, on the same shared engine as Studio ──
    try:
        from .gig import register_gig

        register_gig(app, current_runner)
    except Exception as exc:  # noqa: BLE001 — gig mode is additive; never block the app
        log.warning("gig mode not mounted: %s", exc)

    return app


# ─────────────────────────────────────────────────────────────────────────────
# Preview helpers (module level so they are testable without a request context)
# ─────────────────────────────────────────────────────────────────────────────


def _clip_duration(path: Path) -> float:
    """Duration of a rendered clip in seconds, 0.0 if it cannot be read."""
    try:
        from ..audio.io import probe

        return float(probe(path).duration_sec)
    except Exception:  # pragma: no cover - depends on ffprobe
        return 0.0


def _slice_from_render(rendered: Path, at_sec: float, half_window: float, dest: Path) -> float:
    """Cut ``±half_window`` around ``at_sec`` out of a finished edit into ``dest``.

    Returns the offset of the seam within the clip, which the UI uses to draw the seam
    marker on the scrubber.
    """
    from ..audio.io import load_audio, write_audio

    start = max(0.0, float(at_sec) - float(half_window))
    duration = float(half_window) * 2.0
    buf = load_audio(rendered, offset=start, duration=duration)
    write_audio(dest, buf.samples, buf.sample_rate, output_format="wav", bit_depth=16)
    return float(at_sec) - start


def _render_section_clip(
    *,
    rec: Any,
    spec: CustomSectionSpec,
    stems: Any,
    settings: config.Settings,
    dest: Path,
) -> None:
    """Render one Custom Section to ``dest`` as a wav clip, from the kept stems.

    A thin wrapper over :func:`mixstem.audio.render.render_custom_section`, which walks the
    exact block-building path the final arrangement render uses — so the auditioned section
    is byte-for-byte what an inserted-and-rendered section will sound like, only shorter to
    build (just this section, from the already-separated stems, no full-track work).

    Gated by :data:`_PREVIEW_GATE` — one preview render at a time — because it decodes the
    full-length stem files into memory, exactly like a seam preview.
    """
    from ..audio.io import write_audio
    from ..audio.render import peak_safe, render_custom_section

    sr = int(rec.analysis.track.sample_rate or 44100)
    if not _PREVIEW_GATE.acquire(timeout=120):  # pragma: no cover - contention path
        raise ApiError(
            "Another preview is still rendering",
            "MixStem builds one preview at a time so it does not fight the render queue for "
            "memory. Try again in a moment.",
            status=503,
            code="busy",
            fallbacks=[_fb("job.retry")],
        )
    try:
        buffer = render_custom_section(
            spec,
            stems,
            rec.analysis.beatgrid,
            sample_rate=sr,
            crossfade_ms=float(settings.crossfade_ms),
            loop_variation=float(settings.loop_variation),
            loop_candidates=rec.loop_candidates or None,
        )
    finally:
        _PREVIEW_GATE.release()
    # render_custom_section returns an UN-normalised buffer: several kept stems summed at
    # unity routinely peak above full scale. The final arrangement render tames that in its
    # master stage, but this preview goes straight to 16-bit PCM, so pull the true peak
    # under the ceiling first (single scalar — preserves the stem balance being auditioned)
    # instead of hard-clipping it into distortion.
    buffer, trim_db = peak_safe(buffer, sr)
    if trim_db < 0.0:
        log.info("section preview pulled back %.2f dB to avoid clipping", trim_db)
    # Scratch clip nobody else observes until it is written — atomic=False is fine and
    # skips a temp-file dance in the busy preview path.
    write_audio(dest, buffer, sr, output_format="wav", bit_depth=16, atomic=False)


def _render_seam_from_stems(
    *,
    rec: Any,
    plan: ArrangementPlan,
    splice_at_bar: int,
    bars: int,
    spb: float,
    settings: config.Settings,
    dest: Path,
) -> float:
    """Render a two-block micro-arrangement around one seam.

    The seam is cut by the same renderer, with the same crossfade, off the same stems, so
    what the user auditions is the transition they will get. Only the *context* is
    shortened — and the block fades are dropped, because a 4-bar excerpt of a 32-bar fade
    would misrepresent the ending.

    Returns the seam's offset within the clip in seconds.
    """
    from ..arrangement import model as arrangement_model
    from ..audio import stems as stems_mod
    from ..audio.render import StemRenderer
    from ..contracts import RenderRequest

    stems = rec.stems
    if stems is None or not stems.available:
        try:
            conn = dbmod.connect()
            try:
                stems = stems_mod.cached_stems(
                    Path(rec.analysis.track.path), settings.demucs_model, conn=conn
                )
            finally:
                conn.close()
        except Exception as exc:  # pragma: no cover - disk dependent
            log.warning("stem cache lookup failed: %s", exc)
            stems = None
    if stems is None or not stems.available:
        raise ApiError(
            "Nothing to audition yet",
            "The stems for this track were cleaned up after the last render, so there is "
            "no audio to build the seam from. Render the edit and the seams become "
            "auditionable from the finished file — or turn on Keep stems in settings.",
            status=409,
            code="no_stems",
            fallbacks=[_fb("render.first"), _fb("settings.open", "Keep stems after render")],
        )

    starts = plan.block_starts()
    try:
        to_index = starts.index(int(splice_at_bar))
    except ValueError:
        raise ApiError(
            "That seam doesn't line up with a block",
            "The arrangement changed underneath this preview. Re-plan and try again.",
            status=409,
            code="bad_plan",
            fallbacks=[_fb("template.reset")],
        ) from None
    if to_index == 0:
        raise ApiError(
            "That's the start of the edit, not a seam",
            "There is nothing before the first block to audition against.",
            status=400,
            code="bad_plan",
            fallbacks=[_fb("job.dismiss")],
        )

    head = _trim_block_tail(plan.blocks[to_index - 1], bars)
    tail = _trim_block_head(plan.blocks[to_index], bars)
    mini = arrangement_model.build_plan(
        [head, tail],
        template_name=f"{plan.template_name} · seam preview",
        source_track=rec.analysis.track,
        seconds_per_bar=spb,
    )

    request_obj = RenderRequest(
        plan=mini,
        stems=stems,
        output_path=dest,
        crossfade_ms=int(settings.crossfade_ms),
        loop_variation=float(settings.loop_variation),
        target_lufs=None,  # a snippet normalised on its own would not match the edit
        output_format="wav",
        sample_rate=int(rec.analysis.track.sample_rate or 44100),
        bit_depth=16,
        keep_stems=True,  # a preview must never trigger the ephemeral-stem cleanup
    )
    if not _PREVIEW_GATE.acquire(timeout=120):  # pragma: no cover - contention path
        raise ApiError(
            "Another seam is still rendering",
            "MixStem builds one seam preview at a time so it does not fight the render "
            "queue for memory. Try again in a moment.",
            status=503,
            code="busy",
            fallbacks=[_fb("job.retry")],
        )
    try:
        renderer = StemRenderer(
            rec.analysis.beatgrid, loop_candidates=rec.loop_candidates or None
        )
        renderer.render(request_obj, beatgrid=rec.analysis.beatgrid)
    finally:
        _PREVIEW_GATE.release()
    return head.length_bars * spb
