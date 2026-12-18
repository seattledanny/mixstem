"""MixStem's own SQLite database, plus read-only access to TagDeck's ``library.db``.

Two databases, two very different postures:

* ``mixstem.db`` — **ours**. WAL mode, foreign keys on, a ``schema_migrations`` table
  from day one (ARCHITECTURE §8 / DATABASE.md §6 make this non-negotiable: every Groovix
  DB records what it has applied so a future migration can be additive and forward
  compatible).
* ``library.db`` — **TagDeck's**. Opened ``mode=ro``, never migrated, never written.
  Returns ``None`` when the drive is not mounted or TagDeck is not installed, which is
  the ordinary case on a machine where the music drive lives on an external SSD.

Schema (v1)::

    edits        one row per rendered edit, with the plan that produced it
    stems_cache  one row per separated source track
    arrangements user-saved arrangement templates

Every table is keyed by absolute filesystem path, per the path-as-reference invariant
(ARCHITECTURE §3). Never store a rowid or a Serato asset_id as a track reference.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence

from . import config

log = logging.getLogger(__name__)

__all__ = [
    "SCHEMA_VERSION",
    "connect",
    "init_db",
    "migrate",
    "open_library_db",
    "library_track_count",
    "record_edit",
    "list_edits",
    "get_edit",
    "record_stems",
    "get_stems",
    "touch_stems",
    "delete_stems",
    "stems_cache_bytes",
    "save_arrangement",
    "list_arrangements",
    "get_arrangement",
    "delete_arrangement",
]

#: Bump when adding a migration to :data:`MIGRATIONS`.
SCHEMA_VERSION = 1


# ─────────────────────────────────────────────────────────────────────────────
# Migrations
# ─────────────────────────────────────────────────────────────────────────────

_MIGRATION_001 = """
CREATE TABLE IF NOT EXISTS edits (
    output_path   TEXT PRIMARY KEY,      -- absolute path of the rendered file
    source_path   TEXT NOT NULL,         -- absolute path of the source record
    edit_type     TEXT NOT NULL DEFAULT 'extended_mix',
    template      TEXT NOT NULL,         -- preset name, e.g. 'Wedding Extended'
    plan_json     TEXT NOT NULL,         -- ArrangementPlan.to_dict(), serialised
    render_log    TEXT,                  -- human-readable render log
    duration_sec  REAL,
    lufs          REAL,
    peak_dbfs     REAL,
    created_at    INTEGER NOT NULL       -- unix seconds
);
CREATE INDEX IF NOT EXISTS idx_edits_source  ON edits(source_path);
CREATE INDEX IF NOT EXISTS idx_edits_created ON edits(created_at DESC);

CREATE TABLE IF NOT EXISTS stems_cache (
    source_path     TEXT PRIMARY KEY,    -- absolute path of the separated record
    stem_paths_json TEXT NOT NULL,       -- {"drums": "...", "bass": "...", ...}
    model           TEXT,                -- demucs model that produced them
    sample_rate     INTEGER,
    bytes           INTEGER NOT NULL DEFAULT 0,
    persistent      INTEGER NOT NULL DEFAULT 0,  -- 1 = user opted in to keeping these
    last_used       INTEGER NOT NULL,    -- unix seconds; LRU eviction key
    created_at      INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_stems_last_used  ON stems_cache(last_used);
CREATE INDEX IF NOT EXISTS idx_stems_persistent ON stems_cache(persistent);

CREATE TABLE IF NOT EXISTS arrangements (
    name        TEXT PRIMARY KEY,        -- user-visible template name
    based_on    TEXT,                    -- built-in preset it was derived from
    params_json TEXT NOT NULL,           -- template parameter overrides
    created_at  INTEGER NOT NULL,
    updated_at  INTEGER NOT NULL
);
"""

#: ``(version, description, sql)``. Append only. Never edit a shipped entry — an applied
#: migration is not re-run, so a retroactive edit silently diverges installs.
MIGRATIONS: list[tuple[int, str, str]] = [
    (1, "initial schema: edits, stems_cache, arrangements", _MIGRATION_001),
]


# ─────────────────────────────────────────────────────────────────────────────
# Connection
# ─────────────────────────────────────────────────────────────────────────────


def connect(path: Path | None = None) -> sqlite3.Connection:
    """Open (and if needed create + migrate) MixStem's database.

    WAL is set on every open rather than once at creation because it is a persistent
    per-database property that a copied/restored file can lose, and re-setting it is
    cheap.

    Args:
        path: Database file. Defaults to :func:`mixstem.config.mixstem_db_path`.

    Returns:
        A connection with ``row_factory = sqlite3.Row`` and foreign keys enabled.
    """
    p = path or config.mixstem_db_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA synchronous = NORMAL")
    init_db(conn)
    return conn


@contextmanager
def _tx(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Transaction helper: commit on success, roll back on any exception."""
    try:
        with conn:
            yield conn
    except sqlite3.Error:
        log.exception("mixstem.db transaction failed; rolled back")
        raise


def init_db(conn: sqlite3.Connection) -> None:
    """Create the migrations table and apply anything outstanding."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version     INTEGER PRIMARY KEY,
            description TEXT NOT NULL,
            applied_at  INTEGER NOT NULL
        )
        """
    )
    conn.commit()
    migrate(conn)


def migrate(conn: sqlite3.Connection) -> int:
    """Apply every migration newer than what this database records.

    Returns:
        The schema version after migrating.
    """
    applied = {
        int(row["version"]) for row in conn.execute("SELECT version FROM schema_migrations")
    }
    current = max(applied, default=0)
    for version, description, sql in MIGRATIONS:
        if version in applied:
            continue
        log.info("applying mixstem.db migration %d: %s", version, description)
        with _tx(conn):
            conn.executescript(sql)
            conn.execute(
                "INSERT INTO schema_migrations (version, description, applied_at) "
                "VALUES (?, ?, ?)",
                (version, description, int(time.time())),
            )
        current = max(current, version)
    return current


# ─────────────────────────────────────────────────────────────────────────────
# TagDeck's library.db — read-only
# ─────────────────────────────────────────────────────────────────────────────


def open_library_db(path: Path | None = None) -> sqlite3.Connection | None:
    """Open TagDeck's ``library.db`` read-only, or return ``None``.

    Returns ``None`` — never raises — when the file is absent, the music drive is not
    mounted, or the file is not a usable SQLite database. On this machine the caches
    reference ``/Volumes/My Music Drive/...`` which is often unmounted; the
    library browser must degrade to "drive not mounted" and drag-and-drop must keep
    working.

    Read-only is enforced two ways: ``mode=ro`` in the URI (SQLite refuses writes) and by
    convention (DATABASE.md §2 — non-TagDeck products never migrate or write this file).

    Present tables, for reference: ``tracks``, ``tracks_fts``, ``plays``, ``scan_state``,
    ``serato_crate``, ``serato_crate_membership``, ``serato_enrichment``,
    ``pending_tag_edits``, ``user_tags``, ``track_user_tags``, ``edit_history``.
    Query only the columns you need — never ``SELECT *`` into a dataclass, since TagDeck
    may add columns at any time.
    """
    p = path or config.library_db_path()
    if p is None or not Path(p).is_file():
        return None
    try:
        conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        # Read-only-safe performance pragmas from DATABASE.md §2.
        conn.execute("PRAGMA cache_size = -64000")
        conn.execute("PRAGMA temp_store = MEMORY")
        conn.execute("PRAGMA mmap_size = 268435456")
        # Cheap liveness probe: a corrupt or half-copied file fails here, not later in
        # the middle of rendering the library screen.
        conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
        return conn
    except sqlite3.Error as exc:
        log.warning("could not open library.db at %s read-only: %s", p, exc)
        return None


def library_track_count(conn: sqlite3.Connection | None) -> int:
    """Number of rows in TagDeck's ``tracks`` table, or 0 when unavailable.

    Tolerates a ``library.db`` that predates the ``tracks`` table rather than raising —
    the count is a status-chip nicety, not a correctness requirement.
    """
    if conn is None:
        return 0
    try:
        row = conn.execute("SELECT COUNT(*) AS n FROM tracks").fetchone()
        return int(row["n"]) if row else 0
    except sqlite3.Error:
        return 0


# ─────────────────────────────────────────────────────────────────────────────
# edits
# ─────────────────────────────────────────────────────────────────────────────


def record_edit(
    conn: sqlite3.Connection,
    *,
    output_path: str | Path,
    source_path: str | Path,
    template: str,
    plan: dict[str, Any],
    render_log: str = "",
    edit_type: str = "extended_mix",
    duration_sec: float | None = None,
    lufs: float | None = None,
    peak_dbfs: float | None = None,
) -> None:
    """Persist a finished edit.

    ``plan`` is ``ArrangementPlan.to_dict()``. Storing the whole plan (rather than just
    the preset name) is what makes an edit reproducible months later, when the preset
    itself may have been retuned.

    Upserts on ``output_path`` so re-rendering the same destination replaces the record
    instead of accumulating stale rows.
    """
    now = int(time.time())
    with _tx(conn):
        conn.execute(
            """
            INSERT INTO edits (output_path, source_path, edit_type, template, plan_json,
                               render_log, duration_sec, lufs, peak_dbfs, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(output_path) DO UPDATE SET
                source_path  = excluded.source_path,
                edit_type    = excluded.edit_type,
                template     = excluded.template,
                plan_json    = excluded.plan_json,
                render_log   = excluded.render_log,
                duration_sec = excluded.duration_sec,
                lufs         = excluded.lufs,
                peak_dbfs    = excluded.peak_dbfs,
                created_at   = excluded.created_at
            """,
            (
                str(output_path),
                str(source_path),
                edit_type,
                template,
                json.dumps(plan),
                render_log,
                duration_sec,
                lufs,
                peak_dbfs,
                now,
            ),
        )


def list_edits(conn: sqlite3.Connection, limit: int = 200) -> list[dict[str, Any]]:
    """Most recent edits first. ``plan_json`` is left as a string — decode on demand."""
    rows = conn.execute(
        "SELECT * FROM edits ORDER BY created_at DESC LIMIT ?", (int(limit),)
    ).fetchall()
    return [dict(r) for r in rows]


def get_edit(conn: sqlite3.Connection, output_path: str | Path) -> dict[str, Any] | None:
    """One edit by its output path, with ``plan`` decoded, or ``None``.

    A row whose ``plan_json`` is unparseable still returns, with ``plan`` set to ``None``:
    losing the plan should not hide the fact that the file exists.
    """
    row = conn.execute(
        "SELECT * FROM edits WHERE output_path = ?", (str(output_path),)
    ).fetchone()
    if row is None:
        return None
    out = dict(row)
    try:
        out["plan"] = json.loads(out["plan_json"])
    except (json.JSONDecodeError, TypeError):
        log.warning("edit %s has unparseable plan_json", output_path)
        out["plan"] = None
    return out


# ─────────────────────────────────────────────────────────────────────────────
# stems_cache
# ─────────────────────────────────────────────────────────────────────────────


def record_stems(
    conn: sqlite3.Connection,
    *,
    source_path: str | Path,
    stem_paths: dict[str, str | None],
    model: str,
    sample_rate: int = 44100,
    total_bytes: int = 0,
    persistent: bool = False,
) -> None:
    """Register a separated stem set.

    ``persistent=False`` is the default per the locked storage policy — the render
    pipeline deletes the files afterwards and calls :func:`delete_stems`. A row exists at
    all so the queue screen can report cache size while a batch is in flight.
    """
    now = int(time.time())
    with _tx(conn):
        conn.execute(
            """
            INSERT INTO stems_cache (source_path, stem_paths_json, model, sample_rate,
                                     bytes, persistent, last_used, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(source_path) DO UPDATE SET
                stem_paths_json = excluded.stem_paths_json,
                model           = excluded.model,
                sample_rate     = excluded.sample_rate,
                bytes           = excluded.bytes,
                persistent      = excluded.persistent,
                last_used       = excluded.last_used
            """,
            (
                str(source_path),
                json.dumps(stem_paths),
                model,
                int(sample_rate),
                int(total_bytes),
                1 if persistent else 0,
                now,
                now,
            ),
        )


def get_stems(conn: sqlite3.Connection, source_path: str | Path) -> dict[str, Any] | None:
    """Cached stem record for ``source_path`` with ``stem_paths`` decoded, or ``None``."""
    row = conn.execute(
        "SELECT * FROM stems_cache WHERE source_path = ?", (str(source_path),)
    ).fetchone()
    if row is None:
        return None
    out = dict(row)
    try:
        out["stem_paths"] = json.loads(out["stem_paths_json"])
    except (json.JSONDecodeError, TypeError):
        # A cache row we cannot decode is worthless; report it as a miss so the caller
        # re-separates rather than handing garbage paths to the renderer.
        log.warning("stems_cache row for %s is unparseable; treating as miss", source_path)
        return None
    out["persistent"] = bool(out["persistent"])
    return out


def touch_stems(conn: sqlite3.Connection, source_path: str | Path) -> None:
    """Mark a cached stem set as used now, for LRU eviction."""
    with _tx(conn):
        conn.execute(
            "UPDATE stems_cache SET last_used = ? WHERE source_path = ?",
            (int(time.time()), str(source_path)),
        )


def delete_stems(conn: sqlite3.Connection, source_path: str | Path) -> None:
    """Forget a cached stem set. Does NOT delete files — the caller owns the filesystem."""
    with _tx(conn):
        conn.execute("DELETE FROM stems_cache WHERE source_path = ?", (str(source_path),))


def stems_cache_bytes(conn: sqlite3.Connection, persistent_only: bool = False) -> int:
    """Total bytes tracked in the stem cache — the "1.2 GB · ephemeral" queue stat."""
    sql = "SELECT COALESCE(SUM(bytes), 0) AS n FROM stems_cache"
    params: Sequence[Any] = ()
    if persistent_only:
        sql += " WHERE persistent = 1"
    row = conn.execute(sql, params).fetchone()
    return int(row["n"]) if row else 0


# ─────────────────────────────────────────────────────────────────────────────
# arrangements (user-saved templates)
# ─────────────────────────────────────────────────────────────────────────────


def save_arrangement(
    conn: sqlite3.Connection,
    *,
    name: str,
    params: dict[str, Any],
    based_on: str | None = None,
) -> None:
    """Create or update a user-saved arrangement template ("Save as preset…")."""
    if not name.strip():
        raise ValueError("arrangement name must not be empty")
    now = int(time.time())
    with _tx(conn):
        conn.execute(
            """
            INSERT INTO arrangements (name, based_on, params_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(name) DO UPDATE SET
                based_on    = excluded.based_on,
                params_json = excluded.params_json,
                updated_at  = excluded.updated_at
            """,
            (name.strip(), based_on, json.dumps(params), now, now),
        )


def list_arrangements(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """All user-saved templates, alphabetical, with ``params`` decoded.

    Rows with unparseable params are returned with ``params = {}`` rather than dropped —
    the user can then delete or overwrite the broken preset from the UI.
    """
    rows = conn.execute("SELECT * FROM arrangements ORDER BY name COLLATE NOCASE").fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        try:
            d["params"] = json.loads(d["params_json"])
        except (json.JSONDecodeError, TypeError):
            d["params"] = {}
        out.append(d)
    return out


def get_arrangement(conn: sqlite3.Connection, name: str) -> dict[str, Any] | None:
    """One user-saved template by name, with ``params`` decoded, or ``None``."""
    row = conn.execute("SELECT * FROM arrangements WHERE name = ?", (name,)).fetchone()
    if row is None:
        return None
    out = dict(row)
    try:
        out["params"] = json.loads(out["params_json"])
    except (json.JSONDecodeError, TypeError):
        out["params"] = {}
    return out


def delete_arrangement(conn: sqlite3.Connection, name: str) -> None:
    """Remove a user-saved template."""
    with _tx(conn):
        conn.execute("DELETE FROM arrangements WHERE name = ?", (name,))
