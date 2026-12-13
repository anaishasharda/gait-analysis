"""SQLite schema for per-user session history.

Built first, because everything else writes to it.

Design split, and why:

* **Scalars live in SQL.** The six core metrics get real, indexed columns so
  trend queries are ordinary SQL rather than JSON unpacking.
* **Arrays live on disk.** Joint-angle curves (6 joints x 101 points x N cycles)
  and raw landmark trajectories go to a per-session artifact directory as
  Parquet/NPZ, referenced by ``artifacts_dir``. Stuffing them into a row makes
  both reprocessing and trend queries awkward, and bloats the DB that the
  reporting layer scans on every run.
* **Raw landmarks are retained.** A longitudinal tool must be able to re-derive
  old sessions when the algorithm improves; otherwise an upgrade introduces a
  step change in the numbers that is indistinguishable from real decline. Hence
  ``algo_version`` on every row and a reprocess path.
* **Nullable metrics.** Every metric column is nullable and paired with
  ``metrics_unavailable`` (JSON: metric -> reason). A metric that could not be
  measured stays NULL; it is never defaulted to a plausible-looking number.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA_VERSION = 6

_DDL = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS users (
    user_id      TEXT PRIMARY KEY,
    display_name TEXT,
    created_at   TEXT NOT NULL,
    notes        TEXT
);

-- One row per (user, camera setup). Reused across sessions rather than
-- recalibrated each time, but validated per session for drift: a moved tripod
-- silently rescales every distance-based metric.
CREATE TABLE IF NOT EXISTS calibrations (
    calibration_id   TEXT PRIMARY KEY,
    user_id          TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    created_at       TEXT NOT NULL,
    method           TEXT NOT NULL,          -- 'two_point' | 'homography'
    frame_width      INTEGER NOT NULL,
    frame_height     INTEGER NOT NULL,
    reference_distance_m REAL,
    scale_m_per_px   REAL,                   -- two_point only
    homography_json  TEXT,                   -- homography only, 3x3 row-major
    reference_points_json TEXT NOT NULL,
    -- Drift check baseline: subject pixel height at calibration time.
    expected_subject_px_height REAL,
    is_active        INTEGER NOT NULL DEFAULT 1,
    notes            TEXT
);

CREATE INDEX IF NOT EXISTS idx_calibrations_user
    ON calibrations(user_id, is_active);

CREATE TABLE IF NOT EXISTS sessions (
    session_id     TEXT PRIMARY KEY,
    user_id        TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    session_date   TEXT NOT NULL,            -- ISO date of the recording
    created_at     TEXT NOT NULL,            -- ISO timestamp of processing
    algo_version   TEXT NOT NULL,
    calibration_id TEXT REFERENCES calibrations(calibration_id),

    video_source         TEXT NOT NULL,
    frontal_video_source TEXT,
    video_fps      REAL,
    video_width    INTEGER,
    video_height   INTEGER,
    camera_side    TEXT,                     -- body side facing the camera
    -- Which plane the walk was filmed in: sagittal (side-on, the normal case),
    -- coronal (towards camera), oblique or indeterminate. Sessions filmed in
    -- different planes measure different things and must never share a
    -- baseline, so this is stored per session rather than assumed.
    view_kind      TEXT,
    measurement_hash TEXT,
    assistive_device TEXT,                   -- operator-entered, authoritative
    assistive_device_source TEXT,            -- metadata | heuristic
    baseline_eligible INTEGER NOT NULL DEFAULT 1,
    baseline_ineligible_reason TEXT,

    -- Core metrics (all nullable; see metrics_unavailable).
    gait_speed_mps            REAL,
    stride_time_cv_pct        REAL,
    step_length_asymmetry_pct REAL,
    step_time_asymmetry_pct   REAL,
    cadence_spm               REAL,
    double_support_pct        REAL,
    trunk_ap_sway_norm        REAL,

    -- Coronal-only; null on every side-on session.
    step_width_norm           REAL,
    trunk_lateral_sway_norm   REAL,

    stride_time_mean_s REAL,
    stride_time_sd_s   REAL,
    n_strides_total    INTEGER NOT NULL DEFAULT 0,
    n_strides_valid    INTEGER NOT NULL DEFAULT 0,
    n_passes           INTEGER NOT NULL DEFAULT 0,

    quality_score   REAL,
    low_confidence  INTEGER NOT NULL DEFAULT 0,
    quality_components_json TEXT,
    quality_notes_json      TEXT,

    metrics_unavailable_json      TEXT,
    low_confidence_metrics_json   TEXT,
    speed_feasibility_json        TEXT,
    -- Recording diagnostics: codes only, so the trend view can show at a
    -- glance whether a flat or gappy history is the person or the camera.
    -- The full text lives in the session artifact directory.
    recording_diagnostics_json    TEXT,

    artifacts_dir TEXT,
    notes         TEXT,

    UNIQUE(user_id, session_date, video_source)
);

CREATE INDEX IF NOT EXISTS idx_sessions_user_date
    ON sessions(user_id, session_date);
CREATE INDEX IF NOT EXISTS idx_sessions_algo
    ON sessions(algo_version);

CREATE TABLE IF NOT EXISTS session_flags (
    flag_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    code        TEXT NOT NULL,
    metric      TEXT NOT NULL,
    severity    TEXT NOT NULL,               -- 'moderate' | 'high'
    trigger     TEXT NOT NULL,               -- 'absolute' | 'trend' | 'quality'
    message     TEXT NOT NULL,               -- plain language, for caregivers
    detail_json TEXT,                        -- raw numbers, for clinicians
    confirmed   INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_flags_session ON session_flags(session_id);

-- Gait events, kept for auditability: a caregiver questioning a flag should be
-- able to see which strides it was computed from.
CREATE TABLE IF NOT EXISTS session_events (
    event_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    t          REAL NOT NULL,
    kind       TEXT NOT NULL,
    side       TEXT NOT NULL,
    frame      INTEGER NOT NULL,
    confidence REAL,
    method     TEXT
);

CREATE INDEX IF NOT EXISTS idx_events_session ON session_events(session_id);

-- Identification (gaitscreen.identity). Face embeddings are biometric data:
-- only the 128-number embedding is kept, never the photo, and deleting a
-- person's face data leaves their walks untouched.
CREATE TABLE IF NOT EXISTS face_enrolments (
    enrol_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id        TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    created_at     TEXT NOT NULL,
    embedding_json TEXT NOT NULL,
    source         TEXT                      -- e.g. the photo's file name
);

CREATE INDEX IF NOT EXISTS idx_faces_user ON face_enrolments(user_id);

-- One per saved walk: what the walk looked like, for recognising the person
-- next time. Only walks a person confirmed are used for matching.
CREATE TABLE IF NOT EXISTS walk_signatures (
    session_id     TEXT PRIMARY KEY REFERENCES sessions(session_id) ON DELETE CASCADE,
    user_id        TEXT NOT NULL,
    view_kind      TEXT,
    signature_json TEXT NOT NULL,
    faces_json     TEXT,
    confirmed      INTEGER NOT NULL DEFAULT 1,
    created_at     TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_signatures_user ON walk_signatures(user_id);
"""


def connect(db_path: str | Path, *, create: bool = True) -> sqlite3.Connection:
    """Open the session database, creating and migrating the schema as needed."""
    db_path = Path(db_path)
    if create:
        db_path.parent.mkdir(parents=True, exist_ok=True)
    elif not db_path.exists():
        raise FileNotFoundError(f"no gaitscreen database at {db_path}")

    # check_same_thread=False: the repository is cached with
    # @st.cache_resource and Streamlit reruns the script on a different
    # thread each time, so the creating thread is not the using thread.
    # sqlite3.threadsafety is 3 (serialized), so one shared connection is
    # safe; without this every rerun after the first raises
    # ProgrammingError.
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    if create:
        initialise(conn)
    return conn


def connect_turso(url: str, auth_token: str):
    """Connect to Turso (serverless SQLite). Falls back gracefully on import failure.

    Returns a libsql connection, or raises ImportError if libsql-experimental
    is not installed. The caller is responsible for schema initialisation.
    """
    try:
        import libsql_experimental as libsql
    except ImportError as e:
        raise ImportError(
            "libsql-experimental is required for Turso support. "
            "Install with: pip install libsql-experimental"
        ) from e
    conn = libsql.connect(database=url, auth_token=auth_token)
    # libsql connections support the DB-API execute/commit interface
    return conn


def get_connection(db_path=None, *, create: bool = True):
    """Get a database connection: Turso if configured, else local SQLite.

    Checks Streamlit secrets for [turso] url and auth_token. If present and
    libsql-experimental is installed, connects to Turso. Otherwise falls back
    to local SQLite at db_path. This keeps the app working even if Turso is
    unreachable -- it just won't persist across reboots.
    """
    # Try Turso first (only if secrets are configured)
    note = None
    try:
        import streamlit as st
        turso_cfg = st.secrets.get("turso", {})
        url = turso_cfg.get("url")
        token = turso_cfg.get("auth_token")
        if url and token:
            try:
                conn = connect_turso(url, token)
                # Initialise schema on Turso (idempotent).
                if create:
                    # Foreign keys default off; delete_session relies on CASCADE
                    try:
                        conn.execute("PRAGMA foreign_keys = ON")
                    except Exception:
                        pass
                    _apply_ddl(conn)
                    # A remote backend may reject PRAGMA table_info; a missing
                    # migration is recoverable, losing the Turso path is not.
                    try:
                        _add_missing_columns(conn)
                    except Exception:
                        pass
                    conn.execute(
                        "INSERT INTO schema_meta(key, value) VALUES('schema_version', ?) "
                        "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                        (str(SCHEMA_VERSION),),
                    )
                    conn.commit()
                return conn, "turso", None
            except Exception as exc:
                note = f"Turso unavailable ({exc!r}); using ephemeral local storage"
    except Exception:
        # No streamlit secrets (e.g. CLI/testing) -- use SQLite
        pass
    return connect(db_path, create=create), "sqlite", note


#: Columns added after the first release, as {table: {column: type}}. SQLite
#: CREATE TABLE IF NOT EXISTS does nothing to a table that already exists, so a
#: database created by an earlier version would silently keep the old columns
#: and fail on insert. A longitudinal tool cannot ask people to start their
#: history again over a schema change, so missing columns are added in place.
_ADDED_COLUMNS = {
    "sessions": {
        "view_kind": "TEXT",
        "measurement_hash": "TEXT",
        "assistive_device_source": "TEXT",
        "baseline_eligible": "INTEGER NOT NULL DEFAULT 1",
        "baseline_ineligible_reason": "TEXT",
        "step_width_norm": "REAL",
        "trunk_lateral_sway_norm": "REAL",
    },
    "users": {
        # Who agreed to face recognition for this person, and when. Faces
        # are only enrolled for people with this recorded.
        "face_consent_at": "TEXT",
        "face_consent_by": "TEXT",
    },
}


def _add_missing_columns(conn: sqlite3.Connection) -> list[str]:
    """Bring an existing database up to the current column set."""
    added: list[str] = []
    for table, columns in _ADDED_COLUMNS.items():
        existing = {
            row[1]
            for row in conn.execute(f"PRAGMA table_info({table})", ()).fetchall()
        }
        if not existing:
            continue  # table not created yet; the DDL will do it
        for name, sql_type in columns.items():
            if name not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {sql_type}")
                added.append(f"{table}.{name}")
    return added


def _apply_ddl(conn) -> None:
    """Run the DDL statement by statement: libsql has no executescript().

    Comments are stripped first -- two of them contain a semicolon, and a
    naive split on ";" cuts a CREATE TABLE in half.
    """
    body = "\n".join(line.split("--")[0] for line in _DDL.splitlines())
    for statement in body.split(";"):
        if statement.strip():
            conn.execute(statement)


def initialise(conn: sqlite3.Connection) -> None:
    """Apply the DDL and record the schema version."""
    with conn:
        _apply_ddl(conn)
        _add_missing_columns(conn)
        conn.execute(
            "INSERT INTO schema_meta(key, value) VALUES('schema_version', ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (str(SCHEMA_VERSION),),
        )


def schema_version(conn: sqlite3.Connection) -> int:
    row = conn.execute(
        "SELECT value FROM schema_meta WHERE key='schema_version'"
    ).fetchone()
    return int(row[0]) if row else 0
