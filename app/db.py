"""SQLite connection handling and CLI commands."""
import json
import os
import sqlite3
import time
import urllib.parse
import urllib.request

import click
from flask.cli import with_appcontext
from flask import current_app, g


def open_db(db_path=None):
    """Open a standalone SQLite connection configured for WAL and foreign keys."""
    path = db_path or current_app.config["DATABASE"]
    conn = sqlite3.connect(path, timeout=30)
    conn.row_factory = sqlite3.Row  # rows behave like dicts
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def get_db():
    """One connection per request, stored on Flask's `g`."""
    if "db" not in g:
        g.db = open_db()
    return g.db


def close_db(_exc=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


MISSING_PERSON_CASE_COLUMNS = [
    ("height", "TEXT"),
    ("body_type", "TEXT"),
    ("skin_tone", "TEXT"),
    ("distinguishing_marks", "TEXT"),
    ("other_identifying_features", "TEXT"),
    ("clothing_type", "TEXT"),
    ("top_color", "TEXT"),
    ("bottom_color", "TEXT"),
    ("footwear", "TEXT"),
    ("accessories", "TEXT"),
    ("last_seen_datetime", "TEXT"),
    ("circumstances", "TEXT"),
    ("belongings", "TEXT"),
    ("other_details", "TEXT"),
    ("additional_notes", "TEXT"),
    ("reporter_name", "TEXT"),
    ("reporter_phone", "TEXT"),
    ("reporter_relationship", "TEXT"),
    ("consent_confirmed", "INTEGER NOT NULL DEFAULT 0"),
    ("latitude", "REAL"),
    ("longitude", "REAL"),
    ("location_precision", "TEXT NOT NULL DEFAULT 'exact'"),
    ("geocoded", "INTEGER NOT NULL DEFAULT 0"),
    ("index_status", "TEXT NOT NULL DEFAULT 'done'"),
    ("edit_count", "INTEGER NOT NULL DEFAULT 0"),
    ("edited_at", "TEXT"),
    ("last_recheck_at", "TEXT"),
]

SIGHTING_COLUMNS = [
    ("clothing_description", "TEXT"),
    ("appearance_details", "TEXT"),
    ("activities_observed", "TEXT"),
    ("description", "TEXT"),
    ("contact_name", "TEXT"),
    ("contact_phone", "TEXT"),
    ("latitude", "REAL"),
    ("longitude", "REAL"),
    ("processing_status", "TEXT NOT NULL DEFAULT 'done'"),
    ("processing_note", "TEXT"),
]

MATCH_ALERT_COLUMNS = [
    ("notified", "INTEGER NOT NULL DEFAULT 0"),
    ("from_recheck", "INTEGER NOT NULL DEFAULT 0"),
    ("support_frames", "INTEGER"),
    ("first_seen_sec", "REAL"),
    ("last_seen_sec", "REAL"),
    ("rematch_count", "INTEGER NOT NULL DEFAULT 0"),
    ("last_rematch_at", "TEXT"),
    ("previous_score", "REAL"),
    ("rematch_status", "TEXT NOT NULL DEFAULT 'idle'"),
    ("rematch_note", "TEXT"),
    ("notified_at", "TEXT"),
    ("notify_attempts", "INTEGER NOT NULL DEFAULT 0"),
    ("notify_error", "TEXT"),
    ("created_at", "TEXT"),
]


def _migrate_sighting_table(conn, changes):
    has_sighting = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='sighting'"
    ).fetchone()
    if not has_sighting:
        return

    cols_info = conn.execute("PRAGMA table_info(sighting)").fetchall()
    existing_cols = {row["name"]: row for row in cols_info}
    media_notnull = existing_cols.get("media") and existing_cols["media"]["notnull"] == 1

    if media_notnull:
        conn.execute("PRAGMA foreign_keys = OFF")
        conn.execute(
            """CREATE TABLE sighting_migrated (
                sighting_id          INTEGER PRIMARY KEY AUTOINCREMENT,
                media                TEXT,
                media_type           TEXT CHECK (media_type IN ('image', 'video')),
                location             TEXT,
                date_time            TEXT,
                submitted_by         INTEGER NOT NULL REFERENCES users(user_id),
                case_id              INTEGER REFERENCES missing_person_case(case_id),
                clothing_description TEXT,
                appearance_details   TEXT,
                activities_observed  TEXT,
                description          TEXT,
                contact_name         TEXT,
                contact_phone        TEXT,
                latitude             REAL,
                longitude            REAL,
                processing_status    TEXT NOT NULL DEFAULT 'done',
                processing_note      TEXT,
                created_at           TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )"""
        )
        common = [
            "sighting_id", "media", "media_type", "location", "date_time",
            "submitted_by", "case_id", "description", "contact_phone", "created_at",
        ]
        copy_cols = [c for c in common if c in existing_cols]
        for extra in (
            "clothing_description", "appearance_details", "activities_observed",
            "contact_name", "latitude", "longitude", "processing_status", "processing_note",
        ):
            if extra in existing_cols:
                copy_cols.append(extra)
        col_list = ", ".join(copy_cols)
        conn.execute(f"INSERT INTO sighting_migrated ({col_list}) SELECT {col_list} FROM sighting")
        conn.execute("DROP TABLE sighting")
        conn.execute("ALTER TABLE sighting_migrated RENAME TO sighting")
        conn.execute("PRAGMA foreign_keys = ON")
        changes.append("Rebuilt sighting table with nullable media and migration columns")
    else:
        for col_name, col_type in SIGHTING_COLUMNS:
            if col_name not in existing_cols:
                conn.execute(f"ALTER TABLE sighting ADD COLUMN {col_name} {col_type}")
                changes.append(f"Added sighting.{col_name}")

    has_sighting_media = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='sighting_media'"
    ).fetchone()
    if not has_sighting_media:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS sighting_media (
                media_id    INTEGER PRIMARY KEY AUTOINCREMENT,
                sighting_id INTEGER NOT NULL REFERENCES sighting(sighting_id) ON DELETE CASCADE,
                media       TEXT NOT NULL,
                media_type  TEXT NOT NULL CHECK (media_type IN ('image', 'video')),
                created_at  TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )"""
        )
        changes.append("Created table sighting_media")
    conn.execute(
        """INSERT INTO sighting_media (sighting_id, media, media_type)
           SELECT s.sighting_id, s.media, s.media_type
           FROM sighting s
           WHERE s.media IS NOT NULL AND s.media != ''
             AND s.media_type IN ('image', 'video')
             AND NOT EXISTS (SELECT 1 FROM sighting_media m WHERE m.sighting_id = s.sighting_id)"""
    )


def migrate_db(db=None):
    """Apply non-destructive, idempotent schema updates to an existing SQLite database."""
    conn = db or get_db()
    has_cases = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='missing_person_case'"
    ).fetchone()
    if not has_cases:
        return []

    changes = []
    existing_cols = {
        row["name"]
        for row in conn.execute("PRAGMA table_info(missing_person_case)").fetchall()
    }
    for col_name, col_type in MISSING_PERSON_CASE_COLUMNS:
        if col_name not in existing_cols:
            conn.execute(f"ALTER TABLE missing_person_case ADD COLUMN {col_name} {col_type}")
            changes.append(f"Added missing_person_case.{col_name}")

    has_case_photo = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='case_photo'"
    ).fetchone()
    if not has_case_photo:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS case_photo (
                photo_id   INTEGER PRIMARY KEY AUTOINCREMENT,
                case_id    INTEGER NOT NULL REFERENCES missing_person_case(case_id) ON DELETE CASCADE,
                filename   TEXT NOT NULL,
                is_primary INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )"""
        )
        changes.append("Created table case_photo")
    conn.execute(
        """INSERT INTO case_photo (case_id, filename, is_primary)
           SELECT c.case_id, c.photo, 1
           FROM missing_person_case c
           WHERE c.photo IS NOT NULL AND c.photo != ''
             AND NOT EXISTS (SELECT 1 FROM case_photo p WHERE p.case_id = c.case_id)"""
    )

    _migrate_sighting_table(conn, changes)

    has_users = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='users'"
    ).fetchone()
    if has_users:
        user_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(users)").fetchall()
        }
        if "notify_email" not in user_cols:
            conn.execute("ALTER TABLE users ADD COLUMN notify_email INTEGER NOT NULL DEFAULT 1")
            changes.append("Added users.notify_email")

    has_match_alert = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='match_alert'"
    ).fetchone()
    if has_match_alert:
        alert_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(match_alert)").fetchall()
        }
        added_notified_at = "notified_at" not in alert_cols
        added_created_at = "created_at" not in alert_cols
        for col_name, col_type in MATCH_ALERT_COLUMNS:
            if col_name not in alert_cols:
                conn.execute(f"ALTER TABLE match_alert ADD COLUMN {col_name} {col_type}")
                changes.append(f"Added match_alert.{col_name}")
        if added_notified_at:
            conn.execute("UPDATE match_alert SET notified_at = datetime('now') WHERE notified_at IS NULL")
        if added_created_at:
            conn.execute("UPDATE match_alert SET created_at = datetime('now') WHERE created_at IS NULL")

    has_case_face = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='case_face'"
    ).fetchone()
    if not has_case_face:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS case_face (
                face_id      INTEGER PRIMARY KEY AUTOINCREMENT,
                case_id      INTEGER NOT NULL REFERENCES missing_person_case(case_id) ON DELETE CASCADE,
                source_photo TEXT,
                embedding    BLOB NOT NULL,
                created_at   TEXT DEFAULT CURRENT_TIMESTAMP
            )"""
        )
        changes.append("Created table case_face")

    has_sighting_face = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='sighting_face'"
    ).fetchone()
    if not has_sighting_face:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS sighting_face (
                face_id        INTEGER PRIMARY KEY AUTOINCREMENT,
                sighting_id    INTEGER NOT NULL REFERENCES sighting(sighting_id) ON DELETE CASCADE,
                embedding      BLOB NOT NULL,
                box            TEXT,
                frame_time_sec REAL,
                source_media   TEXT
            )"""
        )
        changes.append("Created table sighting_face")
    else:
        sf_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(sighting_face)").fetchall()
        }
        if "source_media" not in sf_cols:
            conn.execute("ALTER TABLE sighting_face ADD COLUMN source_media TEXT")
            changes.append("Added sighting_face.source_media")

    if has_match_alert:
        dedup_cur = conn.execute(
            """DELETE FROM match_alert
               WHERE match_id NOT IN (
                   SELECT m1.match_id
                   FROM match_alert m1
                   WHERE NOT EXISTS (
                       SELECT 1 FROM match_alert m2
                       WHERE m2.case_id = m1.case_id
                         AND m2.sighting_id = m1.sighting_id
                         AND (
                             (m2.verification_status != 'pending') > (m1.verification_status != 'pending')
                             OR (
                                 (m2.verification_status != 'pending') = (m1.verification_status != 'pending')
                                 AND (
                                     m2.similarity_score > m1.similarity_score
                                     OR (m2.similarity_score = m1.similarity_score AND m2.match_id < m1.match_id)
                                 )
                             )
                         )
                   )
               )"""
        )
        if dedup_cur.rowcount:
            changes.append(f"Removed {dedup_cur.rowcount} duplicate match_alert row(s)")

        has_ux = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='index' AND name='ux_match_case_sighting'"
        ).fetchone()
        if not has_ux:
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS ux_match_case_sighting ON match_alert(case_id, sighting_id)"
            )
            changes.append("Created unique index ux_match_case_sighting")

    has_match_segment = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='match_segment'"
    ).fetchone()
    if not has_match_segment:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS match_segment (
                segment_id     INTEGER PRIMARY KEY AUTOINCREMENT,
                match_id       INTEGER NOT NULL REFERENCES match_alert(match_id) ON DELETE CASCADE,
                start_sec      REAL NOT NULL,
                end_sec        REAL NOT NULL,
                frame_count    INTEGER NOT NULL,
                best_score     REAL NOT NULL,
                best_sec       REAL NOT NULL,
                evidence_image TEXT,
                strength       TEXT NOT NULL CHECK (strength IN ('strong', 'likely', 'weak'))
            )"""
        )
        changes.append("Created table match_segment")

    conn.commit()
    return changes


@click.command("init-db")
@with_appcontext
def init_db_command():
    """Create all tables (WARNING: drops existing ones)."""
    schema = os.path.join(os.path.dirname(__file__), "schema.sql")
    with open(schema) as f:
        get_db().executescript(f.read())
    click.echo("Database initialised.")


@click.command("migrate")
@with_appcontext
def migrate_command():
    """Apply idempotent schema migrations to the existing database."""
    changes = migrate_db()
    if changes:
        for item in changes:
            click.echo(item)
    else:
        click.echo("Database already up to date.")


@click.command("migrate-db")
@with_appcontext
def migrate_db_command():
    """Apply non-destructive schema migrations to the existing database."""
    changes = migrate_db()
    click.echo("Database migrated." if changes else "Database already up to date.")


@click.command("make-admin")
@with_appcontext
@click.argument("email")
def make_admin_command(email):
    """Promote a registered user to admin (self-registration only gives 'public')."""
    db = get_db()
    cur = db.execute("UPDATE users SET role='admin' WHERE email=?", (email,))
    db.commit()
    click.echo("Done." if cur.rowcount else "No user with that email.")


@click.command("reindex-faces")
@with_appcontext
def reindex_faces_command():
    """Rebuild case_face and face_data embeddings for all active cases."""
    from . import matching
    db = get_db()
    rows = db.execute(
        "SELECT case_id FROM missing_person_case WHERE status='approved' ORDER BY case_id"
    ).fetchall()
    succeeded = 0
    failed = 0
    total_faces = 0
    for row in rows:
        n_faces = matching.index_case(db, row["case_id"])
        if n_faces:
            succeeded += 1
            total_faces += n_faces
        else:
            failed += 1
    click.echo(
        f"Reindexed {len(rows)} active case(s): {succeeded} succeeded, {failed} failed ({total_faces} face(s))."
    )


def nominatim_search(query, countrycodes=None):
    """Query OpenStreetMap Nominatim for a single place name. Returns (lat, lng) or None."""
    params = {"format": "json", "limit": 1, "q": query}
    if countrycodes:
        params["countrycodes"] = countrycodes
    url = "https://nominatim.openstreetmap.org/search?" + urllib.parse.urlencode(params)
    contact = os.environ.get("GEOCODER_CONTACT", "unknown")
    req = urllib.request.Request(
        url,
        headers={"User-Agent": f"MissingPersonProject/1.0 ({contact})"},
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if not data:
        return None
    return float(data[0]["lat"]), float(data[0]["lon"])


def geocode_missing_cases(db, search_fn=None, sleep_fn=None, delay=1.0):
    """Geocode unresolved cases that have location text but no coordinates.
    Returns (found, not_found, errors)."""
    search = search_fn or nominatim_search
    sleeper = sleep_fn or time.sleep
    countrycodes = os.environ.get("GEOCODER_COUNTRY", "").strip() or None

    rows = db.execute(
        """SELECT case_id, last_known_location
           FROM missing_person_case
           WHERE status IN ('approved', 'pending')
             AND last_known_location IS NOT NULL
             AND TRIM(last_known_location) != ''
             AND latitude IS NULL
           ORDER BY case_id"""
    ).fetchall()

    found = 0
    not_found = 0
    errors = 0
    for idx, row in enumerate(rows):
        if idx > 0 and delay > 0:
            sleeper(delay)
        try:
            coords = search(row["last_known_location"], countrycodes=countrycodes)
        except Exception:
            errors += 1
            continue
        if not coords:
            not_found += 1
            continue
        lat, lng = float(coords[0]), float(coords[1])
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lng <= 180.0):
            errors += 1
            continue
        db.execute(
            """UPDATE missing_person_case
               SET latitude=?, longitude=?, geocoded=1, location_precision='approx'
               WHERE case_id=?""",
            (lat, lng, row["case_id"]),
        )
        db.commit()
        found += 1
    return found, not_found, errors


@click.command("geocode-cases")
@with_appcontext
def geocode_cases_command():
    """Geocode unresolved cases missing map coordinates via Nominatim."""
    found, not_found, errors = geocode_missing_cases(get_db())
    click.echo(f"Geocoded cases: {found} found, {not_found} not found, {errors} errors.")


@click.command("test-email")
@click.argument("email")
@with_appcontext
def test_email_command(email):
    """Send a test email to EMAIL using configured SMTP settings."""
    from . import notify
    try:
        msg = notify.build_test_email(email)
        status = notify.send_email(msg)
        if status == "disabled":
            click.echo("Email is not configured on this server (SMTP settings missing).")
        else:
            click.echo(f"Test email sent to {email}.")
    except Exception as exc:
        click.echo(f"Failed to send test email: {exc}")


def init_app(app):
    app.teardown_appcontext(close_db)
    app.cli.add_command(init_db_command)
    app.cli.add_command(migrate_command)
    app.cli.add_command(migrate_db_command)
    app.cli.add_command(test_email_command)
    app.cli.add_command(make_admin_command)
    app.cli.add_command(reindex_faces_command)
    app.cli.add_command(geocode_cases_command)
