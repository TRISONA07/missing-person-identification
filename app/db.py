"""SQLite connection handling and CLI commands."""
import os
import sqlite3

import click
from flask.cli import with_appcontext
from flask import current_app, g


def get_db():
    """One connection per request, stored on Flask's `g`."""
    if "db" not in g:
        g.db = sqlite3.connect(current_app.config["DATABASE"])
        g.db.row_factory = sqlite3.Row  # rows behave like dicts
        g.db.execute("PRAGMA foreign_keys = ON")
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
]

SIGHTING_COLUMNS = [
    ("clothing_description", "TEXT"),
    ("appearance_details", "TEXT"),
    ("activities_observed", "TEXT"),
    ("description", "TEXT"),
    ("contact_name", "TEXT"),
    ("contact_phone", "TEXT"),
]


def _migrate_sighting_table(conn):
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
                description          TEXT,
                contact_name         TEXT,
                contact_phone        TEXT,
                created_at           TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )"""
        )
        common = [
            "sighting_id", "media", "media_type", "location", "date_time",
            "submitted_by", "case_id", "description", "contact_phone", "created_at",
        ]
        copy_cols = [c for c in common if c in existing_cols]
        for extra in ("clothing_description", "appearance_details", "contact_name"):
            if extra in existing_cols:
                copy_cols.append(extra)
        col_list = ", ".join(copy_cols)
        conn.execute(f"INSERT INTO sighting_migrated ({col_list}) SELECT {col_list} FROM sighting")
        conn.execute("DROP TABLE sighting")
        conn.execute("ALTER TABLE sighting_migrated RENAME TO sighting")
        conn.execute("PRAGMA foreign_keys = ON")
    else:
        for col_name, col_type in SIGHTING_COLUMNS:
            if col_name not in existing_cols:
                conn.execute(f"ALTER TABLE sighting ADD COLUMN {col_name} {col_type}")

    conn.execute(
        """CREATE TABLE IF NOT EXISTS sighting_media (
            media_id    INTEGER PRIMARY KEY AUTOINCREMENT,
            sighting_id INTEGER NOT NULL REFERENCES sighting(sighting_id) ON DELETE CASCADE,
            media       TEXT NOT NULL,
            media_type  TEXT NOT NULL CHECK (media_type IN ('image', 'video')),
            created_at  TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )"""
    )
    conn.execute(
        """INSERT INTO sighting_media (sighting_id, media, media_type)
           SELECT s.sighting_id, s.media, s.media_type
           FROM sighting s
           WHERE s.media IS NOT NULL AND s.media != ''
             AND s.media_type IN ('image', 'video')
             AND NOT EXISTS (SELECT 1 FROM sighting_media m WHERE m.sighting_id = s.sighting_id)"""
    )


def migrate_db(db=None):
    """Apply non-destructive schema updates to an existing SQLite database."""
    conn = db or get_db()
    has_cases = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='missing_person_case'"
    ).fetchone()
    if not has_cases:
        return

    existing_cols = {
        row["name"]
        for row in conn.execute("PRAGMA table_info(missing_person_case)").fetchall()
    }
    for col_name, col_type in MISSING_PERSON_CASE_COLUMNS:
        if col_name not in existing_cols:
            conn.execute(f"ALTER TABLE missing_person_case ADD COLUMN {col_name} {col_type}")

    conn.execute(
        """CREATE TABLE IF NOT EXISTS case_photo (
            photo_id   INTEGER PRIMARY KEY AUTOINCREMENT,
            case_id    INTEGER NOT NULL REFERENCES missing_person_case(case_id) ON DELETE CASCADE,
            filename   TEXT NOT NULL,
            is_primary INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )"""
    )
    conn.execute(
        """INSERT INTO case_photo (case_id, filename, is_primary)
           SELECT c.case_id, c.photo, 1
           FROM missing_person_case c
           WHERE c.photo IS NOT NULL AND c.photo != ''
             AND NOT EXISTS (SELECT 1 FROM case_photo p WHERE p.case_id = c.case_id)"""
    )
    _migrate_sighting_table(conn)
    conn.commit()


@click.command("init-db")
@with_appcontext
def init_db_command():
    """Create all tables (WARNING: drops existing ones)."""
    schema = os.path.join(os.path.dirname(__file__), "schema.sql")
    with open(schema) as f:
        get_db().executescript(f.read())
    click.echo("Database initialised.")


@click.command("migrate-db")
@with_appcontext
def migrate_db_command():
    """Apply non-destructive schema migrations to the existing database."""
    migrate_db()
    click.echo("Database migrated.")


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
    """Recompute float32 face embeddings for all active cases."""
    from . import matching
    db = get_db()
    rows = db.execute(
        "SELECT case_id FROM missing_person_case WHERE status='approved' ORDER BY case_id"
    ).fetchall()
    succeeded = 0
    failed = 0
    for row in rows:
        if matching.index_case(db, row["case_id"]):
            succeeded += 1
        else:
            failed += 1
    click.echo(f"Reindexed {len(rows)} active case(s): {succeeded} succeeded, {failed} failed.")


def init_app(app):
    app.teardown_appcontext(close_db)
    app.cli.add_command(init_db_command)
    app.cli.add_command(migrate_db_command)
    app.cli.add_command(make_admin_command)
    app.cli.add_command(reindex_faces_command)
