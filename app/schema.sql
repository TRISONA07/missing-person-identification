DROP TABLE IF EXISTS match_segment;
DROP TABLE IF EXISTS match_alert;
DROP TABLE IF EXISTS sighting_face;
DROP TABLE IF EXISTS case_face;
DROP TABLE IF EXISTS face_data;
DROP TABLE IF EXISTS sighting_detail;
DROP TABLE IF EXISTS sighting_media;
DROP TABLE IF EXISTS sighting;
DROP TABLE IF EXISTS case_photo;
DROP TABLE IF EXISTS missing_person_case;
DROP TABLE IF EXISTS users;

CREATE TABLE users (
    user_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    name          TEXT NOT NULL,
    email         TEXT NOT NULL UNIQUE,
    phone         TEXT,
    password_hash TEXT NOT NULL,
    role          TEXT NOT NULL DEFAULT 'public'
                  CHECK (role IN ('public', 'authorized', 'admin')),
    notify_email  INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE missing_person_case (
    case_id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    name                       TEXT NOT NULL,
    age                        INTEGER,
    gender                     TEXT,
    height                     TEXT,
    body_type                  TEXT,
    skin_tone                  TEXT,
    distinguishing_marks       TEXT,
    other_identifying_features TEXT,
    clothing_type              TEXT,
    top_color                  TEXT,
    bottom_color               TEXT,
    footwear                   TEXT,
    accessories                TEXT,
    last_seen_datetime         TEXT,
    last_known_location        TEXT,
    circumstances              TEXT,
    belongings                 TEXT,
    other_details              TEXT,
    additional_notes           TEXT,
    reporter_name              TEXT,
    reporter_phone             TEXT,
    reporter_relationship      TEXT,
    photo                      TEXT NOT NULL,
    status                     TEXT NOT NULL DEFAULT 'pending'
                               CHECK (status IN ('pending', 'approved', 'rejected', 'resolved')),
    consent_confirmed          INTEGER NOT NULL DEFAULT 0,
    latitude                   REAL,
    longitude                  REAL,
    location_precision         TEXT NOT NULL DEFAULT 'exact'
                               CHECK (location_precision IN ('exact', 'approx')),
    geocoded                   INTEGER NOT NULL DEFAULT 0,
    index_status               TEXT NOT NULL DEFAULT 'done'
                               CHECK (index_status IN ('queued', 'indexing', 'done', 'no_face', 'failed')),
    edit_count                 INTEGER NOT NULL DEFAULT 0,
    edited_at                  TEXT,
    last_recheck_at            TEXT,
    reported_by                INTEGER NOT NULL REFERENCES users(user_id),
    created_at                 TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE case_photo (
    photo_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id    INTEGER NOT NULL REFERENCES missing_person_case(case_id) ON DELETE CASCADE,
    filename   TEXT NOT NULL,
    is_primary INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE sighting (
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
    processing_status    TEXT NOT NULL DEFAULT 'done'
                         CHECK (processing_status IN ('queued', 'processing', 'done', 'failed')),
    processing_note      TEXT,
    created_at           TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE sighting_media (
    media_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    sighting_id INTEGER NOT NULL REFERENCES sighting(sighting_id) ON DELETE CASCADE,
    media       TEXT NOT NULL,
    media_type  TEXT NOT NULL CHECK (media_type IN ('image', 'video')),
    created_at  TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE sighting_detail (
    detail_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    sighting_id INTEGER NOT NULL REFERENCES sighting(sighting_id) ON DELETE CASCADE,
    label       TEXT NOT NULL,
    value       TEXT NOT NULL
);

CREATE TABLE face_data (
    face_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id        INTEGER NOT NULL UNIQUE REFERENCES missing_person_case(case_id),
    face_embedding BLOB NOT NULL
);

CREATE TABLE case_face (
    face_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id      INTEGER NOT NULL REFERENCES missing_person_case(case_id) ON DELETE CASCADE,
    source_photo TEXT,
    embedding    BLOB NOT NULL,
    created_at   TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE sighting_face (
    face_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    sighting_id    INTEGER NOT NULL REFERENCES sighting(sighting_id) ON DELETE CASCADE,
    embedding      BLOB NOT NULL,
    box            TEXT,
    frame_time_sec REAL,
    source_media   TEXT
);

CREATE TABLE match_alert (
    match_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id             INTEGER NOT NULL REFERENCES missing_person_case(case_id),
    sighting_id         INTEGER NOT NULL REFERENCES sighting(sighting_id),
    similarity_score    REAL NOT NULL,
    frame_path          TEXT,
    frame_time_sec      REAL,
    verification_status TEXT NOT NULL DEFAULT 'pending'
                        CHECK (verification_status IN ('pending', 'confirmed', 'rejected')),
    verified_by         INTEGER REFERENCES users(user_id),
    notified            INTEGER NOT NULL DEFAULT 0,
    from_recheck        INTEGER NOT NULL DEFAULT 0,
    support_frames      INTEGER,
    first_seen_sec      REAL,
    last_seen_sec       REAL,
    rematch_count       INTEGER NOT NULL DEFAULT 0,
    last_rematch_at     TEXT,
    previous_score      REAL,
    rematch_status      TEXT NOT NULL DEFAULT 'idle',
    rematch_note        TEXT,
    notified_at         TEXT,
    notify_attempts     INTEGER NOT NULL DEFAULT 0,
    notify_error        TEXT,
    created_at          TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE match_segment (
    segment_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    match_id       INTEGER NOT NULL REFERENCES match_alert(match_id) ON DELETE CASCADE,
    start_sec      REAL NOT NULL,
    end_sec        REAL NOT NULL,
    frame_count    INTEGER NOT NULL,
    best_score     REAL NOT NULL,
    best_sec       REAL NOT NULL,
    evidence_image TEXT,
    strength       TEXT NOT NULL CHECK (strength IN ('strong', 'likely', 'weak'))
);

CREATE UNIQUE INDEX IF NOT EXISTS ux_match_case_sighting ON match_alert(case_id, sighting_id);