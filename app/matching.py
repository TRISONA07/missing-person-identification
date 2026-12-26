"""Glue between the face module and the database."""
import json
import math
import os
import threading
import traceback

import cv2
import numpy as np
from flask import current_app

from . import face
from .db import open_db

BG_SEMAPHORE = threading.Semaphore(1)


def _path(filename):
    return os.path.join(current_app.config["UPLOAD_DIR"], filename)


def _case_photos(db, case_id):
    """Return ordered list of photo filenames for a case."""
    rows = db.execute(
        "SELECT filename FROM case_photo WHERE case_id=? ORDER BY is_primary DESC, photo_id ASC",
        (case_id,),
    ).fetchall()
    photos = [r["filename"] for r in rows if r["filename"]]
    case_row = db.execute(
        "SELECT photo FROM missing_person_case WHERE case_id=?", (case_id,)
    ).fetchone()
    if case_row and case_row["photo"] and case_row["photo"] not in photos:
        photos.insert(0, case_row["photo"])
    return photos


def index_case(db, case_id):
    """Index every photo of a case into case_face (and the first into face_data).
    Returns the number of faces indexed."""
    db.execute("DELETE FROM case_face WHERE case_id=?", (case_id,))
    indexed = 0
    first_emb = None
    for filename in _case_photos(db, case_id):
        _img, faces = face.analyze(_path(filename))
        if not faces:
            continue
        emb = faces[0][1]
        blob = face.to_bytes(emb)
        db.execute(
            "INSERT INTO case_face (case_id, source_photo, embedding) VALUES (?, ?, ?)",
            (case_id, filename, blob),
        )
        if first_emb is None:
            first_emb = blob
        indexed += 1

    if first_emb is not None:
        db.execute(
            """INSERT INTO face_data (case_id, face_embedding) VALUES (?, ?)
               ON CONFLICT(case_id) DO UPDATE SET face_embedding=excluded.face_embedding""",
            (case_id, first_emb),
        )
    else:
        db.execute("DELETE FROM face_data WHERE case_id=?", (case_id,))
    db.commit()
    return indexed


def _sighting_media(db, sighting_id, media_type):
    """Return list of filenames of a given media_type ('image' or 'video') for a sighting."""
    rows = db.execute(
        "SELECT media FROM sighting_media WHERE sighting_id=? AND media_type=? ORDER BY media_id ASC",
        (sighting_id, media_type),
    ).fetchall()
    files = [r["media"] for r in rows if r["media"]]
    if not files:
        s = db.execute(
            "SELECT media, media_type FROM sighting WHERE sighting_id=?", (sighting_id,)
        ).fetchone()
        if s and s["media"] and s["media_type"] == media_type:
            files.append(s["media"])
    return files


def _active_case_embeddings(db, only_case_id=None):
    rows = db.execute(
        """SELECT cf.case_id, cf.embedding FROM case_face cf
           JOIN missing_person_case c ON c.case_id = cf.case_id
           WHERE c.status = 'approved' AND (? IS NULL OR cf.case_id = ?)
           ORDER BY cf.face_id ASC""",
        (only_case_id, only_case_id),
    ).fetchall()
    grouped = {}
    for r in rows:
        grouped.setdefault(r["case_id"], []).append(face.from_bytes(r["embedding"]))

    legacy_rows = db.execute(
        """SELECT f.case_id, f.face_embedding FROM face_data f
           JOIN missing_person_case c ON c.case_id = f.case_id
           WHERE c.status = 'approved' AND (? IS NULL OR f.case_id = ?)""",
        (only_case_id, only_case_id),
    ).fetchall()
    for r in legacy_rows:
        if r["case_id"] not in grouped:
            grouped[r["case_id"]] = [face.from_bytes(r["face_embedding"])]

    return list(grouped.items())


def _get_or_cache_sighting_faces(db, sighting_id):
    """Return [(source_filename, img_or_None, [(box, emb), ...]), ...] for an image sighting.
    Uses cached sighting_face rows when available; otherwise analyzes once and stores them."""
    image_files = _sighting_media(db, sighting_id, "image")
    if not image_files:
        return []

    cached_rows = db.execute(
        """SELECT embedding, box, source_media
           FROM sighting_face
           WHERE sighting_id=? AND frame_time_sec IS NULL
           ORDER BY face_id ASC""",
        (sighting_id,),
    ).fetchall()

    if cached_rows:
        by_file = {}
        fallback_file = image_files[0]
        for r in cached_rows:
            fname = r["source_media"] or fallback_file
            box = tuple(json.loads(r["box"])) if r["box"] else (0, 0, 0, 0)
            emb = face.from_bytes(r["embedding"])
            by_file.setdefault(fname, []).append((box, emb))
        return [(fname, None, faces) for fname, faces in by_file.items()]

    groups = []
    inserted = False
    for fname in image_files:
        img, faces = face.analyze(_path(fname))
        if img is not None and faces:
            groups.append((fname, img, faces))
            for box, emb in faces:
                db.execute(
                    """INSERT INTO sighting_face (sighting_id, embedding, box, frame_time_sec, source_media)
                       VALUES (?, ?, ?, NULL, ?)""",
                    (sighting_id, face.to_bytes(emb), json.dumps([int(v) for v in box]), fname),
                )
                inserted = True
    if inserted:
        db.commit()
    return groups


def _save_match_alert(
    db,
    case_id,
    sighting_id,
    best,
    img,
    faces,
    scores,
    best_idx,
    frame_time_sec=None,
    from_recheck=0,
    source_filename=None,
):
    cur = db.execute(
        """INSERT OR IGNORE INTO match_alert
           (case_id, sighting_id, similarity_score, frame_time_sec, from_recheck)
           VALUES (?,?,?,?,?)""",
        (case_id, sighting_id, best, frame_time_sec, int(bool(from_recheck))),
    )
    if cur.rowcount != 1:
        return None

    match_id = cur.lastrowid
    if img is None and source_filename:
        img = face.read_image(_path(source_filename))

    if img is not None:
        evidence = img.copy()
        for j, (box, _) in enumerate(faces):
            if box is None:
                continue
            if j == best_idx:
                face.draw_box(evidence, box, f"MATCH {best:.2f}", (0, 200, 0))
            else:
                face.draw_box(evidence, box, f"{scores[j]:.2f}", (160, 160, 160))
        name = f"match_{match_id}.jpg"
        cv2.imwrite(_path(name), evidence)
        db.execute("UPDATE match_alert SET frame_path=? WHERE match_id=?", (name, match_id))
    return match_id


def match_image_sighting(db, sighting_id, only_case_id=None, from_recheck=0):
    """Compare every face in a sighting image with active cases.
    Caches detected sighting faces in sighting_face so re-checks never re-run detection.
    Returns how many new alerts were created."""
    groups = _get_or_cache_sighting_faces(db, sighting_id)
    if not groups:
        return 0

    threshold = current_app.config["FACE_THRESHOLD"]
    cases = _active_case_embeddings(db, only_case_id=only_case_id)
    found = 0
    for case_id, ref_list in cases:
        best_overall = None
        for ref in ref_list:
            for fname, img, faces in groups:
                scores = [face.cosine(ref, emb) for _, emb in faces]
                i = int(np.argmax(scores))
                best = scores[i]
                if best_overall is None or best > best_overall[0]:
                    best_overall = (best, fname, img, faces, scores, i)

        if best_overall is None or best_overall[0] < threshold:
            continue

        best, fname, img, faces, scores, i = best_overall
        mid = _save_match_alert(
            db, case_id, sighting_id, best, img, faces, scores, i,
            from_recheck=from_recheck, source_filename=fname,
        )
        if mid is not None:
            found += 1

    if found:
        db.commit()
    return found


def match_video_sighting(db, sighting_id, max_frames=120, only_case_id=None, from_recheck=0):
    """Sample ~1 frame per second of the video (first max_frames samples), run
    face.analyze_array on each sampled frame, and compare every face with every active
    case's stored embedding. Keep only the BEST scoring frame per case. For each case
    with best score >= FACE_THRESHOLD: insert one match_alert, save an evidence image
    match_<id>.jpg for that frame, set frame_path and frame_time_sec. Returns alerts created."""
    video_files = _sighting_media(db, sighting_id, "video")
    if not video_files:
        return 0

    cases = _active_case_embeddings(db, only_case_id=only_case_id)
    if not cases:
        return 0

    threshold = current_app.config["FACE_THRESHOLD"]
    best_by_case = {}

    for fname in video_files:
        cap = cv2.VideoCapture(_path(fname))
        if not cap.isOpened():
            cap.release()
            continue
        try:
            raw_fps = cap.get(cv2.CAP_PROP_FPS)
            fps = raw_fps if raw_fps and not math.isnan(raw_fps) and raw_fps > 0 else 25.0
            step = max(1, round(fps))
            frame_idx = 0
            sampled = 0
            while sampled < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_idx % step == 0:
                    sampled += 1
                    img, faces = face.analyze_array(frame)
                    if img is not None and faces:
                        t_sec = round(frame_idx / fps, 2)
                        for case_id, ref_list in cases:
                            for ref in ref_list:
                                scores = [face.cosine(ref, emb) for _, emb in faces]
                                i = int(np.argmax(scores))
                                best = scores[i]
                                prev = best_by_case.get(case_id)
                                if prev is None or best > prev[0]:
                                    best_by_case[case_id] = (best, img, faces, scores, i, t_sec)
                frame_idx += 1
        finally:
            cap.release()

    found = 0
    for case_id, (best, img, faces, scores, i, t_sec) in best_by_case.items():
        if best < threshold:
            continue
        mid = _save_match_alert(
            db, case_id, sighting_id, best, img, faces, scores, i,
            frame_time_sec=t_sec, from_recheck=from_recheck,
        )
        if mid is not None:
            found += 1

    if found:
        db.commit()
    return found


def recheck_sightings(db, case_id):
    """After a case is published, check up to 200 recent IMAGE sightings (within
    SIGHTING_LOOKBACK_DAYS) against it using cached sighting_face embeddings.
    Videos are skipped. Returns how many alerts were created."""
    days = int(current_app.config.get("SIGHTING_LOOKBACK_DAYS", 90))
    rows = db.execute(
        """SELECT DISTINCT s.sighting_id
           FROM sighting s
           LEFT JOIN sighting_media m ON m.sighting_id = s.sighting_id
           WHERE s.created_at >= datetime('now', ?)
             AND (s.media_type = 'image' OR m.media_type = 'image')
           ORDER BY s.sighting_id DESC
           LIMIT 200""",
        (f"-{days} days",),
    ).fetchall()
    total = 0
    for r in rows:
        total += match_image_sighting(
            db, r["sighting_id"], only_case_id=case_id, from_recheck=1
        )
    return total


def run_case_indexing(app, case_id):
    """Background worker: index case photos and re-check recent image sightings."""
    with BG_SEMAPHORE:
        with app.app_context():
            db = open_db()
            try:
                db.execute(
                    "UPDATE missing_person_case SET index_status='indexing' WHERE case_id=?",
                    (case_id,),
                )
                db.commit()
                n_faces = index_case(db, case_id)
                if n_faces > 0:
                    recheck_sightings(db, case_id)
                    new_status = "done"
                else:
                    new_status = "no_face"
                db.execute(
                    "UPDATE missing_person_case SET index_status=? WHERE case_id=?",
                    (new_status, case_id),
                )
                db.commit()
            except Exception:
                traceback.print_exc()
                try:
                    db.execute(
                        "UPDATE missing_person_case SET index_status='failed' WHERE case_id=?",
                        (case_id,),
                    )
                    db.commit()
                except Exception:
                    traceback.print_exc()
            finally:
                db.close()


def run_video_matching(app, sighting_id):
    """Background worker: sample video frames and match against active cases."""
    with BG_SEMAPHORE:
        with app.app_context():
            db = open_db()
            try:
                db.execute(
                    "UPDATE sighting SET processing_status='processing' WHERE sighting_id=?",
                    (sighting_id,),
                )
                db.commit()
                match_video_sighting(db, sighting_id)
                db.execute(
                    "UPDATE sighting SET processing_status='done' WHERE sighting_id=?",
                    (sighting_id,),
                )
                db.commit()
            except Exception as exc:
                traceback.print_exc()
                try:
                    db.execute(
                        "UPDATE sighting SET processing_status='failed', processing_note=? WHERE sighting_id=?",
                        (str(exc)[:300], sighting_id),
                    )
                    db.commit()
                except Exception:
                    traceback.print_exc()
            finally:
                db.close()
