"""Glue between the face module and the database."""
import math
import os

import cv2
import numpy as np
from flask import current_app

from . import face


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
    """Try case photos in order and store the first face embedding found. True if found."""
    for filename in _case_photos(db, case_id):
        emb = face.embed_best(_path(filename))
        if emb is not None:
            db.execute(
                """INSERT INTO face_data (case_id, face_embedding) VALUES (?, ?)
                   ON CONFLICT(case_id) DO UPDATE SET face_embedding=excluded.face_embedding""",
                (case_id, face.to_bytes(emb)),
            )
            db.commit()
            return True
    return False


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
        """SELECT f.case_id, f.face_embedding FROM face_data f
           JOIN missing_person_case c ON c.case_id = f.case_id
           WHERE c.status = 'approved' AND (? IS NULL OR f.case_id = ?)""",
        (only_case_id, only_case_id),
    ).fetchall()
    return [(r["case_id"], face.from_bytes(r["face_embedding"])) for r in rows]


def _save_match_alert(db, case_id, sighting_id, best, img, faces, scores, best_idx, frame_time_sec=None):
    cur = db.execute(
        """INSERT INTO match_alert (case_id, sighting_id, similarity_score, frame_time_sec)
           VALUES (?,?,?,?)""",
        (case_id, sighting_id, best, frame_time_sec),
    )
    match_id = cur.lastrowid
    evidence = img.copy()
    for j, (box, _) in enumerate(faces):
        if j == best_idx:
            face.draw_box(evidence, box, f"MATCH {best:.2f}", (0, 200, 0))
        else:
            face.draw_box(evidence, box, f"{scores[j]:.2f}", (160, 160, 160))
    name = f"match_{match_id}.jpg"
    cv2.imwrite(_path(name), evidence)
    db.execute("UPDATE match_alert SET frame_path=? WHERE match_id=?", (name, match_id))
    return match_id


def match_image_sighting(db, sighting_id, only_case_id=None):
    """Compare every face in a sighting image with active cases.
    For each match above the threshold: create a pending match_alert and save an
    evidence image with the matched face boxed. Returns how many alerts were created."""
    image_files = _sighting_media(db, sighting_id, "image")
    if not image_files:
        return 0

    analyzed = []
    for fname in image_files:
        img, faces = face.analyze(_path(fname))
        if img is not None and faces:
            analyzed.append((img, faces))
    if not analyzed:
        return 0

    threshold = current_app.config["FACE_THRESHOLD"]
    cases = _active_case_embeddings(db, only_case_id=only_case_id)
    found = 0
    for case_id, ref in cases:
        best_overall = None
        for img, faces in analyzed:
            scores = [face.cosine(ref, emb) for _, emb in faces]
            i = int(np.argmax(scores))
            best = scores[i]
            if best_overall is None or best > best_overall[0]:
                best_overall = (best, img, faces, scores, i)

        if best_overall is None or best_overall[0] < threshold:
            continue

        best, img, faces, scores, i = best_overall
        _save_match_alert(db, case_id, sighting_id, best, img, faces, scores, i)
        found += 1

    if found:
        db.commit()
    return found


def match_video_sighting(db, sighting_id, max_frames=120):
    """Sample ~1 frame per second of the video (first max_frames samples), run
    face.analyze_array on each sampled frame, and compare every face with every active
    case's stored embedding. Keep only the BEST scoring frame per case. For each case
    with best score >= FACE_THRESHOLD: insert one match_alert, save an evidence image
    match_<id>.jpg for that frame, set frame_path and frame_time_sec (seconds into
    the video). Return the number of alerts created."""
    video_files = _sighting_media(db, sighting_id, "video")
    if not video_files:
        return 0

    cases = _active_case_embeddings(db)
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
                        for case_id, ref in cases:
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
        _save_match_alert(db, case_id, sighting_id, best, img, faces, scores, i, frame_time_sec=t_sec)
        found += 1

    if found:
        db.commit()
    return found


def recheck_sightings(db, case_id):
    """After a case is published, check earlier image sightings against it.
    Returns how many alerts were created."""
    rows = db.execute(
        """SELECT DISTINCT s.sighting_id
           FROM sighting s
           LEFT JOIN sighting_media m ON m.sighting_id = s.sighting_id
           WHERE s.media_type = 'image' OR m.media_type = 'image'"""
    ).fetchall()
    total = 0
    for r in rows:
        total += match_image_sighting(db, r["sighting_id"], only_case_id=case_id)
    return total
