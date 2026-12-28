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


def _unpack_face(face_item):
    """Return (box, embedding, det_score_or_None) from a 2- or 3-tuple face entry."""
    if len(face_item) >= 3:
        return face_item[0], face_item[1], float(face_item[2])
    return face_item[0], face_item[1], None


def _face_sharpness(img, box):
    """Return Laplacian variance of the grayscale face crop."""
    if img is None or box is None:
        return 0.0
    h_img, w_img = img.shape[:2]
    x, y, w, h = (int(v) for v in box)
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(w_img, x + max(0, w))
    y2 = min(h_img, y + max(0, h))
    if x2 <= x1 or y2 <= y1:
        return 0.0
    crop = img[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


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
    support_frames=None,
    first_seen_sec=None,
    last_seen_sec=None,
):
    cur = db.execute(
        """INSERT OR IGNORE INTO match_alert
           (case_id, sighting_id, similarity_score, frame_time_sec, from_recheck,
            support_frames, first_seen_sec, last_seen_sec)
           VALUES (?,?,?,?,?,?,?,?)""",
        (
            case_id,
            sighting_id,
            best,
            frame_time_sec,
            int(bool(from_recheck)),
            support_frames,
            first_seen_sec,
            last_seen_sec,
        ),
    )
    if cur.rowcount != 1:
        return None

    match_id = cur.lastrowid
    if img is None and source_filename:
        img = face.read_image(_path(source_filename))

    if img is not None:
        evidence = img.copy()
        for j, face_item in enumerate(faces):
            box = face_item[0]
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
    Applies IMAGE_MIN_FACE_PX filter when a photo contains more than 5 faces.
    Returns how many new alerts were created."""
    groups = _get_or_cache_sighting_faces(db, sighting_id)
    if not groups:
        return 0

    threshold = float(current_app.config.get("FACE_THRESHOLD", 0.363))
    image_min_px = int(current_app.config.get("IMAGE_MIN_FACE_PX", 40))
    cases = _active_case_embeddings(db, only_case_id=only_case_id)
    found = 0
    for case_id, ref_list in cases:
        best_overall = None
        for ref in ref_list:
            for fname, img, raw_faces in groups:
                faces = raw_faces
                if len(raw_faces) > 5:
                    faces = [
                        f for f in raw_faces
                        if f[0] is not None and f[0][2] >= image_min_px
                    ]
                    if not faces:
                        continue
                scores = [face.cosine(ref, _unpack_face(f)[1]) for f in faces]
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


def _draw_evidence(img, faces, scores, best_idx, best_score, filename):
    """Draw matched (green) and other (grey) face boxes on a copy of img and save it."""
    if img is None:
        return None
    evidence = img.copy()
    for j, face_item in enumerate(faces):
        box = face_item[0]
        if box is None:
            continue
        if j == best_idx:
            face.draw_box(evidence, box, f"MATCH {best_score:.2f}", (0, 200, 0))
        else:
            face.draw_box(evidence, box, f"{scores[j]:.2f}", (160, 160, 160))
    cv2.imwrite(_path(filename), evidence)
    return filename


def _segment_strength(seg, strong_score, strong_frames):
    if seg["best_score"] >= strong_score or seg["frame_count"] >= strong_frames:
        return "strong"
    if seg["frame_count"] >= 2:
        return "likely"
    return "weak"


def _scan_video_sighting(db, sighting_id, cases, max_frames=None):
    """Scan all frames of a video sighting for the given [(case_id, [emb, ...]), ...].
    Returns (segments_by_case, best_any_by_case, note_text)."""
    video_files = _sighting_media(db, sighting_id, "video")
    if not video_files:
        return {}, {}, ""

    if max_frames is None:
        max_frames = int(current_app.config.get("VIDEO_MAX_FRAMES", 1200))
    sample_fps = float(current_app.config.get("VIDEO_SAMPLE_FPS", 2))
    min_face_px = int(current_app.config.get("VIDEO_MIN_FACE_PX", 60))
    blur_min = float(current_app.config.get("VIDEO_BLUR_MIN", 40))
    seg_threshold = float(current_app.config.get("VIDEO_SEGMENT_THRESHOLD", 0.40))
    seg_gap_sec = float(current_app.config.get("VIDEO_SEGMENT_GAP_SEC", 3.0))

    segments_by_case = {}
    best_any_by_case = {}
    ignored_faces = 0
    cap_hit = False
    sampled_total = 0
    total_duration_sec = 0.0

    for fname in video_files:
        cap = cv2.VideoCapture(_path(fname))
        if not cap.isOpened():
            cap.release()
            continue
        try:
            raw_fps = cap.get(cv2.CAP_PROP_FPS)
            fps = raw_fps if raw_fps and not math.isnan(raw_fps) and raw_fps > 0 else 25.0
            step = max(1, round(fps / sample_fps)) if sample_fps > 0 else max(1, round(fps))
            frame_idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_idx % step == 0:
                    if sampled_total >= max_frames:
                        cap_hit = True
                        break
                    sampled_total += 1
                    img, raw_faces = face.analyze_array(frame)
                    if img is not None and raw_faces:
                        img_h, img_w = img.shape[:2]
                        passing_faces = []
                        for face_item in raw_faces:
                            box, emb, det_score = _unpack_face(face_item)
                            if box is None:
                                ignored_faces += 1
                                continue
                            fx, fy, fw, fh = (int(v) for v in box)
                            if fw < min_face_px:
                                ignored_faces += 1
                                continue
                            if fx <= 0 or fy <= 0 or fx + fw >= img_w or fy + fh >= img_h:
                                ignored_faces += 1
                                continue
                            if det_score is not None and det_score < 0.9:
                                ignored_faces += 1
                                continue
                            if _face_sharpness(img, box) < blur_min:
                                ignored_faces += 1
                                continue
                            passing_faces.append((box, emb))

                        if passing_faces and cases:
                            t_sec = round(frame_idx / fps, 2)
                            for case_id, ref_list in cases:
                                frame_scores = [
                                    max(face.cosine(ref, emb) for ref in ref_list)
                                    for _, emb in passing_faces
                                ]
                                best_idx = int(np.argmax(frame_scores))
                                best_score = float(frame_scores[best_idx])

                                prev_any = best_any_by_case.get(case_id)
                                if prev_any is None or best_score > prev_any["best_score"]:
                                    best_any_by_case[case_id] = {
                                        "best_score": best_score,
                                        "best_img": img.copy(),
                                        "best_faces": passing_faces,
                                        "best_scores": frame_scores,
                                        "best_idx": best_idx,
                                        "best_t_sec": t_sec,
                                    }

                                if best_score < seg_threshold:
                                    continue

                                seg_list = segments_by_case.setdefault(case_id, [])
                                if seg_list and (t_sec - seg_list[-1]["end_sec"]) < seg_gap_sec:
                                    seg = seg_list[-1]
                                    seg["end_sec"] = t_sec
                                    seg["frame_count"] += 1
                                    if best_score > seg["best_score"]:
                                        seg["best_score"] = best_score
                                        seg["best_sec"] = t_sec
                                        seg["best_img"] = img.copy()
                                        seg["best_faces"] = passing_faces
                                        seg["best_scores"] = frame_scores
                                        seg["best_idx"] = best_idx
                                else:
                                    seg_list.append({
                                        "start_sec": t_sec,
                                        "end_sec": t_sec,
                                        "frame_count": 1,
                                        "best_score": best_score,
                                        "best_sec": t_sec,
                                        "best_img": img.copy(),
                                        "best_faces": passing_faces,
                                        "best_scores": frame_scores,
                                        "best_idx": best_idx,
                                    })
                frame_idx += 1
            total_duration_sec += frame_idx / fps
        finally:
            cap.release()

    note_parts = [
        f"Scanned {total_duration_sec:.1f}s ({sampled_total} frames sampled).",
        f"{ignored_faces} faces ignored (small/blurry/edge).",
    ]
    if cap_hit:
        note_parts.append(f"Stopped at video frame cap ({max_frames} sampled frames).")
    return segments_by_case, best_any_by_case, " ".join(note_parts)


def match_video_sighting(db, sighting_id, max_frames=None, only_case_id=None, from_recheck=0):
    """Scan the entire video without early exit, build appearances (segments) per case,
    and create one match_alert per case if at least one appearance is 'strong' or 'likely'.
    Stores all appearances (including 'weak') in match_segment once the alert exists.
    Returns alerts created."""
    cases = _active_case_embeddings(db, only_case_id=only_case_id)
    segments_by_case, _, note_text = _scan_video_sighting(db, sighting_id, cases, max_frames=max_frames)
    if not note_text and not segments_by_case:
        return 0

    strong_score = float(current_app.config.get("VIDEO_STRONG_SCORE", 0.60))
    strong_frames = int(current_app.config.get("VIDEO_STRONG_FRAMES", 6))

    try:
        db.execute(
            "UPDATE sighting SET processing_note=? WHERE sighting_id=?",
            (note_text, sighting_id),
        )
    except Exception:
        pass

    found = 0
    for case_id, segs in segments_by_case.items():
        for seg in segs:
            seg["strength"] = _segment_strength(seg, strong_score, strong_frames)

        if not any(seg["strength"] in ("strong", "likely") for seg in segs):
            continue

        best_idx_seg = max(range(len(segs)), key=lambda idx: segs[idx]["best_score"])
        best_seg = segs[best_idx_seg]
        total_frames = sum(seg["frame_count"] for seg in segs)
        first_seen = min(seg["start_sec"] for seg in segs)
        last_seen = max(seg["end_sec"] for seg in segs)

        cur = db.execute(
            """INSERT OR IGNORE INTO match_alert
               (case_id, sighting_id, similarity_score, frame_time_sec, from_recheck,
                support_frames, first_seen_sec, last_seen_sec)
               VALUES (?,?,?,?,?,?,?,?)""",
            (
                case_id,
                sighting_id,
                best_seg["best_score"],
                best_seg["best_sec"],
                int(bool(from_recheck)),
                total_frames,
                first_seen,
                last_seen,
            ),
        )
        if cur.rowcount != 1:
            continue

        match_id = cur.lastrowid
        best_evidence = None
        for idx, seg in enumerate(segs, start=1):
            ev_name = f"match_{match_id}_s{idx}.jpg"
            saved_name = _draw_evidence(
                seg["best_img"],
                seg["best_faces"],
                seg["best_scores"],
                seg["best_idx"],
                seg["best_score"],
                ev_name,
            )
            db.execute(
                """INSERT INTO match_segment
                   (match_id, start_sec, end_sec, frame_count, best_score, best_sec, evidence_image, strength)
                   VALUES (?,?,?,?,?,?,?,?)""",
                (
                    match_id,
                    seg["start_sec"],
                    seg["end_sec"],
                    seg["frame_count"],
                    seg["best_score"],
                    seg["best_sec"],
                    saved_name,
                    seg["strength"],
                ),
            )
            if idx - 1 == best_idx_seg:
                best_evidence = saved_name

        if best_evidence:
            db.execute("UPDATE match_alert SET frame_path=? WHERE match_id=?", (best_evidence, match_id))
        found += 1

    db.commit()
    return found


def _case_embeddings_for_case(db, case_id):
    """Load stored embeddings for a single case (case_face first, else face_data)."""
    rows = db.execute(
        "SELECT embedding FROM case_face WHERE case_id=? ORDER BY face_id ASC",
        (case_id,),
    ).fetchall()
    if rows:
        return [face.from_bytes(r["embedding"]) for r in rows]
    legacy = db.execute(
        "SELECT face_embedding FROM face_data WHERE case_id=?",
        (case_id,),
    ).fetchone()
    return [face.from_bytes(legacy["face_embedding"])] if legacy else []


def rematch_alert(db, match_id):
    """Re-run face matching for a single match_alert against its case's current embeddings.
    Returns dict(result, old_score, new_score, note) where result is one of
    'updated', 'below_threshold', 'no_face', 'error'."""
    old_score = None
    try:
        alert = db.execute("SELECT * FROM match_alert WHERE match_id=?", (match_id,)).fetchone()
        if alert is None:
            return {"result": "error", "old_score": None, "new_score": None, "note": "Alert not found."}

        old_score = float(alert["similarity_score"])
        case_id = alert["case_id"]
        sighting_id = alert["sighting_id"]
        sighting = db.execute("SELECT * FROM sighting WHERE sighting_id=?", (sighting_id,)).fetchone()
        if sighting is None:
            return {"result": "error", "old_score": old_score, "new_score": None, "note": "Sighting not found."}

        ref_list = _case_embeddings_for_case(db, case_id)
        if not ref_list:
            return {
                "result": "no_face",
                "old_score": old_score,
                "new_score": None,
                "note": "No usable face embeddings stored for this case.",
            }

        is_video = sighting["media_type"] == "video" or bool(_sighting_media(db, sighting_id, "video"))
        new_count = int(alert["rematch_count"] or 0) + 1
        old_frame_path = alert["frame_path"]
        old_segment_files = []

        if is_video:
            segments_by_case, best_any_by_case, note_text = _scan_video_sighting(
                db, sighting_id, [(case_id, ref_list)]
            )
            segs = segments_by_case.get(case_id) or []
            best_any = best_any_by_case.get(case_id)
            if best_any is None:
                return {
                    "result": "no_face",
                    "old_score": old_score,
                    "new_score": None,
                    "note": "No usable face found in the video.",
                }

            old_seg_rows = db.execute(
                "SELECT evidence_image FROM match_segment WHERE match_id=? AND evidence_image IS NOT NULL",
                (match_id,),
            ).fetchall()
            old_segment_files = [r["evidence_image"] for r in old_seg_rows if r["evidence_image"]]
            db.execute("DELETE FROM match_segment WHERE match_id=?", (match_id,))

            video_threshold = float(current_app.config.get("VIDEO_FACE_THRESHOLD", 0.45))
            strong_score = float(current_app.config.get("VIDEO_STRONG_SCORE", 0.60))
            strong_frames = int(current_app.config.get("VIDEO_STRONG_FRAMES", 6))

            if segs:
                for seg in segs:
                    seg["strength"] = _segment_strength(seg, strong_score, strong_frames)
                best_idx_seg = max(range(len(segs)), key=lambda idx: segs[idx]["best_score"])
                best_seg = segs[best_idx_seg]
                new_score = float(best_seg["best_score"])
                frame_time_sec = best_seg["best_sec"]
                support_frames = sum(seg["frame_count"] for seg in segs)
                first_seen_sec = min(seg["start_sec"] for seg in segs)
                last_seen_sec = max(seg["end_sec"] for seg in segs)
                has_strong_or_likely = any(seg["strength"] in ("strong", "likely") for seg in segs)
                result = "updated" if (has_strong_or_likely and new_score >= video_threshold) else "below_threshold"

                new_frame_path = old_frame_path
                for idx, seg in enumerate(segs, start=1):
                    ev_name = f"match_{match_id}_r{new_count}_s{idx}.jpg"
                    saved_name = _draw_evidence(
                        seg["best_img"],
                        seg["best_faces"],
                        seg["best_scores"],
                        seg["best_idx"],
                        seg["best_score"],
                        ev_name,
                    )
                    db.execute(
                        """INSERT INTO match_segment
                           (match_id, start_sec, end_sec, frame_count, best_score, best_sec, evidence_image, strength)
                           VALUES (?,?,?,?,?,?,?,?)""",
                        (
                            match_id,
                            seg["start_sec"],
                            seg["end_sec"],
                            seg["frame_count"],
                            seg["best_score"],
                            seg["best_sec"],
                            saved_name,
                            seg["strength"],
                        ),
                    )
                    if idx - 1 == best_idx_seg and saved_name:
                        new_frame_path = saved_name
            else:
                new_score = float(best_any["best_score"])
                frame_time_sec = best_any["best_t_sec"]
                support_frames = 0
                first_seen_sec = None
                last_seen_sec = None
                result = "below_threshold"
                ev_name = f"match_{match_id}_r{new_count}.jpg"
                saved_name = _draw_evidence(
                    best_any["best_img"],
                    best_any["best_faces"],
                    best_any["best_scores"],
                    best_any["best_idx"],
                    new_score,
                    ev_name,
                )
                new_frame_path = saved_name or old_frame_path
            video_note = note_text
        else:
            image_files = _sighting_media(db, sighting_id, "image")
            if not image_files:
                return {
                    "result": "no_face",
                    "old_score": old_score,
                    "new_score": None,
                    "note": "No sighting image found.",
                }
            image_min_px = int(current_app.config.get("IMAGE_MIN_FACE_PX", 40))
            best_overall = None
            for fname in image_files:
                img, raw_faces = face.analyze(_path(fname))
                if img is None or not raw_faces:
                    continue
                faces = raw_faces
                if len(raw_faces) > 5:
                    faces = [
                        f for f in raw_faces
                        if f[0] is not None and f[0][2] >= image_min_px
                    ]
                    if not faces:
                        continue
                scores = [
                    max(face.cosine(ref, _unpack_face(f)[1]) for ref in ref_list)
                    for f in faces
                ]
                i = int(np.argmax(scores))
                best = float(scores[i])
                if best_overall is None or best > best_overall[0]:
                    best_overall = (best, img, faces, scores, i)

            if best_overall is None:
                return {
                    "result": "no_face",
                    "old_score": old_score,
                    "new_score": None,
                    "note": "No usable face found in the sighting photo.",
                }

            new_score, best_img, best_faces, best_scores, best_idx = best_overall
            threshold = float(current_app.config.get("FACE_THRESHOLD", 0.363))
            result = "updated" if new_score >= threshold else "below_threshold"
            frame_time_sec = alert["frame_time_sec"]
            support_frames = alert["support_frames"]
            first_seen_sec = alert["first_seen_sec"]
            last_seen_sec = alert["last_seen_sec"]
            video_note = ""
            ev_name = f"match_{match_id}_r{new_count}.jpg"
            saved_name = _draw_evidence(
                best_img, best_faces, best_scores, best_idx, new_score, ev_name
            )
            new_frame_path = saved_name or old_frame_path

        db.execute(
            """UPDATE match_alert
               SET previous_score = ?,
                   similarity_score = ?,
                   rematch_count = ?,
                   last_rematch_at = datetime('now'),
                   frame_path = ?,
                   frame_time_sec = ?,
                   support_frames = ?,
                   first_seen_sec = ?,
                   last_seen_sec = ?
               WHERE match_id = ?""",
            (
                old_score,
                new_score,
                new_count,
                new_frame_path,
                frame_time_sec,
                support_frames,
                first_seen_sec,
                last_seen_sec,
                match_id,
            ),
        )
        db.commit()

        to_unlink = set(old_segment_files)
        if old_frame_path:
            to_unlink.add(old_frame_path)
        to_unlink.discard(new_frame_path)
        for fname in to_unlink:
            try:
                os.remove(_path(fname))
            except OSError:
                pass

        return {
            "result": result,
            "old_score": old_score,
            "new_score": new_score,
            "note": video_note or ("Below threshold" if result == "below_threshold" else "Updated"),
        }
    except Exception as exc:
        traceback.print_exc()
        return {"result": "error", "old_score": old_score, "new_score": None, "note": str(exc)}


def run_video_rematch(app, match_id):
    """Background worker: re-run video matching for a single alert."""
    with BG_SEMAPHORE:
        with app.app_context():
            db = open_db()
            try:
                res = rematch_alert(db, match_id)
                if res["result"] == "error":
                    db.execute(
                        "UPDATE match_alert SET rematch_status='failed', rematch_note=? WHERE match_id=?",
                        ((res.get("note") or "Re-run failed.")[:300], match_id),
                    )
                else:
                    db.execute(
                        "UPDATE match_alert SET rematch_status='idle', rematch_note=? WHERE match_id=?",
                        ((res.get("note") or "")[:300], match_id),
                    )
                db.commit()
            except Exception as exc:
                traceback.print_exc()
                try:
                    db.execute(
                        "UPDATE match_alert SET rematch_status='failed', rematch_note=? WHERE match_id=?",
                        (str(exc)[:300], match_id),
                    )
                    db.commit()
                except Exception:
                    traceback.print_exc()
            finally:
                db.close()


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
