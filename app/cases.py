"""Dashboard, case registration, case detail, map view, and admin pages."""
from datetime import datetime, timezone
import hashlib
import math
import os
import threading

from flask import (Blueprint, abort, current_app, flash, g, redirect, render_template,
                   request, url_for)

from . import matching
from .auth import login_required, role_required
from .db import get_db
from .uploads import IMAGE_EXT, save_upload

bp = Blueprint("cases", __name__)

STAFF = ("admin", "authorized")
ACTIVE_STATUSES = ("approved", "pending")
GENDERS = {"Female", "Male", "Other"}
MAX_CASE_PHOTOS = 6

CASE_TEXT_FIELDS = {
    "height": 60,
    "body_type": 60,
    "skin_tone": 60,
    "distinguishing_marks": 500,
    "other_identifying_features": 500,
    "clothing_type": 120,
    "top_color": 60,
    "bottom_color": 60,
    "footwear": 100,
    "accessories": 250,
    "last_seen_datetime": 40,
    "circumstances": 1500,
    "belongings": 500,
    "other_details": 1000,
    "additional_notes": 2000,
    "reporter_name": 120,
    "reporter_phone": 30,
    "reporter_relationship": 80,
}


def _clean(value, limit):
    value = (value or "").strip()[:limit]
    return value or None


def start_case_indexing(app, case_id):
    """Spawn a daemon thread to index case faces and re-check recent sightings."""
    t = threading.Thread(
        target=matching.run_case_indexing,
        args=(app, case_id),
        daemon=True,
    )
    t.start()
    return t


def _is_valid_image(file_storage):
    if not file_storage or not file_storage.filename:
        return False
    ext = file_storage.filename.rsplit(".", 1)[-1].lower() if "." in file_storage.filename else ""
    return ext in IMAGE_EXT


def parse_coordinates(raw_lat, raw_lng):
    """Parse optional latitude/longitude pair. Returns (lat, lng, is_invalid)."""
    lat_str = (raw_lat or "").strip()
    lng_str = (raw_lng or "").strip()
    if not lat_str and not lng_str:
        return None, None, False
    if not lat_str or not lng_str:
        return None, None, True
    try:
        lat = float(lat_str)
        lng = float(lng_str)
    except (ValueError, TypeError):
        return None, None, True
    if math.isnan(lat) or math.isinf(lat) or math.isnan(lng) or math.isinf(lng):
        return None, None, True
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lng <= 180.0):
        return None, None, True
    return lat, lng, False


def _approx_offset(case_id, lat, lng):
    """Deterministically shift coordinates by ~150-400 m for approx public pins."""
    digest = hashlib.sha256(f"mpid-approx-{case_id}".encode("utf-8")).digest()
    angle_frac = int.from_bytes(digest[:4], "big") / 0xFFFFFFFF
    dist_frac = int.from_bytes(digest[4:8], "big") / 0xFFFFFFFF
    theta = angle_frac * 2.0 * math.pi
    dist_m = 150.0 + dist_frac * 250.0
    d_lat = (dist_m * math.cos(theta)) / 111320.0
    cos_lat = max(0.2, math.cos(math.radians(lat)))
    d_lng = (dist_m * math.sin(theta)) / (111320.0 * cos_lat)
    shifted_lat = round(max(-90.0, min(90.0, lat + d_lat)), 6)
    shifted_lng = round(max(-180.0, min(180.0, lng + d_lng)), 6)
    return shifted_lat, shifted_lng


def _days_missing(last_seen_datetime, created_at):
    raw = (last_seen_datetime or "").strip() or (created_at or "").strip()
    if not raw:
        return 0
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(raw[:19], fmt)
            now = datetime.now(timezone.utc).replace(tzinfo=None)
            return max(0, (now - dt).days)
        except ValueError:
            continue
    return 0


@bp.route("/dashboard")
@login_required
def dashboard():
    db = get_db()
    active = db.execute(
        """SELECT case_id, name, age, gender, last_known_location,
                  last_seen_datetime, photo, status, reported_by, created_at
           FROM missing_person_case
           WHERE status IN ('approved', 'pending')
           ORDER BY case_id DESC"""
    ).fetchall()
    mine = db.execute(
        """SELECT case_id, name, age, gender, last_known_location,
                  last_seen_datetime, photo, status, created_at
           FROM missing_person_case
           WHERE reported_by=?
           ORDER BY case_id DESC""",
        (g.user["user_id"],),
    ).fetchall()
    return render_template("dashboard.html", active=active, mine=mine, staff_roles=STAFF)


@bp.route("/cases/<int:case_id>")
@login_required
def case_detail(case_id):
    db = get_db()
    case = db.execute("SELECT * FROM missing_person_case WHERE case_id=?", (case_id,)).fetchone()
    if case is None:
        abort(404)
    is_owner = case["reported_by"] == g.user["user_id"]
    is_staff = g.user["role"] in STAFF
    can_view_case = case["status"] in ACTIVE_STATUSES or is_owner or is_staff
    if not can_view_case:
        abort(403)

    can_see_contact = is_owner or is_staff
    case_data = dict(case)
    contact = None
    if can_see_contact:
        contact = {
            "reporter_name": case_data.get("reporter_name"),
            "reporter_phone": case_data.get("reporter_phone"),
            "reporter_relationship": case_data.get("reporter_relationship"),
        }
    else:
        for key in ("reporter_name", "reporter_phone", "reporter_relationship"):
            case_data.pop(key, None)

    photos = db.execute(
        "SELECT filename, is_primary FROM case_photo WHERE case_id=? ORDER BY is_primary DESC, photo_id ASC",
        (case_id,),
    ).fetchall()
    if not photos and case["photo"]:
        photos = [{"filename": case["photo"], "is_primary": 1}]

    sightings = []
    match_alerts = []
    sighting_trail = []
    if is_owner or is_staff:
        rows = db.execute(
            """SELECT s.*, u.name AS reporter FROM sighting s
               JOIN users u ON u.user_id = s.submitted_by
               WHERE s.case_id=? ORDER BY s.sighting_id DESC""", (case_id,)).fetchall()
        for r in rows:
            extras = db.execute("SELECT label, value FROM sighting_detail WHERE sighting_id=?",
                                (r["sighting_id"],)).fetchall()
            media_list = db.execute(
                "SELECT media, media_type FROM sighting_media WHERE sighting_id=? ORDER BY media_id ASC",
                (r["sighting_id"],),
            ).fetchall()
            if not media_list and r["media"]:
                media_list = [{"media": r["media"], "media_type": r["media_type"]}]
            sightings.append({"row": r, "extras": extras, "media_list": media_list})

        match_alerts = db.execute(
            """SELECT m.*, s.location, s.date_time
               FROM match_alert m
               JOIN sighting s ON s.sighting_id = m.sighting_id
               WHERE m.case_id=?
               ORDER BY m.similarity_score DESC""",
            (case_id,),
        ).fetchall()

    if is_owner:
        trail_rows = db.execute(
            """SELECT s.sighting_id, s.latitude, s.longitude, s.date_time, s.created_at, s.location,
                      EXISTS (
                          SELECT 1 FROM match_alert m
                          WHERE m.case_id = s.case_id
                            AND m.sighting_id = s.sighting_id
                            AND m.verification_status = 'confirmed'
                      ) AS is_confirmed
               FROM sighting s
               WHERE s.case_id=?
                 AND s.latitude IS NOT NULL
                 AND s.longitude IS NOT NULL
               ORDER BY COALESCE(NULLIF(s.date_time, ''), s.created_at) ASC, s.sighting_id ASC""",
            (case_id,),
        ).fetchall()
        sighting_trail = [
            {
                "id": r["sighting_id"],
                "lat": r["latitude"],
                "lng": r["longitude"],
                "when": r["date_time"] or r["created_at"] or "",
                "place": r["location"] or "",
                "confirmed": bool(r["is_confirmed"]),
                "url": url_for("sightings.sighting_detail", sighting_id=r["sighting_id"]),
            }
            for r in trail_rows
        ]

    return render_template(
        "case_detail.html",
        case=case_data,
        photos=photos,
        contact=contact,
        can_see_contact=can_see_contact,
        can_resolve=(is_owner or is_staff) and case["status"] in ACTIVE_STATUSES,
        is_owner=is_owner,
        max_case_edits=int(current_app.config.get("MAX_CASE_EDITS", 1)),
        has_map_pin=(case["latitude"] is not None and case["longitude"] is not None),
        sightings=sightings,
        match_alerts=match_alerts,
        sighting_trail=sighting_trail,
        can_see_sightings=is_owner or is_staff,
        can_verify_matches=is_owner,
    )


@bp.route("/map")
@login_required
def cases_map():
    db = get_db()
    rows = db.execute(
        """SELECT case_id, name, age, gender, photo, last_known_location,
                  last_seen_datetime, created_at, latitude, longitude, location_precision
           FROM missing_person_case
           WHERE status IN ('approved', 'pending')
           ORDER BY case_id DESC"""
    ).fetchall()

    map_cases = []
    no_location_cases = []
    for r in rows:
        lat = r["latitude"]
        lng = r["longitude"]
        if lat is None or lng is None:
            no_location_cases.append(
                {
                    "id": r["case_id"],
                    "name": r["name"],
                    "place": r["last_known_location"] or "",
                    "url": url_for("cases.case_detail", case_id=r["case_id"]),
                }
            )
            continue

        if r["location_precision"] == "approx":
            out_lat, out_lng = _approx_offset(r["case_id"], lat, lng)
        else:
            out_lat, out_lng = float(lat), float(lng)

        map_cases.append(
            {
                "id": r["case_id"],
                "name": r["name"],
                "age": r["age"],
                "gender": r["gender"] or "",
                "photo_url": url_for("sightings.media", filename=r["photo"]),
                "place": r["last_known_location"] or "",
                "last_seen": r["last_seen_datetime"] or r["created_at"] or "",
                "days_missing": _days_missing(r["last_seen_datetime"], r["created_at"]),
                "lat": out_lat,
                "lng": out_lng,
                "url": url_for("cases.case_detail", case_id=r["case_id"]),
                "sighting_url": url_for("sightings.sighting_new", case_id=r["case_id"]),
            }
        )

    focus_case_id = request.args.get("case", type=int)
    return render_template(
        "map.html",
        map_cases=map_cases,
        no_location_cases=no_location_cases,
        focus_case_id=focus_case_id,
    )


@bp.route("/cases/<int:case_id>/resolve", methods=["POST"])
@login_required
def case_resolve(case_id):
    db = get_db()
    case = db.execute(
        "SELECT case_id, status, reported_by FROM missing_person_case WHERE case_id=?",
        (case_id,),
    ).fetchone()
    if case is None:
        abort(404)
    is_owner = case["reported_by"] == g.user["user_id"]
    is_staff = g.user["role"] in STAFF
    if not (is_owner or is_staff):
        abort(403)

    if case["status"] in ACTIVE_STATUSES:
        db.execute(
            "UPDATE missing_person_case SET status='resolved' WHERE case_id=? AND status IN ('approved', 'pending')",
            (case_id,),
        )
        db.commit()
        flash(f"Case #{case_id} marked as resolved.")
    else:
        flash("Only active or pending cases can be marked as resolved.")

    if request.form.get("next") == "dashboard":
        return redirect(url_for("cases.dashboard"))
    return redirect(url_for("cases.case_detail", case_id=case_id))


@bp.route("/cases/<int:case_id>/recheck", methods=["POST"])
@login_required
def case_recheck(case_id):
    db = get_db()
    case = db.execute(
        "SELECT case_id, status, reported_by, last_recheck_at FROM missing_person_case WHERE case_id=?",
        (case_id,),
    ).fetchone()
    if case is None:
        abort(404)
    if case["reported_by"] != g.user["user_id"]:
        abort(403)
    if case["status"] == "resolved":
        flash("Resolved cases cannot be re-checked.")
        return redirect(url_for("cases.case_detail", case_id=case_id))

    if case["last_recheck_at"]:
        recent = db.execute(
            "SELECT 1 FROM missing_person_case WHERE case_id=? AND last_recheck_at > datetime('now', '-5 minutes')",
            (case_id,),
        ).fetchone()
        if recent is not None:
            flash("Please wait 5 minutes before re-checking recent sightings again.")
            return redirect(url_for("cases.case_detail", case_id=case_id))

    db.execute(
        "UPDATE missing_person_case SET last_recheck_at=datetime('now') WHERE case_id=?",
        (case_id,),
    )
    db.commit()
    created = matching.recheck_sightings(db, case_id)
    flash(f"Re-check complete. {created} new potential match(es) found.")
    return redirect(url_for("cases.case_detail", case_id=case_id))


@bp.route("/cases/<int:case_id>/delete", methods=["POST"])
@login_required
def case_delete(case_id):
    db = get_db()
    case = db.execute(
        "SELECT case_id, photo, reported_by FROM missing_person_case WHERE case_id=?",
        (case_id,),
    ).fetchone()
    if case is None:
        abort(404)
    if case["reported_by"] != g.user["user_id"]:
        abort(403)

    files_to_remove = []
    alert_rows = db.execute(
        "SELECT frame_path FROM match_alert WHERE case_id=? AND frame_path IS NOT NULL",
        (case_id,),
    ).fetchall()
    files_to_remove.extend(r["frame_path"] for r in alert_rows if r["frame_path"])

    seg_rows = db.execute(
        """SELECT s.evidence_image
           FROM match_segment s
           JOIN match_alert a ON a.match_id = s.match_id
           WHERE a.case_id=? AND s.evidence_image IS NOT NULL""",
        (case_id,),
    ).fetchall()
    files_to_remove.extend(r["evidence_image"] for r in seg_rows if r["evidence_image"])

    photo_rows = db.execute(
        "SELECT filename FROM case_photo WHERE case_id=? AND filename IS NOT NULL",
        (case_id,),
    ).fetchall()
    files_to_remove.extend(r["filename"] for r in photo_rows if r["filename"])
    if case["photo"]:
        files_to_remove.append(case["photo"])

    db.execute(
        "DELETE FROM match_segment WHERE match_id IN (SELECT match_id FROM match_alert WHERE case_id=?)",
        (case_id,),
    )
    db.execute("DELETE FROM match_alert WHERE case_id=?", (case_id,))
    db.execute("DELETE FROM case_face WHERE case_id=?", (case_id,))
    db.execute("DELETE FROM face_data WHERE case_id=?", (case_id,))
    if db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='case_extra'"
    ).fetchone():
        db.execute("DELETE FROM case_extra WHERE case_id=?", (case_id,))
    db.execute("DELETE FROM case_photo WHERE case_id=?", (case_id,))
    db.execute("UPDATE sighting SET case_id=NULL WHERE case_id=?", (case_id,))
    db.execute("DELETE FROM missing_person_case WHERE case_id=?", (case_id,))
    db.commit()

    upload_dir = current_app.config["UPLOAD_DIR"]
    for filename in set(files_to_remove):
        try:
            os.remove(os.path.join(upload_dir, filename))
        except OSError:
            pass

    flash("Case deleted.")
    return redirect(url_for("cases.dashboard"))


def _parse_case_submission(form):
    """Validate and extract common case fields from a submitted form."""
    name = _clean(form.get("name"), 120)
    raw_age = (form.get("age") or "").strip()
    age = None
    age_error = False
    if raw_age:
        try:
            age = int(raw_age)
            if age < 0 or age > 120:
                age_error = True
        except ValueError:
            age_error = True

    gender = _clean(form.get("gender"), 30)
    if gender and gender not in GENDERS:
        gender = None

    location = _clean(
        form.get("last_known_location") or form.get("location"),
        250,
    )
    values = {field: _clean(form.get(field), limit)
              for field, limit in CASE_TEXT_FIELDS.items()}
    lat, lng, coord_invalid = parse_coordinates(
        form.get("latitude"), form.get("longitude")
    )
    location_precision = "approx" if form.get("approximate") else "exact"
    return {
        "name": name,
        "age": age,
        "age_error": age_error,
        "gender": gender,
        "location": location,
        "values": values,
        "lat": lat,
        "lng": lng,
        "coord_invalid": coord_invalid,
        "location_precision": location_precision,
    }


@bp.route("/cases/<int:case_id>/edit", methods=["GET", "POST"])
@login_required
def case_edit(case_id):
    db = get_db()
    case = db.execute(
        "SELECT * FROM missing_person_case WHERE case_id=?",
        (case_id,),
    ).fetchone()
    if case is None:
        abort(404)
    if case["reported_by"] != g.user["user_id"]:
        abort(403)
    if case["status"] == "resolved":
        flash("Resolved cases cannot be edited.")
        return redirect(url_for("cases.case_detail", case_id=case_id))

    max_edits = int(current_app.config.get("MAX_CASE_EDITS", 1))
    if (case["edit_count"] or 0) >= max_edits:
        flash("You have already used your edit for this case.")
        return redirect(url_for("cases.case_detail", case_id=case_id))

    existing_photos = db.execute(
        "SELECT photo_id, filename, is_primary FROM case_photo WHERE case_id=? ORDER BY is_primary DESC, photo_id ASC",
        (case_id,),
    ).fetchall()

    if request.method == "POST":
        parsed = _parse_case_submission(request.form)
        valid_ids = {p["photo_id"] for p in existing_photos}
        remove_ids = {
            int(val) for val in request.form.getlist("remove_photo")
            if val.isdigit() and int(val) in valid_ids
        }
        kept_photos = [p for p in existing_photos if p["photo_id"] not in remove_ids]
        new_uploads = [
            f for f in (request.files.getlist("photo") + request.files.getlist("photos"))
            if f and f.filename
        ]
        total_photos = len(kept_photos) + len(new_uploads)

        error_msg = None
        if not parsed["name"]:
            error_msg = "Full name is required."
        elif parsed["age_error"]:
            error_msg = "Age must be a whole number between 0 and 120."
        elif new_uploads and not all(_is_valid_image(f) for f in new_uploads):
            error_msg = "Please upload valid JPG or PNG photographs."
        elif total_photos == 0:
            error_msg = "At least one photograph is required."
        elif total_photos > MAX_CASE_PHOTOS:
            error_msg = f"You can upload at most {MAX_CASE_PHOTOS} photos."

        if error_msg:
            flash(error_msg)
            return render_template(
                "case_edit.html",
                case=case,
                form=request.form,
                photos=existing_photos,
                removed_ids=remove_ids,
                max_photos=MAX_CASE_PHOTOS,
            )

        saved_files = [save_upload(f, IMAGE_EXT) for f in new_uploads]
        if new_uploads and any(s is None for s in saved_files):
            flash("Could not save uploaded photograph(s). Please use JPG or PNG files.")
            return render_template(
                "case_edit.html",
                case=case,
                form=request.form,
                photos=existing_photos,
                removed_ids=remove_ids,
                max_photos=MAX_CASE_PHOTOS,
            )

        if parsed["coord_invalid"]:
            flash("Location was invalid and was not saved.")

        photos_changed = bool(remove_ids or saved_files)
        removed_filenames = [
            p["filename"] for p in existing_photos
            if p["photo_id"] in remove_ids and p["filename"]
        ]
        primary_filename = (
            kept_photos[0]["filename"] if kept_photos
            else saved_files[0][0]
        )

        values = parsed["values"]
        set_parts = [f"{field}=?" for field in values.keys()]
        if photos_changed:
            set_parts.append("index_status='queued'")
        set_clause = ", ".join(set_parts)

        db.execute(
            f"""UPDATE missing_person_case
                SET name=?, age=?, gender=?, last_known_location=?, photo=?,
                    latitude=?, longitude=?, location_precision=?,
                    edit_count = edit_count + 1, edited_at = datetime('now'),
                    {set_clause}
                WHERE case_id=? AND reported_by=?""",
            (
                parsed["name"],
                parsed["age"],
                parsed["gender"],
                parsed["location"],
                primary_filename,
                parsed["lat"],
                parsed["lng"],
                parsed["location_precision"],
                *values.values(),
                case_id,
                g.user["user_id"],
            ),
        )

        for pid in remove_ids:
            db.execute("DELETE FROM case_photo WHERE case_id=? AND photo_id=?", (case_id, pid))

        db.execute("UPDATE case_photo SET is_primary=0 WHERE case_id=?", (case_id,))
        if kept_photos:
            db.execute(
                "UPDATE case_photo SET is_primary=1 WHERE case_id=? AND photo_id=?",
                (case_id, kept_photos[0]["photo_id"]),
            )
            for filename, _ext in saved_files:
                db.execute(
                    "INSERT INTO case_photo (case_id, filename, is_primary) VALUES (?,?,0)",
                    (case_id, filename),
                )
        else:
            for idx, (filename, _ext) in enumerate(saved_files):
                db.execute(
                    "INSERT INTO case_photo (case_id, filename, is_primary) VALUES (?,?,?)",
                    (case_id, filename, 1 if idx == 0 else 0),
                )

        if photos_changed:
            db.execute("DELETE FROM face_data WHERE case_id=?", (case_id,))
            db.execute("DELETE FROM case_face WHERE case_id=?", (case_id,))

        db.commit()

        if removed_filenames:
            upload_dir = current_app.config["UPLOAD_DIR"]
            for filename in set(removed_filenames):
                try:
                    os.remove(os.path.join(upload_dir, filename))
                except OSError:
                    pass

        if photos_changed:
            start_case_indexing(current_app._get_current_object(), case_id)

        flash("Case updated.")
        return redirect(url_for("cases.case_detail", case_id=case_id))

    form_data = dict(case)
    form_data["approximate"] = "1" if case["location_precision"] == "approx" else ""
    form_data["latitude"] = "" if case["latitude"] is None else str(case["latitude"])
    form_data["longitude"] = "" if case["longitude"] is None else str(case["longitude"])
    form_data["age"] = "" if case["age"] is None else str(case["age"])
    return render_template(
        "case_edit.html",
        case=case,
        form=form_data,
        photos=existing_photos,
        removed_ids=set(),
        max_photos=MAX_CASE_PHOTOS,
    )


@bp.route("/cases/new", methods=["GET", "POST"])
@login_required
def case_new():
    if request.method == "POST":
        parsed = _parse_case_submission(request.form)
        uploads = [
            f for f in (request.files.getlist("photo") + request.files.getlist("photos"))
            if f and f.filename
        ]

        if not parsed["name"]:
            flash("Full name is required.")
        elif parsed["age_error"]:
            flash("Age must be a whole number between 0 and 120.")
        elif not uploads or not all(_is_valid_image(f) for f in uploads):
            flash("Please upload at least one valid JPG or PNG photograph.")
        elif len(uploads) > MAX_CASE_PHOTOS:
            flash(f"You can upload at most {MAX_CASE_PHOTOS} photos.")
        else:
            saved_files = [save_upload(f, IMAGE_EXT) for f in uploads]
            if not saved_files or any(s is None for s in saved_files):
                flash("Could not save uploaded photograph(s). Please use JPG or PNG files.")
            else:
                values = parsed["values"]
                cols = ", ".join(values.keys())
                marks = ", ".join("?" for _ in values)

                if parsed["coord_invalid"]:
                    flash("Location was invalid and was not saved.")

                db = get_db()
                cur = db.execute(
                    f"""INSERT INTO missing_person_case
                        (name, age, gender, last_known_location, photo, reported_by, status,
                         index_status, latitude, longitude, location_precision, {cols})
                        VALUES (?,?,?,?,?,?,'approved','queued',?,?,?,{marks})""",
                    (parsed["name"], parsed["age"], parsed["gender"], parsed["location"],
                     saved_files[0][0], g.user["user_id"],
                     parsed["lat"], parsed["lng"], parsed["location_precision"], *values.values()),
                )
                case_id = cur.lastrowid
                for idx, (filename, _ext) in enumerate(saved_files):
                    db.execute(
                        "INSERT INTO case_photo (case_id, filename, is_primary) VALUES (?,?,?)",
                        (case_id, filename, 1 if idx == 0 else 0),
                    )
                db.commit()
                start_case_indexing(current_app._get_current_object(), case_id)
                flash("Case published. Face matching is running in the background.")
                return redirect(url_for("cases.dashboard"))
        return render_template("case_new.html", form=request.form)
    return render_template("case_new.html", form={})


@bp.route("/admin/cases")
@role_required("admin")
def admin_cases():
    cases = get_db().execute(
        "SELECT * FROM missing_person_case WHERE status='pending' ORDER BY case_id").fetchall()
    return render_template("admin_cases.html", cases=cases)


@bp.route("/admin/cases/<int:case_id>/<action>", methods=["POST"])
@role_required("admin")
def admin_decide(case_id, action):
    if action not in ("approve", "reject"):
        abort(404)
    db = get_db()
    db.execute("UPDATE missing_person_case SET status=? WHERE case_id=? AND status='pending'",
               ("approved" if action == "approve" else "rejected", case_id))
    db.commit()
    if action == "approve":
        matching.index_case(db, case_id)
    flash(f"Case {case_id} {action}d.")
    return redirect(url_for("cases.admin_cases"))


@bp.route("/admin/users")
@role_required("admin")
def admin_users():
    users = get_db().execute(
        "SELECT user_id, name, email, phone, role FROM users ORDER BY user_id").fetchall()
    return render_template("admin_users.html", users=users)