"""Dashboard, case registration, case detail, and admin pages."""
import os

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


def _is_valid_image(file_storage):
    if not file_storage or not file_storage.filename:
        return False
    ext = file_storage.filename.rsplit(".", 1)[-1].lower() if "." in file_storage.filename else ""
    return ext in IMAGE_EXT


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
        sightings=sightings,
        match_alerts=match_alerts,
        sighting_trail=sighting_trail,
        can_see_sightings=is_owner or is_staff,
        can_verify_matches=is_owner,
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

    photo_rows = db.execute(
        "SELECT filename FROM case_photo WHERE case_id=? AND filename IS NOT NULL",
        (case_id,),
    ).fetchall()
    files_to_remove.extend(r["filename"] for r in photo_rows if r["filename"])
    if case["photo"]:
        files_to_remove.append(case["photo"])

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


@bp.route("/cases/new", methods=["GET", "POST"])
@login_required
def case_new():
    if request.method == "POST":
        name = _clean(request.form.get("name"), 120)
        raw_age = (request.form.get("age") or "").strip()
        age = None
        age_error = False
        if raw_age:
            try:
                age = int(raw_age)
                if age < 0 or age > 120:
                    age_error = True
            except ValueError:
                age_error = True

        gender = _clean(request.form.get("gender"), 30)
        if gender and gender not in GENDERS:
            gender = None

        location = _clean(
            request.form.get("last_known_location") or request.form.get("location"),
            250,
        )

        uploads = [
            f for f in (request.files.getlist("photo") + request.files.getlist("photos"))
            if f and f.filename
        ]

        if not name:
            flash("Full name is required.")
        elif age_error:
            flash("Age must be a whole number between 0 and 120.")
        elif not uploads or not all(_is_valid_image(f) for f in uploads):
            flash("Please upload at least one valid JPG or PNG photograph.")
        else:
            saved_files = [save_upload(f, IMAGE_EXT) for f in uploads]
            if not saved_files or any(s is None for s in saved_files):
                flash("Could not save uploaded photograph(s). Please use JPG or PNG files.")
            else:
                values = {field: _clean(request.form.get(field), limit)
                          for field, limit in CASE_TEXT_FIELDS.items()}
                cols = ", ".join(values.keys())
                marks = ", ".join("?" for _ in values)
                db = get_db()
                cur = db.execute(
                    f"""INSERT INTO missing_person_case
                        (name, age, gender, last_known_location, photo, reported_by, status, {cols})
                        VALUES (?,?,?,?,?,?,'approved',{marks})""",
                    (name, age, gender, location, saved_files[0][0], g.user["user_id"],
                     *values.values()),
                )
                case_id = cur.lastrowid
                for idx, (filename, _ext) in enumerate(saved_files):
                    db.execute(
                        "INSERT INTO case_photo (case_id, filename, is_primary) VALUES (?,?,?)",
                        (case_id, filename, 1 if idx == 0 else 0),
                    )
                db.commit()
                try:
                    if matching.index_case(db, case_id):
                        n = matching.recheck_sightings(db, case_id)
                        flash(
                            f"Case published. {n} earlier sighting(s) matched."
                            if n
                            else "Case published. Matching starts now for new sightings."
                        )
                    else:
                        flash(
                            "No face found in your photos, so automatic matching is off for this case. "
                            "Upload a clearer front-facing photo."
                        )
                except Exception as exc:
                    flash(f"Case published, but face indexing failed: {exc}")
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