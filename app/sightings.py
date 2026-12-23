"""Sighting submission, AI matching integration, match verification, and protected media serving."""
import math
import traceback

from flask import (Blueprint, abort, current_app, flash, g, redirect,
                   render_template, request, send_from_directory, session,
                   url_for)

from . import matching
from .auth import login_required, role_required
from .db import get_db
from .uploads import IMAGE_EXT, VIDEO_EXT, save_upload, validate_upload

bp = Blueprint("sightings", __name__)

STAFF = ("admin", "authorized")
ALLOWED_MEDIA_EXT = IMAGE_EXT | VIDEO_EXT

OPTIONAL_TEXT_FIELDS = {
    "clothing_description": 500,
    "appearance_details": 500,
    "activities_observed": 500,
    "description": 2000,
    "contact_name": 120,
    "contact_phone": 30,
}


def clean(value, limit):
    value = (value or "").strip()[:limit]
    return value or None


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


@bp.route("/sightings/new", methods=["GET", "POST"])
@login_required
def sighting_new():
    db = get_db()
    cases = db.execute(
        """SELECT case_id, name, status
           FROM missing_person_case
           WHERE status IN ('approved', 'pending')
           ORDER BY case_id DESC"""
    ).fetchall()

    if request.method == "POST":
        uploads = [f for f in request.files.getlist("media") if f and f.filename]
        location = clean(request.form.get("location"), 200)
        sighting_date = (request.form.get("sighting_date") or "").strip()
        sighting_time = (request.form.get("sighting_time") or "").strip()
        legacy_dt = (request.form.get("date_time") or "").strip()

        if sighting_date and sighting_time:
            date_time = f"{sighting_date} {sighting_time}"[:40]
        elif legacy_dt:
            date_time = legacy_dt[:40]
        else:
            date_time = None

        selected = request.form.get("case_id", "")
        linked_case = next((c for c in cases if str(c["case_id"]) == str(selected)), None)

        media_error = None
        if not uploads:
            media_error = "Please upload at least one photo (JPG/PNG) or video (MP4/AVI/MOV/MKV)."
        else:
            for f in uploads:
                _ext, err = validate_upload(f, ALLOWED_MEDIA_EXT)
                if err:
                    media_error = err
                    break

        if media_error:
            flash(media_error)
        elif not location:
            flash("Location is required.")
        elif not date_time:
            flash("Date and approximate time of sighting are required.")
        else:
            saved_items = []
            for f in uploads:
                saved = save_upload(f, ALLOWED_MEDIA_EXT)
                if not saved:
                    media_error = "Could not save uploaded media."
                    break
                media_type = "image" if saved[1] in IMAGE_EXT else "video"
                saved_items.append((saved[0], media_type))

            if media_error or not saved_items:
                flash(media_error or "Could not save uploaded media.")
            else:
                raw_case_id = (request.form.get("case_id") or "").strip()
                case_id = None
                if raw_case_id:
                    try:
                        cid = int(raw_case_id)
                        exists = db.execute(
                            "SELECT 1 FROM missing_person_case WHERE case_id=?", (cid,)
                        ).fetchone()
                        if exists:
                            case_id = cid
                    except ValueError:
                        case_id = None

                values = {f: clean(request.form.get(f), limit) for f, limit in OPTIONAL_TEXT_FIELDS.items()}
                cols = ", ".join(values)
                marks = ", ".join("?" for _ in values)
                primary_media, primary_type = saved_items[0]

                lat, lng, coord_invalid = parse_coordinates(
                    request.form.get("latitude"), request.form.get("longitude")
                )
                if coord_invalid:
                    flash("Location was invalid and was not saved.")

                cur = db.execute(
                    f"""INSERT INTO sighting
                        (media, media_type, location, date_time, submitted_by, case_id, latitude, longitude, {cols})
                        VALUES (?,?,?,?,?,?,?,?,{marks})""",
                    (primary_media, primary_type, location, date_time,
                     g.user["user_id"], case_id, lat, lng, *values.values()),
                )
                sighting_id = cur.lastrowid

                for filename, media_type in saved_items:
                    db.execute(
                        "INSERT INTO sighting_media (sighting_id, media, media_type) VALUES (?,?,?)",
                        (sighting_id, filename, media_type),
                    )
                db.commit()

                image_items = [item for item in saved_items if item[1] == "image"]
                video_items = [item for item in saved_items if item[1] == "video"]

                total_matches = 0
                match_error = None
                try:
                    if image_items:
                        total_matches += matching.match_image_sighting(db, sighting_id)
                    if video_items:
                        total_matches += matching.match_video_sighting(db, sighting_id)
                except Exception as exc:
                    traceback.print_exc()
                    match_error = str(exc)

                if match_error:
                    msg = f"Sighting saved, but face matching failed: {match_error}"
                    flash(msg)
                    analysis = {"status": "engine_unavailable", "message": msg}
                elif total_matches > 0:
                    flash(f"{total_matches} potential match(es) sent for verification.")
                    analysis = {
                        "status": "matches_found",
                        "message": (
                            f"Found {total_matches} potential match(es). "
                            "All AI matches require human verification and are NOT confirmed identities."
                        ),
                    }
                else:
                    flash("Sighting submitted. No match found.")
                    analysis = {
                        "status": "no_match_found",
                        "message": "Sighting submitted. No match found.",
                    }

                session[f"sighting_ai_{sighting_id}"] = analysis
                return redirect(url_for("sightings.sighting_detail", sighting_id=sighting_id))

        return render_template(
            "sighting_new.html",
            cases=cases,
            selected=selected,
            linked_case=linked_case,
            form=request.form,
        )

    selected = request.args.get("case_id", "")
    linked_case = next((c for c in cases if str(c["case_id"]) == str(selected)), None)
    initial_form = {
        "contact_name": g.user["name"] or "",
        "contact_phone": g.user["phone"] or "",
    }
    return render_template(
        "sighting_new.html",
        cases=cases,
        selected=selected,
        linked_case=linked_case,
        form=initial_form,
    )


@bp.route("/sightings/<int:sighting_id>")
@login_required
def sighting_detail(sighting_id):
    db = get_db()
    sighting = db.execute(
        """SELECT s.*, u.name AS reporter_account, c.name AS linked_case_name,
                  c.reported_by AS case_owner_id
           FROM sighting s
           JOIN users u ON u.user_id = s.submitted_by
           LEFT JOIN missing_person_case c ON c.case_id = s.case_id
           WHERE s.sighting_id=?""",
        (sighting_id,),
    ).fetchone()
    if sighting is None:
        abort(404)

    is_submitter = sighting["submitted_by"] == g.user["user_id"]
    is_case_owner = sighting["case_owner_id"] == g.user["user_id"]
    is_staff = g.user["role"] in STAFF
    if not (is_submitter or is_case_owner or is_staff):
        abort(403)

    can_see_coords = is_submitter or is_case_owner
    sighting_data = dict(sighting)
    if not can_see_coords:
        sighting_data.pop("latitude", None)
        sighting_data.pop("longitude", None)
    can_see_map = (
        can_see_coords
        and sighting["latitude"] is not None
        and sighting["longitude"] is not None
    )

    media_items = db.execute(
        "SELECT media, media_type FROM sighting_media WHERE sighting_id=? ORDER BY media_id ASC",
        (sighting_id,),
    ).fetchall()
    if not media_items and sighting["media"]:
        media_items = [{"media": sighting["media"], "media_type": sighting["media_type"]}]

    matches = db.execute(
        """SELECT m.*, c.name AS case_name, c.photo AS case_photo
           FROM match_alert m
           JOIN missing_person_case c ON c.case_id = m.case_id
           WHERE m.sighting_id=?
           ORDER BY m.similarity_score DESC""",
        (sighting_id,),
    ).fetchall()

    analysis = session.pop(f"sighting_ai_{sighting_id}", None)
    if analysis is None:
        if matches:
            analysis = {
                "status": "matches_found",
                "message": (
                    f"{len(matches)} potential AI match(es) recorded. "
                    "All AI matches require human verification and are NOT confirmed identities."
                ),
            }
        else:
            analysis = {
                "status": "no_match_found",
                "message": "No automated potential matches are currently recorded for this sighting.",
            }

    return render_template(
        "sighting_detail.html",
        sighting=sighting_data,
        media_items=media_items,
        matches=matches,
        analysis=analysis,
        can_verify_matches=is_staff,
        can_see_map=can_see_map,
    )


@bp.route("/matches/<int:match_id>/<decision>", methods=["POST"])
@role_required("admin", "authorized")
def match_decide(match_id, decision):
    if decision not in ("confirm", "reject"):
        abort(404)
    db = get_db()
    match_row = db.execute(
        "SELECT match_id, case_id, sighting_id FROM match_alert WHERE match_id=?",
        (match_id,),
    ).fetchone()
    if match_row is None:
        abort(404)

    new_status = "confirmed" if decision == "confirm" else "rejected"
    db.execute(
        "UPDATE match_alert SET verification_status=?, verified_by=? WHERE match_id=?",
        (new_status, g.user["user_id"], match_id),
    )
    db.commit()
    flash(f"Potential match #{match_id} marked as {new_status}.")

    if request.form.get("next") == "case":
        return redirect(url_for("cases.case_detail", case_id=match_row["case_id"]))
    return redirect(url_for("sightings.sighting_detail", sighting_id=match_row["sighting_id"]))


@bp.route("/media/<path:filename>")
@login_required  # case photos are sensitive: logged-in users only
def media(filename):
    return send_from_directory(current_app.config["UPLOAD_DIR"], filename)
