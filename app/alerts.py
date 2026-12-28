"""Potential-match alerts. Each user reviews matches for the cases THEY reported."""
from datetime import datetime
import threading

from flask import (Blueprint, abort, current_app, flash, g, jsonify, redirect,
                   render_template, request, url_for)

from . import matching
from .auth import login_required
from .db import get_db

bp = Blueprint("alerts", __name__)

VALID_STATUS_TABS = ("pending", "confirmed", "rejected", "all")


def start_video_rematch(app, match_id):
    """Spawn a daemon thread to re-run video matching for a single alert."""
    t = threading.Thread(
        target=matching.run_video_rematch,
        args=(app, match_id),
        daemon=True,
    )
    t.start()
    return t


def _similarity_label(score, is_video=False, support_frames=None):
    if is_video and support_frames == 1:
        return "Single frame match: check carefully"
    t = float(current_app.config.get("FACE_THRESHOLD", 0.363))
    if score < t + 0.15:
        return "Possible match"
    if score < t + 0.30:
        return "Likely match"
    return "Strong match"


def _fmt_mm_ss(sec):
    if sec is None:
        return ""
    total = max(0, int(round(float(sec))))
    return f"{total // 60}:{total % 60:02d}"


def _format_dt(raw):
    text = (raw or "").strip()
    if not text:
        return ""
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M", "%Y-%m-%dT%H:%M:%S"):
        try:
            dt = datetime.strptime(text[:19], fmt)
            hour = dt.strftime("%I").lstrip("0") or "12"
            return f"{dt.day} {dt.strftime('%b %Y')}, {hour}:{dt.strftime('%M %p')}"
        except ValueError:
            continue
    return text


def _norm(val):
    if val is None:
        return ""
    return " ".join(str(val).split())


def _pick_sighting_val(s_dict, extras_map, *keys):
    for key in keys:
        val = _norm(s_dict.get(key))
        if val:
            return val
    for key in keys:
        val = _norm(extras_map.get(key.lower()))
        if val:
            return val
    return ""


def _build_comparison_rows(case_dict, sighting_dict, extras_rows):
    extras_map = {_norm(r["label"]).lower(): r["value"] for r in extras_rows}

    case_top = " ".join(
        p for p in (_norm(case_dict.get("clothing_type")), _norm(case_dict.get("top_color"))) if p
    )
    sight_top = " ".join(
        p for p in (
            _pick_sighting_val(sighting_dict, extras_map, "top_description"),
            _pick_sighting_val(sighting_dict, extras_map, "top_color", "top colour", "top color"),
        ) if p
    ) or _pick_sighting_val(sighting_dict, extras_map, "clothing_description")

    case_top_color = _norm(case_dict.get("top_color"))
    sight_top_color = _pick_sighting_val(
        sighting_dict, extras_map, "top_color", "top colour", "top color"
    ) or _pick_sighting_val(sighting_dict, extras_map, "clothing_description")

    case_bottom = _norm(case_dict.get("bottom_color"))
    sight_bottom = " ".join(
        p for p in (
            _pick_sighting_val(sighting_dict, extras_map, "bottom_description"),
            _pick_sighting_val(sighting_dict, extras_map, "bottom_color", "bottom colour", "bottom color"),
        ) if p
    )

    case_hb = " / ".join(
        p for p in (_norm(case_dict.get("height")), _norm(case_dict.get("body_type"))) if p
    )
    sight_hb = _pick_sighting_val(
        sighting_dict, extras_map, "height_build", "height", "appearance_details"
    )

    case_marks = " / ".join(
        p for p in (
            _norm(case_dict.get("distinguishing_marks")),
            _norm(case_dict.get("other_identifying_features")),
        ) if p
    )
    sight_marks = _pick_sighting_val(sighting_dict, extras_map, "description", "appearance_details")

    case_age = "" if case_dict.get("age") is None else str(case_dict.get("age"))
    sight_age = _pick_sighting_val(sighting_dict, extras_map, "approx_age", "age")

    candidates = [
        ("Top", case_top, sight_top),
        ("Top colour", case_top_color, sight_top_color),
        ("Bottom", case_bottom, sight_bottom),
        ("Footwear", _norm(case_dict.get("footwear")), _pick_sighting_val(sighting_dict, extras_map, "footwear")),
        ("Accessories", _norm(case_dict.get("accessories")), _pick_sighting_val(sighting_dict, extras_map, "accessories")),
        ("Height / build", case_hb, sight_hb),
        ("Gender", _norm(case_dict.get("gender")), _pick_sighting_val(sighting_dict, extras_map, "person_gender", "gender")),
        ("Age", case_age, sight_age),
        ("Identifying marks", case_marks, sight_marks),
    ]

    rows = []
    for label, reported, seen in candidates:
        if not reported and not seen:
            continue
        is_same = bool(reported and seen and reported.lower() == seen.lower())
        rows.append({"label": label, "reported": reported, "seen": seen, "is_same": is_same})
    return rows


@bp.route("/alerts")
@login_required
def alert_list():
    status = request.args.get("status", "pending")
    if status not in VALID_STATUS_TABS:
        status = "pending"

    db = get_db()
    count_rows = db.execute(
        """SELECT a.verification_status, COUNT(*) AS cnt
           FROM match_alert a
           JOIN missing_person_case c ON c.case_id = a.case_id
           WHERE c.reported_by = ?
           GROUP BY a.verification_status""",
        (g.user["user_id"],),
    ).fetchall()
    counts = {"pending": 0, "confirmed": 0, "rejected": 0, "all": 0}
    for r in count_rows:
        st = r["verification_status"]
        if st in counts:
            counts[st] = r["cnt"]
        counts["all"] += r["cnt"]

    where_extra = "" if status == "all" else "AND a.verification_status = ?"
    params = [g.user["user_id"]] + ([] if status == "all" else [status])
    rows = db.execute(
        f"""SELECT a.*, c.name AS case_name, c.photo AS case_photo,
                   s.media AS s_media, s.media_type AS s_type,
                   s.location AS s_location, s.date_time AS s_time, s.created_at AS s_created_at,
                   (SELECT COUNT(*) FROM match_segment ms WHERE ms.match_id = a.match_id) AS segment_count
            FROM match_alert a
            JOIN missing_person_case c ON c.case_id = a.case_id
            JOIN sighting s ON s.sighting_id = a.sighting_id
            WHERE c.reported_by = ? {where_extra}
            ORDER BY (a.verification_status = 'pending') DESC, a.similarity_score DESC, a.match_id DESC""",
        params,
    ).fetchall()

    alerts = []
    for r in rows:
        item = dict(r)
        is_video = r["s_type"] == "video" or r["frame_time_sec"] is not None
        item["similarity_label"] = _similarity_label(
            float(r["similarity_score"]),
            is_video=is_video,
            support_frames=r["support_frames"],
        )
        item["when_display"] = _format_dt(r["s_time"] or r["s_created_at"])
        seg_count = int(r["segment_count"] or 0)
        if is_video and seg_count > 0 and r["first_seen_sec"] is not None:
            item["video_appearances_text"] = (
                f"{seg_count} appearance{'s' if seg_count != 1 else ''}, "
                f"first at {_fmt_mm_ss(r['first_seen_sec'])}"
            )
        else:
            item["video_appearances_text"] = None
        if r["support_frames"] is not None and r["first_seen_sec"] is not None and r["last_seen_sec"] is not None:
            item["video_support_text"] = (
                f"Seen in {r['support_frames']} frame{'s' if r['support_frames'] != 1 else ''}, "
                f"from {_fmt_mm_ss(r['first_seen_sec'])} to {_fmt_mm_ss(r['last_seen_sec'])}"
            )
        else:
            item["video_support_text"] = None
        alerts.append(item)

    return render_template(
        "alerts.html",
        alerts=alerts,
        status_filter=status,
        counts=counts,
    )


@bp.route("/alerts/<int:match_id>")
@login_required
def alert_detail(match_id):
    db = get_db()
    alert = db.execute(
        """SELECT a.*, c.name AS case_name, c.photo AS case_photo, c.status AS case_status,
                  c.reported_by AS case_reported_by,
                  u.name AS uploader_name
           FROM match_alert a
           JOIN missing_person_case c ON c.case_id = a.case_id
           JOIN sighting s ON s.sighting_id = a.sighting_id
           JOIN users u ON u.user_id = s.submitted_by
           WHERE a.match_id = ?""",
        (match_id,),
    ).fetchone()
    if alert is None or alert["case_reported_by"] != g.user["user_id"]:
        abort(404)

    case_row = db.execute(
        "SELECT * FROM missing_person_case WHERE case_id=?", (alert["case_id"],)
    ).fetchone()
    sighting_row = db.execute(
        "SELECT * FROM sighting WHERE sighting_id=?", (alert["sighting_id"],)
    ).fetchone()

    case_dict = dict(case_row)
    sighting_dict = dict(sighting_row)

    extras = []
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='sighting_detail'").fetchone():
        extras = db.execute(
            "SELECT label, value FROM sighting_detail WHERE sighting_id=? ORDER BY detail_id",
            (alert["sighting_id"],),
        ).fetchall()

    case_extras = []
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='case_extra'").fetchone():
        case_extras = db.execute(
            "SELECT label, value FROM case_extra WHERE case_id=?",
            (alert["case_id"],),
        ).fetchall()

    extra_photos = db.execute(
        "SELECT filename, is_primary FROM case_photo WHERE case_id=? ORDER BY is_primary DESC, photo_id ASC",
        (alert["case_id"],),
    ).fetchall()

    ordered_ids = [
        r["match_id"]
        for r in db.execute(
            """SELECT a.match_id
               FROM match_alert a
               JOIN missing_person_case c ON c.case_id = a.case_id
               WHERE c.reported_by = ?
               ORDER BY (a.verification_status = 'pending') DESC, a.similarity_score DESC, a.match_id DESC""",
            (g.user["user_id"],),
        ).fetchall()
    ]
    prev_id = None
    next_id = None
    if match_id in ordered_ids:
        idx = ordered_ids.index(match_id)
        if idx > 0:
            prev_id = ordered_ids[idx - 1]
        if idx + 1 < len(ordered_ids):
            next_id = ordered_ids[idx + 1]

    score = float(alert["similarity_score"])
    score_pct = max(0, min(100, round(score * 100)))
    is_video = sighting_dict.get("media_type") == "video" or alert["frame_time_sec"] is not None
    score_label = _similarity_label(
        score,
        is_video=is_video,
        support_frames=alert["support_frames"],
    )
    applicable_threshold = (
        float(current_app.config.get("VIDEO_FACE_THRESHOLD", 0.45))
        if is_video
        else float(current_app.config.get("FACE_THRESHOLD", 0.363))
    )
    is_below_threshold = score < applicable_threshold
    rematch_max = int(current_app.config.get("REMATCH_MAX", 10))
    last_rematch_display = _format_dt(alert["last_rematch_at"]) if alert["last_rematch_at"] else ""

    video_pos = None
    if alert["frame_time_sec"] is not None:
        tsec = int(alert["frame_time_sec"])
        video_pos = f"at {tsec // 60}m {tsec % 60:02d}s"

    video_support_text = None
    if (
        alert["support_frames"] is not None
        and alert["first_seen_sec"] is not None
        and alert["last_seen_sec"] is not None
    ):
        n_frames = alert["support_frames"]
        video_support_text = (
            f"Seen in {n_frames} frame{'s' if n_frames != 1 else ''}, "
            f"from {_fmt_mm_ss(alert['first_seen_sec'])} to {_fmt_mm_ss(alert['last_seen_sec'])}"
        )

    comparison_rows = _build_comparison_rows(case_dict, sighting_dict, extras)

    raw_segments = db.execute(
        "SELECT * FROM match_segment WHERE match_id=? ORDER BY start_sec ASC, segment_id ASC",
        (match_id,),
    ).fetchall()
    timeline_max_sec = max(
        [float(alert["last_seen_sec"] or 0)] + [float(s["end_sec"]) for s in raw_segments] + [1.0]
    )
    all_segments = []
    main_segments = []
    weak_segments = []
    for s in raw_segments:
        start_s = float(s["start_sec"])
        end_s = float(s["end_sec"])
        best_s = float(s["best_sec"])
        left_pct = max(0.0, min(98.0, (start_s / timeline_max_sec) * 100.0))
        span_pct = max(2.0, ((end_s - start_s) / timeline_max_sec) * 100.0)
        if left_pct + span_pct > 100.0:
            span_pct = max(2.0, 100.0 - left_pct)
        seg_item = {
            "segment_id": s["segment_id"],
            "start_sec": start_s,
            "end_sec": end_s,
            "frame_count": int(s["frame_count"]),
            "best_score": float(s["best_score"]),
            "best_sec": best_s,
            "evidence_image": s["evidence_image"],
            "strength": s["strength"],
            "range_text": f"{_fmt_mm_ss(start_s)} - {_fmt_mm_ss(end_s)}",
            "best_sec_text": _fmt_mm_ss(best_s),
            "jump_sec": max(0.0, round(best_s - 1.0, 2)),
            "left_pct": round(left_pct, 2),
            "width_pct": round(span_pct, 2),
        }
        all_segments.append(seg_item)
        if s["strength"] == "weak":
            weak_segments.append(seg_item)
        else:
            main_segments.append(seg_item)

    return render_template(
        "alert_detail.html",
        alert=alert,
        case=case_dict,
        sighting=sighting_dict,
        extras=extras,
        case_extras=case_extras,
        extra_photos=extra_photos,
        comparison_rows=comparison_rows,
        prev_id=prev_id,
        next_id=next_id,
        score_pct=score_pct,
        score_label=score_label,
        when_display=_format_dt(sighting_dict.get("date_time") or sighting_dict.get("created_at")),
        uploaded_display=_format_dt(sighting_dict.get("created_at")),
        video_pos=video_pos,
        video_support_text=video_support_text,
        is_below_threshold=is_below_threshold,
        rematch_max=rematch_max,
        last_rematch_display=last_rematch_display,
        is_video=is_video,
        all_segments=all_segments,
        main_segments=main_segments,
        weak_segments=weak_segments,
        processing_note=sighting_dict.get("processing_note") or "",
    )


@bp.route("/alerts/<int:match_id>/<action>", methods=["POST"])
@login_required
def alert_decide(match_id, action):
    if action not in ("confirm", "reject"):
        abort(404)
    db = get_db()
    cur = db.execute(
        """UPDATE match_alert SET verification_status=?, verified_by=?
           WHERE match_id=? AND case_id IN
                 (SELECT case_id FROM missing_person_case WHERE reported_by=?)""",
        ("confirmed" if action == "confirm" else "rejected",
         g.user["user_id"], match_id, g.user["user_id"]),
    )
    db.commit()
    if not cur.rowcount:
        abort(404)
    flash(
        "Match confirmed as the same person."
        if action == "confirm"
        else "Marked as not the same person."
    )
    return redirect(url_for("alerts.alert_detail", match_id=match_id))


@bp.route("/alerts/<int:match_id>/reopen", methods=["POST"])
@login_required
def alert_reopen(match_id):
    db = get_db()
    cur = db.execute(
        """UPDATE match_alert SET verification_status='pending', verified_by=NULL
           WHERE match_id=? AND case_id IN
                 (SELECT case_id FROM missing_person_case WHERE reported_by=?)""",
        (match_id, g.user["user_id"]),
    )
    db.commit()
    if not cur.rowcount:
        abort(404)
    flash("Match reopened for review.")
    return redirect(url_for("alerts.alert_detail", match_id=match_id))


@bp.route("/alerts/<int:match_id>/rematch", methods=["POST"])
@login_required
def alert_rematch(match_id):
    db = get_db()
    alert = db.execute(
        """SELECT a.*, c.reported_by AS case_reported_by, s.media_type AS s_type
           FROM match_alert a
           JOIN missing_person_case c ON c.case_id = a.case_id
           JOIN sighting s ON s.sighting_id = a.sighting_id
           WHERE a.match_id = ?""",
        (match_id,),
    ).fetchone()
    if alert is None or alert["case_reported_by"] != g.user["user_id"]:
        abort(404)

    if alert["verification_status"] == "confirmed":
        flash("Confirmed matches cannot be re-run.")
        return redirect(url_for("alerts.alert_detail", match_id=match_id))

    rematch_max = int(current_app.config.get("REMATCH_MAX", 10))
    if (alert["rematch_count"] or 0) >= rematch_max:
        flash("You have reached the re-run limit for this match.")
        return redirect(url_for("alerts.alert_detail", match_id=match_id))

    if alert["rematch_status"] == "running":
        flash("A re-run is already in progress for this match.")
        return redirect(url_for("alerts.alert_detail", match_id=match_id))

    is_video = alert["s_type"] == "video" or alert["frame_time_sec"] is not None
    if is_video:
        db.execute(
            "UPDATE match_alert SET rematch_status='running', rematch_note=NULL WHERE match_id=?",
            (match_id,),
        )
        db.commit()
        start_video_rematch(current_app._get_current_object(), match_id)
        flash("Re-run started. This page updates when it finishes.")
        return redirect(url_for("alerts.alert_detail", match_id=match_id))

    res = matching.rematch_alert(db, match_id)
    if res["result"] == "updated":
        flash(
            f"Matching re-run. Score {res['old_score']:.2f} -> {res['new_score']:.2f}. "
            "Still above the threshold."
        )
    elif res["result"] == "below_threshold":
        flash(
            f"Matching re-run. Score is now {res['new_score']:.2f}, below the threshold. "
            "Please check the photos carefully."
        )
    elif res["result"] == "no_face":
        flash("No usable face found this time. The previous result was kept.")
    else:
        flash(f"Re-run failed: {res.get('note') or 'unknown error'}")
    return redirect(url_for("alerts.alert_detail", match_id=match_id))


@bp.route("/alerts/<int:match_id>/rematch-status")
@login_required
def alert_rematch_status(match_id):
    row = get_db().execute(
        """SELECT a.rematch_status, a.rematch_note, a.rematch_count, c.reported_by
           FROM match_alert a
           JOIN missing_person_case c ON c.case_id = a.case_id
           WHERE a.match_id = ?""",
        (match_id,),
    ).fetchone()
    if row is None or row["reported_by"] != g.user["user_id"]:
        abort(404)
    return jsonify({
        "status": row["rematch_status"],
        "note": row["rematch_note"],
        "rematch_count": row["rematch_count"],
    })
