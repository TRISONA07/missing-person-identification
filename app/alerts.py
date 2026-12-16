"""Potential-match alerts. Each user reviews matches for the cases THEY reported."""
from flask import Blueprint, abort, flash, g, redirect, render_template, url_for

from .auth import login_required
from .db import get_db

bp = Blueprint("alerts", __name__)


@bp.route("/alerts")
@login_required
def alert_list():
    alerts = get_db().execute(
        """SELECT a.*, c.name AS case_name, c.photo AS case_photo,
                  s.media AS s_media, s.media_type AS s_type,
                  s.location AS s_location, s.date_time AS s_time
           FROM match_alert a
           JOIN missing_person_case c ON c.case_id = a.case_id
           JOIN sighting s ON s.sighting_id = a.sighting_id
           WHERE c.reported_by = ?
           ORDER BY (a.verification_status = 'pending') DESC, a.similarity_score DESC""",
        (g.user["user_id"],),
    ).fetchall()
    return render_template("alerts.html", alerts=alerts)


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
    flash(f"Match {match_id} {action}ed.")
    return redirect(url_for("alerts.alert_list"))
