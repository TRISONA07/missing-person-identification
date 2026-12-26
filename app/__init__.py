"""Application factory: builds and configures the Flask app."""
import os
import threading

from .timing import init_timing
from flask import Flask, g

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_warmed_up = False
_warmup_lock = threading.Lock()


def create_app(test_config=None):
    app = Flask(__name__)
    app.config.update(
        SECRET_KEY=os.environ.get("SECRET_KEY", "change-me-in-production"),
        DATABASE=os.path.join(BASE_DIR, "app.db"),
        UPLOAD_DIR=os.path.join(BASE_DIR, "uploads"),
        MAX_CONTENT_LENGTH=200 * 1024 * 1024,  # 200 MB uploads
        FACE_THRESHOLD=float(os.environ.get("FACE_THRESHOLD", 0.363)),
        SIGHTING_LOOKBACK_DAYS=int(os.environ.get("SIGHTING_LOOKBACK_DAYS", 90)),
        MAX_CASE_EDITS=int(os.environ.get("MAX_CASE_EDITS", 1)),
    )
    if test_config:
        app.config.update(test_config)
    os.makedirs(app.config["UPLOAD_DIR"], exist_ok=True)

    from . import alerts, auth, cases, db, sightings
    db.init_app(app)
    if os.path.exists(app.config["DATABASE"]):
        with app.app_context():
            db.migrate_db()
    app.register_blueprint(auth.bp)
    app.register_blueprint(cases.bp)
    app.register_blueprint(sightings.bp)
    app.register_blueprint(alerts.bp)
    app.add_url_rule("/", endpoint="index", view_func=auth.index)

    @app.context_processor
    def inject_pending_matches():
        if not getattr(g, "user", None):
            return {"pending_matches": 0}
        try:
            count = db.get_db().execute(
                """SELECT COUNT(*) FROM match_alert a
                   JOIN missing_person_case c ON c.case_id = a.case_id
                   WHERE a.verification_status = 'pending'
                     AND c.reported_by = ?""",
                (g.user["user_id"],),
            ).fetchone()[0]
            return {"pending_matches": int(count)}
        except Exception:
            return {"pending_matches": 0}
    init_timing(app)

    if not app.config.get("TESTING"):
        global _warmed_up
        with _warmup_lock:
            if not _warmed_up:
                from . import face
                _warmed_up = True
                threading.Thread(target=face.warm_up, daemon=True).start()

    return app
