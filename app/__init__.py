"""Application factory: builds and configures the Flask app."""
import os

from flask import Flask

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def create_app(test_config=None):
    app = Flask(__name__)
    app.config.update(
        SECRET_KEY=os.environ.get("SECRET_KEY", "change-me-in-production"),
        DATABASE=os.path.join(BASE_DIR, "app.db"),
        UPLOAD_DIR=os.path.join(BASE_DIR, "uploads"),
        MAX_CONTENT_LENGTH=200 * 1024 * 1024,  # 200 MB uploads
        FACE_THRESHOLD=float(os.environ.get("FACE_THRESHOLD", 0.363)),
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
    return app
