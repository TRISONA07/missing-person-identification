"""Registration, login, logout and the access-control decorators."""
import sqlite3
import time
from functools import wraps

from flask import (Blueprint, abort, flash, g, redirect, render_template,
                   request, session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash

from . import notify
from .db import get_db

bp = Blueprint("auth", __name__)

DOMAIN_TYPOS = {
    "gamil.com": "gmail.com",
    "gmial.com": "gmail.com",
    "gmail.co": "gmail.com",
    "gnail.com": "gmail.com",
    "yahho.com": "yahoo.com",
    "hotmial.com": "hotmail.com",
    "outlok.com": "outlook.com",
}


@bp.before_app_request
def load_user():
    """Runs before every request: attach the logged-in user (or None) to `g`."""
    uid = session.get("user_id")
    g.user = None
    if uid is not None:
        g.user = get_db().execute("SELECT * FROM users WHERE user_id=?", (uid,)).fetchone()


def login_required(view):
    @wraps(view)
    def wrapped(*a, **kw):
        if g.user is None:
            return redirect(url_for("auth.login"))
        return view(*a, **kw)
    return wrapped


def role_required(*roles):
    def deco(view):
        @wraps(view)
        @login_required
        def wrapped(*a, **kw):
            if g.user["role"] not in roles:
                abort(403)
            return view(*a, **kw)
        return wrapped
    return deco


def index():
    return redirect(url_for("cases.dashboard") if g.user else url_for("auth.login"))


@bp.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form["name"].strip()
        email = request.form["email"].strip().lower()
        password = request.form["password"]
        if not name or not email or len(password) < 6:
            flash("Name, email and a password of 6+ characters are required.")
        else:
            try:
                db = get_db()
                db.execute(
                    "INSERT INTO users (name, email, phone, password_hash) VALUES (?,?,?,?)",
                    (name, email, request.form.get("phone", ""), generate_password_hash(password)),
                )
                db.commit()
                if "@" in email:
                    local, domain = email.split("@", 1)
                    if domain in DOMAIN_TYPOS:
                        flash(f"Did you mean {local}@{DOMAIN_TYPOS[domain]}?")
                flash("Registered. Please log in.")
                return redirect(url_for("auth.login"))
            except sqlite3.IntegrityError:
                flash("That email is already registered.")
    return render_template("register.html")


@bp.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        user = get_db().execute(
            "SELECT * FROM users WHERE email=?", (request.form["email"].strip().lower(),)
        ).fetchone()
        if user and check_password_hash(user["password_hash"], request.form["password"]):
            session.clear()
            session["user_id"] = user["user_id"]
            return redirect(url_for("cases.dashboard"))
        flash("Invalid email or password.")
    return render_template("login.html")


@bp.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("auth.login"))


@bp.route("/account", methods=["GET", "POST"])
@login_required
def account():
    if request.method == "POST":
        notify_email = 1 if request.form.get("notify_email") else 0
        db = get_db()
        db.execute(
            "UPDATE users SET notify_email=? WHERE user_id=?",
            (notify_email, g.user["user_id"]),
        )
        db.commit()
        flash("Notification preferences saved.")
        return redirect(url_for("auth.account"))
    return render_template("account.html")


@bp.route("/account/test-email", methods=["POST"])
@login_required
def account_test_email():
    now = time.time()
    last_ts = session.get("last_test_email_ts")
    if last_ts is not None and (now - float(last_ts)) < 60:
        flash("Please wait 60 seconds before sending another test email.")
        return redirect(url_for("auth.account"))

    session["last_test_email_ts"] = now
    try:
        msg = notify.build_test_email(g.user["email"])
        status = notify.send_email(msg)
        if status == "disabled":
            flash("Email is not configured on this server (SMTP settings missing)")
        else:
            flash(f"Test email sent to {g.user['email']}")
    except Exception as exc:
        flash(f"Failed to send test email: {exc}")
    return redirect(url_for("auth.account"))
