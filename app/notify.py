"""Email notifications for new potential matches."""
from email.message import EmailMessage
import html
import os
import smtplib
import threading
import time
import traceback

from flask import current_app

from .db import open_db

_NOTIFY_LOCK = threading.Lock()
_NOTIFIER_STARTED = False
_NOTIFIER_START_LOCK = threading.Lock()


def _sanitize_header(text):
    """Strip CR and LF to prevent email header injection."""
    return (text or "").replace("\r", " ").replace("\n", " ").strip()


def build_email(user, groups, base_url):
    """Build an EmailMessage summarizing new pending matches for one case owner.
    groups = [(case_name, case_id, new_count), ...].
    Never includes photos, locations, uploader details, or similarity scores."""
    total_new = sum(int(cnt) for _, _, cnt in groups)
    subject = _sanitize_header(
        f"MPID Alert: {total_new} new possible match{'es' if total_new != 1 else ''} "
        f"for your case{'s' if len(groups) != 1 else ''}"
    )[:120]

    safe_name = _sanitize_header(user["name"]) or "there"
    safe_to = _sanitize_header(user["email"])
    sender = _sanitize_header(
        current_app.config.get("MAIL_FROM")
        or current_app.config.get("SMTP_USER")
        or "noreply@localhost"
    )
    alerts_url = f"{(base_url or 'http://127.0.0.1:5000').rstrip('/')}/alerts"

    lines = [
        f"Hello {safe_name},",
        "",
        "New possible facial matches have been found for your reported case(s):",
        "",
    ]
    html_items = []
    for case_name, _case_id, cnt in groups:
        clean_case = _sanitize_header(case_name)
        cnt_int = int(cnt)
        line = f"{clean_case}: {cnt_int} new possible match{'es' if cnt_int != 1 else ''}"
        lines.append(f"- {line}")
        html_items.append(f"<li>{html.escape(line)}</li>")

    lines.extend([
        "",
        f"Review matches: {alerts_url}",
        "",
        "This is an automatic AI suggestion. Please compare the photos yourself before acting. "
        "If the person may be in danger, contact the police (100 / 112 in India).",
        "You can turn these emails off on your Account page.",
    ])

    html_body = (
        f"<html><body style='font-family:sans-serif;color:#111827;line-height:1.5;'>"
        f"<p>Hello {html.escape(safe_name)},</p>"
        f"<p>New possible facial matches have been found for your reported case(s):</p>"
        f"<ul>{''.join(html_items)}</ul>"
        f"<p><a href='{html.escape(alerts_url)}' "
        f"style='display:inline-block;padding:10px 16px;background:#14B8A6;color:#ffffff;"
        f"text-decoration:none;border-radius:6px;font-weight:600;'>Review matches</a></p>"
        f"<p style='font-size:13px;color:#475569;'>"
        f"This is an automatic AI suggestion. Please compare the photos yourself before acting. "
        f"If the person may be in danger, contact the police (100 / 112 in India).</p>"
        f"<p style='font-size:12px;color:#64748B;'>"
        f"You can turn these emails off on your Account page.</p>"
        f"</body></html>"
    )

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = safe_to
    msg.set_content("\n".join(lines))
    msg.add_alternative(html_body, subtype="html")
    return msg


def build_test_email(to_email):
    """Build a short test EmailMessage."""
    safe_to = _sanitize_header(to_email)
    sender = _sanitize_header(
        current_app.config.get("MAIL_FROM")
        or current_app.config.get("SMTP_USER")
        or "noreply@localhost"
    )
    msg = EmailMessage()
    msg["Subject"] = "MPID Test Email"
    msg["From"] = sender
    msg["To"] = safe_to
    msg.set_content("This is a test email from MPID Alert. Your SMTP settings are working.")
    return msg


def send_email(msg):
    """Send an EmailMessage using configured SMTP settings, or log if SMTP_HOST is empty."""
    smtp_host = (current_app.config.get("SMTP_HOST") or "").strip()
    if not smtp_host:
        print(f"[email disabled] would email {msg['To']}: {msg['Subject']}")
        return "disabled"

    smtp_port = int(current_app.config.get("SMTP_PORT") or 587)
    smtp_user = (current_app.config.get("SMTP_USER") or "").strip()
    smtp_password = current_app.config.get("SMTP_PASSWORD") or ""

    with smtplib.SMTP(smtp_host, smtp_port, timeout=20) as server:
        server.starttls()
        if smtp_user:
            server.login(smtp_user, smtp_password)
        server.send_message(msg)
    return "sent"


def send_pending_notifications(app):
    """Batch and send email notifications for new pending alerts. Never raises."""
    with _NOTIFY_LOCK:
        with app.app_context():
            db = None
            try:
                db = open_db()
                batch_sec = int(app.config.get("NOTIFY_BATCH_SECONDS", 45))
                max_attempts = int(app.config.get("NOTIFY_MAX_ATTEMPTS", 3))
                base_url = app.config.get("APP_BASE_URL", "http://127.0.0.1:5000")

                if batch_sec > 0:
                    rows = db.execute(
                        """SELECT a.match_id, a.case_id, c.name AS case_name,
                                  u.user_id, u.name AS user_name, u.email AS user_email, u.notify_email
                           FROM match_alert a
                           JOIN missing_person_case c ON c.case_id = a.case_id
                           JOIN users u ON u.user_id = c.reported_by
                           WHERE a.notified_at IS NULL
                             AND a.verification_status = 'pending'
                             AND a.notify_attempts < ?
                             AND (a.created_at IS NULL OR a.created_at <= datetime('now', ?))
                           ORDER BY u.user_id, a.case_id, a.match_id""",
                        (max_attempts, f"-{batch_sec} seconds"),
                    ).fetchall()
                else:
                    rows = db.execute(
                        """SELECT a.match_id, a.case_id, c.name AS case_name,
                                  u.user_id, u.name AS user_name, u.email AS user_email, u.notify_email
                           FROM match_alert a
                           JOIN missing_person_case c ON c.case_id = a.case_id
                           JOIN users u ON u.user_id = c.reported_by
                           WHERE a.notified_at IS NULL
                             AND a.verification_status = 'pending'
                             AND a.notify_attempts < ?
                           ORDER BY u.user_id, a.case_id, a.match_id""",
                        (max_attempts,),
                    ).fetchall()

                if not rows:
                    return 0

                opted_out_ids = [r["match_id"] for r in rows if not r["notify_email"]]
                if opted_out_ids:
                    placeholders = ",".join("?" for _ in opted_out_ids)
                    db.execute(
                        f"UPDATE match_alert SET notified_at = datetime('now') WHERE match_id IN ({placeholders})",
                        opted_out_ids,
                    )
                    db.commit()

                by_owner = {}
                for r in rows:
                    if not r["notify_email"]:
                        continue
                    uid = r["user_id"]
                    owner_entry = by_owner.setdefault(
                        uid,
                        {
                            "user": {"user_id": uid, "name": r["user_name"], "email": r["user_email"]},
                            "cases": {},
                            "match_ids": [],
                        },
                    )
                    cid = r["case_id"]
                    if cid not in owner_entry["cases"]:
                        owner_entry["cases"][cid] = [r["case_name"], cid, 0]
                    owner_entry["cases"][cid][2] += 1
                    owner_entry["match_ids"].append(r["match_id"])

                sent_emails = 0
                for owner_entry in by_owner.values():
                    groups = [tuple(g) for g in owner_entry["cases"].values()]
                    match_ids = owner_entry["match_ids"]
                    placeholders = ",".join("?" for _ in match_ids)
                    try:
                        msg = build_email(owner_entry["user"], groups, base_url)
                        send_email(msg)
                        db.execute(
                            f"""UPDATE match_alert
                                SET notified_at = datetime('now'), notify_error = NULL
                                WHERE match_id IN ({placeholders})""",
                            match_ids,
                        )
                        db.commit()
                        sent_emails += 1
                    except Exception as exc:
                        err = str(exc)[:300]
                        db.execute(
                            f"""UPDATE match_alert
                                SET notify_attempts = notify_attempts + 1, notify_error = ?
                                WHERE match_id IN ({placeholders})""",
                            [err, *match_ids],
                        )
                        db.commit()
                return sent_emails
            except Exception:
                traceback.print_exc()
                return 0
            finally:
                if db is not None:
                    db.close()


def start_notifier(app):
    """Start the background email notifier daemon thread (once per live process)."""
    if app.config.get("TESTING") or not app.config.get("NOTIFIER_ENABLED", True):
        return None
    if app.debug and os.environ.get("WERKZEUG_RUN_MAIN") != "true":
        return None

    global _NOTIFIER_STARTED
    with _NOTIFIER_START_LOCK:
        if _NOTIFIER_STARTED:
            return None
        _NOTIFIER_STARTED = True

    def _loop():
        while True:
            time.sleep(15)
            send_pending_notifications(app)

    t = threading.Thread(target=_loop, daemon=True)
    t.start()
    return t
