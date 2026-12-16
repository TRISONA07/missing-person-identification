import io

import numpy as np
import pytest

from app import create_app, face

PNG = bytes.fromhex("89504e470d0a1a0a")  # tiny fake PNG header, enough for upload tests


@pytest.fixture
def app(tmp_path):
    app = create_app({"TESTING": True,
                      "DATABASE": str(tmp_path / "test.db"),
                      "UPLOAD_DIR": str(tmp_path / "uploads")})
    app.test_cli_runner().invoke(args=["init-db"])
    return app


@pytest.fixture
def client(app):
    return app.test_client()


def register_and_login(client, email="a@x.com", name="A"):
    client.post("/register", data=dict(name=name, email=email, password="secret1"))
    client.post("/login", data=dict(email=email, password="secret1"))


def set_role(app, email, role):
    from app.db import get_db
    with app.app_context():
        db = get_db()
        db.execute("UPDATE users SET role=? WHERE email=?", (role, email))
        db.commit()


def test_login_required(client):
    assert client.get("/dashboard").status_code == 302
    assert client.get("/alerts").status_code == 302


def test_public_cannot_open_admin_page(client):
    register_and_login(client)
    assert client.get("/admin/cases").status_code == 403


def test_case_publishes_immediately_and_accepts_sighting(app, client, monkeypatch):
    monkeypatch.setattr(face, "embed_best", lambda p: np.array([1, 0, 0], dtype=np.float32))
    monkeypatch.setattr(face, "analyze", lambda p: (np.zeros((120, 120, 3), dtype=np.uint8), []))

    register_and_login(client, email="reporter@x.com", name="Reporter")
    r = client.post("/cases/new", content_type="multipart/form-data",
                    data=dict(name="Test", age="9", photo=(io.BytesIO(PNG), "p.png")))
    assert r.status_code == 302

    # Immediately visible to another user on /dashboard without admin approval
    client.get("/logout")
    register_and_login(client, email="viewer@x.com", name="Viewer")
    dash = client.get("/dashboard")
    assert dash.status_code == 200
    assert "Test" in dash.get_data(as_text=True)

    r = client.post(
        "/sightings/new",
        content_type="multipart/form-data",
        data=dict(
            location="Y",
            sighting_date="2026-12-07",
            sighting_time="14:30",
            case_id="1",
            media=(io.BytesIO(PNG), "s.png"),
        ),
    )
    assert r.status_code == 302


def test_bad_file_type_rejected(client):
    register_and_login(client)
    r = client.post("/cases/new", content_type="multipart/form-data",
                    data=dict(name="T", photo=(io.BytesIO(b"x"), "evil.exe")))
    assert r.status_code == 200  # stays on form with a flash message

    r2 = client.post(
        "/cases/new",
        content_type="multipart/form-data",
        data={
            "name": "T2",
            "photo": [(io.BytesIO(PNG), "ok.png"), (io.BytesIO(b"x"), "bad.exe")],
        },
    )
    assert r2.status_code == 200


def test_expanded_missing_person_form_and_multi_photo(app, client, monkeypatch):
    monkeypatch.setattr(face, "embed_best", lambda p: None)
    register_and_login(client, email="owner@x.com", name="Owner")
    r = client.post(
        "/cases/new",
        content_type="multipart/form-data",
        data={
            "name": "Ravi Kumar",
            "age": "14",
            "gender": "Male",
            "height": "5 ft 2 in",
            "body_type": "Slim",
            "skin_tone": "Medium",
            "distinguishing_marks": "Small scar on left cheek",
            "other_identifying_features": "Wears braces",
            "clothing_type": "School uniform",
            "top_color": "White",
            "bottom_color": "Navy blue",
            "footwear": "Black shoes",
            "accessories": "Silver wristwatch",
            "last_seen_datetime": "2026-12-07T16:30",
            "last_known_location": "Central Bus Stand, Platform 2",
            "circumstances": "Did not board return bus after school",
            "belongings": "Blue backpack",
            "other_details": "Speaks Hindi and Kannada",
            "additional_notes": "Has mild asthma",
            "reporter_name": "Sita Kumar",
            "reporter_phone": "9998887776",
            "reporter_relationship": "Mother",
            "photo": [(io.BytesIO(PNG), "front.png"), (io.BytesIO(PNG), "side.png")],
        },
    )
    assert r.status_code == 302

    detail = client.get("/cases/1")
    assert detail.status_code == 200
    body = detail.get_data(as_text=True)
    for expected in [
        "Ravi Kumar",
        "5 ft 2 in",
        "Slim",
        "Medium",
        "Small scar on left cheek",
        "Wears braces",
        "School uniform",
        "White",
        "Navy blue",
        "Black shoes",
        "Silver wristwatch",
        "2026-12-07T16:30",
        "Central Bus Stand, Platform 2",
        "Did not board return bus after school",
        "Blue backpack",
        "Speaks Hindi and Kannada",
        "Has mild asthma",
        "Sita Kumar",
        "9998887776",
        "Mother",
    ]:
        assert expected in body
    assert body.count('/media/') == 2


def test_dashboard_multi_user_active_cases_and_privacy(app, client, monkeypatch):
    monkeypatch.setattr(face, "embed_best", lambda p: None)
    monkeypatch.setattr(face, "analyze", lambda p: (np.zeros((120, 120, 3), dtype=np.uint8), []))

    # User 1 publishes a case immediately with sensitive reporter contact info
    register_and_login(client, email="u1@x.com", name="User One")
    client.post(
        "/cases/new",
        content_type="multipart/form-data",
        data={
            "name": "Active Case One",
            "last_known_location": "North Gate",
            "reporter_name": "Secret Reporter 1",
            "reporter_phone": "1112223334",
            "reporter_relationship": "Uncle",
            "photo": (io.BytesIO(PNG), "u1.png"),
        },
    )

    # User 2 publishes 2 cases, then resolves case 3
    client.get("/logout")
    register_and_login(client, email="u2@x.com", name="User Two")
    for cname in ("Active Case Two", "Resolved Case Person"):
        client.post(
            "/cases/new",
            content_type="multipart/form-data",
            data={"name": cname, "photo": (io.BytesIO(PNG), "u2.png")},
        )
    client.post("/cases/3/resolve")

    # User 3 (ordinary public user) logs in and checks dashboard + case details
    client.get("/logout")
    register_and_login(client, email="u3@x.com", name="User Three")
    dash = client.get("/dashboard")
    assert dash.status_code == 200
    dash_html = dash.get_data(as_text=True)

    assert "Active Case One" in dash_html
    assert "Active Case Two" in dash_html
    assert "Approved" in dash_html
    assert "Resolved Case Person" not in dash_html
    assert "1112223334" not in dash_html
    assert "Secret Reporter 1" not in dash_html
    assert "Mark as Resolved" not in dash_html

    # User 3 can view active case details, but NOT contact details
    c1 = client.get("/cases/1")
    assert c1.status_code == 200
    c1_html = c1.get_data(as_text=True)
    assert "Active Case One" in c1_html
    assert "1112223334" not in c1_html
    assert "Secret Reporter 1" not in c1_html
    assert "Uncle" not in c1_html

    # User 3 cannot view resolved case or resolve User 1's case
    assert client.get("/cases/3").status_code == 403
    assert client.post("/cases/1/resolve").status_code == 403

    # Authorized staff user CAN view reporter contact info
    client.get("/logout")
    register_and_login(client, email="staff@x.com", name="Staff")
    set_role(app, "staff@x.com", "authorized")
    staff_c1 = client.get("/cases/1")
    assert staff_c1.status_code == 200
    staff_html = staff_c1.get_data(as_text=True)
    assert "Secret Reporter 1" in staff_html
    assert "1112223334" in staff_html
    assert "Uncle" in staff_html

    # Owner resolves case 1 -> removed from active dashboard
    client.get("/logout")
    client.post("/login", data=dict(email="u1@x.com", password="secret1"))
    res = client.post("/cases/1/resolve", data={"next": "dashboard"})
    assert res.status_code == 302
    dash_after = client.get("/dashboard").get_data(as_text=True)
    active_section = dash_after.split("My reports")[0]
    assert "Active Case One" not in active_section
    assert "Resolved" in dash_after.split("My reports")[1]

    # Sighting form loads with prominent upload/location/datetime + collapsible Additional Details
    s_get = client.get("/sightings/new?case_id=2")
    assert s_get.status_code == 200
    s_html = s_get.get_data(as_text=True)
    assert "Report a sighting" in s_html
    assert "Additional Details (Optional)" in s_html
    assert "Linked to" in s_html
    for forbidden in ("person_gender", "top_color", "bottom_color", "extra_label", "height_build"):
        assert forbidden not in s_html

    # Missing mandatory media, empty file, bad file type, missing location, missing date/time are rejected
    assert client.post(
        "/sightings/new",
        content_type="multipart/form-data",
        data={"location": "Market Road", "sighting_date": "2026-12-07", "sighting_time": "18:00"},
    ).status_code == 200

    assert client.post(
        "/sightings/new",
        content_type="multipart/form-data",
        data={
            "location": "Market Road",
            "sighting_date": "2026-12-07",
            "sighting_time": "18:00",
            "media": (io.BytesIO(b""), "empty.png"),
        },
    ).status_code == 200

    assert client.post(
        "/sightings/new",
        content_type="multipart/form-data",
        data={
            "case_id": "2",
            "location": "Market Road",
            "sighting_date": "2026-12-07",
            "sighting_time": "18:00",
            "media": (io.BytesIO(b"x"), "bad.exe"),
        },
    ).status_code == 200

    assert client.post(
        "/sightings/new",
        content_type="multipart/form-data",
        data={
            "location": "   ",
            "sighting_date": "2026-12-07",
            "sighting_time": "18:00",
            "media": (io.BytesIO(PNG), "ok.png"),
        },
    ).status_code == 200

    assert client.post(
        "/sightings/new",
        content_type="multipart/form-data",
        data={
            "location": "Market Road",
            "sighting_date": "2026-12-07",
            "media": (io.BytesIO(PNG), "ok.png"),
        },
    ).status_code == 200

    # Multiple uploads + mandatory fields + optional Additional Details succeed
    s_ok = client.post(
        "/sightings/new",
        content_type="multipart/form-data",
        data={
            "case_id": "2",
            "sighting_date": "2026-12-07",
            "sighting_time": "18:00",
            "location": "Metro Exit B",
            "clothing_description": "Blue jacket and black pants",
            "appearance_details": "Short hair, wearing glasses",
            "activities_observed": "Walking towards bus stop",
            "description": "Looked hurried",
            "contact_name": "Witness One",
            "contact_phone": "5551234567",
            "media": [(io.BytesIO(PNG), "ev1.png"), (io.BytesIO(b"\x00" * 64), "ev2.mp4")],
        },
    )
    assert s_ok.status_code == 302
    assert "/sightings/" in s_ok.location

    sighting_page = client.get(s_ok.location).get_data(as_text=True)
    assert "AI Facial Matching Summary" in sighting_page
    assert "Metro Exit B" in sighting_page
    assert "Walking towards bus stop" in sighting_page

    # Case owner (u2) sees both uploaded media and optional fields on case 2 detail
    client.get("/logout")
    client.post("/login", data=dict(email="u2@x.com", password="secret1"))
    detail_with_sighting = client.get("/cases/2").get_data(as_text=True)
    for expected in [
        "Metro Exit B",
        "2026-12-07 18:00",
        "Blue jacket and black pants",
        "Short hair, wearing glasses",
        "Walking towards bus stop",
        "Looked hurried",
        "Witness One",
        "5551234567",
    ]:
        assert expected in detail_with_sighting


def test_matching_creates_alert_only_above_threshold_and_owner_only_review(app, client, monkeypatch):
    blank = np.zeros((120, 120, 3), dtype=np.uint8)
    monkeypatch.setattr(face, "embed_best", lambda p: np.array([1, 0, 0], dtype=np.float32))

    # Reporter A publishes a case immediately (indexed automatically)
    register_and_login(client, email="caseowner@x.com", name="Case Owner")
    client.post(
        "/cases/new",
        content_type="multipart/form-data",
        data={"name": "Asha Rao", "photo": (io.BytesIO(PNG), "asha.png")},
    )

    # User B uploads a group sighting where face 2 matches Asha Rao, then a stranger sighting
    client.get("/logout")
    register_and_login(client, email="spotter@x.com", name="Spotter")

    monkeypatch.setattr(
        face,
        "analyze",
        lambda p: (
            blank.copy(),
            [
                ((5, 5, 30, 30), np.array([0, 1, 0], dtype=np.float32)),
                ((60, 60, 30, 30), np.array([0.99, 0.1, 0], dtype=np.float32)),
            ],
        ),
    )
    r1 = client.post(
        "/sightings/new",
        content_type="multipart/form-data",
        data={
            "location": "Central Park",
            "sighting_date": "2026-12-07",
            "sighting_time": "09:15",
            "media": (io.BytesIO(PNG), "group.png"),
        },
    )
    assert r1.status_code == 302

    # Dissimilar face only -> no alert created
    monkeypatch.setattr(
        face,
        "analyze",
        lambda p: (blank.copy(), [((5, 5, 30, 30), np.array([0, 1, 0], dtype=np.float32))]),
    )
    r2 = client.post(
        "/sightings/new",
        content_type="multipart/form-data",
        data={
            "location": "Station Road",
            "sighting_date": "2026-12-07",
            "sighting_time": "10:00",
            "media": (io.BytesIO(PNG), "stranger.png"),
        },
    )
    assert r2.status_code == 302

    # User B (not the case reporter) sees NO alerts for User A's case and gets 404 on POST confirm
    other_alerts = client.get("/alerts")
    assert other_alerts.status_code == 200
    assert "No matches yet." in other_alerts.get_data(as_text=True)
    assert "Asha Rao" not in other_alerts.get_data(as_text=True)
    assert client.post("/alerts/1/confirm").status_code == 404

    # Case owner logs in, sees the alert with match_1.jpg and can confirm it
    client.get("/logout")
    client.post("/login", data=dict(email="caseowner@x.com", password="secret1"))
    owner_page = client.get("/alerts").get_data(as_text=True)
    assert owner_page.count("Same person") == 1
    assert "match_1.jpg" in owner_page
    assert "Green box = suspected match" in owner_page

    assert client.post("/alerts/1/confirm").status_code == 302
    assert "confirmed" in client.get("/alerts").get_data(as_text=True)


def test_all_pages_static_assets_and_stats_accuracy(app, client, monkeypatch):
    monkeypatch.setattr(face, "embed_best", lambda p: None)

    for asset in ("/static/css/theme.css", "/static/css/components.css", "/static/js/app.js"):
        res = client.get(asset)
        assert res.status_code == 200

    assert "Sign in to MPID" in client.get("/login").get_data(as_text=True)
    assert "Create an account" in client.get("/register").get_data(as_text=True)

    register_and_login(client, email="adm@x.com", name="Admin")
    app.test_cli_runner().invoke(args=["make-admin", "adm@x.com"])

    for cname in ("Case One", "Case Two"):
        client.post(
            "/cases/new",
            content_type="multipart/form-data",
            data={"name": cname, "photo": (io.BytesIO(PNG), "c.png")},
        )

    dash = client.get("/dashboard").get_data(as_text=True)
    assert "theme.css" in dash and "components.css" in dash and "app.js" in dash
    assert 'class="nav-link is-active"' in dash
    assert 'data-status="approved"' in dash
    assert "Matches" in dash

    for path in ("/cases/new", "/cases/1", "/sightings/new", "/alerts", "/admin/cases", "/admin/users"):
        page = client.get(path)
        assert page.status_code == 200
        assert "MPID Alert" in page.get_data(as_text=True)


def test_delete_case_owner_only_and_cleanup(app, client, monkeypatch):
    import os
    from app.db import get_db

    blank = np.zeros((120, 120, 3), dtype=np.uint8)
    monkeypatch.setattr(face, "embed_best", lambda p: np.array([1, 0, 0], dtype=np.float32))
    monkeypatch.setattr(
        face,
        "analyze",
        lambda p: (blank.copy(), [((10, 10, 40, 40), np.array([0.99, 0.1, 0], dtype=np.float32))]),
    )

    # Logged-out POST redirects to login
    assert client.post("/cases/1/delete").status_code == 302
    assert "/login" in client.post("/cases/1/delete").location

    # Owner creates a multi-photo case
    register_and_login(client, email="owner@x.com", name="Owner")
    client.post(
        "/cases/new",
        content_type="multipart/form-data",
        data={
            "name": "Delete Me",
            "photo": [(io.BytesIO(PNG), "p1.png"), (io.BytesIO(PNG), "p2.png")],
        },
    )
    assert "Delete case" in client.get("/cases/1").get_data(as_text=True)

    # Another user submits a sighting linked to case 1 -> creates match_alert + match_1.jpg
    client.get("/logout")
    register_and_login(client, email="other@x.com", name="Other")
    client.post(
        "/sightings/new",
        content_type="multipart/form-data",
        data={
            "case_id": "1",
            "location": "Bus Stop",
            "sighting_date": "2026-12-15",
            "sighting_time": "12:00",
            "media": (io.BytesIO(PNG), "s.png"),
        },
    )

    # Another user (even promoted to admin) cannot delete owner's case (403)
    app.test_cli_runner().invoke(args=["make-admin", "other@x.com"])
    assert "Delete case" not in client.get("/cases/1").get_data(as_text=True)
    assert client.post("/cases/1/delete").status_code == 403
    with app.app_context():
        db = get_db()
        case_row = db.execute("SELECT photo FROM missing_person_case WHERE case_id=1").fetchone()
        assert case_row is not None
        photo_rows = db.execute("SELECT filename FROM case_photo WHERE case_id=1").fetchall()
        alert_row = db.execute("SELECT frame_path FROM match_alert WHERE case_id=1").fetchone()
        uploaded_files = [case_row["photo"], *(r["filename"] for r in photo_rows), alert_row["frame_path"]]

    # Owner deletes the case
    client.get("/logout")
    client.post("/login", data=dict(email="owner@x.com", password="secret1"))
    res = client.post("/cases/1/delete")
    assert res.status_code == 302
    assert "/dashboard" in res.location

    dash_html = client.get("/dashboard").get_data(as_text=True)
    assert "Delete Me" not in dash_html

    upload_dir = app.config["UPLOAD_DIR"]
    for fn in uploaded_files:
        assert not os.path.exists(os.path.join(upload_dir, fn))

    with app.app_context():
        db = get_db()
        assert db.execute("SELECT * FROM missing_person_case WHERE case_id=1").fetchone() is None
        assert db.execute("SELECT * FROM case_photo WHERE case_id=1").fetchall() == []
        assert db.execute("SELECT * FROM face_data WHERE case_id=1").fetchone() is None
        assert db.execute("SELECT * FROM match_alert WHERE case_id=1").fetchall() == []
        sighting = db.execute("SELECT sighting_id, case_id FROM sighting WHERE sighting_id=1").fetchone()
        assert sighting is not None
        assert sighting["case_id"] is None


def test_sighting_image_and_video_single_pipeline_no_decode_error(app, client, monkeypatch):
    import cv2

    blank = np.zeros((120, 120, 3), dtype=np.uint8)
    monkeypatch.setattr(face, "embed_best", lambda p: np.array([1, 0, 0], dtype=np.float32))
    monkeypatch.setattr(
        face,
        "analyze",
        lambda p: (blank.copy(), [((10, 10, 40, 40), np.array([0.99, 0.05, 0], dtype=np.float32))]),
    )

    register_and_login(client, email="owner@x.com", name="Owner")
    client.post(
        "/cases/new",
        content_type="multipart/form-data",
        data={"name": "Priya", "photo": (io.BytesIO(PNG), "p.png")},
    )

    # Image + unreadable video upload must NOT hit ai_matching UnicodeDecodeError
    r_img = client.post(
        "/sightings/new",
        content_type="multipart/form-data",
        data={
            "location": "Main Square",
            "sighting_date": "2026-12-15",
            "sighting_time": "11:00",
            "media": [(io.BytesIO(PNG), "s1.png"), (io.BytesIO(b"\x00" * 64), "bad.mp4")],
        },
    )
    assert r_img.status_code == 302
    assert "match_1.jpg" in client.get("/alerts").get_data(as_text=True)

    # Non-readable video alone returns 0 alerts and still saves sighting
    r_bad_vid = client.post(
        "/sightings/new",
        content_type="multipart/form-data",
        data={
            "location": "Gate 3",
            "sighting_date": "2026-12-15",
            "sighting_time": "11:15",
            "media": (io.BytesIO(b"\x00" * 64), "unreadable.mp4"),
        },
    )
    assert r_bad_vid.status_code == 302
    assert "Sighting submitted. No match found." in client.get(r_bad_vid.location).get_data(as_text=True)

    # Video matching picks best frame and records frame_time_sec (displayed as 0m 12s)
    class FakeCap:
        def __init__(self, _path):
            self.idx = 0

        def isOpened(self):
            return True

        def get(self, prop):
            return 1.0 if prop == cv2.CAP_PROP_FPS else 0.0

        def read(self):
            if self.idx >= 15:
                return False, None
            self.idx += 1
            return True, blank.copy()

        def release(self):
            pass

    frame_counter = {"n": 0}

    def fake_analyze_array(img):
        n = frame_counter["n"]
        frame_counter["n"] += 1
        # Frame at 12s has highest score
        vec = np.array([0.99, 0.05, 0], dtype=np.float32) if n == 12 else np.array([0.4, 0.9, 0], dtype=np.float32)
        return img, [((10, 10, 30, 30), vec)]

    monkeypatch.setattr(cv2, "VideoCapture", FakeCap)
    monkeypatch.setattr(face, "analyze_array", fake_analyze_array)

    r_vid = client.post(
        "/sightings/new",
        content_type="multipart/form-data",
        data={
            "location": "Platform 1",
            "sighting_date": "2026-12-15",
            "sighting_time": "11:30",
            "media": (io.BytesIO(b"\x00" * 64), "clip.mp4"),
        },
    )
    assert r_vid.status_code == 302
    alerts_html = client.get("/alerts").get_data(as_text=True)
    assert "at 0m 12s into the video" in alerts_html
    assert "match_2.jpg" in alerts_html

    # reindex-faces CLI command succeeds cleanly
    cli_res = app.test_cli_runner().invoke(args=["reindex-faces"])
    assert cli_res.exit_code == 0
    assert "1 succeeded, 0 failed" in cli_res.output
