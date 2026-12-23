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
    monkeypatch.setattr(face, "analyze", lambda p: (None, []))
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
    monkeypatch.setattr(
        face,
        "analyze",
        lambda p: (blank.copy(), [((10, 10, 30, 30), np.array([1, 0, 0], dtype=np.float32))]),
    )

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
    assert "No matches waiting for review." in other_alerts.get_data(as_text=True)
    assert "Asha Rao" not in other_alerts.get_data(as_text=True)
    assert client.post("/alerts/1/confirm").status_code == 404

    # Case owner logs in, sees the alert card with match_1.jpg and Review match link
    client.get("/logout")
    client.post("/login", data=dict(email="caseowner@x.com", password="secret1"))
    owner_page = client.get("/alerts").get_data(as_text=True)
    assert owner_page.count("Review match") == 1
    assert "match_1.jpg" in owner_page

    assert client.post("/alerts/1/confirm").status_code == 302
    assert "Confirmed" in client.get("/alerts?status=confirmed").get_data(as_text=True)


def test_all_pages_static_assets_and_stats_accuracy(app, client, monkeypatch):
    monkeypatch.setattr(face, "analyze", lambda p: (None, []))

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


def test_multi_photo_case_face_matching_delete_and_idempotent_migrate(app, client, monkeypatch):
    from app.db import get_db

    blank = np.zeros((120, 120, 3), dtype=np.uint8)
    # Photo 1 has face [1, 0, 0]; Photo 2 has face [0, 1, 0]
    case_embs = [
        np.array([1, 0, 0], dtype=np.float32),
        np.array([0, 1, 0], dtype=np.float32),
    ]
    call_idx = {"i": 0}

    def fake_analyze_case(path):
        emb = case_embs[call_idx["i"] % len(case_embs)]
        call_idx["i"] += 1
        return blank.copy(), [((5, 5, 30, 30), emb)]

    monkeypatch.setattr(face, "analyze", fake_analyze_case)
    register_and_login(client, email="multi@x.com", name="Multi")
    r_case = client.post(
        "/cases/new",
        content_type="multipart/form-data",
        data={
            "name": "Two Photo Person",
            "photo": [(io.BytesIO(PNG), "p1.png"), (io.BytesIO(PNG), "p2.png")],
        },
    )
    assert r_case.status_code == 302

    with app.app_context():
        db = get_db()
        cf_rows = db.execute("SELECT source_photo, embedding FROM case_face WHERE case_id=1").fetchall()
        assert len(cf_rows) == 2
        assert db.execute("SELECT face_embedding FROM face_data WHERE case_id=1").fetchone() is not None

    # Sighting matches ONLY the second photo ([0, 1, 0]) and is orthogonal to the first ([1, 0, 0])
    monkeypatch.setattr(
        face,
        "analyze",
        lambda p: (blank.copy(), [((20, 20, 35, 35), np.array([0.05, 0.99, 0], dtype=np.float32))]),
    )
    r_sight = client.post(
        "/sightings/new",
        content_type="multipart/form-data",
        data={
            "location": "East Exit",
            "sighting_date": "2026-12-19",
            "sighting_time": "10:00",
            "media": (io.BytesIO(PNG), "sight.png"),
        },
    )
    assert r_sight.status_code == 302
    alerts_html = client.get("/alerts").get_data(as_text=True)
    assert "Two Photo Person" in alerts_html
    assert "match_1.jpg" in alerts_html

    # reindex-faces rebuilds case_face for active cases
    call_idx["i"] = 0
    monkeypatch.setattr(face, "analyze", fake_analyze_case)
    reindex_res = app.test_cli_runner().invoke(args=["reindex-faces"])
    assert reindex_res.exit_code == 0
    assert "2 face(s)" in reindex_res.output

    # migrate CLI is idempotent when run twice
    runner = app.test_cli_runner()
    m1 = runner.invoke(args=["migrate"])
    m2 = runner.invoke(args=["migrate"])
    assert m1.exit_code == 0
    assert m2.exit_code == 0
    assert "already up to date" in m2.output

    # Deleting the case removes its case_face rows too
    assert client.post("/cases/1/delete").status_code == 302
    with app.app_context():
        assert get_db().execute("SELECT * FROM case_face WHERE case_id=1").fetchall() == []


def test_sighting_map_coordinates_trail_ordering_and_privacy(app, client, monkeypatch, tmp_path):
    import json
    import re
    import sqlite3
    from app.db import get_db

    # 1) Migrate on a legacy DB missing latitude/longitude adds both columns and runs twice cleanly
    legacy_db = tmp_path / "legacy_map.db"
    conn = sqlite3.connect(legacy_db)
    conn.executescript(
        """
        CREATE TABLE users (user_id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, email TEXT NOT NULL UNIQUE, phone TEXT, password_hash TEXT NOT NULL, role TEXT NOT NULL DEFAULT 'public');
        CREATE TABLE missing_person_case (case_id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, photo TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'approved', reported_by INTEGER NOT NULL);
        CREATE TABLE sighting (sighting_id INTEGER PRIMARY KEY AUTOINCREMENT, media TEXT, media_type TEXT, location TEXT, date_time TEXT, submitted_by INTEGER NOT NULL, case_id INTEGER, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE match_alert (match_id INTEGER PRIMARY KEY AUTOINCREMENT, case_id INTEGER NOT NULL, sighting_id INTEGER NOT NULL, similarity_score REAL NOT NULL, verification_status TEXT DEFAULT 'pending');
        """
    )
    conn.close()
    legacy_app = create_app({"TESTING": True, "DATABASE": str(legacy_db), "UPLOAD_DIR": str(tmp_path / "up2")})
    runner = legacy_app.test_cli_runner()
    assert runner.invoke(args=["migrate"]).exit_code == 0
    assert runner.invoke(args=["migrate"]).exit_code == 0
    check_conn = sqlite3.connect(legacy_db)
    sighting_cols = {r[1] for r in check_conn.execute("PRAGMA table_info(sighting)").fetchall()}
    check_conn.close()
    assert "latitude" in sighting_cols and "longitude" in sighting_cols

    # 2) Publish a case as Owner
    blank = np.zeros((120, 120, 3), dtype=np.uint8)
    monkeypatch.setattr(
        face,
        "analyze",
        lambda p: (blank.copy(), [((10, 10, 30, 30), np.array([1, 0, 0], dtype=np.float32))]),
    )
    register_and_login(client, email="trail_owner@x.com", name="Trail Owner")
    client.post(
        "/cases/new",
        content_type="multipart/form-data",
        data={"name": "Trail Person", "photo": (io.BytesIO(PNG), "tp.png")},
    )

    # 3) Invalid coordinates (lat=999, or only one coordinate) save sighting WITHOUT coordinates & flash warning
    client.get("/logout")
    register_and_login(client, email="spotter1@x.com", name="Spotter One")

    for bad_coords in (
        {"latitude": "999", "longitude": "78.9"},
        {"latitude": "17.44", "longitude": ""},
        {"latitude": "abc", "longitude": "78.9"},
    ):
        res_bad = client.post(
            "/sightings/new",
            content_type="multipart/form-data",
            data={
                "case_id": "1",
                "location": "Bad Pin Place",
                "sighting_date": "2026-12-20",
                "sighting_time": "10:00",
                "media": (io.BytesIO(PNG), "bad.png"),
                **bad_coords,
            },
            follow_redirects=True,
        )
        assert res_bad.status_code == 200
        assert "Location was invalid and was not saved." in res_bad.get_data(as_text=True)

    with app.app_context():
        rows = get_db().execute("SELECT sighting_id, latitude, longitude FROM sighting ORDER BY sighting_id").fetchall()
        assert len(rows) == 3
        for r in rows:
            assert r["latitude"] is None and r["longitude"] is None

    # 4) Submit two sightings with valid coordinates OUT OF chronological order
    # First submitted: later time (18:00), later spot
    r_late = client.post(
        "/sightings/new",
        content_type="multipart/form-data",
        data={
            "case_id": "1",
            "location": "Second Spot",
            "sighting_date": "2026-12-20",
            "sighting_time": "18:00",
            "latitude": "17.451200",
            "longitude": "78.382100",
            "media": (io.BytesIO(PNG), "late.png"),
        },
    )
    assert r_late.status_code == 302

    # Second submitted: earlier time (09:30), first spot -> should appear FIRST in trail!
    r_early = client.post(
        "/sightings/new",
        content_type="multipart/form-data",
        data={
            "case_id": "1",
            "location": "First Spot",
            "sighting_date": "2026-12-20",
            "sighting_time": "09:30",
            "latitude": "17.412300",
            "longitude": "78.456700",
            "media": (io.BytesIO(PNG), "early.png"),
        },
    )
    assert r_early.status_code == 302

    # Uploader sees read-only map on their sighting detail page
    uploader_detail = client.get(r_early.location).get_data(as_text=True)
    assert "Pinned Location" in uploader_detail
    assert "17.412300" in uploader_detail

    # 5) Another logged-in user (and even non-owner authorized staff) does NOT see Sighting trail or coordinates
    client.get("/logout")
    register_and_login(client, email="other_viewer@x.com", name="Other Viewer")
    other_case_html = client.get("/cases/1").get_data(as_text=True)
    assert "Sighting trail" not in other_case_html
    assert "17.4123" not in other_case_html
    assert "17.4512" not in other_case_html

    set_role(app, "other_viewer@x.com", "authorized")
    staff_case_html = client.get("/cases/1").get_data(as_text=True)
    assert "Sighting trail" not in staff_case_html
    assert "17.4123" not in staff_case_html
    staff_sight_html = client.get(r_early.location).get_data(as_text=True)
    assert "Pinned Location" not in staff_sight_html
    assert "17.4123" not in staff_sight_html

    # 6) Case owner confirms match on the late sighting (sighting 4) and views Sighting trail
    client.get("/logout")
    client.post("/login", data=dict(email="trail_owner@x.com", password="secret1"))
    # Confirm alert for sighting 4 (first valid-coord sighting -> match_id=4)
    with app.app_context():
        m_row = get_db().execute(
            "SELECT match_id FROM match_alert WHERE case_id=1 AND sighting_id=4"
        ).fetchone()
        assert m_row is not None
        mid = m_row["match_id"]
    assert client.post(f"/alerts/{mid}/confirm").status_code == 302

    owner_case_html = client.get("/cases/1").get_data(as_text=True)
    assert "Sighting trail" in owner_case_html
    m = re.search(r"var trail = (\[.*?\]);", owner_case_html)
    assert m is not None
    trail = json.loads(m.group(1))
    assert len(trail) == 2
    assert trail[0]["place"] == "First Spot"
    assert trail[0]["when"] == "2026-12-20 09:30"
    assert trail[0]["confirmed"] is False
    assert trail[1]["place"] == "Second Spot"
    assert trail[1]["when"] == "2026-12-20 18:00"
    assert trail[1]["confirmed"] is True

    # Case owner can also open the sighting detail page and see the read-only map
    owner_sight_html = client.get(trail[0]["url"]).get_data(as_text=True)
    assert "Pinned Location" in owner_sight_html
    assert "17.412300" in owner_sight_html


def test_pending_matches_indicator_and_recheck_lookback(app, client, monkeypatch, tmp_path):
    import sqlite3
    from app.db import get_db

    # Verify idempotent migration adds match_alert.from_recheck
    legacy_db = tmp_path / "legacy_recheck.db"
    c = sqlite3.connect(legacy_db)
    c.executescript(
        """
        CREATE TABLE users (user_id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, email TEXT NOT NULL UNIQUE, phone TEXT, password_hash TEXT NOT NULL, role TEXT NOT NULL DEFAULT 'public');
        CREATE TABLE missing_person_case (case_id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, photo TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'approved', reported_by INTEGER NOT NULL);
        CREATE TABLE sighting (sighting_id INTEGER PRIMARY KEY AUTOINCREMENT, media TEXT, media_type TEXT, location TEXT, date_time TEXT, submitted_by INTEGER NOT NULL, case_id INTEGER, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE match_alert (match_id INTEGER PRIMARY KEY AUTOINCREMENT, case_id INTEGER NOT NULL, sighting_id INTEGER NOT NULL, similarity_score REAL NOT NULL, verification_status TEXT DEFAULT 'pending');
        """
    )
    c.close()
    legacy_app = create_app({"TESTING": True, "DATABASE": str(legacy_db), "UPLOAD_DIR": str(tmp_path / "up_legacy")})
    runner = legacy_app.test_cli_runner()
    assert runner.invoke(args=["migrate"]).exit_code == 0
    assert runner.invoke(args=["migrate"]).exit_code == 0
    check_c = sqlite3.connect(legacy_db)
    alert_cols = {r[1] for r in check_c.execute("PRAGMA table_info(match_alert)").fetchall()}
    check_c.close()
    assert "from_recheck" in alert_cols

    # Setup matching face embedding
    blank = np.zeros((120, 120, 3), dtype=np.uint8)
    monkeypatch.setattr(
        face,
        "analyze",
        lambda p: (blank.copy(), [((10, 10, 30, 30), np.array([1, 0, 0], dtype=np.float32))]),
    )

    # User B submits 2 sightings BEFORE User A creates a case:
    # one 120 days old (outside 90-day lookback) and one 10 days old (inside lookback)
    register_and_login(client, email="spotter@x.com", name="Spotter")
    for loc in ("Old Sighting", "Recent Sighting"):
        r_s = client.post(
            "/sightings/new",
            content_type="multipart/form-data",
            data={
                "location": loc,
                "sighting_date": "2026-12-01",
                "sighting_time": "10:00",
                "media": (io.BytesIO(PNG), "s.png"),
            },
        )
        assert r_s.status_code == 302

    with app.app_context():
        db = get_db()
        db.execute("UPDATE sighting SET created_at = datetime('now', '-120 days') WHERE sighting_id = 1")
        db.execute("UPDATE sighting SET created_at = datetime('now', '-10 days') WHERE sighting_id = 2")
        db.commit()

    # User A registers a case -> recheck matches ONLY the recent sighting (from_recheck=1)
    client.get("/logout")
    register_and_login(client, email="owner@x.com", name="Owner")
    r_case = client.post(
        "/cases/new",
        content_type="multipart/form-data",
        data={"name": "Case A", "photo": (io.BytesIO(PNG), "a.png")},
    )
    assert r_case.status_code == 302

    with app.app_context():
        alerts = get_db().execute(
            "SELECT match_id, sighting_id, from_recheck FROM match_alert ORDER BY match_id"
        ).fetchall()
        assert len(alerts) == 1
        assert alerts[0]["sighting_id"] == 2
        assert alerts[0]["from_recheck"] == 1

    # User A sees badge=1, singular banner, NEW tag, and recheck caption
    dash_1 = client.get("/dashboard").get_data(as_text=True)
    assert '<span class="badge">1</span>' in dash_1
    assert "You have 1 match waiting for your review." in dash_1

    alerts_1 = client.get("/alerts").get_data(as_text=True)
    assert "NEW" in alerts_1
    assert "Found in a sighting uploaded before you reported this case." in alerts_1

    # User B uploads a new live sighting -> creates second alert with from_recheck=0
    client.get("/logout")
    client.post("/login", data=dict(email="spotter@x.com", password="secret1"))
    r_live = client.post(
        "/sightings/new",
        content_type="multipart/form-data",
        data={
            "location": "Live Spot",
            "sighting_date": "2026-12-23",
            "sighting_time": "12:00",
            "media": (io.BytesIO(PNG), "live.png"),
        },
    )
    assert r_live.status_code == 302

    # User B owns no cases -> sees NO badge and NO pending-matches banner
    spotter_dash = client.get("/dashboard").get_data(as_text=True)
    assert "waiting for your review." not in spotter_dash
    assert 'href="/alerts"' in spotter_dash
    assert '<span class="badge">1</span>' not in spotter_dash
    assert '<span class="badge">2</span>' not in spotter_dash

    with app.app_context():
        live_alert = get_db().execute(
            "SELECT match_id, from_recheck FROM match_alert WHERE sighting_id=3"
        ).fetchone()
        assert live_alert is not None
        assert live_alert["from_recheck"] == 0

    # User A now sees badge=2 and plural banner
    client.get("/logout")
    client.post("/login", data=dict(email="owner@x.com", password="secret1"))
    dash_2 = client.get("/dashboard").get_data(as_text=True)
    assert '<span class="badge">2</span>' in dash_2
    assert "You have 2 matches waiting for your review." in dash_2

    # Confirm 1 -> badge drops to 1; reject remaining -> badge and banner disappear
    assert client.post("/alerts/1/confirm").status_code == 302
    dash_after_one = client.get("/dashboard").get_data(as_text=True)
    assert '<span class="badge">1</span>' in dash_after_one
    assert "You have 1 match waiting for your review." in dash_after_one

    assert client.post("/alerts/2/reject").status_code == 302
    dash_none = client.get("/dashboard").get_data(as_text=True)
    assert "waiting for your review." not in dash_none
    assert '<span class="badge">1</span>' not in dash_none
    assert '<span class="badge">2</span>' not in dash_none


def test_alert_detail_review_reopen_status_tabs_and_same_tag(app, client, monkeypatch):
    from app.db import get_db

    blank = np.zeros((120, 120, 3), dtype=np.uint8)
    monkeypatch.setattr(
        face,
        "analyze",
        lambda p: (blank.copy(), [((10, 10, 30, 30), np.array([1, 0, 0], dtype=np.float32))]),
    )

    # Logged-out GET /alerts/1 redirects to login
    assert client.get("/alerts/1").status_code == 302

    # Owner creates case with top_color="Navy Blue"
    register_and_login(client, email="case_rep@x.com", name="Case Rep")
    client.post(
        "/cases/new",
        content_type="multipart/form-data",
        data={
            "name": "Meera Devi",
            "top_color": "Navy Blue",
            "photo": (io.BytesIO(PNG), "meera.png"),
        },
    )

    # Spotter submits sighting with matching top colour ignoring case ("navy blue") + phone
    client.get("/logout")
    register_and_login(client, email="spot@x.com", name="Spotter Two")
    client.post(
        "/sightings/new",
        content_type="multipart/form-data",
        data={
            "location": "City Library",
            "sighting_date": "2026-12-24",
            "sighting_time": "15:40",
            "clothing_description": "navy blue",
            "contact_phone": "9876500001",
            "media": (io.BytesIO(PNG), "spot.png"),
        },
    )
    # Create a second rejected alert on case 1 to test status tab filtering
    with app.app_context():
        db = get_db()
        db.execute(
            """INSERT INTO match_alert (case_id, sighting_id, similarity_score, verification_status)
               VALUES (1, 1, 0.45, 'rejected')"""
        )
        db.commit()

    # Non-owner gets 404 on detail and reopen
    assert client.get("/alerts/1").status_code == 404
    assert client.post("/alerts/1/reopen").status_code == 404

    # Owner views Match #1 detail page
    client.get("/logout")
    client.post("/login", data=dict(email="case_rep@x.com", password="secret1"))
    detail = client.get("/alerts/1")
    assert detail.status_code == 200
    html = detail.get_data(as_text=True)
    assert "Match #1 for Meera Devi" in html
    assert "City Library" in html
    assert "1.00" in html
    assert "This is an AI similarity score, not a probability. Compare the faces yourself." in html
    assert "9876500001" in html
    assert "Contact them directly." in html
    assert "✓ same" in html
    assert "Yes, same person" in html
    assert "Not the same person" in html
    assert "Next match" in html

    # Confirm from detail flow -> redirects to /alerts/1, shows resolve button, updates badge to 0
    confirm_res = client.post("/alerts/1/confirm", follow_redirects=True)
    assert confirm_res.status_code == 200
    assert confirm_res.request.path == "/alerts/1"
    confirm_html = confirm_res.get_data(as_text=True)
    assert "You confirmed this match" in confirm_html
    assert "Mark case as resolved" in confirm_html
    assert '<span class="badge">1</span>' not in confirm_html

    # /alerts?status=confirmed shows Match #1 only (not rejected Match #2)
    confirmed_tab = client.get("/alerts?status=confirmed").get_data(as_text=True)
    assert "Match #1" in confirmed_tab
    assert "Match #2" not in confirmed_tab

    # /alerts (default pending tab) shows pending empty state
    pending_tab = client.get("/alerts").get_data(as_text=True)
    assert "No matches waiting for review." in pending_tab

    # Reopen rejected Match #2 via Undo -> sets back to pending and badge becomes 1
    reopen_res = client.post("/alerts/2/reopen", follow_redirects=True)
    assert reopen_res.status_code == 200
    reopen_html = reopen_res.get_data(as_text=True)
    assert "Yes, same person" in reopen_html
    assert '<span class="badge">1</span>' in reopen_html
