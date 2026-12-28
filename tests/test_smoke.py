import io

import numpy as np
import pytest

from app import create_app, face

PNG = bytes.fromhex("89504e470d0a1a0a")  # tiny fake PNG header, enough for upload tests


@pytest.fixture
def app(tmp_path, monkeypatch):
    from app import cases, sightings

    app = create_app({"TESTING": True,
                      "DATABASE": str(tmp_path / "test.db"),
                      "UPLOAD_DIR": str(tmp_path / "uploads")})
    app.test_cli_runner().invoke(args=["init-db"])

    orig_start_case = cases.start_case_indexing
    orig_start_video = sightings.start_video_matching

    def sync_case_indexing(app_obj, case_id):
        t = orig_start_case(app_obj, case_id)
        t.join(timeout=10)
        return t

    def sync_video_matching(app_obj, sighting_id):
        t = orig_start_video(app_obj, sighting_id)
        t.join(timeout=10)
        return t

    monkeypatch.setattr(cases, "start_case_indexing", sync_case_indexing)
    monkeypatch.setattr(sightings, "start_video_matching", sync_video_matching)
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
    assert "Video matching is running in the background." in client.get(r_bad_vid.location).get_data(as_text=True)

    # Video matching picks best frame and records frame_time_sec (displayed as 0m 12s)
    sharp_frame = np.zeros((120, 120, 3), dtype=np.uint8)
    sharp_frame[::2, ::2] = 255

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
            return True, sharp_frame.copy()

        def release(self):
            pass

    frame_counter = {"n": 0}

    def fake_analyze_array(img):
        n = frame_counter["n"]
        frame_counter["n"] += 1
        # Frame at 12s has highest score
        vec = np.array([0.99, 0.05, 0], dtype=np.float32) if n == 12 else np.array([0.4, 0.9, 0], dtype=np.float32)
        return img, [((10, 10, 70, 70), vec)]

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
    assert "match_2_s1.jpg" in alerts_html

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

    # 3) Sighting form no longer has map/coordinates; POST ignores any submitted latitude/longitude
    client.get("/logout")
    register_and_login(client, email="spotter1@x.com", name="Spotter One")
    s_form_html = client.get("/sightings/new").get_data(as_text=True)
    assert "Use my current location" not in s_form_html
    assert 'name="latitude"' not in s_form_html

    # 4) Submit two sightings OUT OF chronological order and populate coordinates on DB rows
    # (preserving owner-only Sighting trail testing on case_detail)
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

    r_early = client.post(
        "/sightings/new",
        content_type="multipart/form-data",
        data={
            "case_id": "1",
            "location": "First Spot",
            "sighting_date": "2026-12-20",
            "sighting_time": "09:30",
            "media": (io.BytesIO(PNG), "early.png"),
        },
    )
    assert r_early.status_code == 302

    with app.app_context():
        db = get_db()
        # Sighting form does NOT store coordinates on POST /sightings/new
        assert db.execute("SELECT latitude FROM sighting WHERE sighting_id=1").fetchone()["latitude"] is None
        db.execute("UPDATE sighting SET latitude=17.451200, longitude=78.382100 WHERE sighting_id=1")
        db.execute("UPDATE sighting SET latitude=17.412300, longitude=78.456700 WHERE sighting_id=2")
        db.commit()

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

    # 6) Case owner confirms match on the late sighting (sighting 1) and views Sighting trail
    client.get("/logout")
    client.post("/login", data=dict(email="trail_owner@x.com", password="secret1"))
    with app.app_context():
        m_row = get_db().execute(
            "SELECT match_id FROM match_alert WHERE case_id=1 AND sighting_id=1"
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
    # Create a second sighting + rejected alert on case 1 to test status tab filtering
    with app.app_context():
        db = get_db()
        db.execute(
            "INSERT INTO sighting (location, date_time, submitted_by) VALUES ('North Station', '2026-12-24 16:00', 2)"
        )
        db.execute(
            """INSERT INTO match_alert (case_id, sighting_id, similarity_score, verification_status)
               VALUES (1, 2, 0.45, 'rejected')"""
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


def test_case_coordinates_map_page_approx_privacy_and_geocode_cases(app, client, monkeypatch, tmp_path):
    import json
    import re
    import sqlite3
    from app import db as db_mod
    from app.db import get_db

    # 1) migrate twice on a legacy DB missing new missing_person_case columns
    legacy_db = tmp_path / "legacy_case_geo.db"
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
    legacy_app = create_app({"TESTING": True, "DATABASE": str(legacy_db), "UPLOAD_DIR": str(tmp_path / "up_geo")})
    runner = legacy_app.test_cli_runner()
    assert runner.invoke(args=["migrate"]).exit_code == 0
    assert runner.invoke(args=["migrate"]).exit_code == 0
    check_c = sqlite3.connect(legacy_db)
    case_cols = {r[1] for r in check_c.execute("PRAGMA table_info(missing_person_case)").fetchall()}
    check_c.close()
    for col in ("latitude", "longitude", "location_precision", "geocoded"):
        assert col in case_cols

    # 2) /map redirects when logged out
    assert client.get("/map").status_code == 302

    monkeypatch.setattr(face, "analyze", lambda p: (None, []))
    register_and_login(client, email="mapuser@x.com", name="Map User")

    # 3) case_new saves valid approx coordinates and ignores invalid ones without 500
    r_approx = client.post(
        "/cases/new",
        content_type="multipart/form-data",
        data={
            "name": "Approx Person",
            "age": "28",
            "gender": "Female",
            "last_known_location": "Charminar, Hyderabad",
            "latitude": "17.361564",
            "longitude": "78.474665",
            "approximate": "1",
            "reporter_phone": "9990001112",
            "photo": (io.BytesIO(PNG), "a.png"),
        },
    )
    assert r_approx.status_code == 302

    # Resolved case with exact coordinates -> should NOT appear on /map
    r_resolved = client.post(
        "/cases/new",
        content_type="multipart/form-data",
        data={
            "name": "Resolved Map Person",
            "last_known_location": "Marine Drive, Mumbai",
            "latitude": "18.943210",
            "longitude": "72.823450",
            "photo": (io.BytesIO(PNG), "b.png"),
        },
    )
    assert r_resolved.status_code == 302
    client.post("/cases/2/resolve")

    # Invalid coordinates (lat=999 and missing lng) save case WITHOUT coords + flash warning
    for bad in (
        {"latitude": "999", "longitude": "78.5"},
        {"latitude": "17.4", "longitude": ""},
    ):
        res_bad = client.post(
            "/cases/new",
            content_type="multipart/form-data",
            data={
                "name": "No Pin Person",
                "last_known_location": "Secunderabad Station",
                "photo": (io.BytesIO(PNG), "c.png"),
                **bad,
            },
            follow_redirects=True,
        )
        assert res_bad.status_code == 200
        assert "Location was invalid and was not saved." in res_bad.get_data(as_text=True)

    # Case with text location and no coords (to test geocode-cases CLI)
    with app.app_context():
        rows = get_db().execute("SELECT case_id, latitude, longitude, location_precision FROM missing_person_case ORDER BY case_id").fetchall()
        assert rows[0]["latitude"] == 17.361564 and rows[0]["location_precision"] == "approx"
        assert rows[2]["latitude"] is None and rows[3]["latitude"] is None

    # 4) case_detail shows "View on map" when case has coordinates, and does NOT print exact coordinates
    detail_1 = client.get("/cases/1").get_data(as_text=True)
    assert "View on map" in detail_1
    assert "/map?case=1" in detail_1
    assert "17.361564" not in detail_1

    # 5) /map returns 200, excludes resolved case, shifts approx coordinates, and leaks no phone/sightings
    client.post(
        "/sightings/new",
        content_type="multipart/form-data",
        data={
            "case_id": "1",
            "location": "Secret Sighting Spot",
            "sighting_date": "2026-12-26",
            "sighting_time": "10:00",
            "contact_phone": "8887776665",
            "media": (io.BytesIO(PNG), "s.png"),
        },
    )

    map_res = client.get("/map")
    assert map_res.status_code == 200
    map_html = map_res.get_data(as_text=True)
    assert "Approx Person" in map_html
    assert "Resolved Map Person" not in map_html
    assert "18.94321" not in map_html
    assert "17.361564" not in map_html
    assert "78.474665" not in map_html
    assert "9990001112" not in map_html
    assert "8887776665" not in map_html
    assert "Secret Sighting Spot" not in map_html
    assert "have no map location" in map_html

    m = re.search(r"var CASES = (\[.*?\]);", map_html)
    assert m is not None
    map_data = json.loads(m.group(1))
    assert len(map_data) == 1
    assert abs(map_data[0]["lat"] - 17.361564) < 0.01
    assert abs(map_data[0]["lng"] - 78.474665) < 0.01
    assert (map_data[0]["lat"], map_data[0]["lng"]) != (17.361564, 78.474665)

    # 6) geocode-cases CLI with monkeypatched HTTP + sleep geocodes only unresolved cases without coords
    calls = []
    sleeps = []

    def fake_search(query, countrycodes=None):
        calls.append((query, countrycodes))
        return (17.4399, 78.4983)

    monkeypatch.setattr(db_mod, "nominatim_search", fake_search)
    monkeypatch.setattr(db_mod.time, "sleep", lambda s: sleeps.append(s))

    geo_res = app.test_cli_runner().invoke(args=["geocode-cases"])
    assert geo_res.exit_code == 0
    assert "2 found, 0 not found, 0 errors" in geo_res.output
    assert len(calls) == 2  # skipped case 1 (has coords) and case 2 (resolved)
    assert sleeps == [1.0]

    with app.app_context():
        c3 = get_db().execute(
            "SELECT latitude, longitude, geocoded, location_precision FROM missing_person_case WHERE case_id=3"
        ).fetchone()
        assert c3["latitude"] == 17.4399 and c3["longitude"] == 78.4983
        assert c3["geocoded"] == 1 and c3["location_precision"] == "approx"


def test_background_jobs_dedup_cached_sighting_faces_and_migrate(app, client, monkeypatch, tmp_path):
    import sqlite3
    from app import cases, matching, sightings
    from app.db import get_db

    # 1) Legacy DB with duplicate (case_id, sighting_id) alerts -> migrate deduplicates keeping confirmed/highest
    legacy_db = tmp_path / "legacy_dup.db"
    c = sqlite3.connect(legacy_db)
    c.executescript(
        """
        CREATE TABLE users (user_id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, email TEXT NOT NULL UNIQUE, phone TEXT, password_hash TEXT NOT NULL, role TEXT NOT NULL DEFAULT 'public');
        CREATE TABLE missing_person_case (case_id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, photo TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'approved', reported_by INTEGER NOT NULL);
        CREATE TABLE sighting (sighting_id INTEGER PRIMARY KEY AUTOINCREMENT, media TEXT, media_type TEXT, location TEXT, date_time TEXT, submitted_by INTEGER NOT NULL, case_id INTEGER, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE match_alert (match_id INTEGER PRIMARY KEY AUTOINCREMENT, case_id INTEGER NOT NULL, sighting_id INTEGER NOT NULL, similarity_score REAL NOT NULL, verification_status TEXT NOT NULL DEFAULT 'pending');
        INSERT INTO users (user_id, name, email, password_hash) VALUES (1, 'U', 'u@x.com', 'h');
        INSERT INTO missing_person_case (case_id, name, photo, reported_by) VALUES (1, 'C1', 'p.png', 1);
        INSERT INTO sighting (sighting_id, media, media_type, submitted_by) VALUES (1, 's.png', 'image', 1);
        INSERT INTO sighting (sighting_id, media, media_type, submitted_by) VALUES (2, 's2.png', 'image', 1);
        -- Pair (1, 1): pending 0.90 vs confirmed 0.70 -> keep confirmed (match_id=2)
        INSERT INTO match_alert (match_id, case_id, sighting_id, similarity_score, verification_status) VALUES (1, 1, 1, 0.90, 'pending');
        INSERT INTO match_alert (match_id, case_id, sighting_id, similarity_score, verification_status) VALUES (2, 1, 1, 0.70, 'confirmed');
        -- Pair (1, 2): pending 0.50 vs pending 0.85 -> keep highest score (match_id=4)
        INSERT INTO match_alert (match_id, case_id, sighting_id, similarity_score, verification_status) VALUES (3, 1, 2, 0.50, 'pending');
        INSERT INTO match_alert (match_id, case_id, sighting_id, similarity_score, verification_status) VALUES (4, 1, 2, 0.85, 'pending');
        """
    )
    c.close()
    legacy_app = create_app({"TESTING": True, "DATABASE": str(legacy_db), "UPLOAD_DIR": str(tmp_path / "up_dup")})
    runner = legacy_app.test_cli_runner()
    m1 = runner.invoke(args=["migrate"])
    m2 = runner.invoke(args=["migrate"])
    assert m1.exit_code == 0
    assert m2.exit_code == 0

    chk = sqlite3.connect(legacy_db)
    kept = chk.execute("SELECT match_id, verification_status, similarity_score FROM match_alert ORDER BY match_id").fetchall()
    idx = chk.execute("SELECT name FROM sqlite_master WHERE type='index' AND name='ux_match_case_sighting'").fetchone()
    sf_tbl = chk.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='sighting_face'").fetchone()
    chk.close()
    assert [(r[0], r[1], r[2]) for r in kept] == [(2, "confirmed", 0.70), (4, "pending", 0.85)]
    assert idx is not None and sf_tbl is not None

    # 2) Background job isolation: case_new returns immediately without calling heavy job
    queued_cases = []
    queued_videos = []
    monkeypatch.setattr(cases, "start_case_indexing", lambda a, cid: queued_cases.append(cid))
    monkeypatch.setattr(sightings, "start_video_matching", lambda a, sid: queued_videos.append(sid))

    blank = np.zeros((120, 120, 3), dtype=np.uint8)
    analyze_calls = []

    def counting_analyze(path):
        analyze_calls.append(path)
        return blank.copy(), [((10, 10, 30, 30), np.array([1, 0, 0], dtype=np.float32))]

    monkeypatch.setattr(face, "analyze", counting_analyze)
    monkeypatch.setattr(face, "read_image", lambda p: blank.copy())

    # User submits an image sighting and a video sighting BEFORE any case exists
    register_and_login(client, email="bg@x.com", name="BG User")
    client.post(
        "/sightings/new",
        content_type="multipart/form-data",
        data={
            "location": "Spot Img",
            "sighting_date": "2026-12-26",
            "sighting_time": "10:00",
            "media": (io.BytesIO(PNG), "img1.png"),
        },
    )
    r_vid = client.post(
        "/sightings/new",
        content_type="multipart/form-data",
        data={
            "location": "Spot Vid",
            "sighting_date": "2026-12-26",
            "sighting_time": "10:05",
            "media": (io.BytesIO(b"\x00" * 64), "vid1.mp4"),
        },
    )
    assert r_vid.status_code == 302
    assert queued_videos == [2]  # video queued in background, not run synchronously
    assert len(analyze_calls) == 1  # only the image sighting was analyzed and cached in sighting_face

    with app.app_context():
        assert len(get_db().execute("SELECT * FROM sighting_face WHERE sighting_id=1").fetchall()) == 1

    # Now user publishes Case 1: returns immediately with flash & index_status='queued'
    r_case = client.post(
        "/cases/new",
        content_type="multipart/form-data",
        data={"name": "Async Case", "photo": (io.BytesIO(PNG), "c1.png")},
        follow_redirects=True,
    )
    assert r_case.status_code == 200
    assert "Case published. Face matching is running in the background." in r_case.get_data(as_text=True)
    assert queued_cases == [1]
    assert "Indexing faces..." in client.get("/cases/1").get_data(as_text=True)

    with app.app_context():
        assert get_db().execute("SELECT COUNT(*) FROM match_alert").fetchone()[0] == 0

    # Run background job directly: analyzes ONLY Case 1 photo (NOT sighting 1 again, and skips video sighting 2!)
    analyze_calls.clear()
    matching.run_case_indexing(app, 1)
    assert len(analyze_calls) == 1  # ONLY c1.png was analyzed; sighting 1 used cached sighting_face!
    assert "Ready for matching" in client.get("/cases/1").get_data(as_text=True)

    with app.app_context():
        db = get_db()
        alerts = db.execute("SELECT case_id, sighting_id, from_recheck FROM match_alert").fetchall()
        assert len(alerts) == 1
        assert alerts[0]["case_id"] == 1 and alerts[0]["sighting_id"] == 1 and alerts[0]["from_recheck"] == 1

        # Duplicate insert / re-run does NOT create a second alert and does NOT double count
        assert matching.match_image_sighting(db, 1, only_case_id=1, from_recheck=1) == 0
        assert db.execute("SELECT COUNT(*) FROM match_alert").fetchone()[0] == 1


def test_edit_case_once_photos_permissions_and_idempotent_migrate(app, client, monkeypatch):
    import os
    from app import cases
    from app.db import get_db, migrate_db

    blank = np.zeros((120, 120, 3), dtype=np.uint8)
    monkeypatch.setattr(face, "analyze", lambda p: (blank.copy(), [((10, 10, 30, 30), np.array([1, 0, 0], dtype=np.float32))]))
    monkeypatch.setattr(face, "embed_best", lambda p: np.array([1, 0, 0], dtype=np.float32))

    # 1) Legacy DB migration adds edit_count & edited_at and running twice is safe
    legacy_db_path = os.path.join(app.config["UPLOAD_DIR"], "legacy_edit_mig.db")
    import sqlite3
    lconn = sqlite3.connect(legacy_db_path)
    lconn.row_factory = sqlite3.Row
    lconn.executescript(
        """
        CREATE TABLE missing_person_case (
            case_id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            photo TEXT NOT NULL,
            reported_by INTEGER NOT NULL
        );
        CREATE TABLE sighting (
            sighting_id INTEGER PRIMARY KEY AUTOINCREMENT,
            media TEXT NOT NULL,
            media_type TEXT NOT NULL DEFAULT 'image',
            reported_by INTEGER NOT NULL
        );
        CREATE TABLE match_alert (
            match_id INTEGER PRIMARY KEY AUTOINCREMENT,
            case_id INTEGER NOT NULL,
            sighting_id INTEGER NOT NULL,
            similarity_score REAL NOT NULL,
            verification_status TEXT NOT NULL DEFAULT 'pending'
        );
        """
    )
    assert migrate_db(lconn)
    migrate_db(lconn)
    cols = {r[1] for r in lconn.execute("PRAGMA table_info(missing_person_case)").fetchall()}
    lconn.close()
    assert "edit_count" in cols and "edited_at" in cols

    # Track calls to start_case_indexing after initial publish
    index_calls = []
    orig_start = cases.start_case_indexing

    def tracked_start(app_obj, cid):
        index_calls.append(cid)
        return orig_start(app_obj, cid)

    monkeypatch.setattr(cases, "start_case_indexing", tracked_start)

    # 2) Owner creates Case 1 with 2 photos
    register_and_login(client, email="editowner@x.com", name="Edit Owner")
    r_too_many = client.post(
        "/cases/new",
        content_type="multipart/form-data",
        data={
            "name": "Too Many Photos",
            "photo": [(io.BytesIO(PNG), f"p{i}.png") for i in range(7)],
        },
    )
    assert "at most 6 photos" in r_too_many.get_data(as_text=True)

    client.post(
        "/cases/new",
        content_type="multipart/form-data",
        data={
            "name": "Before Edit",
            "age": "21",
            "last_known_location": "Old Plaza",
            "top_color": "Blue",
            "photo": [(io.BytesIO(PNG), "a.png"), (io.BytesIO(PNG), "b.png")],
        },
    )
    assert index_calls == [1]
    index_calls.clear()

    # Logged-out user redirects to login on GET & POST
    client.get("/logout")
    assert client.get("/cases/1/edit").status_code == 302
    assert "/login" in client.get("/cases/1/edit").location
    assert "/login" in client.post("/cases/1/edit", data={"name": "Hack"}).location

    # Another logged-in user gets 403 on GET & POST
    register_and_login(client, email="other@x.com", name="Other User")
    assert client.get("/cases/1/edit").status_code == 403
    assert client.post("/cases/1/edit", data={"name": "Hijack"}).status_code == 403

    # Log back in as owner
    client.post("/login", data={"email": "editowner@x.com", "password": "secret1"})

    # Case 2: text-only edit does NOT re-index
    client.post(
        "/cases/new",
        content_type="multipart/form-data",
        data={"name": "Text Case", "last_known_location": "Station A", "photo": (io.BytesIO(PNG), "t.png")},
    )
    assert index_calls == [2]
    index_calls.clear()

    g_edit2 = client.get("/cases/2/edit")
    assert g_edit2.status_code == 200
    assert "You can edit this case only once." in g_edit2.get_data(as_text=True)
    assert "Station A" in g_edit2.get_data(as_text=True)

    p_edit2 = client.post(
        "/cases/2/edit",
        content_type="multipart/form-data",
        data={"name": "Text Case Updated", "last_known_location": "Station B"},
        follow_redirects=True,
    )
    assert p_edit2.status_code == 200
    body2 = p_edit2.get_data(as_text=True)
    assert "Case updated." in body2
    assert "Text Case Updated" in body2
    assert "Station B" in body2
    assert "Edit used" in body2
    assert "Last edited" in body2
    assert index_calls == []  # text-only edit must not re-index faces

    with app.app_context():
        row2 = get_db().execute("SELECT edit_count, edited_at FROM missing_person_case WHERE case_id=2").fetchone()
        assert row2["edit_count"] == 1
        assert row2["edited_at"] is not None

    # Second edit attempt on Case 2 is refused and data stays unchanged
    p_second = client.post(
        "/cases/2/edit",
        content_type="multipart/form-data",
        data={"name": "Should Not Change"},
        follow_redirects=True,
    )
    second_html = p_second.get_data(as_text=True)
    assert "You have already used your edit for this case." in second_html
    assert "Text Case Updated" in second_html
    assert "Should Not Change" not in second_html

    # Case 1: photo validation (removing ALL photos is rejected and changes nothing)
    with app.app_context():
        photos1 = get_db().execute("SELECT photo_id, filename FROM case_photo WHERE case_id=1 ORDER BY photo_id").fetchall()
        assert len(photos1) == 2
        pid1, fn1 = photos1[0]["photo_id"], photos1[0]["filename"]
        pid2, fn2 = photos1[1]["photo_id"], photos1[1]["filename"]

    r_remove_all = client.post(
        "/cases/1/edit",
        content_type="multipart/form-data",
        data={"name": "Still Before", "remove_photo": [str(pid1), str(pid2)]},
    )
    assert "At least one photograph is required." in r_remove_all.get_data(as_text=True)
    with app.app_context():
        assert get_db().execute("SELECT name, edit_count FROM missing_person_case WHERE case_id=1").fetchone()["name"] == "Before Edit"
        assert os.path.exists(os.path.join(app.config["UPLOAD_DIR"], fn1))
        assert os.path.exists(os.path.join(app.config["UPLOAD_DIR"], fn2))

    # Case 1: remove 1 of 2 photos and add 1 new photo -> old file removed, new saved, start_case_indexing called once
    r_photo_edit = client.post(
        "/cases/1/edit",
        content_type="multipart/form-data",
        data={
            "name": "After Photo Edit",
            "remove_photo": [str(pid1)],
            "photo": (io.BytesIO(PNG), "c.png"),
        },
        follow_redirects=True,
    )
    assert "Case updated." in r_photo_edit.get_data(as_text=True)
    assert index_calls == [1]
    with app.app_context():
        db = get_db()
        rem_photos = db.execute("SELECT photo_id, filename FROM case_photo WHERE case_id=1 ORDER BY photo_id").fetchall()
        assert len(rem_photos) == 2
        assert all(r["photo_id"] != pid1 for r in rem_photos)
        assert not os.path.exists(os.path.join(app.config["UPLOAD_DIR"], fn1))
        assert os.path.exists(os.path.join(app.config["UPLOAD_DIR"], fn2))

    # Resolved case cannot be edited
    client.post(
        "/cases/new",
        content_type="multipart/form-data",
        data={"name": "Resolved Case", "photo": (io.BytesIO(PNG), "res.png")},
    )
    client.post("/cases/3/resolve")
    assert "Resolved cases cannot be edited." in client.get("/cases/3/edit", follow_redirects=True).get_data(as_text=True)
    assert "Resolved cases cannot be edited." in client.post(
        "/cases/3/edit", data={"name": "X"}, follow_redirects=True
    ).get_data(as_text=True)


def test_video_full_scan_quality_gates_support_frames_and_migrate(app, client, monkeypatch):
    import os
    import sqlite3
    import cv2
    from app.db import get_db, migrate_db

    sharp = np.zeros((160, 160, 3), dtype=np.uint8)
    sharp[::2, ::2] = 255
    blurry = np.zeros((160, 160, 3), dtype=np.uint8)

    # 1) Migrate twice is safe and adds support_frames, first_seen_sec, last_seen_sec
    legacy_db_path = os.path.join(app.config["UPLOAD_DIR"], "legacy_video_mig.db")
    lconn = sqlite3.connect(legacy_db_path)
    lconn.row_factory = sqlite3.Row
    lconn.executescript(
        """
        CREATE TABLE missing_person_case (
            case_id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            photo TEXT NOT NULL,
            reported_by INTEGER NOT NULL
        );
        CREATE TABLE sighting (
            sighting_id INTEGER PRIMARY KEY AUTOINCREMENT,
            media TEXT NOT NULL,
            media_type TEXT NOT NULL DEFAULT 'image',
            reported_by INTEGER NOT NULL
        );
        CREATE TABLE match_alert (
            match_id INTEGER PRIMARY KEY AUTOINCREMENT,
            case_id INTEGER NOT NULL,
            sighting_id INTEGER NOT NULL,
            similarity_score REAL NOT NULL,
            verification_status TEXT NOT NULL DEFAULT 'pending'
        );
        """
    )
    assert migrate_db(lconn)
    migrate_db(lconn)
    ma_cols = {r[1] for r in lconn.execute("PRAGMA table_info(match_alert)").fetchall()}
    lconn.close()
    assert {"support_frames", "first_seen_sec", "last_seen_sec"}.issubset(ma_cols)

    # Setup: Case 1 has embedding [1, 0]
    monkeypatch.setattr(
        face,
        "analyze",
        lambda p: (sharp.copy(), [((10, 10, 80, 80), np.array([1.0, 0.0], dtype=np.float32))]),
    )
    register_and_login(client, email="vidowner@x.com", name="Vid Owner")
    client.post(
        "/cases/new",
        content_type="multipart/form-data",
        data={"name": "Video Target", "photo": (io.BytesIO(PNG), "target.png")},
    )

    def make_fake_cap(frames_list, fps=2.0):
        class FakeCap:
            def __init__(self, _path):
                self.i = 0

            def isOpened(self):
                return True

            def get(self, prop):
                return fps if prop == cv2.CAP_PROP_FPS else 0.0

            def read(self):
                if self.i >= len(frames_list):
                    return False, None
                f = frames_list[self.i]
                self.i += 1
                return True, f.copy()

            def release(self):
                pass

        return FakeCap

    # Vectors with exact cosine similarity to [1, 0]:
    # [0.50, sqrt(1-0.25)] -> cos = 0.50 (above 0.45, below 0.60 strong)
    # [0.65, sqrt(1-0.4225)] -> cos = 0.65 (above 0.60 strong)
    # [0.55, sqrt(1-0.3025)] -> cos = 0.55
    v_050 = np.array([0.50, float(np.sqrt(1.0 - 0.50**2))], dtype=np.float32)
    v_065 = np.array([0.65, float(np.sqrt(1.0 - 0.65**2))], dtype=np.float32)
    v_055 = np.array([0.55, float(np.sqrt(1.0 - 0.55**2))], dtype=np.float32)
    v_010 = np.array([0.10, float(np.sqrt(1.0 - 0.10**2))], dtype=np.float32)

    # 2) Unopenable video returns 0 and sighting is still saved
    r_unopen = client.post(
        "/sightings/new",
        content_type="multipart/form-data",
        data={
            "location": "Unopenable",
            "sighting_date": "2026-12-27",
            "sighting_time": "10:00",
            "media": (io.BytesIO(b"\x00" * 32), "bad.mp4"),
        },
    )
    assert r_unopen.status_code == 302
    with app.app_context():
        assert get_db().execute("SELECT COUNT(*) FROM sighting").fetchone()[0] == 1
        assert get_db().execute("SELECT COUNT(*) FROM match_alert").fetchone()[0] == 0

    # 3) Stranger scoring 0.50 in ONE frame (below strong 0.60) + small & blurry faces -> NO alert, ignored counted
    # fps=2.0, VIDEO_SAMPLE_FPS=2 -> step=1 (every frame sampled)
    scenario1_frames = [
        (sharp, [((10, 10, 80, 80), v_050)]),   # 1 frame at 0.50 (< 2 frames, < 0.60)
        (sharp, [((10, 10, 30, 30), v_065)]),   # too narrow (30 < 60) -> ignored
        (blurry, [((10, 10, 80, 80), v_065)]),  # blurry (Laplacian var 0 < 40) -> ignored
    ]
    idx_holder = {"i": 0}

    def analyze_s1(img):
        _, faces_out = scenario1_frames[idx_holder["i"]]
        idx_holder["i"] += 1
        return img, faces_out

    monkeypatch.setattr(cv2, "VideoCapture", make_fake_cap([f for f, _ in scenario1_frames], fps=2.0))
    monkeypatch.setattr(face, "analyze_array", analyze_s1)

    client.post(
        "/sightings/new",
        content_type="multipart/form-data",
        data={
            "location": "One Stranger Frame",
            "sighting_date": "2026-12-27",
            "sighting_time": "10:05",
            "media": (io.BytesIO(b"\x00" * 32), "s1.mp4"),
        },
    )
    with app.app_context():
        db = get_db()
        assert db.execute("SELECT COUNT(*) FROM match_alert").fetchone()[0] == 0
        s_row = db.execute("SELECT processing_note FROM sighting WHERE sighting_id=2").fetchone()
        assert "2 faces ignored (small/blurry" in (s_row["processing_note"] or "")

    # 4) Stranger frame appears FIRST, then true person at 3 later frames -> alert with support_frames == 3
    # At fps=1.0, VIDEO_SAMPLE_FPS=2 -> step=1, so frames 0,1,2,3 are at 0s, 1s, 2s, 3s
    scenario2_frames = [
        (sharp, [((10, 10, 80, 80), v_010)]),  # t=0s stranger
        (sharp, [((10, 10, 80, 80), v_055)]),  # t=1s hit 1
        (sharp, [((10, 10, 80, 80), v_050)]),  # t=2s hit 2
        (sharp, [((10, 10, 80, 80), v_055)]),  # t=3s hit 3
    ]
    idx_holder["i"] = 0

    def analyze_s2(img):
        _, faces_out = scenario2_frames[idx_holder["i"]]
        idx_holder["i"] += 1
        return img, faces_out

    monkeypatch.setattr(cv2, "VideoCapture", make_fake_cap([f for f, _ in scenario2_frames], fps=1.0))
    monkeypatch.setattr(face, "analyze_array", analyze_s2)

    client.post(
        "/sightings/new",
        content_type="multipart/form-data",
        data={
            "location": "Later 3 Frames",
            "sighting_date": "2026-12-27",
            "sighting_time": "10:10",
            "media": (io.BytesIO(b"\x00" * 32), "s2.mp4"),
        },
    )
    with app.app_context():
        a1 = get_db().execute(
            "SELECT match_id, support_frames, first_seen_sec, last_seen_sec FROM match_alert WHERE sighting_id=3"
        ).fetchone()
        assert a1 is not None
        assert a1["support_frames"] == 3
        assert a1["first_seen_sec"] == 1.0
        assert a1["last_seen_sec"] == 3.0

    alerts_html = client.get("/alerts").get_data(as_text=True)
    assert "Seen in 3 frames, from 0:01 to 0:03" in alerts_html
    detail_html = client.get(f"/alerts/{a1['match_id']}").get_data(as_text=True)
    assert "Seen in 3 frames, from 0:01 to 0:03" in detail_html
    assert "<video id=\"alert-video-player\" controls" in detail_html

    # 5) Single frame scoring 0.65 (>= 0.60 strong) -> alert with single-frame warning label
    scenario3_frames = [
        (sharp, [((10, 10, 80, 80), v_065)]),
    ]
    idx_holder["i"] = 0

    def analyze_s3(img):
        _, faces_out = scenario3_frames[idx_holder["i"]]
        idx_holder["i"] += 1
        return img, faces_out

    monkeypatch.setattr(cv2, "VideoCapture", make_fake_cap([f for f, _ in scenario3_frames], fps=2.0))
    monkeypatch.setattr(face, "analyze_array", analyze_s3)

    client.post(
        "/sightings/new",
        content_type="multipart/form-data",
        data={
            "location": "Strong Single Frame",
            "sighting_date": "2026-12-27",
            "sighting_time": "10:15",
            "media": (io.BytesIO(b"\x00" * 32), "s3.mp4"),
        },
    )
    with app.app_context():
        a2 = get_db().execute(
            "SELECT match_id, support_frames FROM match_alert WHERE sighting_id=4"
        ).fetchone()
        assert a2 is not None
        assert a2["support_frames"] == 1

    assert "Single frame match: check carefully" in client.get("/alerts").get_data(as_text=True)
    assert "Single frame match: check carefully" in client.get(f"/alerts/{a2['match_id']}").get_data(as_text=True)


def test_rematch_alert_image_video_permissions_limits_and_migrate(app, client, monkeypatch):
    import os
    import sqlite3
    from app import alerts as alerts_mod
    from app.db import get_db, migrate_db

    sharp = np.zeros((160, 160, 3), dtype=np.uint8)
    sharp[::2, ::2] = 255

    # 1) Migrate twice is safe and adds rematch columns + last_recheck_at
    legacy_db_path = os.path.join(app.config["UPLOAD_DIR"], "legacy_rematch_mig.db")
    lconn = sqlite3.connect(legacy_db_path)
    lconn.row_factory = sqlite3.Row
    lconn.executescript(
        """
        CREATE TABLE missing_person_case (
            case_id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            photo TEXT NOT NULL,
            reported_by INTEGER NOT NULL
        );
        CREATE TABLE sighting (
            sighting_id INTEGER PRIMARY KEY AUTOINCREMENT,
            media TEXT NOT NULL,
            media_type TEXT NOT NULL DEFAULT 'image',
            reported_by INTEGER NOT NULL
        );
        CREATE TABLE match_alert (
            match_id INTEGER PRIMARY KEY AUTOINCREMENT,
            case_id INTEGER NOT NULL,
            sighting_id INTEGER NOT NULL,
            similarity_score REAL NOT NULL,
            verification_status TEXT NOT NULL DEFAULT 'pending'
        );
        """
    )
    assert migrate_db(lconn)
    migrate_db(lconn)
    ma_cols = {r[1] for r in lconn.execute("PRAGMA table_info(match_alert)").fetchall()}
    mc_cols = {r[1] for r in lconn.execute("PRAGMA table_info(missing_person_case)").fetchall()}
    lconn.close()
    assert {"rematch_count", "last_rematch_at", "previous_score", "rematch_status", "rematch_note"}.issubset(ma_cols)
    assert "last_recheck_at" in mc_cols

    # Setup: owner publishes Case 1 (emb [1, 0]) and uploads image Sighting 1 (emb [0.80, 0.60] -> cos 0.80)
    v_080 = np.array([0.80, 0.60], dtype=np.float32)
    v_055 = np.array([0.55, float(np.sqrt(1.0 - 0.55**2))], dtype=np.float32)
    v_020 = np.array([0.20, float(np.sqrt(1.0 - 0.20**2))], dtype=np.float32)

    monkeypatch.setattr(
        face,
        "analyze",
        lambda p: (sharp.copy(), [((10, 10, 80, 80), np.array([1.0, 0.0], dtype=np.float32))]),
    )
    register_and_login(client, email="rmowner@x.com", name="RM Owner")
    client.post(
        "/cases/new",
        content_type="multipart/form-data",
        data={"name": "Rematch Person", "photo": (io.BytesIO(PNG), "case.png")},
    )

    monkeypatch.setattr(
        face,
        "analyze",
        lambda p: (sharp.copy(), [((10, 10, 80, 80), v_080)]),
    )
    client.post(
        "/sightings/new",
        content_type="multipart/form-data",
        data={
            "location": "Gate A",
            "sighting_date": "2026-12-27",
            "sighting_time": "12:00",
            "media": (io.BytesIO(PNG), "s_img.png"),
        },
    )

    with app.app_context():
        row0 = get_db().execute("SELECT match_id, similarity_score, frame_path FROM match_alert WHERE match_id=1").fetchone()
        assert row0 is not None
        old_frame = row0["frame_path"]
        assert os.path.exists(os.path.join(app.config["UPLOAD_DIR"], old_frame))

    # Another user gets 404 on rematch and rematch-status
    register_and_login(client, email="intruder@x.com", name="Intruder")
    assert client.post("/alerts/1/rematch").status_code == 404
    assert client.get("/alerts/1/rematch-status").status_code == 404

    # Log back in as owner
    client.post("/login", data={"email": "rmowner@x.com", "password": "secret1"})

    # 2) Re-run image match -> score & frame_path change, rematch_count=1, previous_score=old, old file removed
    monkeypatch.setattr(
        face,
        "analyze",
        lambda p: (sharp.copy(), [((15, 15, 80, 80), v_055)]),
    )
    r_rm1 = client.post("/alerts/1/rematch", follow_redirects=True)
    html1 = r_rm1.get_data(as_text=True)
    assert "Matching re-run. Score 0.80 -&gt; 0.55. Still above the threshold." in html1
    assert "Previous score 0.80" in html1

    with app.app_context():
        row1 = get_db().execute(
            "SELECT similarity_score, previous_score, rematch_count, frame_path, verification_status FROM match_alert WHERE match_id=1"
        ).fetchone()
        assert abs(row1["similarity_score"] - 0.55) < 0.01
        assert abs(row1["previous_score"] - 0.80) < 0.01
        assert row1["rematch_count"] == 1
        assert row1["verification_status"] == "pending"
        assert row1["frame_path"] == "match_1_r1.jpg"
        assert os.path.exists(os.path.join(app.config["UPLOAD_DIR"], "match_1_r1.jpg"))
        assert not os.path.exists(os.path.join(app.config["UPLOAD_DIR"], old_frame))

    # 3) Re-run that falls below threshold keeps alert & status, saves new score, shows amber banner
    monkeypatch.setattr(
        face,
        "analyze",
        lambda p: (sharp.copy(), [((15, 15, 80, 80), v_020)]),
    )
    r_rm2 = client.post("/alerts/1/rematch", follow_redirects=True)
    html2 = r_rm2.get_data(as_text=True)
    assert "below the threshold. Please check the photos carefully." in html2
    assert "This match is now below the matching threshold. Please compare the photos carefully." in html2

    with app.app_context():
        row2 = get_db().execute(
            "SELECT similarity_score, rematch_count, frame_path, verification_status FROM match_alert WHERE match_id=1"
        ).fetchone()
        assert abs(row2["similarity_score"] - 0.20) < 0.01
        assert row2["rematch_count"] == 2
        assert row2["verification_status"] == "pending"
        assert row2["frame_path"] == "match_1_r2.jpg"

    # 4) 'no_face' keeps old score and image
    monkeypatch.setattr(face, "analyze", lambda p: (sharp.copy(), []))
    r_rm3 = client.post("/alerts/1/rematch", follow_redirects=True)
    assert "No usable face found this time. The previous result was kept." in r_rm3.get_data(as_text=True)
    with app.app_context():
        row3 = get_db().execute(
            "SELECT similarity_score, rematch_count, frame_path FROM match_alert WHERE match_id=1"
        ).fetchone()
        assert abs(row3["similarity_score"] - 0.20) < 0.01
        assert row3["rematch_count"] == 2
        assert row3["frame_path"] == "match_1_r2.jpg"

    # 5) REMATCH_MAX limit is enforced
    app.config["REMATCH_MAX"] = 2
    r_max = client.post("/alerts/1/rematch", follow_redirects=True)
    assert "You have reached the re-run limit for this match." in r_max.get_data(as_text=True)
    app.config["REMATCH_MAX"] = 10

    # 6) Confirmed match is refused
    client.post("/alerts/1/confirm")
    r_conf = client.post("/alerts/1/rematch", follow_redirects=True)
    assert "Confirmed matches cannot be re-run." in r_conf.get_data(as_text=True)

    # 7) Video re-run calls job function (monkeypatched) and sets rematch_status='running'
    with app.app_context():
        db = get_db()
        cur_s = db.execute(
            "INSERT INTO sighting (media, media_type, location, date_time, submitted_by) VALUES ('v.mp4', 'video', 'Lot B', '2026-12-27 13:00', 1)"
        )
        vid_sid = cur_s.lastrowid
        cur_a = db.execute(
            "INSERT INTO match_alert (case_id, sighting_id, similarity_score, frame_time_sec, support_frames) VALUES (1, ?, 0.65, 5.0, 2)",
            (vid_sid,),
        )
        vid_mid = cur_a.lastrowid
        db.commit()

    called_video_rematch = []
    monkeypatch.setattr(alerts_mod, "start_video_rematch", lambda app_obj, mid: called_video_rematch.append(mid))
    r_vrm = client.post(f"/alerts/{vid_mid}/rematch", follow_redirects=True)
    assert "Re-run started. This page updates when it finishes." in r_vrm.get_data(as_text=True)
    assert called_video_rematch == [vid_mid]
    status_json = client.get(f"/alerts/{vid_mid}/rematch-status").get_json()
    assert status_json["status"] == "running"


def test_video_segments_appearances_gap_rematch_delete_and_migrate(app, client, monkeypatch):
    import os
    import sqlite3
    import cv2
    from app import matching
    from app.db import get_db, migrate_db

    sharp = np.zeros((160, 160, 3), dtype=np.uint8)
    sharp[::2, ::2] = 255

    # 1) Migrate twice is safe and creates match_segment
    legacy_db_path = os.path.join(app.config["UPLOAD_DIR"], "legacy_seg_mig.db")
    lconn = sqlite3.connect(legacy_db_path)
    lconn.row_factory = sqlite3.Row
    lconn.executescript(
        """
        CREATE TABLE missing_person_case (
            case_id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            photo TEXT NOT NULL,
            reported_by INTEGER NOT NULL
        );
        CREATE TABLE sighting (
            sighting_id INTEGER PRIMARY KEY AUTOINCREMENT,
            media TEXT NOT NULL,
            media_type TEXT NOT NULL DEFAULT 'image',
            reported_by INTEGER NOT NULL
        );
        CREATE TABLE match_alert (
            match_id INTEGER PRIMARY KEY AUTOINCREMENT,
            case_id INTEGER NOT NULL,
            sighting_id INTEGER NOT NULL,
            similarity_score REAL NOT NULL,
            verification_status TEXT NOT NULL DEFAULT 'pending'
        );
        """
    )
    assert migrate_db(lconn)
    migrate_db(lconn)
    has_seg_tbl = lconn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='match_segment'"
    ).fetchone()
    lconn.close()
    assert has_seg_tbl is not None

    # Setup Case 1 with embedding [1, 0]
    monkeypatch.setattr(
        face,
        "analyze",
        lambda p: (sharp.copy(), [((10, 10, 80, 80), np.array([1.0, 0.0], dtype=np.float32))]),
    )
    register_and_login(client, email="segowner@x.com", name="Seg Owner")
    client.post(
        "/cases/new",
        content_type="multipart/form-data",
        data={"name": "Segment Target", "photo": (io.BytesIO(PNG), "case.png")},
    )

    def cos_vec(score):
        return np.array([score, float(np.sqrt(max(0.0, 1.0 - score**2)))], dtype=np.float32)

    v_hit = cos_vec(0.50)     # >= 0.40 segment threshold, < 0.60 strong score
    v_weak = cos_vec(0.45)    # >= 0.40, 1 frame -> 'weak'
    v_strong = cos_vec(0.70)  # >= 0.60 -> 'strong'
    v_stranger = cos_vec(0.20)

    def make_cap(n_frames, fps=10.0):
        class FakeCap:
            def __init__(self, _path):
                self.i = 0

            def isOpened(self):
                return True

            def get(self, prop):
                return fps if prop == cv2.CAP_PROP_FPS else 0.0

            def read(self):
                if self.i >= n_frames:
                    return False, None
                self.i += 1
                return True, sharp.copy()

            def release(self):
                pass

        return FakeCap

    # 2) Video with only weak single hit + small/edge-cutoff faces -> NO alert
    app.config["VIDEO_SAMPLE_FPS"] = 10  # sample every frame at fps=10
    weak_map = {
        20: [((10, 10, 80, 80), v_weak)],    # 2.0s: 1 weak hit
        40: [((0, 10, 80, 80), v_strong)],   # 4.0s: cut off at x=0 -> ignored
        50: [((90, 10, 80, 80), v_strong)],  # 5.0s: cut off at x+w=170 >= 160 -> ignored
        60: [((10, 10, 30, 80), v_strong)],  # 6.0s: too narrow (30 < 60) -> ignored
    }
    idx_w = {"i": 0}
    monkeypatch.setattr(cv2, "VideoCapture", make_cap(70, fps=10.0))
    monkeypatch.setattr(
        face,
        "analyze_array",
        lambda img: (img, weak_map.get(idx_w.__setitem__("i", idx_w["i"] + 1) or (idx_w["i"] - 1), [])),
    )
    client.post(
        "/sightings/new",
        content_type="multipart/form-data",
        data={
            "location": "Weak Only",
            "sighting_date": "2026-12-27",
            "sighting_time": "14:00",
            "media": (io.BytesIO(b"\x00" * 32), "weak.mp4"),
        },
    )
    with app.app_context():
        assert get_db().execute("SELECT COUNT(*) FROM match_alert").fetchone()[0] == 0

    # 3) Multi-appearance video:
    #    - 5-7s (frames 50, 60, 70 at fps=10) -> 3 frames ('likely')
    #    - 10s stranger (0.20)
    #    - 16-17s (frames 160, 170) -> 2 frames ('likely')
    #    - 22s (frame 220) -> 1 frame ('weak')
    #    Proves early hit at 5s does NOT stop scan (16-17s & 22s still found).
    multi_map = {
        50: [((10, 10, 80, 80), v_hit)],
        60: [((10, 10, 80, 80), v_strong)],
        70: [((10, 10, 80, 80), v_hit)],
        100: [((10, 10, 80, 80), v_stranger)],
        160: [((10, 10, 80, 80), v_hit)],
        170: [((10, 10, 80, 80), v_hit)],
        220: [((10, 10, 80, 80), v_weak)],
    }
    idx_m = {"i": 0}
    monkeypatch.setattr(cv2, "VideoCapture", make_cap(240, fps=10.0))

    def analyze_multi(img):
        fnum = idx_m["i"]
        idx_m["i"] += 1
        return img, multi_map.get(fnum, [])

    monkeypatch.setattr(face, "analyze_array", analyze_multi)
    client.post(
        "/sightings/new",
        content_type="multipart/form-data",
        data={
            "location": "Main Concourse",
            "sighting_date": "2026-12-27",
            "sighting_time": "14:10",
            "media": (io.BytesIO(b"\x00" * 32), "multi.mp4"),
        },
    )
    with app.app_context():
        db = get_db()
        alert_row = db.execute("SELECT * FROM match_alert WHERE sighting_id=2").fetchone()
        assert alert_row is not None
        mid = alert_row["match_id"]
        segs = db.execute(
            "SELECT * FROM match_segment WHERE match_id=? ORDER BY start_sec ASC",
            (mid,),
        ).fetchall()
        assert len(segs) == 3
        assert (segs[0]["start_sec"], segs[0]["end_sec"], segs[0]["frame_count"], segs[0]["strength"]) == (5.0, 7.0, 3, "strong")
        assert (segs[1]["start_sec"], segs[1]["end_sec"], segs[1]["frame_count"], segs[1]["strength"]) == (16.0, 17.0, 2, "likely")
        assert (segs[2]["start_sec"], segs[2]["end_sec"], segs[2]["frame_count"], segs[2]["strength"]) == (22.0, 22.0, 1, "weak")
        old_seg_files = [s["evidence_image"] for s in segs]
        for fname in old_seg_files:
            assert os.path.exists(os.path.join(app.config["UPLOAD_DIR"], fname))

    alerts_html = client.get("/alerts").get_data(as_text=True)
    assert "3 appearances, first at 0:05" in alerts_html

    detail_html = client.get(f"/alerts/{mid}").get_data(as_text=True)
    assert "Appearances in this video (3)" in detail_html
    assert "The whole video was scanned." in detail_html
    assert "0:05 - 0:07" in detail_html
    assert "0:16 - 0:17" in detail_html
    assert "0:22 - 0:22" in detail_html
    assert "Jump to 0:06" in detail_html
    assert "Jump to 0:16" in detail_html
    assert "Show 1 weak possibility" in detail_html

    # 4) Gap handling: 2.9s apart merge, 3.1s apart split
    #    t=1.0s, t=3.9s (gap=2.9s < 3.0 -> merge!), t=7.0s (gap=3.1s >= 3.0 -> split!)
    gap_map = {
        10: [((10, 10, 80, 80), v_hit)],
        39: [((10, 10, 80, 80), v_hit)],
        70: [((10, 10, 80, 80), v_strong)],
    }
    idx_g = {"i": 0}
    monkeypatch.setattr(cv2, "VideoCapture", make_cap(80, fps=10.0))
    monkeypatch.setattr(
        face,
        "analyze_array",
        lambda img: (img, gap_map.get(idx_g.__setitem__("i", idx_g["i"] + 1) or (idx_g["i"] - 1), [])),
    )
    client.post(
        "/sightings/new",
        content_type="multipart/form-data",
        data={
            "location": "Gap Test",
            "sighting_date": "2026-12-27",
            "sighting_time": "14:20",
            "media": (io.BytesIO(b"\x00" * 32), "gap.mp4"),
        },
    )
    with app.app_context():
        db = get_db()
        gap_alert = db.execute("SELECT match_id FROM match_alert WHERE sighting_id=3").fetchone()
        gap_segs = db.execute(
            "SELECT start_sec, end_sec, frame_count FROM match_segment WHERE match_id=? ORDER BY start_sec ASC",
            (gap_alert["match_id"],),
        ).fetchall()
        assert len(gap_segs) == 2
        assert (gap_segs[0]["start_sec"], gap_segs[0]["end_sec"], gap_segs[0]["frame_count"]) == (1.0, 3.9, 2)
        assert (gap_segs[1]["start_sec"], gap_segs[1]["end_sec"], gap_segs[1]["frame_count"]) == (7.0, 7.0, 1)

    # 5) Rematch replaces old segments and deletes old segment files
    rematch_map = {
        20: [((10, 10, 80, 80), v_strong)],
        25: [((10, 10, 80, 80), v_strong)],
    }
    idx_r = {"i": 0}
    monkeypatch.setattr(cv2, "VideoCapture", make_cap(40, fps=10.0))
    monkeypatch.setattr(
        face,
        "analyze_array",
        lambda img: (img, rematch_map.get(idx_r.__setitem__("i", idx_r["i"] + 1) or (idx_r["i"] - 1), [])),
    )
    with app.app_context():
        res = matching.rematch_alert(get_db(), mid)
        assert res["result"] == "updated"
        new_segs = get_db().execute(
            "SELECT * FROM match_segment WHERE match_id=?", (mid,)
        ).fetchall()
        assert len(new_segs) == 1
        assert (new_segs[0]["start_sec"], new_segs[0]["end_sec"], new_segs[0]["frame_count"]) == (2.0, 2.5, 2)
        new_seg_file = new_segs[0]["evidence_image"]
        assert os.path.exists(os.path.join(app.config["UPLOAD_DIR"], new_seg_file))
        for old_f in old_seg_files:
            assert not os.path.exists(os.path.join(app.config["UPLOAD_DIR"], old_f))

    # 6) Deleting the case removes segment rows and segment files
    client.post("/cases/1/delete")
    with app.app_context():
        assert get_db().execute("SELECT COUNT(*) FROM match_segment").fetchone()[0] == 0
        assert not os.path.exists(os.path.join(app.config["UPLOAD_DIR"], new_seg_file))


def test_email_notifications_batching_privacy_account_typo_and_migrate(app, client, monkeypatch, capsys):
    import os
    import smtplib
    import sqlite3
    from app import notify
    from app.db import get_db, migrate_db

    # 1) Migrate on legacy DB marks pre-existing alerts notified_at so they are NOT emailed
    legacy_db_path = os.path.join(app.config["UPLOAD_DIR"], "legacy_email_mig.db")
    lconn = sqlite3.connect(legacy_db_path)
    lconn.row_factory = sqlite3.Row
    lconn.executescript(
        """
        CREATE TABLE users (
            user_id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT NOT NULL UNIQUE,
            password_hash TEXT NOT NULL
        );
        CREATE TABLE missing_person_case (
            case_id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            photo TEXT NOT NULL,
            reported_by INTEGER NOT NULL
        );
        CREATE TABLE sighting (
            sighting_id INTEGER PRIMARY KEY AUTOINCREMENT,
            media TEXT NOT NULL,
            media_type TEXT NOT NULL DEFAULT 'image',
            submitted_by INTEGER NOT NULL
        );
        CREATE TABLE match_alert (
            match_id INTEGER PRIMARY KEY AUTOINCREMENT,
            case_id INTEGER NOT NULL,
            sighting_id INTEGER NOT NULL,
            similarity_score REAL NOT NULL,
            verification_status TEXT NOT NULL DEFAULT 'pending'
        );
        INSERT INTO users (name, email, password_hash) VALUES ('Old', 'old@x.com', 'h');
        INSERT INTO missing_person_case (name, photo, reported_by) VALUES ('Old Case', 'p.png', 1);
        INSERT INTO sighting (media, submitted_by) VALUES ('s.png', 1);
        INSERT INTO match_alert (case_id, sighting_id, similarity_score) VALUES (1, 1, 0.8);
        """
    )
    assert migrate_db(lconn)
    migrate_db(lconn)
    old_notified = lconn.execute("SELECT notified_at FROM match_alert WHERE match_id=1").fetchone()[0]
    u_cols = {r[1] for r in lconn.execute("PRAGMA table_info(users)").fetchall()}
    lconn.close()
    assert old_notified is not None
    assert "notify_email" in u_cols

    # 2) Registration typo warning (does not block registration)
    r_typo = client.post(
        "/register",
        data={"name": "Sona", "email": "sona@gamil.com", "password": "secret1"},
        follow_redirects=True,
    )
    assert "Did you mean sona@gmail.com?" in r_typo.get_data(as_text=True)

    # Setup 2 owners + 1 uploader in app DB
    app.config["NOTIFY_BATCH_SECONDS"] = 0
    app.config["NOTIFY_MAX_ATTEMPTS"] = 3
    app.config["SMTP_HOST"] = "smtp.example.com"
    app.config["SMTP_PORT"] = 587
    app.config["SMTP_USER"] = "bot@example.com"
    app.config["SMTP_PASSWORD"] = "pw"
    app.config["MAIL_FROM"] = "bot@example.com"

    sent_messages = []

    class FakeSMTP:
        def __init__(self, host, port, timeout=20):
            self.host = host
            self.port = port

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def starttls(self):
            pass

        def login(self, user, pw):
            pass

        def send_message(self, msg):
            sent_messages.append(msg)

    monkeypatch.setattr(smtplib, "SMTP", FakeSMTP)

    with app.app_context():
        db = get_db()
        db.execute("INSERT INTO users (name, email, password_hash) VALUES ('Owner One', 'o1@x.com', 'h')")
        db.execute("INSERT INTO users (name, email, password_hash) VALUES ('Owner Two', 'o2@x.com', 'h')")
        db.execute("INSERT INTO users (name, email, password_hash) VALUES ('Uploader', 'up@x.com', 'h')")
        # Owner One has 2 cases (one with CRLF header injection attempt in name)
        db.execute("INSERT INTO missing_person_case (name, photo, reported_by, status) VALUES ('Asha\r\nBcc: x@y.com', 'p1.png', 2, 'approved')")
        db.execute("INSERT INTO missing_person_case (name, photo, reported_by, status) VALUES ('Rohan', 'p2.png', 2, 'approved')")
        # Owner Two has 1 case
        db.execute("INSERT INTO missing_person_case (name, photo, reported_by, status) VALUES ('Vikram', 'p3.png', 3, 'approved')")
        # Sightings by Uploader (user_id=4)
        db.execute("INSERT INTO sighting (media, media_type, location, submitted_by) VALUES ('s1.png', 'image', 'Secret Loc', 4)")
        db.execute("INSERT INTO sighting (media, media_type, location, submitted_by) VALUES ('s2.png', 'image', 'Secret Loc 2', 4)")
        # 2 pending alerts for Case 1 (Asha), 1 pending alert for Case 2 (Rohan), 1 rejected for Case 2, 1 pending for Case 3 (Vikram)
        db.execute("INSERT INTO match_alert (case_id, sighting_id, similarity_score, frame_path) VALUES (1, 1, 0.87, 'match_1.jpg')")
        db.execute("INSERT INTO match_alert (case_id, sighting_id, similarity_score, frame_path) VALUES (1, 2, 0.77, 'match_2.jpg')")
        db.execute("INSERT INTO match_alert (case_id, sighting_id, similarity_score, frame_path) VALUES (2, 1, 0.66, 'match_3.jpg')")
        db.execute("INSERT INTO match_alert (case_id, sighting_id, similarity_score, verification_status) VALUES (2, 2, 0.61, 'rejected')")
        db.execute("INSERT INTO match_alert (case_id, sighting_id, similarity_score) VALUES (3, 1, 0.71)")
        db.commit()

    # 3) Batching: 2 owners -> 2 emails; Owner 1 gets 1 email listing both cases ("2 new possible matches" & "1 new possible match")
    assert notify.send_pending_notifications(app) == 2
    assert len(sent_messages) == 2

    msg_o1 = next(m for m in sent_messages if m["To"] == "o1@x.com")
    msg_o2 = next(m for m in sent_messages if m["To"] == "o2@x.com")
    assert "Bcc" not in msg_o1
    assert "\r" not in msg_o1["Subject"] and "\n" not in msg_o1["Subject"]

    plain_o1 = msg_o1.get_body(preferencelist=("plain",)).get_content()
    html_o1 = msg_o1.get_body(preferencelist=("html",)).get_content()
    for body in (plain_o1, html_o1):
        assert "2 new possible matches" in body
        assert "Rohan: 1 new possible match" in body
        assert "Uploader" not in body
        assert "Secret Loc" not in body
        assert "0.87" not in body
        assert "match_1.jpg" not in body
        assert "/media/" not in body

    assert "Vikram: 1 new possible match" in msg_o2.get_body(preferencelist=("plain",)).get_content()

    # Same alert is never emailed twice
    sent_messages.clear()
    assert notify.send_pending_notifications(app) == 0
    assert len(sent_messages) == 0

    # 4) Owner with notify_email = 0 gets no email
    with app.app_context():
        db = get_db()
        db.execute("UPDATE users SET notify_email=0 WHERE user_id=2")
        db.execute("INSERT INTO sighting (media, media_type, submitted_by) VALUES ('s3.png', 'image', 4)")
        db.execute("INSERT INTO match_alert (case_id, sighting_id, similarity_score) VALUES (1, 3, 0.72)")
        db.commit()
    assert notify.send_pending_notifications(app) == 0
    assert len(sent_messages) == 0

    # 5) SMTP failure increments notify_attempts, stores notify_error, does not raise, stops after NOTIFY_MAX_ATTEMPTS
    class FailingSMTP:
        def __init__(self, *args, **kwargs):
            raise OSError("SMTP down")

    monkeypatch.setattr(smtplib, "SMTP", FailingSMTP)
    with app.app_context():
        db = get_db()
        db.execute("INSERT INTO match_alert (case_id, sighting_id, similarity_score) VALUES (3, 2, 0.75)")
        db.commit()

    for _ in range(4):
        assert notify.send_pending_notifications(app) == 0

    with app.app_context():
        fail_row = get_db().execute(
            "SELECT notify_attempts, notify_error, notified_at FROM match_alert WHERE case_id=3 AND sighting_id=2"
        ).fetchone()
        assert fail_row["notify_attempts"] == 3  # stopped after NOTIFY_MAX_ATTEMPTS=3
        assert "SMTP down" in fail_row["notify_error"]
        assert fail_row["notified_at"] is None

    # 6) Disabled mode (no SMTP_HOST) prints console line and marks alerts notified
    app.config["SMTP_HOST"] = ""
    with app.app_context():
        db = get_db()
        db.execute("INSERT INTO match_alert (case_id, sighting_id, similarity_score) VALUES (3, 3, 0.79)")
        db.commit()
    capsys.readouterr()
    assert notify.send_pending_notifications(app) == 1
    out = capsys.readouterr().out
    assert "[email disabled] would email o2@x.com:" in out
    with app.app_context():
        dis_row = get_db().execute(
            "SELECT notified_at FROM match_alert WHERE case_id=3 AND sighting_id=3"
        ).fetchone()
        assert dis_row["notified_at"] is not None

    # 7) Account page toggles notify_email & test email button is rate limited (60s)
    client.post("/login", data={"email": "sona@gamil.com", "password": "secret1"})
    r_acc = client.get("/account")
    assert r_acc.status_code == 200
    assert "sona@gamil.com" in r_acc.get_data(as_text=True)

    client.post("/account", data={}, follow_redirects=True)  # unchecked -> 0
    with app.app_context():
        assert get_db().execute("SELECT notify_email FROM users WHERE email='sona@gamil.com'").fetchone()[0] == 0
    client.post("/account", data={"notify_email": "1"}, follow_redirects=True)  # checked -> 1
    with app.app_context():
        assert get_db().execute("SELECT notify_email FROM users WHERE email='sona@gamil.com'").fetchone()[0] == 1

    r_t1 = client.post("/account/test-email", follow_redirects=True)
    assert "Email is not configured on this server (SMTP settings missing)" in r_t1.get_data(as_text=True)
    r_t2 = client.post("/account/test-email", follow_redirects=True)
    assert "Please wait 60 seconds" in r_t2.get_data(as_text=True)

