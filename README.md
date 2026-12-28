# MPID Alert: AI-Based Missing Person Identification and Alert System

A web platform where families publish missing-person cases and anyone can report a
sighting. When a sighting photo or video contains a face that resembles an active case,
the system flags a **potential match** to the family, who verify it themselves.

> **Important:** matches are AI *suggestions*, not identifications. A person always makes
> the final decision.

College project, Department of Computer Science and Engineering,
Bangalore Institute of Technology.

---

## Screenshots

| Dashboard | Report a missing person |
|---|---|
| ![Dashboard](docs/screenshots/dashboard.png) | ![Report case](docs/screenshots/report-case.png) |

| Match review (green box = matched face) | Cases map |
|---|---|
| ![Match](docs/screenshots/match.png) | ![Map](docs/screenshots/map.png) |

<!-- TODO: take these screenshots and save them in docs/screenshots/ -->

---

## Features

**Cases**
- Report a missing person with several photos, physical description, clothing, extra
  custom details, contact number, and a pinned last-seen location
- Cases go live immediately; no admin approval needed
- Owner can edit a published case once, remove photos, delete the case, or mark it resolved
- Every unresolved case is visible to all users; resolved cases are visible only to their owner

**Sightings**
- Anyone can report a sighting with an image or video and details: where, when, what the
  person wore, condition, direction, and extra notes
- Each sighting is compared against **all unresolved cases**
- When a new case is published, recent earlier sightings are re-checked against it

**Face matching**
- Faces are detected and converted to numeric templates (embeddings) with pretrained
  deep-learning models, then compared by cosine similarity
- Every match shows an evidence image with the matched face **boxed in green** and other
  faces in grey with their scores

**Review and alerts**
- Case owners get a badge and dashboard banner for matches waiting for review
- A match page shows the two photos side by side, similarity, when and where, and the
  reported vs seen details; the owner confirms or rejects
- Only the case owner can see alerts, sighting details and contact numbers for their case

**Map**
- A separate map page shows all active cases at their last-known locations, coloured by
  how long they have been missing, with search, filters and a "near me" option

---

## How it works

```mermaid
flowchart LR
    A[Family reports a case<br>photos + details] --> B[Faces detected and<br>stored as embeddings]
    C[Public uploads a sighting<br>image or video] --> D[Faces detected in the sighting]
    B --> E{Compare with all<br>unresolved cases}
    D --> E
    E -->|similarity above threshold| F[Alert + evidence image<br>with boxed face]
    F --> G[Case owner reviews:<br>same person / not same]
    G -->|confirmed| H[Contact the reporter,<br>mark case resolved]
```

1. A user registers and reports a missing person. The photos are indexed for matching.
2. Anyone can submit a sighting. The system finds faces and scores each one against every
   unresolved case.
3. A score at or above the threshold (default **0.363**, the SFace cosine threshold)
   creates a pending alert for that case's owner.
4. The owner opens the alert, compares the photos, and confirms or rejects it.

---

## Technologies

| Layer | Technology |
|---|---|
| Language | Python 3 |
| Web framework | Flask (blueprints), Jinja2 templates |
| Front end | HTML, CSS, JavaScript |
| Database | SQLite |
| Security | Werkzeug password hashing, session login, owner-only access checks |
| Face detection | OpenCV **YuNet** (ONNX) |
| Face recognition | OpenCV **SFace** (ONNX, 128-d embeddings) |
| Matching | Cosine similarity with NumPy |
| Image / video | OpenCV (`opencv-python-headless`) |
| Maps | Leaflet, OpenStreetMap tiles, Nominatim geocoding |
| Testing | pytest |

No model is trained in this project. YuNet and SFace are pretrained models from the
[OpenCV Model Zoo](https://github.com/opencv/opencv_zoo); they are downloaded
automatically into `models/` the first time they are needed.

---

## Setup

Requires Python 3.10+ and an internet connection on first run (model download, map tiles).

```bash
git clone https://github.com/TRISONA07/missing-person-identification.git
cd missing-person-identification

python -m venv venv
venv\Scripts\activate          # Windows PowerShell
# source venv/bin/activate     # macOS / Linux

pip install -r requirements.txt

flask --app run init-db        # creates the tables (deletes existing data!)
python run.py
```

Open <http://127.0.0.1:5000>, register an account and report your first case.

**Updating an existing database** (keeps your data):

```bash
flask --app run migrate
```

**Optional**

```bash
flask --app run geocode-cases  # place older cases on the map from their text location
flask --app run reindex-faces  # rebuild stored face data for all cases
```

### Configuration (environment variables)

| Variable | Purpose | Default |
|---|---|---|
| `SECRET_KEY` | Flask session key. **Set your own** | insecure dev value |
| `FACE_THRESHOLD` | Similarity needed to raise an alert | `0.363` |
| `SIGHTING_LOOKBACK_DAYS` | How far back a new case re-checks old sightings | `90` |
| `MAX_CASE_EDITS` | Edits allowed per case | `1` |

---

## Tests

```bash
pytest
```

The tests replace the face functions with small fake data, so they do not need the model
files or any photos.

---

## Project structure

```
run.py                 entry point
app/
  __init__.py          app factory and configuration
  auth.py              register, login, logout
  cases.py             dashboard, report / edit / delete / resolve, map
  sightings.py         sighting upload and details
  alerts.py            match list, match review page
  matching.py          compares faces and creates alerts
  face.py              YuNet + SFace detection and embeddings
  db.py                database connection and CLI commands
  schema.sql           database tables
  templates/  static/  pages, CSS, JavaScript
experiments/           throwaway face-recognition trials (not used by the app)
tests/                 pytest tests
uploads/               uploaded photos (git-ignored)
models/                downloaded model files (git-ignored)
```

---

## Evaluation

<!-- TODO: fill in from your own test photos. Do not copy numbers from elsewhere. -->

| Measure | Result |
|---|---|
| People tested | TODO |
| Photos per person | TODO |
| Average similarity, same person | TODO |
| Average similarity, different people | TODO |
| False matches at threshold 0.363 | TODO |
| Missed matches at threshold 0.363 | TODO |

---

## Limitations and ethics

- Matches are **suggestions**. A human must compare the photos before acting.
- Accuracy drops for children, photos taken years apart, blur, poor light, masks, side views
  and small faces. Test results above show how it behaved on our own photos only.
- Face data is personal data. Face templates and photos are used only for matching, and
  deleting a case removes its photos and stored face data.
- Case reporters must be family or authorised persons; the form asks for this confirmation.
- Sighting details and phone numbers are visible only to the owner of the matching case.
- Locations are entered by users and may be wrong; a pin shows where someone was last seen
  or reported, not where they are now.
- Anyone with an account can publish a case, so a misuse risk exists. A moderation or police
  verification step would be needed in real use.
- The pretrained models are provided for research use; check their licences before any
  commercial deployment.

---

## Future scope

- Live CCTV and camera streams
- SMS / WhatsApp / email alerts
- Mobile app
- Age-progression matching for long-term cases
- Stronger recognition models (ArcFace / InsightFace)
- Police or NGO verification role
- Deployment with HTTPS and PostgreSQL

---

## Team

<!-- TODO: confirm names and roles -->
- Anushka
- Bollineni Guru Prakash
- Deepak Methre
- Trisona Ganivada

## Credits

- Inspired by [gaganmanku96/Finding-missing-person-using-AI](https://github.com/gaganmanku96/Finding-missing-person-using-AI);
  this project is a separate implementation with a different framework, models and a
  human-verification workflow.
- Face models: OpenCV Model Zoo (YuNet, SFace)
- Maps: Leaflet and OpenStreetMap contributors
