# AI-Based Missing Person Identification and Alert System

College project (BIT, Dept. of CSE). Flask web portal where cases are registered,
approved by an admin, and sighting images/videos are submitted. AI face matching
produces *potential* matches only; humans verify.

## Status
- [x] Accounts, roles (public / authorized / admin)
- [x] Case registration + admin approval
- [x] Sighting upload (image / video)
- [ ] Face detection + matching (images)
- [ ] Video frame processing
- [ ] Alerts, verification, dashboard reports

## Run
```
python -m venv venv
venv\Scripts\activate        # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
flask --app run init-db
python run.py
flask --app run make-admin you@example.com   # after registering that email
```

## Tests
```
pytest
```

## Layout
- `run.py` entry point
- `app/` Flask package (auth, cases, sightings, db, templates, schema.sql)
- `experiments/` throwaway face-recognition trials (not imported by the app)
- `tests/` pytest tests
- `uploads/` user uploads (git-ignored)
