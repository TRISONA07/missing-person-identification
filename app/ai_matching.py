"""Deprecated legacy face-matching module (neutralised).

All active image and video matching now uses app/face.py + app/matching.py
with raw float32 embeddings stored in face_data.face_embedding.
"""


def serialize_embedding(_vec):
    raise RuntimeError("Legacy ai_matching module is deprecated; use app.face.to_bytes.")


def deserialize_embedding(_blob):
    raise RuntimeError("Legacy ai_matching module is deprecated; use app.face.from_bytes.")


def enroll_case_face(*_args, **_kwargs):
    raise RuntimeError("Legacy ai_matching module is deprecated; use app.matching.index_case.")


def process_sighting_media(*_args, **_kwargs):
    raise RuntimeError("Legacy ai_matching module is deprecated; use app.matching.")
