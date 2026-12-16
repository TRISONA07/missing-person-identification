"""Run this FIRST to check face matching works on your laptop.

    python experiments/check_faces.py reference.jpg scene.jpg

reference.jpg = a clear photo of the person you are looking for
scene.jpg     = any photo (single person or a group)
Prints a score for EVERY face in the scene and saves experiments/output_match.jpg
with the best match boxed in green.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2  # noqa: E402
from app import face  # noqa: E402

THRESHOLD = 0.363

if len(sys.argv) != 3:
    sys.exit("Usage: python experiments/check_faces.py reference.jpg scene.jpg")

ref_path, scene_path = sys.argv[1], sys.argv[2]
_, ref_faces = face.analyze(ref_path)
img, scene_faces = face.analyze(scene_path)
print(f"{ref_path}: {len(ref_faces)} face(s) found")
print(f"{scene_path}: {len(scene_faces)} face(s) found")
if not ref_faces or not scene_faces:
    sys.exit("Need at least one face in both photos.")

ref = ref_faces[0][1]  # most confident face in the reference photo
scores = [face.cosine(ref, emb) for _, emb in scene_faces]
for i, sc in enumerate(scores, 1):
    print(f"  face {i}: similarity {sc:.3f}")
best = max(range(len(scores)), key=lambda i: scores[i])

for i, (box, _) in enumerate(scene_faces):
    if i == best and scores[i] >= THRESHOLD:
        face.draw_box(img, box, f"MATCH {scores[i]:.2f}", (0, 200, 0))
    else:
        face.draw_box(img, box, f"{scores[i]:.2f}", (160, 160, 160))

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output_match.jpg")
cv2.imwrite(out, img)
print("=> LIKELY SAME PERSON" if scores[best] >= THRESHOLD else "=> no match above threshold")
print(f"Saved annotated image: {out}")
