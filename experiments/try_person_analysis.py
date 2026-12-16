"""Try InsightFace PersonAnalysis on your own test photos.

    python experiments/try_person_analysis.py experiments/testdata/ref_A.jpg \
        experiments/testdata/A_same1.jpg experiments/testdata/B1.jpg ...

First argument = reference photo (registered as case_1).
Remaining arguments = images (or an .mp4) to search.
"""
import sys
import time

import cv2
from insightface.app import PersonAnalysis

VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv")

if len(sys.argv) < 3:
    sys.exit("Usage: python experiments/try_person_analysis.py reference.jpg scene1.jpg [scene2.jpg ...]")

reference, scenes = sys.argv[1], sys.argv[2:]


def frames_of(path):
    """Yield (label, frame). Images give one frame; videos give ~1 frame per second."""
    if path.lower().endswith(VIDEO_EXT):
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % int(fps) == 0:
                yield f"{path} @ {i / fps:.0f}s", frame
            i += 1
        cap.release()
    else:
        img = cv2.imread(path)
        if img is None:
            print(f"!! cannot read {path}")
            return
        yield path, img


with PersonAnalysis(name="cheetah_s") as app:
    reg = app.register("case_1", reference)
    if reg.accepted == 0:
        sys.exit(f"Reference photo rejected: {reg.rejected}")
    print("Reference registered.\n")

    for scene in scenes:
        for label, frame in frames_of(scene):
            t0 = time.time()
            matches = app.match(app.get(frame))
            ms = (time.time() - t0) * 1000
            if not matches:
                print(f"{label}: no match   ({ms:.0f} ms)")
            for m in matches:
                print(f"{label}: person={m.person_id} matched_by={m.matched_by}   ({ms:.0f} ms)")
                print("   full result:", m)  # shows score fields so you can see what's available