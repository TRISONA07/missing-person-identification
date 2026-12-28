"""Scan a video against ONE reference photo and list every possible appearance.

    python experiments/scan_video.py reference.jpg video.mp4 [per_sec] [start_sec] [duration_sec]

Examples
    python experiments/scan_video.py ref.jpg clip.mp4                 whole clip, 2 samples/second
    python experiments/scan_video.py ref.jpg ep.mkv 2 600 60          60 seconds starting at 10:00

It reads the whole range (it never stops at the first hit), prints one line per sampled
frame, then a list of APPEARANCES: stretches of the video where the person may be on screen,
each with a time range, number of supporting frames and best score. The best frame of each
appearance is saved, with the face boxed, in experiments/video_hits/.
"""
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2  # noqa: E402
from app import face  # noqa: E402

THRESHOLD = 0.363          # image threshold, only used to flag lines while scanning
SEGMENT_THRESHOLD = 0.40   # a frame counts towards an appearance at or above this score
MIN_FACE_PX = 48           # smaller faces are ignored for appearances (unreliable)
EDGE_MARGIN = 8            # faces closer than this to the frame edge are "cut off" (ignored)
GAP_SEC = 3.0              # hits closer together than this belong to the same appearance
STRONG_SCORE = 0.60        # best score at or above this -> STRONG
MAX_SAVED = 20             # at most this many appearance images are saved


def fmt(seconds):
    m, s = divmod(seconds, 60)
    return f"{int(m)}:{s:04.1f}"


def strength(frames, best):
    if best >= STRONG_SCORE or frames >= 6:
        return "STRONG"
    if frames >= 2:
        return "LIKELY"
    return "WEAK (1 frame)"


def main():
    if len(sys.argv) < 3:
        sys.exit("Usage: python experiments/scan_video.py reference.jpg video.mp4 "
                 "[per_sec] [start_sec] [duration_sec]")
    ref_path, video_path = sys.argv[1], sys.argv[2]
    per_sec = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
    start = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
    duration = float(sys.argv[5]) if len(sys.argv) > 5 else None

    _, ref_faces = face.analyze(ref_path)
    if not ref_faces:
        sys.exit("No face found in the reference photo.")
    ref = ref_faces[0][1]

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        sys.exit("Cannot open the video.")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps <= 0:
        fps = 25.0
    step = max(1, round(fps / per_sec))
    print(f"Video fps={fps:.1f}, sampling every {step} frames (~{fps / step:.1f} per second)")
    if start > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
        print(f"Starting at {start:.0f}s" + (f" for {duration:.0f}s" if duration else ""))
    print()

    tmp = tempfile.mkdtemp()
    tmp_file = os.path.join(tmp, "frame.jpg")
    sampled = with_faces = hits = ignored_hits = 0
    records = []      # (score, time, width) for every frame with a face (no images kept)
    segments = []     # finished appearances
    cur = None        # appearance being built
    i = 0

    def close_current():
        nonlocal cur
        if cur is not None:
            segments.append(cur)
            cur = None

    try:
        while True:
            ok, frame = cap.read()
            if not ok or (duration is not None and i / fps > duration):
                break
            if i % step == 0:
                t = start + i / fps
                sampled += 1
                cv2.imwrite(tmp_file, frame)
                img, faces = face.analyze(tmp_file)
                if faces:
                    with_faces += 1
                    ih, iw = img.shape[:2]
                    # best reliable face (big enough, not cut off) and best face overall
                    scored = []
                    for box, emb in faces:
                        x, y, bw, bh = box
                        cut = (x < EDGE_MARGIN or y < EDGE_MARGIN
                               or x + bw > iw - EDGE_MARGIN or y + bh > ih - EDGE_MARGIN)
                        scored.append((face.cosine(ref, emb), box, cut))
                    score, box, cut = max(scored, key=lambda s: s[0])
                    bw = box[2]
                    reliable = bw >= MIN_FACE_PX and not cut
                    flag = ""
                    if score >= SEGMENT_THRESHOLD:
                        hits += 1
                        flag = "  <-- possible match"
                        if not reliable:
                            ignored_hits += 1
                            flag += " (ignored: " + ("small" if bw < MIN_FACE_PX else "cut off") + ")"
                    print(f"t={fmt(t):>7}  faces={len(faces):2d}  best={score:6.3f}  width={bw:4d}px{flag}")
                    records.append((score, t, bw))

                    if score >= SEGMENT_THRESHOLD and reliable:
                        if cur is not None and t - cur["end"] > GAP_SEC:
                            close_current()
                        if cur is None:
                            cur = {"start": t, "end": t, "frames": 0, "best": -1.0,
                                   "best_t": t, "img": None, "box": None, "width": 0}
                        cur["end"] = t
                        cur["frames"] += 1
                        if score > cur["best"]:
                            cur.update(best=score, best_t=t, img=img.copy(), box=box, width=bw)
                else:
                    print(f"t={fmt(t):>7}  faces= 0")
            i += 1
    except KeyboardInterrupt:
        print("\n(stopped by you, showing the results so far)")
    finally:
        cap.release()
        shutil.rmtree(tmp, ignore_errors=True)
    close_current()

    print("\n=== SUMMARY ===")
    print(f"sampled frames: {sampled}, with a face: {with_faces}, possible matches "
          f"(score >= {SEGMENT_THRESHOLD}): {hits} ({ignored_hits} ignored as small or cut off)")
    if records:
        top = sorted(records, reverse=True)[:5]
        print("Top 5 scores overall: " + ", ".join(f"{s:.3f} at {fmt(t)}" for s, t, _ in top))

    print(f"\n=== POSSIBLE APPEARANCES ({len(segments)}) ===")
    if not segments:
        print("None. No reliable face reached the score needed in the scanned range.")
        return
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "video_hits")
    shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir)
    for n, seg in enumerate(segments, 1):
        label = strength(seg["frames"], seg["best"])
        print(f"{n:2d}. {fmt(seg['start'])} - {fmt(seg['end'])}   frames={seg['frames']:3d}   "
              f"best={seg['best']:.3f} at {fmt(seg['best_t'])}   [{label}]")
        if n <= MAX_SAVED:
            face.draw_box(seg["img"], seg["box"], f"{seg['best']:.2f}", (0, 200, 0))
            name = f"seg{n:02d}_{int(seg['best_t'])}s_{seg['best']:.2f}.jpg"
            cv2.imwrite(os.path.join(out_dir, name), seg["img"])
    print(f"\nBest frame of each appearance saved in {out_dir}")
    print("Open them and check whether the green box is really the person you are looking for.")


if __name__ == "__main__":
    main()