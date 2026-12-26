"""Face detection + recognition with OpenCV only (no dlib / TensorFlow needed).

Detector:   YuNet  (finds faces and 5 landmarks)
Recognizer: SFace  (turns an aligned face into a 128-number embedding)
Two faces are "similar" when the cosine similarity of their embeddings is high.
"""
import os
import threading
import urllib.request

import numpy as np

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
_ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models"
MODELS = {
    "detector": ("face_detection_yunet_2023mar.onnx",
                 f"{_ZOO}/face_detection_yunet/face_detection_yunet_2023mar.onnx"),
    "recognizer": ("face_recognition_sface_2021dec.onnx",
                   f"{_ZOO}/face_recognition_sface/face_recognition_sface_2021dec.onnx"),
}
MAX_SIDE = 1280          # shrink huge photos so detection stays fast
MIN_DETECT_SCORE = 0.8   # ignore weak "faces"

_detector = None
_recognizer = None
_model_lock = threading.Lock()


def _model_path(key):
    """Return the local model path, downloading it on first use."""
    filename, url = MODELS[key]
    path = os.path.join(MODEL_DIR, filename)
    if not os.path.exists(path):
        os.makedirs(MODEL_DIR, exist_ok=True)
        print(f"Downloading {filename} (one time)...")
        tmp = path + ".part"
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, path)
    return path


def _load_models():
    global _detector, _recognizer
    if _detector is None:
        with _model_lock:
            if _detector is None:
                import cv2
                _detector = cv2.FaceDetectorYN.create(
                    _model_path("detector"), "", (320, 320), MIN_DETECT_SCORE, 0.3, 5000)
                _recognizer = cv2.FaceRecognizerSF.create(_model_path("recognizer"), "")
    return _detector, _recognizer


def warm_up():
    """Preload face detection & recognition models in the background."""
    try:
        _load_models()
    except Exception:
        pass


def read_image(path):
    import cv2
    img = cv2.imread(path)
    if img is None:
        return None
    h, w = img.shape[:2]
    scale = MAX_SIDE / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    return img


def analyze_array(img):
    """Detect faces on an in-memory BGR image.
    Returns (image, faces); faces = [(box, embedding), ...], best face first.
    box = (x, y, w, h) in pixels of the returned image."""
    if img is None:
        return None, []
    import cv2
    h, w = img.shape[:2]
    scale = MAX_SIDE / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    detector, recognizer = _load_models()
    h, w = img.shape[:2]
    detector.setInputSize((w, h))
    _, found = detector.detect(img)
    if found is None:
        return img, []
    found = sorted(found, key=lambda f: f[14], reverse=True)  # column 14 = detection score
    faces = []
    for f in found:
        aligned = recognizer.alignCrop(img, f)
        emb = recognizer.feature(aligned).flatten().astype(np.float32)
        faces.append((tuple(int(v) for v in f[:4]), emb))
    return img, faces


def analyze(path):
    """Detect faces. Returns (image, faces); faces = [(box, embedding), ...], best face first.
    box = (x, y, w, h) in pixels of the returned image."""
    img = read_image(path)
    if img is None:
        return None, []
    return analyze_array(img)


def embed_all(path):
    """List of embeddings, one per face, best face first."""
    return [emb for _, emb in analyze(path)[1]]


def draw_box(img, box, label, color=(0, 200, 0)):
    """Draw a labelled rectangle on img (in place) and return it."""
    import cv2
    x, y, w, h = box
    cv2.rectangle(img, (x, y), (x + w, y + h), color, 3)
    cv2.putText(img, label, (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    return img


def embed_best(path):
    """Embedding of the most confident face in the photo, or None if no face."""
    embs = embed_all(path)
    return embs[0] if embs else None


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def to_bytes(emb):
    return np.asarray(emb, dtype=np.float32).tobytes()


def from_bytes(blob):
    return np.frombuffer(blob, dtype=np.float32)