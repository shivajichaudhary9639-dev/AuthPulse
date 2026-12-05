"""Face detect (YuNet) + face embedding (SFace) + quality check + CNN ke liye sahi crop. Sirf cv2 + numpy."""
import os
import threading
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
DET_PATH = os.path.join(HERE, "onnx", "face_detection_yunet_2023mar.onnx")
REC_PATH = os.path.join(HERE, "onnx", "face_recognition_sface_2021dec.onnx")

MIN_FACE_PX = 80
BLUR_MIN = 20.0
BRIGHT_MIN, BRIGHT_MAX = 45, 215
CNN_CROP_SCALE = 2.0     # sirf fallback, jab landmarks na hon


def decode_image(data, max_side=1280):
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    m = max(h, w)
    if m > max_side:
        k = max_side / m
        img = cv2.resize(img, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
    return img


def cosine(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def normalize(v):
    v = np.asarray(v, float).ravel()
    return v / (np.linalg.norm(v) + 1e-12)


def main_face(faces, min_other_ratio=0.25):
    """(sabse bada chehra, kya koi doosra bhi hai?)"""
    if faces is None or len(faces) == 0:
        return None, False
    areas = faces[:, 2] * faces[:, 3]
    i = int(np.argmax(areas))
    others = [j for j in range(len(faces)) if j != i and areas[j] >= min_other_ratio * areas[i]]
    return faces[i], bool(others)


def ffhq_quad(landmarks):
    """5 landmarks -> (center, half_x, half_y) of the FFHQ-style square the CNN was trained on."""
    lm = np.asarray(landmarks, float).reshape(5, 2)
    eye_l, eye_r = sorted(lm[:2], key=lambda p: p[0])
    mouth = (lm[3] + lm[4]) / 2
    eye_avg = (eye_l + eye_r) / 2
    e2e, e2m = eye_r - eye_l, mouth - eye_avg
    x = e2e - np.array([-e2m[1], e2m[0]])
    x /= np.hypot(*x) + 1e-12
    x *= max(np.hypot(*e2e) * 2.0, np.hypot(*e2m) * 1.8)
    return eye_avg + e2m * 0.1, x, np.array([-x[1], x[0]])


def crop_for_cnn(bgr, row, scale=CNN_CROP_SCALE):
    """Face -> square RGB crop. Landmarks ho to training (FFHQ) jaisa align; warna box crop.
    Bahar ka hissa REFLECT se bharte hain: REPLICATE ki lambi dhaariyon se CNN har fake ko "real" bolta tha."""
    if len(row) >= 14:
        c, x, y = ffhq_quad(row[4:14])
        n = max(int(round(2 * np.hypot(*x))), 2)
        src = np.float32([c - x - y, c - x + y, c + x + y])
        dst = np.float32([[-0.5, -0.5], [-0.5, n - 0.5], [n - 0.5, n - 0.5]])
        crop = cv2.warpAffine(bgr, cv2.getAffineTransform(src, dst), (n, n),
                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    bx, by, w, h = [float(v) for v in row[:4]]
    side = int(max(w, h) * scale)
    x0, y0 = int(round(bx + w / 2 - side / 2)), int(round(by + h / 2 - side / 2))
    H, W = bgr.shape[:2]
    pad = max(0, -x0, -y0, x0 + side - W, y0 + side - H)
    if pad:
        bgr = cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_REFLECT_101)
        x0 += pad
        y0 += pad
    return cv2.cvtColor(bgr[y0:y0 + side, x0:x0 + side], cv2.COLOR_BGR2RGB)


class FaceEngine:
    def __init__(self):
        for p in (DET_PATH, REC_PATH):
            if not os.path.exists(p):
                raise RuntimeError("Model file nahi mili: %s\nPehle chalao:  python -m ml.download_models" % p)
        mk_det = getattr(cv2.FaceDetectorYN, "create", None) or cv2.FaceDetectorYN_create
        mk_rec = getattr(cv2.FaceRecognizerSF, "create", None) or cv2.FaceRecognizerSF_create
        self._det = mk_det(DET_PATH, "", (320, 320), 0.8, 0.3, 5000)
        self._rec = mk_rec(REC_PATH, "")
        self._lock = threading.Lock()   # detector ka input size shared state hai

    def detect(self, bgr):
        h, w = bgr.shape[:2]
        with self._lock:
            self._det.setInputSize((w, h))
            _, faces = self._det.detect(bgr)
        return np.zeros((0, 15), np.float32) if faces is None else faces

    def embed(self, bgr, row):
        with self._lock:
            aligned = self._rec.alignCrop(bgr, row)
            feat = self._rec.feature(aligned)
        return normalize(feat)

    @staticmethod
    def quality(bgr, row):
        x, y, w, h = [int(v) for v in row[:4]]
        H, W = bgr.shape[:2]
        crop = bgr[max(y, 0):min(y + h, H), max(x, 0):min(x + w, W)]
        if crop.size == 0:
            return {"ok": False, "why": "face frame se bahar"}
        g = cv2.cvtColor(cv2.resize(crop, (112, 112)), cv2.COLOR_BGR2GRAY)
        blur = float(cv2.Laplacian(g, cv2.CV_64F).var())
        bright = float(g.mean())
        if w < MIN_FACE_PX:
            why = "camera ke thoda paas aao"
        elif bright < BRIGHT_MIN:
            why = "roshni kam hai"
        elif bright > BRIGHT_MAX:
            why = "roshni bahut tez hai"
        elif blur < BLUR_MIN:
            why = "image blur hai, camera saaf karo / hilo mat"
        else:
            why = ""
        return {"ok": not why, "why": why, "blur": round(blur, 1), "bright": round(bright, 1), "w": w}


_engine = None
_engine_lock = threading.Lock()


def get_engine():
    global _engine
    with _engine_lock:
        if _engine is None:
            _engine = FaceEngine()
        return _engine
