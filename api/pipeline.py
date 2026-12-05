"""Ek capture (kai frames + challenge steps) ka poora analysis. Torch yahan nahi; CNN `fake_fn` se inject hota hai."""
from collections import Counter
import numpy as np
from ml import liveness
from ml.face_engine import decode_image, main_face, cosine, normalize

MAX_FRAMES = 30
MAX_FRAME_BYTES = 2_000_000
FRONTAL_YAW = 0.15
SELF_MEDIAN_MIN = 0.55
SELF_MIN = 0.35
TURNED_MEDIAN_MIN = 0.25
FAKE_FRAMES = 6


class CaptureError(Exception):
    def __init__(self, code, msg):
        super().__init__(msg)
        self.code, self.msg = code, msg


def _even(items, n):
    if len(items) <= n:
        return list(items)
    idx = np.linspace(0, len(items) - 1, n).round().astype(int)
    return [items[i] for i in idx]


def analyze_capture(raw_frames, step_idx, steps, engine, fake_fn, need_frontal=3):
    """raw_frames: list[bytes], step_idx: list[int]. fake_fn([(bgr,row)...]) -> [fake_prob,...]"""
    n = len(raw_frames)
    if n == 0 or n != len(step_idx) or n > MAX_FRAMES or any(len(b) > MAX_FRAME_BYTES for b in raw_frames):
        raise CaptureError("BADREQ", "Frames sahi format me nahi aaye")

    obs, good, multi, noface = [], [], 0, 0
    for data, s in zip(raw_frames, step_idx):
        img = decode_image(data, max_side=960)
        if img is None:
            raise CaptureError("BADIMG", "Frame image nahi hai")
        row, extra = main_face(engine.detect(img))
        if row is None:
            noface += 1
            obs.append((s, None))
            continue
        multi += int(extra)
        yaw = liveness.yaw_ratio(row[4:14])
        obs.append((s, yaw))
        good.append({"step": s, "img": img, "row": row, "yaw": yaw, "q": engine.quality(img, row)})

    if multi >= 2:
        raise CaptureError("MULTI", "Frame me ek hi insaan hona chahiye")
    if noface / n > 0.3:
        raise CaptureError("NOFACE", "Chehra clearly nahi dikha. Roshni theek karo aur seedha camera dekho")

    live_ok, live_msg, live_info = liveness.verify(steps, obs)
    out = {"live_ok": live_ok, "live_msg": live_msg, "live_info": live_info,
           "embedding": None, "fake": 0.0, "frames": n}
    if not live_ok:
        return out          # spoof pe aage ka mehnga kaam nahi

    frontal = [g for g in good if abs(g["yaw"]) <= FRONTAL_YAW and g["q"]["ok"]]
    if len(frontal) < need_frontal:
        reasons = Counter(g["q"]["why"] for g in good if g["q"]["why"])
        hint = reasons.most_common(1)[0][0] if reasons else "seedha camera dekho"
        raise CaptureError("QUALITY", "Saaf frontal frames kam mile (%s)" % hint)

    frontal = _even(frontal, 8)
    embs = [engine.embed(g["img"], g["row"]) for g in frontal]
    ref = normalize(np.mean(embs, axis=0))
    sims = [cosine(e, ref) for e in embs]
    if float(np.median(sims)) < SELF_MEDIAN_MIN or min(sims) < SELF_MIN:
        raise CaptureError("SWAP", "Capture ke beech chehra badal gaya / frames consistent nahi")

    turned = _even([g for g in good if abs(g["yaw"]) > FRONTAL_YAW], 4)
    if turned:
        ts = [cosine(engine.embed(g["img"], g["row"]), ref) for g in turned]
        if float(np.median(ts)) < TURNED_MEDIAN_MIN:
            raise CaptureError("SWAP", "Sir ghumate waqt chehra alag insaan ka lag raha hai")

    fakes = fake_fn([(g["img"], g["row"]) for g in _even(frontal, FAKE_FRAMES)])
    out.update(embedding=ref, fake=float(np.mean(fakes)), frontal_frames=len(frontal))
    return out
