"""Challenge-response liveness (sirf numpy/stdlib).

Server random challenge deta hai, e.g. ["center","left","right","left"]. User ko sach me sir ghumana padta hai.
Ek photo / AI image / purani recording ye random sequence follow nahi kar sakti.
'left' / 'right' = USER ka apna left/right.  Raw (unmirrored) image me user ke left = image ka right,
isliye "left" => nose image-right ki taraf => yaw_ratio > 0.  Agar tumhare camera pe ulta nikle to YAW_SIGN = -1 kar do.
"""
import secrets
import numpy as np

YAW_SIGN = 1
TURN_MIN = 0.18        # itna yaw ratio ho to "turn hua" maana jaayega (~15-20 degree)
CENTER_MAX = 0.14
MIN_RANGE = 0.30       # poore challenge me yaw ka kul ghoomna
MIN_TURN_FRAMES = 2

SETTLE_MS = 700        # instruction dikhne ke baad user ko react karne ka time
FRAMES_PER_STEP = 4
FRAME_GAP_MS = 250


def make_challenge(n_turns=3, rng=None):
    rng = rng or secrets.SystemRandom()
    while True:
        turns = [rng.choice(["left", "right"]) for _ in range(n_turns)]
        if "left" in turns and "right" in turns:
            return ["center"] + turns


def min_duration_seconds(n_steps):
    """Isse tez submit hua to insaan nahi, script hai."""
    return 0.8 * n_steps * (SETTLE_MS + FRAMES_PER_STEP * FRAME_GAP_MS) / 1000.0


def yaw_ratio(landmarks):
    """5 landmarks (x,y)*5 -> sir ghumav. 0 = seedha. Eyes order-independent."""
    lm = np.asarray(landmarks, dtype=float).reshape(5, 2)
    (x1, _), (x2, _) = sorted([tuple(lm[0]), tuple(lm[1])])
    nose_x = lm[2][0]
    d = max(x2 - x1, 1e-6)
    return float((nose_x - (x1 + x2) / 2.0) / d)


def verify(steps, observations):
    """observations: [(step_index, yaw_ratio | None), ...]  ->  (ok, msg, info)"""
    all_yaw = [y for _, y in observations if y is not None]
    info = {"yaw_min": round(min(all_yaw), 3) if all_yaw else None,
            "yaw_max": round(max(all_yaw), 3) if all_yaw else None}
    if len(all_yaw) < 4:
        return False, "chehra frames me clearly nahi mila", info
    if max(all_yaw) - min(all_yaw) < MIN_RANGE:
        return False, "sir hila hi nahi (photo / static image jaisa)", info

    for i, step in enumerate(steps):
        ys = [y for s, y in observations if s == i and y is not None]
        if len(ys) < 2:
            return False, "step %d me chehra nahi dikha" % (i + 1), info
        if step == "center":
            if float(np.median(np.abs(ys))) > CENTER_MAX:
                return False, "step %d: seedha dekhna tha" % (i + 1), info
        else:
            sign = YAW_SIGN if step == "left" else -YAW_SIGN
            if sum(1 for y in ys if sign * y >= TURN_MIN) < MIN_TURN_FRAMES:
                return False, "step %d: %s ghumna tha" % (i + 1, step), info
    return True, "ok", info
