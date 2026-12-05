"""Saare thresholds + final decision ek jagah. Torch/Django import nahi karta, isliye unit-test aasan hai."""

# --- Face recognition (OpenCV SFace, cosine similarity) ---
MATCH_BLOCK = 0.363      # OpenCV ka documented "same person" threshold. Isse neeche = alag insaan
MATCH_OK = 0.45          # MATCH_BLOCK..MATCH_OK = borderline -> OTP maango

# --- Deepfake CNN (EfficientNet-B0) ---
# Training me folders alphabetical the: fake=0, real=1.  Agar evaluate_cnn.py ulta dikhaye to 1 kar do.
FAKE_INDEX = 0
FAKE_BLOCK = 0.90        # itna fake + user ke apne baseline se kaafi upar -> BLOCK
FAKE_STEPUP = 0.60       # shak -> OTP
FAKE_DELTA_BLOCK = 0.40
FAKE_DELTA_STEPUP = 0.20
CNN_UNRELIABLE_BASELINE = 0.70   # agar user ke apne enroll frames hi "fake" lag rahe -> CNN is camera pe bharosemand nahi

# --- LSTM session risk ---
RISK_OTP = 0.40
RISK_BLOCK = 0.70

SEVERITY = {"ALLOW": 0, "OTP": 1, "BLOCK": 2}


def decide_risk(risk):
    return "ALLOW" if risk < RISK_OTP else "OTP" if risk < RISK_BLOCK else "BLOCK"


def cnn_verdict(fake, baseline):
    """OK | SUSPECT | FAKE | IGNORED"""
    if baseline >= CNN_UNRELIABLE_BASELINE:
        return "IGNORED"
    delta = fake - baseline
    if fake >= FAKE_BLOCK and delta >= FAKE_DELTA_BLOCK:
        return "FAKE"
    if fake >= FAKE_STEPUP and delta >= FAKE_DELTA_STEPUP:
        return "SUSPECT"
    return "OK"


def decide(live_ok, live_msg, match, fake, baseline, risk):
    """Sab signals ko milakar final action. Sabse sakht signal jeetta hai."""
    checks = []   # (action, reason, face_label)

    if not live_ok:
        checks.append(("BLOCK", "Liveness fail: " + live_msg, "SPOOF"))
    if match < MATCH_BLOCK:
        checks.append(("BLOCK", "Chehra enrolled user se match nahi hua", "MISMATCH"))
    elif match < MATCH_OK:
        checks.append(("OTP", "Chehra thoda kam match hua, OTP verify karo", "REAL"))

    cv = cnn_verdict(fake, baseline)
    if cv == "FAKE":
        checks.append(("BLOCK", "Deepfake / AI-generated chehra detect hua", "FAKE"))
    elif cv == "SUSPECT":
        checks.append(("OTP", "Chehra shak wala lag raha hai, OTP verify karo", "SUSPECT"))

    ra = decide_risk(risk)
    if ra == "BLOCK":
        checks.append(("BLOCK", "Session hijack ka high risk", "REAL"))
    elif ra == "OTP":
        checks.append(("OTP", "Suspicious login (location/device), OTP verify karo", "REAL"))

    if not checks:
        return {"action": "ALLOW", "reason": "Normal login", "face": "REAL", "cnn": cv}
    worst = max(checks, key=lambda c: SEVERITY[c[0]])   # max() pehla maximum deta hai -> order = priority
    return {"action": worst[0], "reason": worst[1], "face": worst[2], "cnn": cv}
