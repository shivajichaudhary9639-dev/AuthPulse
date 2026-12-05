import logging
import secrets
import time

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from django.conf import settings
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.models import User
from django.contrib.auth.password_validation import validate_password
from django.core.cache import cache
from django.core.exceptions import ValidationError
from django.db import transaction
from django.utils import timezone
from django.utils.crypto import constant_time_compare
from rest_framework.decorators import api_view, authentication_classes, permission_classes
from rest_framework.permissions import AllowAny
from rest_framework.response import Response

from ml import liveness, policy, scan
from ml.defs import ALL
from ml.face_engine import get_engine, decode_image, main_face, cosine, crop_for_cnn
from ml.loader import cnn_model, lstm_model, featurize, tf_eval, device
from .models import FaceProfile, LoginEvent
from .pipeline import analyze_capture, CaptureError

log = logging.getLogger("authpulse")

CHALLENGE_TTL = 120          # seconds
OTP_TTL = 300
OTP_TRIES = 3
LOGIN_LIMIT, LOGIN_WINDOW = 5, 600
DEMO_MIN_GAP_HOURS = 12.0    # demo me logins jaldi-jaldi hote hain
ENROLL_MIN_FRAMES = 4


def open_api(method):
    def wrap(fn):
        fn = permission_classes([AllowAny])(fn)
        fn = authentication_classes([])(fn)
        return api_view([method])(fn)
    return wrap


# ---------------------------------------------------------------- helpers
def client_ip(request):
    return request.META.get("REMOTE_ADDR") or None


def throttle_key(request, username):
    return "login:%s:%s" % (client_ip(request), username.lower())


def throttled(key):
    return cache.get(key, 0) >= LOGIN_LIMIT


def note_failure(key):
    cache.set(key, cache.get(key, 0) + 1, LOGIN_WINDOW)


def mask(name):
    return name[:2] + "*" * max(len(name) - 2, 1)


def fake_probs(items):
    """[(bgr,row)] -> [fake_prob]. Chehre ko training jaisa crop karke CNN ko dete hain."""
    xs = torch.stack([tf_eval(Image.fromarray(crop_for_cnn(img, row))) for img, row in items]).to(device)
    with torch.no_grad():
        p = F.softmax(cnn_model(xs), dim=1)[:, policy.FAKE_INDEX]
    return p.cpu().numpy().tolist()


def scan_probs(img, row):
    """Ek chehre ke kai views par fake score."""
    xs = torch.stack([tf_eval(v) for v in scan.views(Image.fromarray(crop_for_cnn(img, row)))]).to(device)
    with torch.no_grad():
        return F.softmax(cnn_model(xs), dim=1)[:, policy.FAKE_INDEX].cpu().numpy().tolist()


def lstm_risk(events):
    x = torch.tensor([featurize(events, noise=False)], dtype=torch.float32).to(device)
    with torch.no_grad():
        return torch.sigmoid(lstm_model(x)).item()


def validate_context(data):
    city = str(data.get("city", "Mathura"))
    if city not in ALL:
        raise ValueError("Unknown city")
    return city, int(data.get("device", 1))


def read_capture(request):
    """Challenge ek hi baar use hota hai. Frames + step_idx nikalta hai."""
    ch = request.session.pop("challenge", None)
    nonce = str(request.data.get("nonce", ""))
    if not ch or not constant_time_compare(ch["nonce"], nonce) or time.time() > ch["exp"]:
        raise CaptureError("CHALLENGE", "Challenge expire / galat. Dubara try karo")
    if time.time() - ch["iat"] < liveness.min_duration_seconds(len(ch["steps"])):
        raise CaptureError("TOOFAST", "Capture bahut tez aaya (insaan nahi lag raha)")
    try:
        step_idx = [int(s) for s in request.data.getlist("step_idx")]
    except ValueError:
        raise CaptureError("BADREQ", "step_idx galat hai")
    if any(s < 0 or s >= len(ch["steps"]) for s in step_idx):
        raise CaptureError("BADREQ", "step_idx range se bahar")
    frames = [f.read() for f in request.FILES.getlist("frames")]
    return frames, step_idx, ch["steps"]


def log_event(user, city, dev, hour, gap, action, face, reason, ip, risk=0.0, match=0.0, fake=0.0):
    return LoginEvent.objects.create(
        user=user, city=city, device=dev, hour=hour, gap=gap, risk=round(risk, 3), face=face, action=action,
        match=round(match, 3), fake_prob=round(fake, 3), ip=ip, reason=reason[:120])


# ---------------------------------------------------------------- endpoints
@open_api("GET")
def challenge(request):
    steps = liveness.make_challenge()
    request.session["challenge"] = {"nonce": secrets.token_urlsafe(16), "steps": steps,
                                    "iat": time.time(), "exp": time.time() + CHALLENGE_TTL}
    return Response({"nonce": request.session["challenge"]["nonce"], "steps": steps,
                     "settle_ms": liveness.SETTLE_MS, "frames_per_step": liveness.FRAMES_PER_STEP,
                     "frame_gap_ms": liveness.FRAME_GAP_MS})


@open_api("POST")
def register(request):
    u = str(request.data.get("username", "")).strip()
    p = str(request.data.get("password", ""))
    if not u or len(u) > 150:
        return Response({"ok": False, "msg": "Username do"}, status=400)
    try:
        validate_password(p, user=User(username=u))
    except ValidationError as e:
        return Response({"ok": False, "msg": " ".join(e.messages)}, status=400)
    if User.objects.filter(username=u).exists():
        return Response({"ok": False, "msg": "Ye username already hai"}, status=400)

    try:
        frames, step_idx, steps = read_capture(request)
        cap = analyze_capture(frames, step_idx, steps, get_engine(), fake_probs, need_frontal=ENROLL_MIN_FRAMES)
    except CaptureError as e:
        return Response({"ok": False, "msg": e.msg}, status=400)
    if not cap["live_ok"]:
        return Response({"ok": False, "msg": "Liveness fail: " + cap["live_msg"]}, status=400)
    if cap["fake"] >= policy.FAKE_BLOCK:
        return Response({"ok": False, "msg": "Enroll ke liye real live chehra chahiye (AI/fake image nahi)"}, status=400)

    with transaction.atomic():
        user = User.objects.create_user(username=u, password=p)
        FaceProfile.objects.create(user=user, embedding=cap["embedding"].tolist(),
                                   fake_baseline=cap["fake"], samples=cap["frontal_frames"])
    return Response({"ok": True, "msg": "Account + chehra enroll ho gaya, ab login karo"})


@open_api("POST")
def login_view(request):
    d = request.data
    username = str(d.get("username", "")).strip()
    ip = client_ip(request)
    tkey = throttle_key(request, username)
    if throttled(tkey):
        return Response({"action": "BLOCK", "msg": "Bahut zyada galat try. 10 minute baad aao"}, status=429)

    user = authenticate(username=username, password=d.get("password"))
    if not user:
        note_failure(tkey)
        return Response({"action": "BLOCK", "msg": "Galat username ya password"}, status=401)
    profile = FaceProfile.objects.filter(user=user).first()
    if not profile:
        return Response({"action": "BLOCK", "msg": "Is account ka chehra enroll nahi hai. Naya account register karo"}, status=409)
    try:
        city, dev = validate_context(d)
    except ValueError:
        return Response({"action": "BLOCK", "msg": "city / device galat"}, status=400)

    hour = timezone.localtime().hour

    def reject(face, msg, count=True):
        if count:      # kharab roshni/camera se legit user lock na ho, isliye NOFACE/ERROR gine nahi jaate
            note_failure(tkey)
        log_event(user, city, dev, hour, 0.0, "BLOCK", face, msg, ip)
        return Response({"action": "BLOCK", "face": face, "msg": msg}, status=400)

    # 1) chehra: liveness + identity + deepfake
    try:
        frames, step_idx, steps = read_capture(request)
        cap = analyze_capture(frames, step_idx, steps, get_engine(), fake_probs)
    except CaptureError as e:
        spoofy = e.code in ("SWAP", "MULTI", "TOOFAST")
        return reject("SPOOF" if spoofy else "NOFACE" if e.code in ("NOFACE", "QUALITY") else "ERROR", e.msg, count=spoofy)

    match = cosine(cap["embedding"], profile.embedding) if cap["embedding"] is not None else 0.0

    # 2) LSTM: pichle 7 trusted logins + abhi wala
    trusted = LoginEvent.objects.filter(user=user, action__in=["ALLOW", "OTP_OK"]).order_by("-created")
    past = list(trusted[:7])[::-1]
    gap = 24.0
    if past:
        gap = max((timezone.now() - past[-1].created).total_seconds() / 3600, DEMO_MIN_GAP_HOURS)
    events, prev_ip = [], None
    for e in past:
        events.append([e.city, e.device, e.hour, e.gap, int(prev_ip is not None and e.ip != prev_ip)])
        prev_ip = e.ip
    events.append([city, dev, hour, gap, int(prev_ip is not None and ip != prev_ip)])
    while len(events) < 8:
        events.insert(0, events[0])
    risk = lstm_risk(events)

    # 3) final decision
    out = policy.decide(cap["live_ok"], cap["live_msg"], match, cap["fake"], profile.fake_baseline, risk)
    action = out["action"]
    if action == "BLOCK":
        note_failure(tkey)
    ev = log_event(user, city, dev, hour, gap, action, out["face"], out["reason"], ip, risk, match, cap["fake"])

    if action == "ALLOW":
        cache.delete(tkey)
        login(request._request, user)
    elif action == "OTP":
        otp = "%06d" % secrets.randbelow(1_000_000)
        request.session["pending"] = {"event": ev.id, "otp": otp, "uid": user.id,
                                      "exp": time.time() + OTP_TTL, "tries": 0}
        if settings.DEBUG:
            print("\n*** OTP for %s: %s ***\n" % (user.username, otp))

    resp = {"action": action, "risk": round(risk, 3), "face": out["face"], "match": round(match, 3),
            "fake": round(cap["fake"], 3), "live": cap["live_ok"], "msg": out["reason"], "user": user.username}
    if settings.DEBUG:
        resp["debug"] = {"live": cap["live_info"], "cnn": out["cnn"], "baseline": round(profile.fake_baseline, 3)}
    return Response(resp)


@open_api("POST")
def verify_otp(request):
    pend = request.session.get("pending")
    if not pend or time.time() > pend["exp"]:
        request.session.pop("pending", None)
        return Response({"ok": False, "msg": "OTP expire ho gaya, dubara login karo"}, status=400)
    pend["tries"] += 1
    request.session["pending"] = pend
    if pend["tries"] > OTP_TRIES:
        request.session.pop("pending", None)
        return Response({"ok": False, "msg": "Zyada galat OTP. Dubara login karo"}, status=400)
    if not constant_time_compare(str(request.data.get("otp", "")), pend["otp"]):
        return Response({"ok": False, "msg": "Galat OTP"}, status=400)
    LoginEvent.objects.filter(id=pend["event"]).update(action="OTP_OK")
    user = User.objects.get(id=pend["uid"])
    request.session.pop("pending", None)
    login(request._request, user)
    return Response({"ok": True, "user": user.username})


@open_api("POST")
def logout_view(request):
    logout(request._request)
    return Response({"ok": True})


@open_api("GET")
def events(request):
    qs = LoginEvent.objects.select_related("user").order_by("-created")
    u = request._request.user      # authentication_classes([]) hone se DRF ka request.user hamesha anonymous hota hai
    me = u if u.is_authenticated else None
    if me and not me.is_staff:
        qs = qs.filter(user=me)
    elif not me and not settings.DEMO_PUBLIC_LOG:
        return Response([], status=401)
    show_names = bool(me)
    return Response([{
        "user": e.user.username if show_names else mask(e.user.username),
        "city": e.city, "device": e.device, "risk": e.risk, "match": e.match, "fake": e.fake_prob,
        "face": e.face, "action": e.action, "reason": e.reason,
        "time": timezone.localtime(e.created).strftime("%d %b %H:%M:%S"),
    } for e in qs[:15]])


@open_api("POST")
def scan_image(request):
    """Demo: ek image me real/AI-generated chehra check. Login ka hissa nahi hai."""
    ip = client_ip(request) or "x"
    key = "scan:" + ip
    if cache.get(key, 0) >= 30:
        return Response({"msg": "Thoda ruko, bahut requests"}, status=429)
    cache.set(key, cache.get(key, 0) + 1, 60)
    f = request.FILES.get("image")
    if not f or f.size > 8_000_000:
        return Response({"msg": "Image do (max 8MB)"}, status=400)
    data = f.read()
    img = decode_image(data)
    if img is None:
        return Response({"msg": "Ye image file nahi lag rahi"}, status=400)
    row, multi = main_face(get_engine().detect(img))
    source = scan.ai_metadata(data)
    if source:
        return Response({"label": "FAKE", "fake_prob": 1.0, "multiple_faces": multi,
                         "msg": "File ke metadata me AI generator ka nishaan mila: " + source})
    if row is None:
        return Response({"label": "NOFACE", "msg": "Image me chehra nahi mila"})
    q = get_engine().quality(img, row)
    probs = scan_probs(img, row)
    p = float(np.mean(probs))
    label = scan.verdict(probs)
    note = ("Ye sirf andaza hai. Model naye generators (diffusion), edited ya zyada compressed photos par galat ho sakta hai; "
            "REAL ka matlab asli hone ka saboot nahi.")
    return Response({"label": label, "fake_prob": round(p, 3), "range": [round(min(probs), 3), round(max(probs), 3)],
                     "multiple_faces": multi, "quality": q, "msg": note})
