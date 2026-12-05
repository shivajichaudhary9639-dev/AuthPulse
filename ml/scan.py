"""Single-image scanner ka logic (torch/Django ke bina testable)."""
import io
from PIL import Image

FAKE_MIN, REAL_MAX = 0.65, 0.35
GENERATORS = ("stable diffusion", "midjourney", "dall-e", "dall\u00b7e", "comfyui", "novelai",
              "adobe firefly", "invokeai", "trainedalgorithmicmedia")
PNG_KEYS = ("parameters", "prompt", "workflow")     # AUTOMATIC1111 / ComfyUI


def views(img):
    """Ek hi chehre ke halke badlav. Agar jawab in par badal jaaye to model bharosemand nahi."""
    img = img.convert("RGB")
    small = img.resize((256, 256), Image.LANCZOS) if max(img.size) > 256 else img
    buf = io.BytesIO()
    small.save(buf, "JPEG", quality=85)
    return [img, small, Image.open(buf).convert("RGB"), img.transpose(Image.FLIP_LEFT_RIGHT)]


def verdict(probs):
    """FAKE/REAL sirf tab jab saare views sehmat hon, warna UNSURE."""
    if min(probs) >= FAKE_MIN:
        return "FAKE"
    if max(probs) <= REAL_MAX:
        return "REAL"
    return "UNSURE"


def ai_metadata(data):
    """File ke andar generator ka nishaan. Mile to saboot; na mile to kuch sabit nahi hota."""
    low = data.lower()
    for g in GENERATORS:
        if g.encode("utf-8") in low:
            return g
    try:
        info = Image.open(io.BytesIO(data)).info
    except Exception:
        return None
    return next(("PNG '%s' chunk" % k for k in PNG_KEYS if k in info), None)
