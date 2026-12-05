"""CNN ko real/fake images par jaanchna: purana tareeka (poori image squash) vs naya (chehra crop).
Chalao:  python evaluate_cnn.py samples_real samples_fake [aur folders: fakes webcam_real ...]
Folder ke naam me 'fake' ho to us folder ko fake maana jaata hai, warna real. Apne webcam ki 10-20 selfies ka folder
(webcam_real) zaroor daalo: asli accuracy wahi batati hai."""
import glob, os, sys
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
from ml import policy, scan
from ml.face_engine import get_engine, decode_image, main_face, crop_for_cnn
from ml.loader import cnn_model, tf_eval, device


def fake_prob(pil):
    x = tf_eval(pil).unsqueeze(0).to(device)
    with torch.no_grad():
        return F.softmax(cnn_model(x), dim=1)[0, policy.FAKE_INDEX].item()


def report(folder, files):
    """Scanner jaisa 3-way jawab: FAKE / REAL / UNSURE ki ginti."""
    eng, c = get_engine(), {"FAKE": 0, "REAL": 0, "UNSURE": 0}
    for f in files:
        img = decode_image(open(f, "rb").read())
        row = None if img is None else main_face(eng.detect(img))[0]
        if row is not None:
            c[scan.verdict([fake_prob(v) for v in scan.views(Image.fromarray(crop_for_cnn(img, row)))])] += 1
    print("  scanner verdicts:", c)


def run(folder):
    old, new, nf = [], [], 0
    eng = get_engine()
    for f in sorted(glob.glob(os.path.join(folder, "*.*")))[:100]:
        try:
            raw = open(f, "rb").read()
            img = decode_image(raw)
            if img is None:
                continue
            old.append(fake_prob(Image.open(f).convert("RGB")))
            row, _ = main_face(eng.detect(img))
            if row is None:
                nf += 1
                continue
            new.append(fake_prob(Image.fromarray(crop_for_cnn(img, row))))
        except Exception as e:
            print("skip", f, e)
    return np.array(old), np.array(new), nf


if len(sys.argv) < 2:
    sys.exit(__doc__)
for folder in sys.argv[1:]:
    is_fake = "fake" in os.path.basename(folder.rstrip("/\\")).lower()
    old, new, nf = run(folder)
    report(folder, sorted(glob.glob(os.path.join(folder, "*.*")))[:100])
    want = "FAKE" if is_fake else "REAL"
    acc = lambda p: (np.mean(p >= 0.5) if is_fake else np.mean(p < 0.5)) * 100 if len(p) else float("nan")
    print("\n%s  (expected %s, %d images, %d me chehra nahi mila)" % (folder, want, len(old), nf))
    print("  purana (squash):   mean fake-prob %.2f   sahi %.0f%%" % (old.mean() if len(old) else float("nan"), acc(old)))
    print("  naya (face crop):  mean fake-prob %.2f   sahi %.0f%%" % (new.mean() if len(new) else float("nan"), acc(new)))
    if len(new) and ((is_fake and new.mean() < 0.3) or (not is_fake and new.mean() > 0.7)):
        print("  !! Score ulta lag raha hai -> ml/policy.py me FAKE_INDEX = 1 try karo")
