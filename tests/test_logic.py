"""Chalao:  python -m unittest discover -s tests -v   (torch/Django/models ki zaroorat nahi)"""
import io, os, sys, unittest
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml import liveness, policy, scan
from ml.face_engine import crop_for_cnn, cosine
from api.pipeline import analyze_capture, CaptureError


def lm(yaw, size=100.0):
    """yaw ratio se 5 landmarks banao (eyes, nose, mouth)."""
    cx = 200.0
    return [cx - size / 2, 150, cx + size / 2, 150, cx + yaw * size, 190, cx - 30, 230, cx + 30, 230]


class FakeEngine:
    """Har frame me byte[0] se yaw decide hota hai: 0..255 -> -1.28..+1.27 (/100)."""
    def __init__(self, who=0): self.who = who
    def detect(self, img):
        yaw = (int(img[0, 0, 0]) - 128) / 100.0
        return np.array([[100, 100, 200, 220] + lm(yaw) + [0.99]], np.float32)
    def quality(self, img, row): return {"ok": True, "why": ""}
    def embed(self, img, row):
        v = np.zeros(128); v[self.who] = 1.0; v[(self.who + 1) % 128] = 0.1
        return v


def frames_for(yaws):
    import cv2
    raw, steps = [], []
    for i, y in enumerate(yaws):
        for _ in range(4):
            img = np.full((300, 400, 3), int(round(y * 100)) + 128, np.uint8)
            raw.append(cv2.imencode(".jpg", img)[1].tobytes()); steps.append(i)
    return raw, steps


class Liveness(unittest.TestCase):
    def test_yaw_sign(self):
        self.assertGreater(liveness.yaw_ratio(lm(0.3)), 0.25)
        self.assertLess(liveness.yaw_ratio(lm(-0.3)), -0.25)
        self.assertAlmostEqual(liveness.yaw_ratio(lm(0.0)), 0.0, places=3)

    def test_challenge_has_both_directions(self):
        for _ in range(200):
            c = liveness.make_challenge()
            self.assertEqual(c[0], "center"); self.assertIn("left", c); self.assertIn("right", c)

    def obs(self, steps, yaws):
        return [(i, y) for i, ys in enumerate(yaws) for y in [ys] * 4]

    def test_pass(self):
        steps = ["center", "left", "right"]
        ok, msg, _ = liveness.verify(steps, self.obs(steps, [0.0, 0.3, -0.3]))
        self.assertTrue(ok, msg)

    def test_static_photo_fails(self):
        steps = ["center", "left", "right"]
        ok, msg, _ = liveness.verify(steps, self.obs(steps, [0.02, 0.03, 0.01]))
        self.assertFalse(ok)

    def test_wrong_direction_fails(self):
        steps = ["center", "left", "right"]
        ok, msg, _ = liveness.verify(steps, self.obs(steps, [0.0, -0.3, 0.3]))
        self.assertFalse(ok)

    def test_no_face_in_step_fails(self):
        steps = ["center", "left"]
        o = [(0, 0.0)] * 4 + [(1, None)] * 4
        self.assertFalse(liveness.verify(steps, o)[0])


class Policy(unittest.TestCase):
    base = dict(live_ok=True, live_msg="ok", match=0.7, fake=0.1, baseline=0.1, risk=0.05)
    def d(self, **kw): return policy.decide(**{**self.base, **kw})

    def test_allow(self): self.assertEqual(self.d()["action"], "ALLOW")
    def test_spoof_blocks(self): self.assertEqual(self.d(live_ok=False, live_msg="x")["action"], "BLOCK")
    def test_other_person_blocks(self):
        r = self.d(match=0.15); self.assertEqual((r["action"], r["face"]), ("BLOCK", "MISMATCH"))
    def test_borderline_match_otp(self): self.assertEqual(self.d(match=0.40)["action"], "OTP")
    def test_ai_face_blocks(self): self.assertEqual(self.d(fake=0.97)["face"], "FAKE")
    def test_cnn_unreliable_camera_ignored(self):
        r = self.d(fake=0.97, baseline=0.85); self.assertEqual(r["action"], "ALLOW"); self.assertEqual(r["cnn"], "IGNORED")
    def test_suspect_otp(self): self.assertEqual(self.d(fake=0.7)["action"], "OTP")
    def test_risk_levels(self):
        self.assertEqual(self.d(risk=0.5)["action"], "OTP"); self.assertEqual(self.d(risk=0.9)["action"], "BLOCK")


class Pipeline(unittest.TestCase):
    steps = ["center", "left", "right"]
    fake_fn = staticmethod(lambda items: [0.05] * len(items))

    def test_good_capture(self):
        raw, idx = frames_for([0.0, 0.3, -0.3])
        r = analyze_capture(raw, idx, self.steps, FakeEngine(), self.fake_fn)
        self.assertTrue(r["live_ok"]); self.assertIsNotNone(r["embedding"]); self.assertAlmostEqual(r["fake"], 0.05)

    def test_static_image_replay_fails_liveness(self):
        raw, idx = frames_for([0.0, 0.0, 0.0])
        r = analyze_capture(raw, idx, self.steps, FakeEngine(), self.fake_fn)
        self.assertFalse(r["live_ok"]); self.assertIsNone(r["embedding"])

    def test_garbage_frame_rejected(self):
        with self.assertRaises(CaptureError): analyze_capture([b"nope"], [0], self.steps, FakeEngine(), self.fake_fn)

    def test_mismatch_arrays_rejected(self):
        raw, idx = frames_for([0.0, 0.3, -0.3])
        with self.assertRaises(CaptureError): analyze_capture(raw, idx[:-1], self.steps, FakeEngine(), self.fake_fn)


class Helpers(unittest.TestCase):
    def test_crop_edge_padding(self):
        img = np.zeros((100, 100, 3), np.uint8)
        c = crop_for_cnn(img, np.array([0, 0, 40, 40]))   # chehra corner me
        self.assertEqual(c.shape[0], c.shape[1]); self.assertEqual(c.shape[0], 80)

    def test_cosine(self):
        self.assertAlmostEqual(cosine([1, 0], [1, 0]), 1.0); self.assertAlmostEqual(cosine([1, 0], [0, 1]), 0.0)


class CnnInput(unittest.TestCase):
    def test_aligned_face_is_barely_changed(self):
        # FFHQ-aligned 256px chehre ke landmarks -> crop lagbhag poori image honi chahiye
        from ml.face_engine import ffhq_quad
        c, x, _ = ffhq_quad([97, 120, 159, 120, 128, 150, 105, 184, 151, 184])
        self.assertAlmostEqual(2 * np.linalg.norm(x), 256, delta=15)
        np.testing.assert_allclose(c, [128, 128], atol=8)

    def test_landmark_crop_is_square(self):
        img = np.zeros((300, 400, 3), np.uint8)
        c = crop_for_cnn(img, np.array([100, 100, 200, 220] + lm(0.0) + [0.99]))
        self.assertEqual(c.shape[0], c.shape[1])

    def test_scan_verdict_needs_agreement(self):
        self.assertEqual(scan.verdict([0.9, 0.8]), "FAKE")
        self.assertEqual(scan.verdict([0.1, 0.2]), "REAL")
        self.assertEqual(scan.verdict([0.05, 0.95]), "UNSURE")

    def test_ai_metadata(self):
        from PIL import Image
        from PIL.PngImagePlugin import PngInfo
        info = PngInfo(); info.add_text("parameters", "a face, steps 20")
        a, b = io.BytesIO(), io.BytesIO()
        Image.new("RGB", (8, 8)).save(a, "PNG", pnginfo=info)
        Image.new("RGB", (8, 8)).save(b, "PNG")
        self.assertIsNotNone(scan.ai_metadata(a.getvalue()))
        self.assertIsNone(scan.ai_metadata(b.getvalue()))


try:
    import torch  # noqa
    from ml.defs import featurize

    class Featurize(unittest.TestCase):
        def test_deterministic(self):
            ev = [["Mathura", 1, 10, 24.0]] * 7 + [["Delhi", 1, 11, 24.0]]
            self.assertEqual(featurize(ev), featurize(ev))
except ImportError:
    pass

if __name__ == "__main__":
    unittest.main()
