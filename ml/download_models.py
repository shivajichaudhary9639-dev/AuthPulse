"""Ek baar chalao:  python -m ml.download_models
OpenCV ke 2 chhote ONNX models (YuNet face detector + SFace face recognition) ml/onnx/ me download karta hai."""
import os
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(HERE, "onnx")
BASE = "https://github.com/opencv/opencv_zoo/raw/main/models/"
FILES = {
    "face_detection_yunet_2023mar.onnx": BASE + "face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface_2021dec.onnx": BASE + "face_recognition_sface/face_recognition_sface_2021dec.onnx",
}

if __name__ == "__main__":
    os.makedirs(DEST, exist_ok=True)
    for name, url in FILES.items():
        path = os.path.join(DEST, name)
        if os.path.exists(path) and os.path.getsize(path) > 100_000:
            print("already hai:", name)
            continue
        print("download:", name)
        urllib.request.urlretrieve(url, path)
        size = os.path.getsize(path)
        if size < 100_000:
            os.remove(path)
            raise SystemExit("Download kharab (%d bytes). Internet / URL check karo: %s" % (size, url))
        print("  ok, %.1f MB" % (size / 1e6))
