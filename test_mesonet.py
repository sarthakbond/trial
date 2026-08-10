"""
Test MesoNet Deepfake Detector on Real Photo vs AI Face
"""

import os
import sys
import time

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

from core.detector import DeepfakeDetector

base_dir = os.path.dirname(os.path.abspath(__file__))
real_photo = os.path.join(base_dir, "storage", "temp", "real_photo.png")
ai_face = os.path.join(base_dir, "storage", "temp", "ai_face_test.jpg")
ai_face_2 = os.path.join(base_dir, "storage", "temp", "new_ai_face.jpg")

print("=" * 65)
print("  NARI-SHIELD - MesoNet Deepfake Test")
print("=" * 65)

try:
    t0 = time.time()
    detector = DeepfakeDetector()
    print(f"  Loaded in {time.time() - t0:.1f}s\n")

    for img_path, label, expected in [
        (real_photo, "REAL PHOTO (human selfie)", "Real"),
        (ai_face, "AI-GENERATED FACE 1", "Fake"),
        (ai_face_2, "AI-GENERATED FACE 2", "Fake"),
    ]:
        print(f"  [{label}]")
        
        # For this test, just pass the whole image to the detector
        # The detector will resize it to 256x256
        result = detector.analyze(img_path)

        pct = result['fake_confidence'] * 100
        bar_len = int(pct / 100 * 30)
        bar = "#" * bar_len + "." * (30 - bar_len)
        print(f"    Fake Confidence: [{bar}] {pct:.2f}%")
        print(f"    Real Confidence: {result['real_confidence']*100:.2f}%")

        match = "CORRECT" if result['label'] == expected else "WRONG"
        symbol = "[OK]" if match == "CORRECT" else "[!!]"
        print(f"    --> {symbol} Classified as: {result['label']} (expected: {expected})")
        print()

except Exception as e:
    print(f"  FAILED: {e}\n")

print("=" * 65)
