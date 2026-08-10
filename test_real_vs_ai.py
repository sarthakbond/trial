"""
Test deepfake detection: REAL photo vs AI-generated face
Using the best model from our comparison (prithivMLmods)
and also testing the other two for comparison.
"""

import os
import sys
import time

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

from transformers import pipeline
from PIL import Image

base_dir = os.path.dirname(os.path.abspath(__file__))
real_photo = os.path.join(base_dir, "storage", "temp", "real_photo.png")
ai_face = os.path.join(base_dir, "storage", "temp", "ai_face_test.jpg")

MODELS = [
    "prithivMLmods/deepfake-detector-model-v1",
    "Wvolf/ViT_Deepfake_Detection",
    "dima806/deepfake_vs_real_image_detection",
]

print("=" * 65)
print("  NARI-SHIELD - Real Photo vs AI Face - Deepfake Test")
print("=" * 65)

for model_name in MODELS:
    print(f"\n{'_' * 65}")
    print(f"  MODEL: {model_name}")
    print(f"{'_' * 65}")

    try:
        t0 = time.time()
        classifier = pipeline("image-classification", model=model_name, device=-1)
        print(f"  Loaded in {time.time() - t0:.1f}s\n")

        for img_path, label, expected in [
            (real_photo, "REAL PHOTO (human selfie)", "Real"),
            (ai_face, "AI-GENERATED FACE", "Fake"),
        ]:
            img = Image.open(img_path).convert("RGB")
            results = classifier(img)

            print(f"  [{label}]")
            for r in results:
                pct = r['score'] * 100
                bar_len = int(pct / 100 * 30)
                bar = "#" * bar_len + "." * (30 - bar_len)
                print(f"    {r['label']:>12}: [{bar}] {pct:.2f}%")

            # Determine the top classification
            top = results[0]
            top_label = top['label']
            match = "CORRECT" if (
                (expected == "Real" and "real" in top_label.lower()) or
                (expected == "Fake" and "fake" in top_label.lower())
            ) else "WRONG"
            symbol = "[OK]" if match == "CORRECT" else "[!!]"
            print(f"    --> {symbol} Classified as: {top_label} (expected: {expected})")
            print()

    except Exception as e:
        print(f"  FAILED: {e}\n")

print("=" * 65)
print("  TEST COMPLETE")
print("=" * 65)
