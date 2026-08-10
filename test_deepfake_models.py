"""
Quick test: Try multiple deepfake detection models to find the best one
for detecting AI-generated faces vs real faces.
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
real_img = os.path.join(base_dir, "storage", "temp", "real_face_test.jpg")
ai_img = os.path.join(base_dir, "storage", "temp", "ai_face_test.jpg")

# Models to test (all public, no auth needed)
MODELS = [
    "Wvolf/ViT_Deepfake_Detection",
    "dima806/deepfake_vs_real_image_detection",
    "prithivMLmods/deepfake-detector-model-v1",
]

print("=" * 65)
print("  NARI-SHIELD — Deepfake Model Comparison Test")
print("=" * 65)
print(f"\n  Real face: {os.path.basename(real_img)}")
print(f"  AI face:   {os.path.basename(ai_img)}\n")

for model_name in MODELS:
    print(f"{'─' * 65}")
    print(f"  Model: {model_name}")
    print(f"{'─' * 65}")

    try:
        t0 = time.time()
        classifier = pipeline("image-classification", model=model_name, device=-1)
        load_time = time.time() - t0
        print(f"  Loaded in {load_time:.1f}s")

        for img_path, label in [(real_img, "REAL"), (ai_img, "AI-GEN")]:
            img = Image.open(img_path).convert("RGB")
            results = classifier(img)

            print(f"\n  [{label}] {os.path.basename(img_path)}")
            for r in results:
                bar_len = int(r['score'] * 30)
                bar = "█" * bar_len + "░" * (30 - bar_len)
                print(f"    {r['label']:>12}: {bar} {r['score']:.2%}")

    except Exception as e:
        print(f"  ✗ FAILED: {e}")

    print()

print("=" * 65)
print("  Done — pick the model with the best Real/Fake separation")
print("=" * 65)
