"""
Quick test of the newly uploaded image against the 3 deepfake models.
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
test_img = os.path.join(base_dir, "storage", "temp", "new_ai_face.jpg")

MODELS = [
    "prithivMLmods/deepfake-detector-model-v1",
    "Wvolf/ViT_Deepfake_Detection",
    "dima806/deepfake_vs_real_image_detection",
]

print("=" * 65)
print("  TESTING NEW UPLOADED IMAGE")
print("=" * 65)

for model_name in MODELS:
    print(f"\n{'_' * 65}")
    print(f"  MODEL: {model_name}")
    print(f"{'_' * 65}")

    try:
        t0 = time.time()
        classifier = pipeline("image-classification", model=model_name, device=-1)
        print(f"  Loaded in {time.time() - t0:.1f}s\n")

        img = Image.open(test_img).convert("RGB")
        results = classifier(img)

        for r in results:
            pct = r['score'] * 100
            bar_len = int(pct / 100 * 30)
            bar = "#" * bar_len + "." * (30 - bar_len)
            print(f"    {r['label']:>12}: [{bar}] {pct:.2f}%")

        top_label = results[0]['label']
        print(f"\n    --> Classified as: {top_label}")

    except Exception as e:
        print(f"  FAILED: {e}\n")

print("\n" + "=" * 65)
