"""
Test the Bombek1/ai-image-detector-siglip-dinov2 model on our images.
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
ai_face_1 = os.path.join(base_dir, "storage", "temp", "ai_face_test.jpg")
ai_face_2 = os.path.join(base_dir, "storage", "temp", "new_ai_face.jpg")

print("=" * 65)
print("  TESTING AI IMAGE DETECTOR")
print("=" * 65)

model_name = "Bombek1/ai-image-detector-siglip-dinov2"

print(f"\n{'_' * 65}")
print(f"  MODEL: {model_name}")
print(f"{'_' * 65}")

try:
    t0 = time.time()
    # device=-1 for CPU. Change to 0 if CUDA is configured for PyTorch properly.
    classifier = pipeline("image-classification", model=model_name, device=-1, trust_remote_code=True)
    print(f"  Loaded in {time.time() - t0:.1f}s\n")

    for img_path, label in [
        (real_photo, "REAL PHOTO (human selfie)"),
        (ai_face_1, "AI-GENERATED FACE 1"),
        (ai_face_2, "AI-GENERATED FACE 2"),
    ]:
        print(f"  [{label}]")
        img = Image.open(img_path).convert("RGB")
        results = classifier(img)

        for r in results:
            pct = r['score'] * 100
            bar_len = int(pct / 100 * 30)
            bar = "#" * bar_len + "." * (30 - bar_len)
            print(f"    {r['label']:>12}: [{bar}] {pct:.2f}%")

        top_label = results[0]['label']
        print(f"\n    --> Classified as: {top_label}\n")

except Exception as e:
    print(f"  FAILED: {e}\n")

print("=" * 65)
