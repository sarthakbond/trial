"""
Test Bombek1/ai-image-detector-siglip-dinov2 manually
"""
import os
import sys
import time

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

from huggingface_hub import hf_hub_download
from PIL import Image
import torch

base_dir = os.path.dirname(os.path.abspath(__file__))
real_photo = os.path.join(base_dir, "storage", "temp", "real_photo.png")
ai_face_1 = os.path.join(base_dir, "storage", "temp", "ai_face_test.jpg")
ai_face_2 = os.path.join(base_dir, "storage", "temp", "new_ai_face.jpg")

repo_id = "Bombek1/ai-image-detector-siglip-dinov2"

print("=" * 65)
print("  TESTING BOMBEK1 AI IMAGE DETECTOR")
print("=" * 65)

try:
    print("Downloading model.py...")
    model_py_path = hf_hub_download(repo_id=repo_id, filename="model.py", local_dir=base_dir)
    print("Downloading model weights...")
    model_weights_path = hf_hub_download(repo_id=repo_id, filename="pytorch_model.pt", local_dir=base_dir)

    print("Importing model architecture...")
    # Import the custom class
    from model import AIImageDetector

    t0 = time.time()
    detector = AIImageDetector(model_weights_path)
    print(f"  Loaded in {time.time() - t0:.1f}s\n")

    for img_path, label in [
        (real_photo, "REAL PHOTO (human selfie)"),
        (ai_face_1, "AI-GENERATED FACE 1"),
        (ai_face_2, "AI-GENERATED FACE 2"),
    ]:
        print(f"  [{label}]")
        
        # Bombek1 model outputs a dictionary: {'real': score, 'fake': score} (approximate, let's see)
        result = detector.predict(img_path)
        
        print(f"    Raw Result: {result}")
        print()

except Exception as e:
    print(f"  FAILED: {e}\n")

print("=" * 65)
