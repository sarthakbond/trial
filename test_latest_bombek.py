"""
Quick test script to run the new Bombek1 AI detector on the latest image upload.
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

base_dir = os.path.dirname(os.path.abspath(__file__))
latest_img = os.path.join(base_dir, "storage", "temp", "latest_upload.jpg")

print("=" * 65)
print("  TESTING LATEST IMAGE (BOMBEK1)")
print("=" * 65)

try:
    print("Loading model weights...")
    repo_id = "Bombek1/ai-image-detector-siglip-dinov2"
    model_weights_path = hf_hub_download(repo_id=repo_id, filename="pytorch_model.pt", local_dir=base_dir)

    print("Initializing detector...")
    from model import AIImageDetector
    
    t0 = time.time()
    detector = AIImageDetector(model_weights_path)
    print(f"  Loaded in {time.time() - t0:.1f}s\n")

    print(f"  [LATEST UPLOAD]")
    result = detector.predict(latest_img)
    
    print(f"    Raw Result: {result}")
    
    # It seems to return a dict like {'real': 0.0012, 'fake': 0.9988}
    if 'real' in result and 'fake' in result:
        fake_pct = result['fake'] * 100
        real_pct = result['real'] * 100
        bar_len = int(fake_pct / 100 * 30)
        bar = "#" * bar_len + "." * (30 - bar_len)
        print(f"    Fake: [{bar}] {fake_pct:.2f}%")
        print(f"    Real: {' ' * 32}{real_pct:.2f}%")
        print(f"    --> Classified as: {'Fake' if fake_pct > 50 else 'Real'}")

except Exception as e:
    print(f"  FAILED: {e}\n")

print("=" * 65)
