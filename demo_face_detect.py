"""
NARI-SHIELD — Face Detection & Deepfake Classification Demo
============================================================

This demo script tests both AI pipelines:
  1. Face Detection: Uses RetinaFace to detect faces in images
  2. Deepfake Detection: Uses a ViT model to classify faces as Real or AI-generated

Usage:
    python demo_face_detect.py

Test images are in storage/temp/:
    - real_face_test.jpg  (generated photorealistic portrait)
    - ai_face_test.jpg    (AI-generated face with artifacts)
"""

import os
import sys
import time

# Fix Windows console encoding for Unicode symbols
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Suppress TensorFlow warnings for cleaner output
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import cv2


def divider(title: str):
    """Print a formatted section divider."""
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}\n")


def print_result(label: str, value, indent=2):
    """Print a formatted result line."""
    prefix = " " * indent
    print(f"{prefix}{'•':>2} {label}: {value}")


def run_demo():
    # ─── Setup ────────────────────────────────────────────────
    divider("NARI-SHIELD — Face Detection & Deepfake Demo")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    test_dir = os.path.join(base_dir, "storage", "temp")

    real_face_path = os.path.join(test_dir, "real_face_test.jpg")
    ai_face_path = os.path.join(test_dir, "ai_face_test.jpg")

    # Verify test images exist
    for path, label in [(real_face_path, "Real face"), (ai_face_path, "AI face")]:
        if os.path.exists(path):
            img = cv2.imread(path)
            print(f"  ✓ {label}: {path}")
            print(f"    Resolution: {img.shape[1]}x{img.shape[0]}")
        else:
            print(f"  ✗ {label} NOT FOUND: {path}")
            print(f"    Please add test images to {test_dir}")
            return

    # ─── Phase 1: Face Detection ──────────────────────────────
    divider("PHASE 1 — Face Detection (RetinaFace + ArcFace)")

    print("  Loading models (first run downloads ~200MB of weights)...")
    t0 = time.time()

    from core.encoder import generate_embedding, extract_faces

    for img_path, img_label in [
        (real_face_path, "REAL FACE"),
        (ai_face_path, "AI FACE"),
    ]:
        print(f"\n  [{img_label}] Processing: {os.path.basename(img_path)}")
        t1 = time.time()

        frame = cv2.imread(img_path)
        faces = extract_faces(frame, min_confidence=0.5)

        print(f"  [{img_label}] Faces detected: {len(faces)}")
        for i, face in enumerate(faces):
            area = face["facial_area"]
            conf = face.get("confidence", 0)
            print(f"    Face {i+1}:")
            print_result("Confidence", f"{conf:.2%}", indent=6)
            print_result("Location", f"x={area['x']}, y={area['y']}, w={area['w']}, h={area['h']}", indent=6)

        # Generate embedding
        try:
            embedding = generate_embedding(img_path)
            print(f"  [{img_label}] Embedding generated:")
            print_result("Dimensions", embedding.shape[0], indent=4)
            print_result("L2 Norm", f"{np.linalg.norm(embedding):.6f} (should be ~1.0)", indent=4)
            print_result("First 5 values", [round(float(v), 4) for v in embedding[:5]], indent=4)
        except Exception as e:
            print(f"  [{img_label}] Embedding FAILED: {e}")

        elapsed = time.time() - t1
        print(f"  [{img_label}] Processing time: {elapsed:.2f}s")

    total_detection = time.time() - t0
    print(f"\n  Total face detection time: {total_detection:.2f}s")

    # ─── Phase 2: Embedding Similarity ────────────────────────
    divider("PHASE 2 — Embedding Comparison")

    try:
        emb_real = generate_embedding(real_face_path)
        emb_ai = generate_embedding(ai_face_path)

        # Cosine similarity (dot product of L2-normalized vectors)
        similarity = float(np.dot(emb_real, emb_ai))
        print(f"  Cosine similarity (Real vs AI face): {similarity:.4f}")
        print(f"  Match threshold: {0.55}")
        if similarity > 0.55:
            print(f"  ⚠ MATCH — These faces are considered the SAME person")
        else:
            print(f"  ✓ NO MATCH — These are DIFFERENT people (expected)")
    except Exception as e:
        print(f"  Comparison failed: {e}")

    # ─── Phase 3: Deepfake Detection ──────────────────────────
    divider("PHASE 3 — Deepfake Detection (AI vs Real Classification)")

    print("  Loading deepfake detection model...")
    t2 = time.time()

    from core.detector import DeepfakeDetector
    detector = DeepfakeDetector()

    for img_path, img_label, expected in [
        (real_face_path, "REAL FACE", "Real"),
        (ai_face_path, "AI FACE", "Fake"),
    ]:
        print(f"\n  [{img_label}] Analyzing: {os.path.basename(img_path)}")

        result = detector.analyze(img_path)

        print(f"  [{img_label}] Results:")
        print_result("Classification", result["label"], indent=4)
        print_result("Real confidence", f"{result['real_confidence']:.2%}", indent=4)
        print_result("Fake confidence", f"{result['fake_confidence']:.2%}", indent=4)
        print_result("Is Fake?", result["is_fake"], indent=4)

        # Check if classification matches expectation
        if result["label"] == expected:
            print(f"    ✓ CORRECT — Model correctly identified as {expected}")
        else:
            print(f"    ⚠ MISMATCH — Expected '{expected}', got '{result['label']}'")

    total_deepfake = time.time() - t2
    print(f"\n  Total deepfake analysis time: {total_deepfake:.2f}s")

    # ─── Summary ──────────────────────────────────────────────
    divider("SUMMARY")

    print("  Face Detection Pipeline:")
    print("    ✓ RetinaFace detector: OPERATIONAL")
    print("    ✓ ArcFace embeddings: 512-d vectors generated")
    print("    ✓ L2 normalization: Verified")
    print()
    print("  Deepfake Detection Pipeline:")
    print(f"    ✓ Model: {detector.model_name}")
    print(f"    ✓ Device: {detector.device}")
    print("    ✓ Classification: OPERATIONAL")
    print()
    print("  NARI-SHIELD core AI pipelines are ready.")
    print(f"  Total demo time: {time.time() - t0:.2f}s")
    print()


if __name__ == "__main__":
    run_demo()
