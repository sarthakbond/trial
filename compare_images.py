"""Compare two face images using DeepFace ArcFace embeddings.

Usage:
    python compare_images.py person_A.jpg test_face.jpg
"""

import argparse
from pathlib import Path

import config
from core.matcher import compare_images


def main() -> int:
    parser = argparse.ArgumentParser(description="Check whether two images show the same person.")
    parser.add_argument("registered_image", type=Path, help="Reference image of Person A")
    parser.add_argument("test_image", type=Path, help="Image to compare with Person A")
    parser.add_argument(
        "--threshold",
        type=float,
        default=config.MATCH_THRESHOLD,
        help=f"Cosine similarity threshold (default: {config.MATCH_THRESHOLD})",
    )
    args = parser.parse_args()

    for image_path in (args.registered_image, args.test_image):
        if not image_path.is_file():
            parser.error(f"Image not found: {image_path}")

    try:
        result = compare_images(args.registered_image, args.test_image, args.threshold)
    except Exception as error:
        print(f"Comparison failed: {error}")
        return 1

    print(f"Verified: {result['verified']}")
    print(f"Similarity: {result['similarity_percent']:.2f}%")
    print(f"Cosine similarity: {result['similarity']:.4f}")
    print(f"Threshold: {result['threshold']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
