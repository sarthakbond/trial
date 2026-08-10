"""Create a multi-angle reference profile for one protected person.

Usage:
    python register_person.py reference_faces registered_faces/person_A.npz
"""

import argparse
from pathlib import Path

from core.matcher import build_reference_profile

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main() -> int:
    parser = argparse.ArgumentParser(description="Register several reference angles for one person.")
    parser.add_argument("reference_dir", type=Path, help="Directory containing the reference face images")
    parser.add_argument("output_profile", type=Path, help="Output .npz profile path")
    args = parser.parse_args()

    if not args.reference_dir.is_dir():
        parser.error(f"Reference directory not found: {args.reference_dir}")

    reference_images = sorted(
        path for path in args.reference_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not reference_images:
        parser.error("No supported images found in the reference directory.")

    try:
        result = build_reference_profile(reference_images, args.output_profile)
    except Exception as error:
        print(f"Registration failed: {error}")
        return 1

    print(f"Registered {result['image_count']} reference images")
    print(f"Profile: {result['path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())