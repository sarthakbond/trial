"""Compare a candidate image against a multi-angle person profile."""

import argparse
from pathlib import Path

import config
from core.matcher import compare_against_profile


def main() -> int:
    parser = argparse.ArgumentParser(description="Find a protected person in a candidate image.")
    parser.add_argument("profile", type=Path, help="Saved .npz reference profile")
    parser.add_argument("test_image", type=Path, help="Candidate image")
    parser.add_argument("--threshold", type=float, default=config.MATCH_THRESHOLD)
    args = parser.parse_args()

    for path in (args.profile, args.test_image):
        if not path.is_file():
            parser.error(f"File not found: {path}")

    try:
        result = compare_against_profile(args.profile, args.test_image, args.threshold)
    except Exception as error:
        print(f"Comparison failed: {error}")
        return 1

    print(f"Person A detected: {result['verified']}")
    print(f"Confidence: {result['similarity_percent']:.2f}%")
    print(f"Best reference: {result['matched_reference']}")
    print(f"Threshold: {result['threshold']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())