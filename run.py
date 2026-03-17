#!/usr/bin/env python3
"""HAIED CLI — Hybrid Artificial Intelligence and Edge Detection.

Measure leg-length and offset discrepancies from a pelvic radiograph."""

import argparse
import json
import sys


def main():
    parser = argparse.ArgumentParser(
        description="HAIED (Hybrid Artificial Intelligence and Edge Detection): "
        "Automated measurement of leg-length (LLD) and lateral-offset (LOD) "
        "discrepancies from a pelvic radiograph.",
    )
    parser.add_argument("image", help="Path to pelvic radiograph (JPG, PNG, BMP, or DICOM)")
    parser.add_argument(
        "--keller-mm",
        type=float,
        default=120.0,
        help="Inter-teardrop (Köhler) distance in mm (default: 120)",
    )
    parser.add_argument(
        "--model",
        default="model.pth",
        help="Path to UNet model weights (default: model.pth)",
    )

    args = parser.parse_args()

    from haied import measure

    try:
        results = measure(args.image, keller_mm=args.keller_mm, model_path=args.model)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
