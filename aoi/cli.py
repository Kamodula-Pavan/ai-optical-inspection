"""Command-line inspection of one test image against its golden template.

    python -m aoi.cli test.jpg template.jpg -o result.png
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict

import cv2

from aoi import InspectConfig, draw, inspect


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Golden-template PCB defect inspection")
    ap.add_argument("test")
    ap.add_argument("template")
    ap.add_argument("-o", "--output", help="write an annotated image here")
    ap.add_argument("--min-area", type=int, default=InspectConfig.min_area)
    ap.add_argument("--tol", type=int, default=InspectConfig.tol)
    args = ap.parse_args(argv)

    test = cv2.imread(args.test, cv2.IMREAD_GRAYSCALE)
    temp = cv2.imread(args.template, cv2.IMREAD_GRAYSCALE)
    if test is None or temp is None:
        ap.error("could not read input images")
    defects = inspect(test, temp, InspectConfig(min_area=args.min_area, tol=args.tol))
    print(json.dumps({"verdict": "FAIL" if defects else "PASS",
                      "defects": [asdict(d) for d in defects]}, indent=2))
    if args.output:
        cv2.imwrite(args.output, draw(test, defects))
    return 1 if defects else 0


if __name__ == "__main__":
    raise SystemExit(main())
