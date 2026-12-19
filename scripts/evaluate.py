"""Evaluate golden-template inspection on DeepPCB.

Settings in ``InspectConfig`` were chosen on the trainval split only; this
script reports the untouched official test split (500 image pairs).

Also runs two ablations:
  * alignment on/off on the real data
  * robustness to extra synthetic misregistration (template shifted by k px)

Usage:
    python scripts/evaluate.py --root data/DeepPCB/PCBData --split test.txt
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np

from aoi import CLASS_NAMES, InspectConfig, inspect
from aoi.metrics import Evaluator, load_annotation


def read_pairs(root: Path, split: str) -> list[tuple[Path, Path, Path]]:
    toks = (root / split).read_text().split()
    out = []
    for img_rel, ann_rel in zip(toks[::2], toks[1::2], strict=True):
        base = root / img_rel.replace(".jpg", "")
        out.append((Path(f"{base}_test.jpg"), Path(f"{base}_temp.jpg"), root / ann_rel))
    return out


def run(pairs, cfg: InspectConfig, shift: int = 0, timing: list | None = None) -> dict:
    ev = Evaluator()
    for k, (t_path, m_path, a_path) in enumerate(pairs):
        test = cv2.imread(str(t_path), cv2.IMREAD_GRAYSCALE)
        temp = cv2.imread(str(m_path), cv2.IMREAD_GRAYSCALE)
        if shift:
            temp = cv2.warpAffine(temp, np.float32([[1, 0, shift], [0, 1, -shift]]),
                                  temp.shape[::-1], borderMode=cv2.BORDER_REPLICATE)
        t0 = time.perf_counter()
        defects = inspect(test, temp, cfg)
        if timing is not None and k >= 5:
            timing.append((time.perf_counter() - t0) * 1000)
        pred = np.array([[*d.box, d.class_id] for d in defects], float).reshape(-1, 5)
        ev.update(pred, load_annotation(a_path))
    return ev.summary(CLASS_NAMES)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True, help="DeepPCB/PCBData")
    ap.add_argument("--split", default="test.txt")
    ap.add_argument("--out", type=Path, default=Path("results/metrics.json"))
    ap.add_argument("--no-ablations", action="store_true")
    args = ap.parse_args()

    pairs = read_pairs(args.root, args.split)
    cfg = InspectConfig()
    timing: list[float] = []
    main_res = run(pairs, cfg, timing=timing)
    report = {"split": args.split, "image_pairs": len(pairs), "config": asdict(cfg),
              **main_res,
              "latency_ms": {"median": round(statistics.median(timing), 1),
                             "p95": round(float(np.percentile(timing, 95)), 1),
                             "note": "single CPU thread, 640x640, incl. alignment"}}
    print(json.dumps({k: report[k] for k in ("localisation", "detection_with_class",
                                             "latency_ms")}, indent=2), flush=True)

    if not args.no_ablations:
        report["ablation_alignment"] = {}
        for shift in (0, 2, 4, 6):
            row = {}
            for align in (True, False):
                r = run(pairs, replace(cfg, align=align), shift=shift)
                row["aligned" if align else "not_aligned"] = r["localisation"]["f_score"]
            report["ablation_alignment"][f"extra_shift_{shift}px"] = row
            print(f"extra shift {shift}px: {row}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    main()
