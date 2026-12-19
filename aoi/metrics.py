"""DeepPCB evaluation protocol: a prediction is correct when IoU > 0.33."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

N_CLASSES = 6


def load_annotation(path: str | Path) -> np.ndarray:
    """DeepPCB ``x1,y1,x2,y2,type`` lines -> (N, 5) array with class ids 0..5."""
    rows = []
    for line in Path(path).read_text().splitlines():
        p = [x for x in re.split(r"[,\s]+", line.strip()) if x]
        if len(p) == 5:
            x1, y1, x2, y2, t = map(int, map(float, p))
            if 1 <= t <= 6:
                rows.append([min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2), t - 1])
    return np.array(rows, dtype=float).reshape(-1, 5)


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1 = np.maximum(a[0], b[:, 0]); y1 = np.maximum(a[1], b[:, 1])
    x2 = np.minimum(a[2], b[:, 2]); y2 = np.minimum(a[3], b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a + area_b - inter + 1e-9)


class Evaluator:
    """Accumulates localisation (class-agnostic) and classification matches."""

    def __init__(self, thr: float = 0.33) -> None:
        self.thr = thr
        self.loc = np.zeros(3, int)              # TP, FP, FN ignoring class
        self.cls = np.zeros((N_CLASSES, 3), int)  # per-class TP, FP, FN
        # rows: ground truth class (last row = background / false alarm)
        # cols: predicted class   (last col = missed)
        self.confusion = np.zeros((N_CLASSES + 1, N_CLASSES + 1), int)

    def update(self, pred: np.ndarray, gt: np.ndarray) -> None:
        """pred: (M, 5) x1,y1,x2,y2,cls ; gt: (N, 5) x1,y1,x2,y2,cls."""
        used = np.zeros(len(gt), bool)
        for p in pred:
            j = -1
            if len(gt):
                ious = iou(p[:4], gt[:, :4]); ious[used] = 0
                j = int(ious.argmax()) if ious.max() > self.thr else -1
            if j >= 0:
                used[j] = True; self.loc[0] += 1
                self.confusion[int(gt[j, 4]), int(p[4])] += 1
            else:
                self.loc[1] += 1; self.confusion[N_CLASSES, int(p[4])] += 1
        self.loc[2] += int((~used).sum())
        for j in np.where(~used)[0]:
            self.confusion[int(gt[j, 4]), N_CLASSES] += 1

        used = np.zeros(len(gt), bool)
        for p in pred:
            c = int(p[4])
            cand = np.where((gt[:, 4] == c) & ~used)[0] if len(gt) else []
            if len(cand):
                ious = iou(p[:4], gt[cand, :4]); j = int(ious.argmax())
                if ious[j] > self.thr:
                    used[cand[j]] = True; self.cls[c, 0] += 1
                    continue
            self.cls[c, 1] += 1
        for c in gt[~used, 4].astype(int):
            self.cls[c, 2] += 1

    @staticmethod
    def prf(tp: int, fp: int, fn: int) -> dict[str, float]:
        p = float(tp) / max(tp + fp, 1); r = float(tp) / max(tp + fn, 1)
        return {"precision": round(p, 4), "recall": round(r, 4),
                "f_score": round(2 * p * r / max(p + r, 1e-9), 4)}

    def summary(self, class_names: list[str]) -> dict:
        return {
            "localisation": self.prf(*self.loc),
            "detection_with_class": self.prf(*self.cls.sum(0)),
            "per_class": {n: self.prf(*self.cls[i]) for i, n in enumerate(class_names)},
            "confusion": self.confusion.tolist(),
        }
