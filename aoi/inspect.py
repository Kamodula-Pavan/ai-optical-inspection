"""Golden-template PCB inspection: align, compare, localise and classify defects.

Pipeline (no training data, no GPU):

1. **Align** the defect-free template to the test image with ECC
   (translation), so a few pixels of scanner misregistration do not show up
   as defects.
2. **Compare** binarised copper masks inside a tolerance band:
   * *missing copper* = template copper (eroded by ``tol``) that is absent in the test image
   * *extra copper*   = test copper outside the template copper (dilated by ``tol``)
   The band absorbs edge jitter that a plain XOR would report.
3. **Localise**: morphological opening removes speckle, nearby fragments are
   grouped, connected components below ``min_area`` px are dropped.
4. **Classify** each region with topology rules from PCB inspection practice:

   ============  ===============================================  ==========
   region        rule                                             defect
   ============  ===============================================  ==========
   missing       hole fully enclosed by copper                    pin-hole
   missing       conductor splits into more pieces                open
   missing       otherwise (bite out of a conductor edge)         mousebite
   extra         two conductors become one                        short
   extra         touches an existing conductor                    spur
   extra         isolated                                         copper (spurious)
   ============  ===============================================  ==========
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

CLASS_NAMES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]


@dataclass(frozen=True)
class InspectConfig:
    tol: int = 2            # px of edge tolerance between template and test
    min_area: int = 40      # smallest defect kept, in px
    group: int = 6          # px radius for merging fragments of one defect
    ctx: int = 12           # px context window for topology rules
    pad: int = 10           # px added around a region to form the reported box
    copper_thresh: int = 128  # copper is dark (< thresh) in DeepPCB scans
    align: bool = True


@dataclass
class Defect:
    label: str
    class_id: int
    box: tuple[int, int, int, int]  # x1, y1, x2, y2
    area: int                       # px of changed copper
    kind: str                       # "missing" or "extra"


def _disk(r: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _n_components(mask: np.ndarray) -> int:
    return cv2.connectedComponents(mask, connectivity=8)[0] - 1


def estimate_shift(test: np.ndarray, template: np.ndarray) -> np.ndarray:
    """ECC translation that maps the template onto the test image (2x3 warp)."""
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        _, warp = cv2.findTransformECC(
            template.astype(np.float32), test.astype(np.float32), warp,
            cv2.MOTION_TRANSLATION,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-4), None, 5)
    except cv2.error:
        pass  # featureless or degenerate input: fall back to identity
    return warp


def _to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def inspect(test: np.ndarray, template: np.ndarray,
            cfg: InspectConfig = InspectConfig()) -> list[Defect]:
    """Find and classify defects in ``test`` relative to the golden ``template``."""
    test, template = _to_gray(test), _to_gray(template)
    if test.shape != template.shape:
        raise ValueError(f"shape mismatch: test {test.shape} vs template {template.shape}")
    h, w = test.shape

    if cfg.align:
        warp = estimate_shift(test, template)
        template = cv2.warpAffine(template, warp, (w, h), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)

    tc = (test < cfg.copper_thresh).astype(np.uint8)
    mc = (template < cfg.copper_thresh).astype(np.uint8)
    masks = {
        "missing": cv2.erode(mc, _disk(cfg.tol)) & (1 - tc),
        "extra": tc & (1 - cv2.dilate(mc, _disk(cfg.tol))),
    }

    defects: list[Defect] = []
    for kind, mask in masks.items():
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _disk(1))
        mask = cv2.dilate(mask, _disk(cfg.tol))  # give back what the band removed
        grouped = cv2.dilate(mask, _disk(cfg.group)) if cfg.group else mask
        n, labels = cv2.connectedComponents(grouped, connectivity=8)
        labels = labels * mask
        for i in range(1, n):
            ys, xs = np.nonzero(labels == i)
            if len(xs) < cfg.min_area:
                continue
            x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
            cid = _classify(kind, labels == i, tc, mc, (x0, y0, x1, y1), cfg.ctx)
            defects.append(Defect(
                label=CLASS_NAMES[cid], class_id=cid, area=int(len(xs)), kind=kind,
                box=(max(0, int(x0) - cfg.pad), max(0, int(y0) - cfg.pad),
                     min(w, int(x1) + cfg.pad), min(h, int(y1) + cfg.pad))))
    return defects


def _classify(kind: str, region: np.ndarray, tc: np.ndarray, mc: np.ndarray,
              bbox: tuple[int, int, int, int], ctx: int) -> int:
    x0, y0, x1, y1 = bbox
    H, W = tc.shape
    rows = slice(max(0, y0 - ctx), min(H, y1 + ctx))
    cols = slice(max(0, x0 - ctx), min(W, x1 + ctx))
    t_win, m_win = tc[rows, cols], mc[rows, cols]
    reg = region[rows, cols].astype(np.uint8)
    ring = (cv2.dilate(reg, _disk(3)) & (1 - reg)) > 0
    if not ring.any():  # region fills the whole window
        ring = np.ones_like(ring)
    n_test, n_temp = _n_components(t_win), _n_components(m_win)

    if kind == "missing":
        if t_win[ring].mean() > 0.9:
            return CLASS_NAMES.index("pin-hole")
        if n_test > n_temp:
            return CLASS_NAMES.index("open")
        return CLASS_NAMES.index("mousebite")
    if n_test < n_temp:
        return CLASS_NAMES.index("short")
    if m_win[ring].mean() > 0.05:
        return CLASS_NAMES.index("spur")
    return CLASS_NAMES.index("copper")


PALETTE = [(56, 56, 255), (151, 157, 255), (31, 112, 255), (29, 178, 255),
           (49, 210, 207), (10, 249, 72)]


def draw(image: np.ndarray, defects: list[Defect]) -> np.ndarray:
    out = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    for d in defects:
        x1, y1, x2, y2 = d.box
        col = PALETTE[d.class_id]
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        cv2.putText(out, d.label, (x1, max(10, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    col, 1, cv2.LINE_AA)
    return out
