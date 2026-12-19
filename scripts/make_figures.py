"""Build the README figures from results/metrics.json and one DeepPCB test pair.

    python scripts/make_figures.py --root data/DeepPCB/PCBData
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from aoi import CLASS_NAMES, draw, inspect  # noqa: E402

INK, INK2, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})


def demo(root: Path, out: Path, stem: str) -> None:
    base = root / stem
    test = cv2.imread(f"{base}_test.jpg", cv2.IMREAD_GRAYSCALE)
    temp = cv2.imread(f"{base}_temp.jpg", cv2.IMREAD_GRAYSCALE)
    res = draw(test, inspect(test, temp))
    pad = np.full((640, 12), 255, np.uint8)
    row = np.hstack([cv2.cvtColor(temp, cv2.COLOR_GRAY2BGR), cv2.cvtColor(pad, cv2.COLOR_GRAY2BGR),
                     cv2.cvtColor(test, cv2.COLOR_GRAY2BGR), cv2.cvtColor(pad, cv2.COLOR_GRAY2BGR),
                     res])
    head = np.full((40, row.shape[1], 3), 255, np.uint8)
    for i, t in enumerate(["golden template", "test image", "detected defects"]):
        cv2.putText(head, t, (i * 652 + 10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (25, 25, 25), 2,
                    cv2.LINE_AA)
    cv2.imwrite(str(out), np.vstack([head, row]), [cv2.IMWRITE_JPEG_QUALITY, 88])


def alignment_chart(m: dict, out: Path) -> None:
    ab = m["ablation_alignment"]
    shifts = [int(k.split("_")[2].rstrip("px")) for k in ab]
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=150)
    for key, col, name in (("aligned", BLUE, "with ECC alignment"),
                           ("not_aligned", ORANGE, "without alignment")):
        ys = [ab[k][key] for k in ab]
        ax.plot(shifts, ys, color=col, lw=2, marker="o", ms=7, mec="white", mew=2)
        ax.annotate(name, (shifts[-1], ys[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", color=INK)
        ax.annotate(f"{ys[-1]:.2f}", (shifts[-1], ys[-1]), xytext=(0, 10),
                    textcoords="offset points", ha="center", color=INK2, fontsize=9)
    ax.set_xticks(shifts, [f"+{s} px" for s in shifts])
    ax.set_ylim(0, 1); ax.set_xlim(-0.3, shifts[-1] + 3.2)
    ax.set_xlabel("extra misregistration added to the template")
    ax.set_ylabel("localisation F-score")
    ax.set_title("Alignment keeps inspection usable under misregistration",
                 loc="left", fontsize=12, color=INK)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def confusion_chart(m: dict, out: Path) -> None:
    c = np.array(m["confusion"])
    labels = CLASS_NAMES + ["(none)"]
    rows = c / np.maximum(c.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.4, 5.4), dpi=150)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    ax.imshow(rows, cmap=cmap, vmin=0, vmax=1)
    for i in range(c.shape[0]):
        for j in range(c.shape[1]):
            if c[i, j]:
                ax.text(j, i, c[i, j], ha="center", va="center", fontsize=9,
                        color="white" if rows[i, j] > 0.55 else INK)
    ax.set_xticks(range(7), labels, rotation=35, ha="right")
    ax.set_yticks(range(7), labels[:-1] + ["(false alarm)"])
    ax.set_xlabel("predicted"); ax.set_ylabel("ground truth")
    ax.set_title("Test-set confusion (counts; shading = row share)", loc="left",
                 fontsize=12, color=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--metrics", type=Path, default=Path("results/metrics.json"))
    ap.add_argument("--stem", default="group20085/20085/20085300")
    ap.add_argument("--out", type=Path, default=Path("docs"))
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True)
    m = json.loads(args.metrics.read_text())
    demo(args.root, args.out / "demo.jpg", args.stem)
    alignment_chart(m, args.out / "alignment_ablation.png")
    confusion_chart(m, args.out / "confusion.png")
    print("figures written to", args.out)


if __name__ == "__main__":
    main()
