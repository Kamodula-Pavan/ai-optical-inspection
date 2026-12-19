# AI Optical Inspection — Golden-Template PCB Defect Detection

[![CI](https://github.com/Kamodula-Pavan/ai-optical-inspection/actions/workflows/ci.yml/badge.svg)](https://github.com/Kamodula-Pavan/ai-optical-inspection/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-only-green)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

A training-free **automated optical inspection (AOI)** pipeline for printed circuit boards.
It compares each scanned board against a defect-free *golden template*, finds every
region where copper is missing or extra, and classifies it as one of six defect types
using circuit **topology rules**. This is the same idea used by production AOI machines,
which makes it a useful, explainable baseline next to deep-learning detectors
(see the companion project
[Industrial-defect-detection-API](https://github.com/Kamodula-Pavan/Industrial-defect-detection-API)).

![demo](docs/demo.jpg)

## Results on the DeepPCB test set

All settings were chosen on the `trainval` split only. The official 500-pair `test`
split was evaluated once, with the DeepPCB protocol (a detection is correct when
IoU > 0.33).

| Metric | Precision | Recall | F-score |
|---|---:|---:|---:|
| **Localisation** (is there a defect here?) | 0.903 | 0.956 | **0.929** |
| **Detection + correct class** | 0.817 | 0.865 | **0.841** |

| Class | open | short | mousebite | spur | copper | pin-hole |
|---|---:|---:|---:|---:|---:|---:|
| F-score | 0.78 | 0.92 | 0.61 | 0.86 | 0.97 | 0.96 |

**Speed:** 27 ms median per 640×640 image on one CPU thread (40 ms p95), alignment included.
**Training data needed:** none. **GPU needed:** no.

### Why alignment matters

Scanned boards never line up perfectly with the template. Without alignment, a shift
of 2 px makes every conductor edge look like a defect. ECC alignment keeps the
F-score at 0.80 even with 6 px of extra misregistration added on purpose:

![alignment ablation](docs/alignment_ablation.png)

### Where it goes wrong

![confusion matrix](docs/confusion.png)

* **Mousebite vs open** is the main confusion: 222 mousebites were called opens. A
  deep bite that nearly cuts a thin trace looks like a break inside the 12 px context
  window. A learned classifier on the region crops, or a wider topology check along the
  trace, would be the next step.
* Most **false alarms** (245 of 321) are labelled mousebite or spur, which suggests
  residual edge noise that survives the 40 px area filter.
* About 4% of defects are **missed**. A likely cause is the 2 px tolerance band, which
  also hides real changes smaller than the band.

## How it works

```
template ─► ECC alignment ─┐
                           ├─► tolerance-band compare ─► clean & group ─► topology rules ─► defects
test image ────────────────┘    missing = erode(T) ∧ ¬test
                                extra   = test ∧ ¬dilate(T)
```

| Region | Rule | Defect |
|---|---|---|
| missing copper | hole fully enclosed by copper | **pin-hole** |
| missing copper | conductor splits into more pieces | **open** |
| missing copper | otherwise (bite out of an edge) | **mousebite** |
| extra copper | two conductors become one | **short** |
| extra copper | attached to an existing conductor | **spur** |
| extra copper | isolated | **spurious copper** |

All of the logic is in [`aoi/inspect.py`](aoi/inspect.py) (~150 lines, OpenCV + NumPy).

## Quick start

```bash
git clone https://github.com/Kamodula-Pavan/ai-optical-inspection.git
cd ai-optical-inspection
pip install -e ".[dev]"

# inspect one board (exit code 1 = defects found, handy in a production script)
aoi-inspect test.jpg template.jpg -o result.png
```

```python
import cv2
from aoi import inspect

test = cv2.imread("test.jpg", cv2.IMREAD_GRAYSCALE)
template = cv2.imread("template.jpg", cv2.IMREAD_GRAYSCALE)
for d in inspect(test, template):
    print(d.label, d.box, d.area)
```

### Reproduce the numbers

```bash
make data        # clones DeepPCB (MIT license) into data/
make evaluate    # writes results/metrics.json (~10 min with ablations)
python scripts/make_figures.py --root data/DeepPCB/PCBData
make test        # 15 unit tests, including one synthetic board per defect type
```

## Project layout

```
aoi/
  inspect.py      alignment, comparison, grouping, topology classification
  metrics.py      DeepPCB IoU>0.33 protocol, per-class P/R/F, confusion matrix
  cli.py          `aoi-inspect` command
scripts/
  evaluate.py     test-set evaluation + alignment ablation
  make_figures.py README figures
tests/            synthetic boards with each defect type injected
results/          metrics.json from the run reported above
```

## Dataset

[DeepPCB](https://github.com/tangsanli5201/DeepPCB) (Tang et al., 2019, MIT license):
1,500 aligned template/test pairs at 640×640, with 6 annotated defect types. This
project uses the official 1,000/500 train/test split and does not use any
proprietary or factory data.

## License

MIT © Pavan Kamodula
