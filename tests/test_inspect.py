"""Synthetic tests: draw a small PCB, inject one defect of each type, check the result.

Copper is dark (0) on a light background (255), as in DeepPCB scans.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from aoi import InspectConfig, estimate_shift, inspect
from aoi.metrics import Evaluator, iou

COPPER, BG = 0, 255


def make_board() -> np.ndarray:
    img = np.full((320, 320), BG, np.uint8)
    for x in (60, 120, 180, 240):                           # four vertical traces, 12 px wide
        cv2.rectangle(img, (x - 6, 20), (x + 6, 300), COPPER, -1)
    cv2.rectangle(img, (20, 150), (40, 170), COPPER, -1)     # a pad
    cv2.circle(img, (280, 60), 22, COPPER, -1)               # a round pad for the pin-hole
    return img


@pytest.fixture
def board():
    return make_board()


def only(defects):
    assert len(defects) == 1, [(d.label, d.box) for d in defects]
    return defects[0]


def test_clean_board_passes(board):
    assert inspect(board.copy(), board) == []


def test_open(board):
    test = board.copy()
    cv2.rectangle(test, (110, 140), (130, 150), BG, -1)      # cut trace at x=120
    d = only(inspect(test, board))
    assert d.label == "open" and d.kind == "missing"


def test_mousebite(board):
    test = board.copy()
    cv2.circle(test, (186, 100), 5, BG, -1)                  # bite out of the edge of x=180
    assert only(inspect(test, board)).label == "mousebite"


def test_pin_hole(board):
    test = board.copy()
    cv2.circle(test, (280, 60), 5, BG, -1)                   # hole inside the round pad
    assert only(inspect(test, board)).label == "pin-hole"


def test_short(board):
    test = board.copy()
    cv2.rectangle(test, (60, 220), (120, 228), COPPER, -1)   # bridge x=60 and x=120
    d = only(inspect(test, board))
    assert d.label == "short" and d.kind == "extra"


def test_spur(board):
    test = board.copy()
    cv2.rectangle(test, (246, 230), (262, 236), COPPER, -1)  # stub off the side of x=240
    assert only(inspect(test, board)).label == "spur"


def test_spurious_copper(board):
    test = board.copy()
    cv2.circle(test, (150, 60), 7, COPPER, -1)               # isolated blob between traces
    assert only(inspect(test, board)).label == "copper"


def test_box_covers_defect(board):
    test = board.copy()
    cv2.circle(test, (150, 60), 7, COPPER, -1)
    x1, y1, x2, y2 = only(inspect(test, board)).box
    assert x1 <= 143 and y1 <= 53 and x2 >= 157 and y2 >= 67


def test_small_speckle_is_ignored(board):
    test = board.copy()
    test[100:103, 150:153] = COPPER                          # 9 px dust
    assert inspect(test, board) == []


@pytest.mark.parametrize("dx,dy", [(6, 0), (0, -6), (5, 5)])
def test_alignment_absorbs_misregistration(board, dx, dy):
    shifted = cv2.warpAffine(board, np.float32([[1, 0, dx], [0, 1, dy]]), (320, 320),
                             borderValue=BG)
    warp = estimate_shift(shifted, board)
    assert abs(warp[0, 2] - dx) < 0.5 and abs(warp[1, 2] - dy) < 0.5
    assert inspect(shifted, board) == []
    assert inspect(shifted, board, InspectConfig(align=False)) != []


def test_shape_mismatch_raises(board):
    with pytest.raises(ValueError):
        inspect(board, board[:100])


def test_color_input_is_accepted(board):
    color = cv2.cvtColor(board, cv2.COLOR_GRAY2BGR)
    assert inspect(color, color) == []


def test_iou_and_evaluator():
    np.testing.assert_allclose(iou(np.array([0, 0, 10, 10.0]),
                                   np.array([[0, 0, 10, 10.0], [5, 0, 15, 10.0]])),
                               [1.0, 1 / 3], atol=1e-6)
    ev = Evaluator()
    gt = np.array([[0, 0, 10, 10, 0], [20, 20, 30, 30, 1]], float)
    pred = np.array([[0, 0, 10, 10, 0], [20, 20, 30, 30, 3], [50, 50, 60, 60, 2]], float)
    ev.update(pred, gt)
    assert ev.loc.tolist() == [2, 1, 0]             # both found, one false alarm
    assert ev.cls.sum(0).tolist() == [1, 2, 1]      # one wrong class
