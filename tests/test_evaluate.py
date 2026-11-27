"""Unit tests for IoU and one-to-one detection matching."""

import pandas as pd
import pytest

from hand_raise.evaluate import COLUMNS, evaluate, iou, match_image

BOX = (0.0, 0.0, 10.0, 10.0)


@pytest.mark.parametrize("other, expected", [
    ((0.0, 0.0, 10.0, 10.0), 1.0),
    ((5.0, 0.0, 15.0, 10.0), 50.0 / 150.0),
    ((20.0, 20.0, 30.0, 30.0), 0.0),
])
def test_iou(other, expected):
    assert iou(BOX, other) == pytest.approx(expected)


def test_one_detection_cannot_match_two_ground_truths():
    scores = match_image([("1-hand", BOX)], [("1-hand", BOX), ("1-hand", BOX)])
    assert (scores.tp, scores.fp, scores.fn) == (1, 0, 1)


def test_label_mismatch_is_fp_and_fn():
    scores = match_image([("2-hands", BOX)], [("1-hand", BOX)])
    assert (scores.tp, scores.fp, scores.fn) == (0, 1, 1)


def test_evaluate_counts_missing_images():
    pred = pd.DataFrame([["a.jpg", "1-hand", 0, 10, 0, 10], ["c.jpg", "1-hand", 0, 10, 0, 10]], columns=COLUMNS)
    gt = pd.DataFrame([["a.jpg", "1-hand", 0, 10, 0, 10], ["b.jpg", "2-hands", 0, 10, 0, 10]], columns=COLUMNS)
    scores = evaluate(pred, gt)
    assert (scores.tp, scores.fp, scores.fn) == (1, 1, 1)
    assert scores.precision == pytest.approx(0.5)
    assert scores.recall == pytest.approx(0.5)
    assert scores.f1 == pytest.approx(0.5)
    assert scores.mean_iou == pytest.approx(1.0)


def test_empty_inputs_give_zero_scores():
    empty = pd.DataFrame(columns=COLUMNS)
    scores = evaluate(empty, empty)
    assert (scores.precision, scores.recall, scores.f1) == (0.0, 0.0, 0.0)
