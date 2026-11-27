"""Unit tests for the hand-above-mouth rule and the box helpers."""

import pytest

from hand_raise.rules import (MOUTH_LEFT, MOUTH_RIGHT, ONE_HAND, TWO_HANDS, Landmark, best_person_box,
                              classify_pose, count_inside, pose_box)

N_LANDMARKS = 33
MOUTH_Y = 0.30
LOW_Y = 0.60   # below the mouth (y grows downward)
HIGH_Y = 0.10  # above the mouth


def make_pose(left_y: float, right_y: float, presence: float = 1.0) -> list:
    """Pose with all landmarks at LOW_Y, the mouth at MOUTH_Y and both hands at the given heights."""
    pose = [Landmark(0.5, LOW_Y) for _ in range(N_LANDMARKS)]
    pose[MOUTH_LEFT] = Landmark(0.48, MOUTH_Y)
    pose[MOUTH_RIGHT] = Landmark(0.52, MOUTH_Y)
    for idx in (17, 19, 21):
        pose[idx] = Landmark(0.4, left_y, presence)
    for idx in (18, 20, 22):
        pose[idx] = Landmark(0.6, right_y, presence)
    return pose


@pytest.mark.parametrize("left_y, right_y, expected", [
    (LOW_Y, LOW_Y, None),
    (HIGH_Y, LOW_Y, ONE_HAND),
    (LOW_Y, HIGH_Y, ONE_HAND),
    (HIGH_Y, HIGH_Y, TWO_HANDS),
    (MOUTH_Y, LOW_Y, ONE_HAND),  # exactly at mouth height counts as raised
])
def test_classify_pose(left_y, right_y, expected):
    assert classify_pose(make_pose(left_y, right_y)) == expected


def test_low_presence_hands_are_ignored():
    assert classify_pose(make_pose(HIGH_Y, HIGH_Y, presence=0.1)) is None


def test_pose_box_grows_by_twenty_percent():
    x, y, w, h = pose_box([(100.0, 200.0), (200.0, 400.0)])
    assert (x, y, w, h) == (90, 180, 120, 240)


def test_pose_box_is_clamped_to_image():
    x, y, _, _ = pose_box([(0.0, 0.0), (10.0, 10.0)])
    assert (x, y) == (1, 1)


def test_best_person_box_needs_enough_points():
    points = [(10.0 + i, 10.0 + i) for i in range(8)]
    boxes = [(0, 0, 5, 5), (0, 0, 50, 50)]
    assert count_inside(points, boxes[1]) == 8
    assert best_person_box(points, boxes) == 1
    assert best_person_box(points[:7], boxes) is None
