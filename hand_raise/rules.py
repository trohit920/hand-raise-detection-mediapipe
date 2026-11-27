"""Pure geometry rules for hand-raise detection on MediaPipe pose landmarks.

A person counts as raising a hand when a hand landmark (pinky, index or thumb tip) is higher in the
image than the mouth. Coordinates follow MediaPipe: normalised to [0, 1], y grows downward.
"""

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

# MediaPipe BlazePose landmark indices (33-point model).
MOUTH_LEFT = 9
MOUTH_RIGHT = 10
LEFT_HAND = (17, 19, 21)    # left pinky, left index, left thumb
RIGHT_HAND = (18, 20, 22)   # right pinky, right index, right thumb
HAND_LANDMARKS = LEFT_HAND + RIGHT_HAND

MIN_PRESENCE = 0.2          # landmarks below this presence score are ignored
BOX_MARGIN = 0.1            # pose box is grown by 10% of its size on the left and top
BOX_SCALE = 1.2             # and to 120% of its size in total
MIN_POINTS_IN_BOX = 8       # landmarks that must fall inside a person box to accept it

LABELS = ("1-hand", "2-hands")
ONE_HAND, TWO_HANDS = 0, 1

Box = Tuple[int, int, int, int]  # x, y, width, height in pixels


@dataclass(frozen=True)
class Landmark:
    """One pose landmark in normalised image coordinates."""

    x: float
    y: float
    presence: float = 1.0


def is_usable(landmark: Landmark) -> bool:
    """True if the landmark is confidently present and inside the image."""
    inside = 0.0 <= landmark.x <= 1.0 and 0.0 <= landmark.y <= 1.0
    return inside and landmark.presence >= MIN_PRESENCE


def classify_pose(landmarks: Sequence[Landmark]) -> Optional[int]:
    """Return ONE_HAND or TWO_HANDS if a hand is above the mouth, otherwise None."""
    mouth_y = max(landmarks[MOUTH_LEFT].y, landmarks[MOUTH_RIGHT].y)  # lower mouth corner
    hand_ys = [landmarks[i].y for i in HAND_LANDMARKS if is_usable(landmarks[i])]
    if not hand_ys or min(hand_ys) > mouth_y:
        return None
    left_up = min(landmarks[i].y for i in LEFT_HAND) <= mouth_y
    right_up = min(landmarks[i].y for i in RIGHT_HAND) <= mouth_y
    return TWO_HANDS if left_up and right_up else ONE_HAND


def pixel_points(landmarks: Sequence[Landmark], width: int, height: int) -> List[Tuple[float, float]]:
    """Convert the usable landmarks of one pose to pixel coordinates."""
    return [(lm.x * width, lm.y * height) for lm in landmarks if is_usable(lm)]


def pose_box(points: Sequence[Tuple[float, float]]) -> Box:
    """Box around the pose landmarks, enlarged by BOX_SCALE (fallback when no person box matches)."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    box_w, box_h = max(xs) - min(xs), max(ys) - min(ys)
    x = max(1, int(min(xs) - BOX_MARGIN * box_w))
    y = max(1, int(min(ys) - BOX_MARGIN * box_h))
    return x, y, int(box_w * BOX_SCALE), int(box_h * BOX_SCALE)


def count_inside(points: Sequence[Tuple[float, float]], box: Box) -> int:
    """Number of points that fall inside the box (edges included)."""
    x, y, w, h = box
    return sum(1 for px, py in points if x <= px <= x + w and y <= py <= y + h)


def best_person_box(points: Sequence[Tuple[float, float]], boxes: Sequence[Box]) -> Optional[int]:
    """Index of the person box holding the most landmarks (at least MIN_POINTS_IN_BOX), else None."""
    best_idx, best_count = None, MIN_POINTS_IN_BOX - 1
    for idx, box in enumerate(boxes):
        inside = count_inside(points, box)
        if inside > best_count:
            best_idx, best_count = idx, inside
    return best_idx
