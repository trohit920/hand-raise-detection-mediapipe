"""Score hand-raise detections against ground truth: precision, recall, F1 and mean IoU.

Both inputs are CSV files with columns ImageID, LabelName, XMin, XMax, YMin, YMax (pixels).
Matching is one-to-one per image: each detection is matched to the unmatched ground-truth box with
the same label and the highest IoU, if that IoU is at least the threshold.
"""

import argparse
import logging
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import pandas as pd

LOGGER = logging.getLogger("evaluate")
IOU_THRESHOLD = 0.5
COLUMNS = ["ImageID", "LabelName", "XMin", "XMax", "YMin", "YMax"]

Corners = Tuple[float, float, float, float]  # x1, y1, x2, y2


@dataclass
class Scores:
    """Detection counts and the metrics derived from them."""

    tp: int
    fp: int
    fn: int
    matched_ious: List[float]

    @property
    def precision(self) -> float:
        """TP / (TP + FP); 0 when there are no detections."""
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        """TP / (TP + FN); 0 when there is no ground truth."""
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        """Harmonic mean of precision and recall."""
        total = self.precision + self.recall
        return 2 * self.precision * self.recall / total if total else 0.0

    @property
    def mean_iou(self) -> float:
        """Mean IoU over matched pairs; 0 when nothing matched."""
        return sum(self.matched_ious) / len(self.matched_ious) if self.matched_ious else 0.0


def iou(box_a: Corners, box_b: Corners) -> float:
    """Intersection over union of two corner-format boxes."""
    inter_w = max(0.0, min(box_a[2], box_b[2]) - max(box_a[0], box_b[0]))
    inter_h = max(0.0, min(box_a[3], box_b[3]) - max(box_a[1], box_b[1]))
    inter = inter_w * inter_h
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def match_image(dets: Sequence[Tuple[str, Corners]], gts: Sequence[Tuple[str, Corners]],
                threshold: float = IOU_THRESHOLD) -> Scores:
    """Greedy one-to-one matching of detections to ground truth for one image."""
    used = set()
    ious = []
    for det_label, det_box in dets:
        best_idx, best_iou = None, threshold
        for idx, (gt_label, gt_box) in enumerate(gts):
            score = iou(det_box, gt_box)
            if idx not in used and gt_label == det_label and score >= best_iou:
                best_idx, best_iou = idx, score
        if best_idx is not None:
            used.add(best_idx)
            ious.append(best_iou)
    tp = len(ious)
    return Scores(tp=tp, fp=len(dets) - tp, fn=len(gts) - tp, matched_ious=ious)


def _rows_by_image(frame: pd.DataFrame) -> Dict[str, List[Tuple[str, Corners]]]:
    """Group CSV rows into {image: [(label, (x1, y1, x2, y2)), ...]}."""
    grouped: Dict[str, List[Tuple[str, Corners]]] = {}
    for row in frame.itertuples(index=False):
        box = (float(row.XMin), float(row.YMin), float(row.XMax), float(row.YMax))
        grouped.setdefault(row.ImageID, []).append((row.LabelName, box))
    return grouped


def evaluate(detections: pd.DataFrame, ground_truth: pd.DataFrame,
             threshold: float = IOU_THRESHOLD) -> Scores:
    """Score all images; images present in only one of the two tables count as FP or FN."""
    dets, gts = _rows_by_image(detections), _rows_by_image(ground_truth)
    total = Scores(tp=0, fp=0, fn=0, matched_ious=[])
    for image in sorted(set(dets) | set(gts)):
        scores = match_image(dets.get(image, []), gts.get(image, []), threshold)
        total.tp += scores.tp
        total.fp += scores.fp
        total.fn += scores.fn
        total.matched_ious.extend(scores.matched_ious)
    return total


def main() -> None:
    """CLI: evaluate a detection CSV against a ground-truth CSV."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred", required=True, help="detections CSV written by detect.py")
    parser.add_argument("--gt", required=True, help="ground-truth CSV")
    parser.add_argument("--iou", type=float, default=IOU_THRESHOLD, help="IoU threshold for a match")
    args = parser.parse_args()
    scores = evaluate(pd.read_csv(args.pred, usecols=COLUMNS), pd.read_csv(args.gt, usecols=COLUMNS), args.iou)
    LOGGER.info("TP=%d FP=%d FN=%d", scores.tp, scores.fp, scores.fn)
    LOGGER.info("precision=%.4f recall=%.4f F1=%.4f meanIoU=%.4f",
                scores.precision, scores.recall, scores.f1, scores.mean_iou)


if __name__ == "__main__":
    main()
