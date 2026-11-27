"""Run hand-raise detection on a folder of images with MediaPipe and write boxes to CSV.

Pipeline per image: BlazePose landmarks -> hand-above-mouth rule (rules.py) -> match each raised pose
to an EfficientDet person box -> non-maximum suppression -> CSV row and an annotated image.
"""

import argparse
import logging
import os
from typing import List, Tuple

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from hand_raise.rules import (LABELS, Box, Landmark, best_person_box, classify_pose, pixel_points,
                              pose_box)

LOGGER = logging.getLogger("detect")
MAX_POSES = 99
POSE_MIN_CONFIDENCE = 0.5
PERSON_MIN_SCORE = 0.5
NMS_SCORE_THRESHOLD = 0.5
NMS_IOU_THRESHOLD = 0.4
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp")
BOX_COLOR = (0, 255, 0)
COLUMNS = ["ImageID", "LabelName", "XMin", "XMax", "YMin", "YMax"]


def build_models(pose_model: str, det_model: str) -> Tuple[vision.PoseLandmarker, vision.ObjectDetector]:
    """Create the MediaPipe pose landmarker and the person detector."""
    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=pose_model),
        num_poses=MAX_POSES, min_pose_detection_confidence=POSE_MIN_CONFIDENCE))
    person = vision.ObjectDetector.create_from_options(vision.ObjectDetectorOptions(
        base_options=mp_python.BaseOptions(model_asset_path=det_model),
        score_threshold=PERSON_MIN_SCORE, category_allowlist=["person"]))
    return pose, person


def detect_image(image: mp.Image, pose: vision.PoseLandmarker,
                 person: vision.ObjectDetector) -> List[Tuple[int, Box]]:
    """Return (label_id, box) for every person with a raised hand in one image."""
    height, width = image.height, image.width
    candidates = []
    for raw in pose.detect(image).pose_landmarks:
        landmarks = [Landmark(lm.x, lm.y, lm.presence) for lm in raw]
        label_id = classify_pose(landmarks)
        points = pixel_points(landmarks, width, height)
        if label_id is not None and points:
            candidates.append((label_id, points))
    if not candidates:
        return []
    person_boxes = [(d.bounding_box.origin_x, d.bounding_box.origin_y, d.bounding_box.width,
                     d.bounding_box.height) for d in person.detect(image).detections]
    results = []
    for label_id, points in candidates:
        idx = best_person_box(points, person_boxes)
        results.append((label_id, person_boxes[idx] if idx is not None else pose_box(points)))
    keep = cv2.dnn.NMSBoxes([list(box) for _, box in results], [1.0] * len(results),
                            NMS_SCORE_THRESHOLD, NMS_IOU_THRESHOLD)
    return [results[i] for i in np.array(keep).flatten()]


def draw(image_rgb: np.ndarray, detections: List[Tuple[int, Box]]) -> np.ndarray:
    """Draw labelled boxes on a copy of the image (returns BGR for cv2.imwrite)."""
    code = cv2.COLOR_RGBA2BGR if image_rgb.shape[-1] == 4 else cv2.COLOR_RGB2BGR
    canvas = cv2.cvtColor(image_rgb, code)
    for label_id, (x, y, w, h) in detections:
        cv2.rectangle(canvas, (x, y), (x + w, y + h), BOX_COLOR, 2)
        cv2.putText(canvas, LABELS[label_id], (x + 5, y + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, BOX_COLOR, 2)
    return canvas


def run(input_dir: str, output_dir: str, pose_model: str, det_model: str) -> pd.DataFrame:
    """Process every image in input_dir; save annotated images and return all detections."""
    pose, person = build_models(pose_model, det_model)
    os.makedirs(os.path.join(output_dir, "visualization"), exist_ok=True)
    rows = []
    names = sorted(n for n in os.listdir(input_dir) if n.lower().endswith(IMAGE_SUFFIXES))
    for name in names:
        image = mp.Image.create_from_file(os.path.join(input_dir, name))
        detections = detect_image(image, pose, person)
        for label_id, (x, y, w, h) in detections:
            rows.append([name, LABELS[label_id], x, x + w, y, y + h])
        cv2.imwrite(os.path.join(output_dir, "visualization", name), draw(image.numpy_view(), detections))
    LOGGER.info("processed %d images, %d detections", len(names), len(rows))
    return pd.DataFrame(rows, columns=COLUMNS)


def main() -> None:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--input", required=True, help="folder of images")
    parser.add_argument("-o", "--output", required=True, help="output folder")
    parser.add_argument("--pose_model", required=True, help="pose_landmarker_heavy.task")
    parser.add_argument("--det_model", required=True, help="efficientdet_lite0.tflite")
    args = parser.parse_args()
    frame = run(args.input, args.output, args.pose_model, args.det_model)
    frame.to_csv(os.path.join(args.output, "result.csv"), index=False)


if __name__ == "__main__":
    main()
