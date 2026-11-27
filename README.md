# Hand-Raise Detection with MediaPipe

Finds people who raise a hand in an image and labels each one `1-hand` or `2-hands`. It uses two pretrained MediaPipe models and a simple geometric rule, so no training is needed.

## How it works

```
image --> BlazePose (33 landmarks per person) --> rule: is a hand above the mouth?
                                                         |
                                     yes (1-hand / 2-hands) |
                                                         v
image --> EfficientDet-Lite0 (person boxes) ----> pick the person box that contains the pose
                                                         |
                                                         v
                                   non-maximum suppression --> CSV + annotated image
```

1. **Pose.** MediaPipe Pose Landmarker (BlazePose) returns 33 landmarks per person in normalised coordinates. Landmarks with a presence score below 0.2 or outside the image are ignored.
2. **Rule.** A person is a candidate when the highest hand landmark (pinky, index or thumb tip) is at or above the lower mouth corner. If both the left and the right hand reach that height, the label is `2-hands`, otherwise `1-hand`. See `hand_raise/rules.py`.
3. **Person box.** MediaPipe Object Detector (EfficientDet-Lite0, COCO) finds people. Each raised pose is assigned to the person box that contains the most of its landmarks (at least 8). If no box qualifies, the box around the landmarks, enlarged to 120%, is used instead.
4. **Clean-up.** Overlapping boxes from duplicated poses are removed with non-maximum suppression (IoU 0.4).
5. **Evaluation.** `hand_raise/evaluate.py` matches detections to ground truth one-to-one per image (same label and IoU >= 0.5) and reports precision, recall, F1 and mean IoU of the matched pairs.

Why this design: pose models already locate wrists and fingers reliably, so a rule on landmark heights is transparent and needs no labelled training data. The person detector gives a tighter, more stable box than the landmark extent.

## Setup

```bash
pip install -r requirements.txt
mkdir models
# download the two public MediaPipe models into models/:
#   pose_landmarker_heavy.task  (MediaPipe Pose Landmarker, "heavy" variant)
#   efficientdet_lite0.tflite   (MediaPipe Object Detector, EfficientDet-Lite0)
# links: https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker
#        https://ai.google.dev/edge/mediapipe/solutions/vision/object_detector
```

## Usage

```bash
# detect: writes output/result.csv and output/visualization/<image>
python -m hand_raise.detect -i path/to/images -o output \
    --pose_model models/pose_landmarker_heavy.task --det_model models/efficientdet_lite0.tflite

# evaluate against a ground-truth CSV with the same columns
python -m hand_raise.evaluate --pred output/result.csv --gt path/to/ground_truth.csv
```

CSV columns (pixel coordinates): `ImageID, LabelName, XMin, XMax, YMin, YMax`.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

The tests cover the hand-above-mouth rule, the box helpers, IoU and the matching logic. They use synthetic landmarks and boxes, so they need no images or models.

## Data

No images are included. The rule was developed and checked on about 200 images of people raising one or both hands, mixed with people who are not raising a hand. Those images came from stock-photo sites and existing datasets whose licences do not allow redistribution. To evaluate on your own data, label the people with a raised hand in the CSV format above.

Local origin (author's machine): the original experiment, its images and labels live in `rohit\Projects\Edge_and_CV_2022-24\Hand_face_fire\hand_ups`; the MediaPipe model files are in its `models\` folder. This repository is a cleaned rewrite of that code.

## Limitations

- The rule only compares heights in the image, so it can fire when a hand is near the face (for example drinking or phoning) and miss raised hands when the person is lying down or the camera is strongly tilted.
- If the mouth landmarks are badly estimated (back view, heavy occlusion), the result is unreliable.
- Accuracy depends on MediaPipe's pose quality for small or crowded people.

## Licences of dependencies

MediaPipe and its models are released by Google under Apache-2.0. OpenCV is Apache-2.0, NumPy is BSD-3-Clause, pandas is BSD-3-Clause.
