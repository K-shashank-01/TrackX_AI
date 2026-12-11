"""Evaluate appearance similarities between tracks in the recorded clips."""
import json
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
from ai_engine.appearance_extractor import AppearanceExtractor, crop_from_bbox

analysis = json.loads(Path("sample-videos/three-camera-analysis-new-cam1.json").read_text())
extractor = AppearanceExtractor()
features = defaultdict(list)
for index in range(1, 4):
    camera = f"CAM_0{index}"
    data = analysis["cameras"][camera]
    capture = cv2.VideoCapture(f"sample-videos/cam{index}-new.mp4")
    for sample in data["samples"]:
        frame_id = round(sample["time"] * data["fps"])
        if frame_id % 12 or sample["confidence"] < .55:
            continue
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
        ok, frame = capture.read()
        if ok:
            vector = extractor.extract(crop_from_bbox(frame, tuple(sample["bbox"])))
            if vector is not None:
                features[(camera, sample["local_track_id"])].append(vector)
    capture.release()
    print(camera, [(key, len(value)) for key, value in features.items() if key[0] == camera], flush=True)
for a, b in [("CAM_01", "CAM_02"), ("CAM_01", "CAM_03"), ("CAM_02", "CAM_03")]:
    for left in [key for key in features if key[0] == a]:
        for right in [key for key in features if key[0] == b]:
            scores = np.array([float(np.dot(x, y)) for x in features[left] for y in features[right]])
            print(left, right, "max", round(float(scores.max()), 3), "median", round(float(np.median(scores)), 3), "p90", round(float(np.quantile(scores, .9)), 3), flush=True)
