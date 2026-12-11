"""Sample actual video frames to assess detection, tracking and ReID."""
from pathlib import Path
from collections import Counter
import cv2
import numpy as np
from ai_engine.local_tracker import LocalTracker
from ai_engine.appearance_extractor import AppearanceExtractor, crop_from_bbox

extractor = AppearanceExtractor()
features = {}
for index in (1, 2, 3):
    camera = f'CAM_0{index}'
    capture = cv2.VideoCapture(str(Path('sample-videos') / f'cam{index}-new.mp4'))
    tracker = LocalTracker(camera, confidence_threshold=.25)
    counts = Counter()
    vectors = []
    frame_number = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame_number % 15 == 0:
            tracks = tracker.track(frame, inference_size=320)
            for track in tracks:
                counts[track.local_track_id] += 1
                if track.confidence >= .6 and frame_number % 60 == 0:
                    embedding = extractor.extract(crop_from_bbox(frame, track.bbox_xyxy))
                    if embedding is not None:
                        vectors.append((frame_number, track.local_track_id, embedding))
        frame_number += 1
    capture.release()
    features[camera] = vectors
    print(camera, 'frames', frame_number, 'sampled track observations', dict(counts), 'appearance samples', len(vectors), flush=True)

for a, b in [('CAM_01', 'CAM_02'), ('CAM_01', 'CAM_03'), ('CAM_02', 'CAM_03')]:
    pairs = [(float(np.dot(x[2], y[2])), x[:2], y[:2]) for x in features[a] for y in features[b]]
    print(a, b, 'best appearance candidates', sorted(pairs, reverse=True)[:3], flush=True)
