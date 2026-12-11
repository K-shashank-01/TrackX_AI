"""Prepare sampled real detections and appearance candidates for recorded playback."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from ai_engine.appearance_extractor import AppearanceExtractor, crop_from_bbox
from ai_engine.local_tracker import LocalTracker


def analyze(paths, interval=6, embedding_interval=12):
    extractor = AppearanceExtractor()
    cameras = {}
    features = defaultdict(list)
    for camera_id, path in paths.items():
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise ValueError(f"Cannot open {path}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid frame rate for {path}")
        tracker = LocalTracker(camera_id, confidence_threshold=0.25)
        samples = []
        frame_id = 0
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if frame_id % interval == 0:
                    tracks = tracker.track(frame, inference_size=320)
                    for track in tracks:
                        samples.append({"time": frame_id / fps, "local_track_id": track.local_track_id,
                                        "bbox": list(track.bbox_xyxy), "confidence": track.confidence})
                        if frame_id % embedding_interval == 0 and track.confidence >= 0.6:
                            vector = extractor.extract(crop_from_bbox(frame, track.bbox_xyxy))
                            if vector is not None:
                                features[(camera_id, track.local_track_id)].append(vector)
                frame_id += 1
        finally:
            capture.release()
        cameras[camera_id] = {"fps": fps, "width": width, "height": height, "samples": samples}
        print(f"{camera_id}: {frame_id} frames, {len(samples)} sampled observations", flush=True)

    candidates = []
    keys = list(features)
    for index, left in enumerate(keys):
        for right in keys[index + 1:]:
            if left[0] == right[0]:
                continue
            scores = [float(np.dot(a, b)) for a in features[left] for b in features[right]]
            if scores and max(scores) >= .7:
                # A single flattering crop is not enough to make an automatic match.
                score_p90 = float(np.quantile(scores, .9))
                candidates.append({"source_camera_id": left[0], "source_local_track_id": left[1],
                                   "target_camera_id": right[0], "target_local_track_id": right[1],
                                   "similarity": max(scores), "similarity_p90": score_p90,
                                   "source_samples": len(features[left]), "target_samples": len(features[right]),
                                   "auto_eligible": len(features[left]) >= 3 and len(features[right]) >= 3 and score_p90 >= .65})
    candidates.sort(key=lambda candidate: candidate["similarity"], reverse=True)
    return {"interval": interval, "cameras": cameras, "candidates": candidates}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    result = analyze({f"CAM_0{i}": Path("sample-videos") / f"cam{i}-new.mp4" for i in range(1, 4)})
    with output.open("x", encoding="utf-8") as file:
        json.dump(result, file)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
