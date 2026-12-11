"""Check provisional correspondences against the sampled observations."""
import json
from pathlib import Path
import cv2
import numpy as np

POINTS = {
    "CAM_01": ([(375, 464), (463, 458), (371, 420), (451, 407)], [(219, 457), (299, 457), (219, 273), (299, 273)]),
    "CAM_02": ([(181, 380), (351, 198), (571, 438), (555, 304)], [(319, 273), (680, 273), (439, 478), (564, 478)]),
    "CAM_03": ([(263, 479), (291, 437), (572, 476), (562, 434)], [(1220, 478), (1141, 478), (1220, 273), (1141, 273)]),
}

analysis = json.loads(Path("sample-videos/three-camera-analysis.json").read_text())
for camera, (source, destination) in POINTS.items():
    src = np.array(source, dtype=np.float32)
    dst = np.array(destination, dtype=np.float32) / [1310, 740] * 1000
    matrix, _ = cv2.findHomography(src, dst)
    print(camera, "matrix", matrix)
    samples = analysis["cameras"][camera]["samples"]
    projected = []
    for sample in samples:
        x1, _, x2, y2 = sample["bbox"]
        xy = cv2.perspectiveTransform(np.array([[[((x1+x2)/2), y2]]], np.float32), matrix)[0][0]
        projected.append(xy)
    valid = [p for p in projected if np.isfinite(p).all() and 0 <= p[0] <= 1000 and 0 <= p[1] <= 1000]
    hull = cv2.convexHull(src)
    inside = sum(cv2.pointPolygonTest(hull, ((s["bbox"][0] + s["bbox"][2]) / 2, s["bbox"][3]), False) >= 0 for s in samples)
    print("in map", len(valid), "/", len(projected), "ranges", (np.min(projected, axis=0), np.max(projected, axis=0)))
    print("ground points inside calibration hull", inside, "/", len(samples))
    print("source hull indices", cv2.convexHull(src, returnPoints=False).flatten(), "map hull indices", cv2.convexHull(dst.astype(np.float32), returnPoints=False).flatten())
