"""Evaluate the user's proposed calibration points without saving them."""
import json
from pathlib import Path
import cv2
import numpy as np

POINTS = {
    "CAM_01": [[363, 470, 214, 474], [471, 465, 309, 466], [364, 423, 228, 291], [458, 405, 350, 293]],
    "CAM_02": [[284, 287, 418, 284], [350, 198, 680, 273], [566, 442, 392, 473], [545, 299, 666, 476]],
    "CAM_03": [[263, 478, 948, 475], [573, 478, 1055, 289], [526, 278, 300, 284], [413, 292, 556, 477]],
}


def main():
    analysis = json.loads(Path("sample-videos/three-camera-analysis.json").read_text())
    for camera, points in POINTS.items():
        values = np.asarray(points, dtype=np.float32)
        src = np.ascontiguousarray(values[:, :2])
        dst = np.ascontiguousarray(values[:, 2:] / np.array([1310, 740], dtype=np.float32) * 1000)
        matrix, _ = cv2.findHomography(src, dst)
        src_hull = cv2.convexHull(src, returnPoints=False).flatten().tolist()
        dst_hull = cv2.convexHull(dst, returnPoints=False).flatten().tolist()
        samples = analysis["cameras"][camera]["samples"]
        valid = [sample for sample in samples if cv2.pointPolygonTest(cv2.convexHull(src), ((sample["bbox"][0] + sample["bbox"][2]) / 2, sample["bbox"][3]), False) >= 0]
        print(camera, "source hull", src_hull, "map hull", dst_hull, "inside", len(valid), "/", len(samples), "matrix", None if matrix is None else matrix.tolist())


if __name__ == "__main__":
    main()
