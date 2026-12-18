"""Read CITIC calibration data without treating unvalidated geometry as ground truth."""
import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class CiticCalibration:
    name: str
    width: int
    height: int
    position: tuple[float, ...]
    visibility_polygon: tuple[tuple[float, float], ...]
    homography: np.ndarray | None
    calibration_kind: str
    validated: bool = False

    def project_candidate(self, image_xy):
        """Apply source homography as a candidate image-to-map transform, not validated geometry."""
        if self.homography is None:
            return None
        x, y = map(float, image_xy)
        if not np.isfinite([x, y]).all() or not (0 <= x < self.width and 0 <= y < self.height):
            return None
        result = self.homography @ np.array([x, y, 1.0])
        if not np.isfinite(result).all() or abs(result[2]) < 1e-9:
            return None
        return float(result[0] / result[2]), float(result[1] / result[2])


def load_node(path: str | Path) -> CiticCalibration:
    raw = json.loads(Path(path).read_text(encoding='utf-8'))
    cal = raw['calibration']
    matrix = None
    if 'homography' in cal:
        matrix = np.asarray(cal['homography'], dtype=float)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) != 3:
            raise ValueError('invalid homography')
        kind = 'provided_homography_direction_unverified'
    else:
        kind = 'intrinsics_extrinsics_convention_unverified'
    width, height = int(raw['image']['width']), int(raw['image']['height'])
    if width <= 0 or height <= 0:
        raise ValueError('invalid calibration image dimensions')
    return CiticCalibration(raw['name'], width, height, tuple(raw['position']),
                            tuple(tuple(p) for p in raw.get('visibility_polygon', [])), matrix, kind)
