"""Validate measured, held-out ground landmarks in metres.

This does not fit or save a calibration. Inputs must use the original image
dimensions and the same metric floor coordinates as the supplied homography.
"""

import math
from statistics import median


def fit_metric_calibration(image_size, fit_points, held_out_points, bounds_m, max_median_error_m=0.30):
    """Fit a ground-plane homography and accept it only after held-out checks.

    Landmark pairs use image_xy and floor_xy_m. Callers supply measured data;
    this function does not persist or install the resulting calibration.
    """
    import cv2
    import numpy as np

    if len(fit_points) < 4:
        raise ValueError("at least four fitting points are required")
    if not held_out_points:
        raise ValueError("independent held-out points are required")
    source = np.asarray([p["image_xy"] for p in fit_points], dtype=np.float64)
    destination = np.asarray([p["floor_xy_m"] for p in fit_points], dtype=np.float64)
    if source.shape != (len(fit_points), 2) or destination.shape != source.shape or not np.isfinite(source).all() or not np.isfinite(destination).all():
        raise ValueError("fitting coordinates must be finite pairs")
    if len(image_size) != 2 or any(type(n) is not int or n <= 0 for n in image_size):
        raise ValueError("image_size must contain positive integer dimensions")
    if np.any(source < 0) or np.any(source[:, 0] >= image_size[0]) or np.any(source[:, 1] >= image_size[1]):
        raise ValueError("fitting landmark is outside the original image")
    if any(tuple(p["image_xy"]) in {tuple(q) for q in source} for p in held_out_points):
        raise ValueError("held-out image landmarks must differ from fitting landmarks")
    if np.linalg.matrix_rank(source - source.mean(axis=0)) < 2 or np.linalg.matrix_rank(destination - destination.mean(axis=0)) < 2:
        raise ValueError("landmarks must not be collinear")
    if len(bounds_m) != 4 or not all(math.isfinite(v) for v in bounds_m) or bounds_m[0] >= bounds_m[2] or bounds_m[1] >= bounds_m[3]:
        raise ValueError("invalid metric bounds")
    matrix, _ = cv2.findHomography(source, destination, 0)
    if matrix is None or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-12:
        raise ValueError("degenerate homography")
    report = validate_held_out(matrix.tolist(), image_size, held_out_points, max_median_error_m)
    if not report["accepted"]:
        raise ValueError("held-out median error exceeds the target")
    return {"image_size": image_size, "fit_points": fit_points, "held_out_points": held_out_points,
            "homography": matrix.tolist(), "bounds_m": bounds_m, "validation": report}


def validate_held_out(matrix, image_size, points, max_median_error_m=0.30):
    """Return measured errors and acceptance for independent landmark pairs.

    Each point is a mapping with image_xy (pixels) and floor_xy_m (metres).
    The caller must keep these points separate from the fitting landmarks.
    """
    if len(image_size) != 2 or any(not isinstance(v, int) or isinstance(v, bool) or v <= 0 for v in image_size):
        raise ValueError("image_size must contain positive integer width and height")
    if len(matrix) != 3 or any(len(row) != 3 for row in matrix):
        raise ValueError("homography must be a 3 by 3 matrix")
    if not all(math.isfinite(v) for row in matrix for v in row):
        raise ValueError("homography must contain finite values")
    if not math.isfinite(max_median_error_m) or max_median_error_m <= 0:
        raise ValueError("max_median_error_m must be positive and finite")
    if not points:
        raise ValueError("at least one independent validation point is required")

    errors = []
    for point in points:
        image_xy, floor_xy = point["image_xy"], point["floor_xy_m"]
        if len(image_xy) != 2 or len(floor_xy) != 2 or not all(
            math.isfinite(v) for v in (*image_xy, *floor_xy)
        ):
            raise ValueError("landmark coordinates must be finite pairs")
        x, y = image_xy
        if not (0 <= x < image_size[0] and 0 <= y < image_size[1]):
            raise ValueError("validation landmark is outside the original image")
        denominator = matrix[2][0] * x + matrix[2][1] * y + matrix[2][2]
        if abs(denominator) < 1e-12:
            raise ValueError("homography maps a validation landmark to infinity")
        mapped_x = (matrix[0][0] * x + matrix[0][1] * y + matrix[0][2]) / denominator
        mapped_y = (matrix[1][0] * x + matrix[1][1] * y + matrix[1][2]) / denominator
        error = math.hypot(mapped_x - floor_xy[0], mapped_y - floor_xy[1])
        if not math.isfinite(error):
            raise ValueError("homography produces a non-finite result")
        errors.append(error)

    median_error = median(errors)
    return {"point_count": len(errors), "errors_m": errors,
            "median_error_m": median_error, "max_error_m": max(errors),
            "max_median_error_m": max_median_error_m,
            "accepted": median_error <= max_median_error_m}
