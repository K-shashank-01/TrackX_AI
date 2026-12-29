"""Read-only calibration summaries. Never export landmarks, frames or operator notes."""
from contextlib import nullcontext

import cv2
import numpy as np


def health(registry, camera_ids, frame_sizes):
    """Summarize configured slots, including cameras absent from the import.

    Import already enforces nonzero geometry and finite, invertible matrices
    consistent with the supplied training pairs. Warnings are advisory.
    """
    with registry.lock if registry is not None else nullcontext():
        floor = registry.floor if registry is not None else None
        ids = tuple(camera_ids) or (floor.statuses if floor else ())
        return {
            "loaded": floor is not None,
            "geometry": "valid" if floor else "missing",
            "cameras": {key: _camera(registry, floor, key, frame_sizes.get(key)) for key in ids},
        }


def _camera(registry, floor, key, size):
    result = dict(status="missing", reason="Import a calibration for this camera.",
                  points=0, validation_points=0, p95_m=None, coverage_pct=None)
    calibration = floor.calibrations.get(key) if floor else None
    if calibration is None:
        return result

    result["points"] = len(registry.training[key])
    width, height = calibration.source_size
    polygon = np.asarray(calibration.ground_polygon, dtype=np.float32)
    warnings = []
    if np.any(polygon < 0) or np.any(polygon > [width, height]):
        warnings.append("Redraw the coverage polygon inside the camera frame.")
    else:
        # The footprint is in image pixels. It is not the building's covered area.
        area = cv2.contourArea(polygon)
        result["coverage_pct"] = round(100 * area / (width * height), 2)
    if size and min(size) > 0 and abs(size[0] * height / (size[1] * width) - 1) > .01:
        warnings.append("Frame aspect ratio changed. Calibrate the current camera view.")

    if floor.statuses.get(key) == "revalidate after reconnect":
        warnings.append("Camera reconnected. Revalidate the mounted view.")
    elif calibration.validated and key in registry.error_m:
        evidence = registry.error_m[key]
        result.update(status="validated", validation_points=evidence["points"],
                      p95_m=evidence["p95"], reason="Matrix and independent points checked.")
    else:
        count, error = registry.validation_checks.get(key, (0, None))
        result.update(status="unverified", validation_points=count, p95_m=error,
                      reason="Add two independent validation pairs inside the coverage polygon.")
        issue = registry.validation_warnings.get(key, "")
        if issue:
            if error is not None:
                warnings.append("Validation error exceeds 0.5 m. Check the landmarks and matrix.")
            elif "counts differ" in issue:
                warnings.append("Complete all independent validation pairs.")
            elif "differ from calibration" in issue:
                warnings.append("Use independent landmarks outside the training set.")
            else:
                warnings.append("Check two distinct validation pairs inside the coverage polygon.")
    if warnings:
        result.update(status="warning", reason=" ".join(warnings))
    return result
