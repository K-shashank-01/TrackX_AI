"""Quality checks for appearance features; never filters tracking detections."""
from dataclasses import dataclass
from math import isfinite

import cv2
import numpy as np


@dataclass(frozen=True)
class QualityConfig:
    min_confidence: float = .70
    max_overlap_iou: float = .15
    max_occluded_fraction: float = .20
    min_crop_height: int = 100
    min_crop_width: int = 25
    min_blur_variance: float = 40.0
    min_association_confidence: float = .70
    boundary_margin: int = 0


@dataclass(frozen=True)
class QualityResult:
    accepted: bool
    reasons: tuple[str, ...]
    max_iou: float
    max_intersection_over_person: float
    blur_variance: float | None


def _intersection(a, b):
    return max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))


def evaluate_embedding_quality(frame, box, confidence, other_boxes=(), *, association_confidence=None, suspicious_switch=False, config=QualityConfig()):
    """Return rejection reasons. Overlap is a proxy, not an actual occlusion measurement."""
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3 or not frame.size or frame.dtype != np.uint8:
        raise ValueError('frame must be a nonempty uint8 BGR image')
    try:
        coords = tuple(float(x) for x in box)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('box must contain four finite coordinates') from exc
    if len(coords) != 4 or not all(isfinite(x) for x in coords):
        raise ValueError('box must contain four finite coordinates')
    x1, y1, x2, y2 = coords
    if x2 <= x1 or y2 <= y1:
        raise ValueError('box must have positive area')
    if not isinstance(confidence, (int, float)) or not isfinite(confidence) or not 0 <= confidence <= 1:
        raise ValueError('confidence must be finite and between zero and one')
    if association_confidence is not None and (not isinstance(association_confidence, (int, float)) or not isfinite(association_confidence) or not 0 <= association_confidence <= 1):
        raise ValueError('association confidence must be finite and between zero and one')
    height, width = frame.shape[:2]
    reasons = []
    if confidence < config.min_confidence:
        reasons.append('low_detection_confidence')
    if x1 <= config.boundary_margin or y1 <= config.boundary_margin or x2 >= width - config.boundary_margin or y2 >= height - config.boundary_margin:
        reasons.append('image_boundary')
    if x2 - x1 < config.min_crop_width or y2 - y1 < config.min_crop_height:
        reasons.append('crop_too_small')
    if association_confidence is not None and association_confidence < config.min_association_confidence:
        reasons.append('low_association_confidence')
    if suspicious_switch:
        reasons.append('possible_id_switch')
    area = (x2 - x1) * (y2 - y1)
    max_iou = max_ioa = 0.0
    for other in other_boxes:
        try:
            b = tuple(float(x) for x in other)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError('other boxes must have four finite coordinates') from exc
        if len(b) != 4 or not all(isfinite(x) for x in b) or b[2] <= b[0] or b[3] <= b[1]:
            raise ValueError('other boxes must have four finite coordinates and positive area')
        overlap = _intersection(coords, b)
        other_area = (b[2] - b[0]) * (b[3] - b[1])
        max_iou = max(max_iou, overlap / (area + other_area - overlap))
        max_ioa = max(max_ioa, overlap / area)
    if max_iou > config.max_overlap_iou:
        reasons.append('overlap_iou')
    if max_ioa > config.max_occluded_fraction:
        reasons.append('overlap_person_fraction')
    left, top = max(0, int(np.floor(x1))), max(0, int(np.floor(y1)))
    right, bottom = min(width, int(np.ceil(x2))), min(height, int(np.ceil(y2)))
    crop = frame[top:bottom, left:right]
    blur = float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()) if crop.size else None
    if blur is None or blur < config.min_blur_variance:
        reasons.append('blurred_or_empty_crop')
    return QualityResult(not reasons, tuple(reasons), max_iou, max_ioa, blur)
