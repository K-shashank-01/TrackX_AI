"""Independent camera streams; unknown clocks never become fake global timestamps."""
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator
import cv2
import numpy as np
from ai_engine.camera_clock import CameraClock


@dataclass(frozen=True)
class FrameObservation:
    camera_id: str
    frame_index: int
    camera_time_s: float
    global_time_s: float | None
    time_uncertainty_s: float | None
    duplicate: bool
    image: np.ndarray


def iter_camera_frames(path: str | Path, clock: CameraClock) -> Iterator[FrameObservation]:
    """Decode in source order; timestamps use constant reported FPS, not inferred sync."""
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f'cannot open camera video: {path}')
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError('video FPS must be positive and finite')
        index = 0
        previous = None
        while True:
            ok, image = cap.read()
            if not ok:
                break
            camera_time = index / fps
            converted = clock.to_global(camera_time)
            duplicate = previous is not None and np.array_equal(previous, image)
            yield FrameObservation(clock.camera_id, index, camera_time,
                                   converted[0] if converted is not None else None,
                                   converted[1] if converted is not None else None,
                                   duplicate, image)
            previous = image.copy()
            index += 1
    finally:
        cap.release()
