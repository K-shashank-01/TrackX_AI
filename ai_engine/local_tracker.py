from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from ultralytics import YOLO

from ai_engine.detector import BoundingBox


DEFAULT_TRACKER_CONFIG = Path(__file__).parent / "config" / "bytetrack.yaml"
DEFAULT_BOTSORT_REID_CONFIG = Path(__file__).parent / "config" / "botsort_reid.yaml"
TrackerType = Literal["bytetrack", "botsort"]
DEFAULT_TRACKER_CONFIGS = {
    "bytetrack": DEFAULT_TRACKER_CONFIG,
    "botsort": DEFAULT_BOTSORT_REID_CONFIG,
}


@dataclass(frozen=True)
class Track:
    local_track_id: int
    bbox_xyxy: BoundingBox
    confidence: float


class LocalTracker:
    def __init__(
        self,
        camera_id: str,
        model_path: str = "yolo11n.pt",
        confidence_threshold: float = 0.1,
        tracker_config: str | Path | None = None,
        tracker_type: TrackerType = "botsort",
        device: str | None = None,
    ) -> None:
        if not camera_id.strip():
            raise ValueError("camera_id must not be empty")
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0.0 and 1.0")
        if tracker_type not in DEFAULT_TRACKER_CONFIGS:
            raise ValueError(f"Unsupported tracker_type: {tracker_type}")

        self.camera_id = camera_id
        self.confidence_threshold = confidence_threshold
        self.tracker_type = tracker_type
        self.device = device
        self.tracker_config = (
            tracker_config
            if tracker_config is not None
            else DEFAULT_TRACKER_CONFIGS[tracker_type]
        )
        self.model = YOLO(model_path)

    def track(
        self,
        frame: np.ndarray,
        inference_size: int = 640,
    ) -> list[Track]:
        if not isinstance(frame, np.ndarray):
            raise TypeError("frame must be a NumPy image")
        if (
            frame.ndim != 3
            or frame.shape[2] != 3
            or frame.shape[0] == 0
            or frame.shape[1] == 0
        ):
            raise ValueError("frame must be a non-empty BGR image with three channels")
        if (
            isinstance(inference_size, bool)
            or not isinstance(inference_size, int)
            or inference_size < 1
        ):
            raise ValueError("inference_size must be a positive integer")

        results = self.model.track(
            source=frame,
            persist=True,
            tracker=self.tracker_config,
            device=self.device,
            classes=[0],
            conf=self.confidence_threshold,
            imgsz=inference_size,
            verbose=False,
        )
        if not results or results[0].boxes is None:
            return []

        boxes = results[0].boxes
        if boxes.id is None:
            return []

        track_ids = boxes.id.int().cpu().tolist()
        class_ids = boxes.cls.int().cpu().tolist()
        coordinates = boxes.xyxy.cpu().tolist()
        confidences = boxes.conf.cpu().tolist()

        tracks = []
        for track_id, class_id, bbox, confidence in zip(
            track_ids, class_ids, coordinates, confidences
        ):
            if class_id != 0:
                continue
            bbox_xyxy: BoundingBox = (
                float(bbox[0]),
                float(bbox[1]),
                float(bbox[2]),
                float(bbox[3]),
            )
            tracks.append(
                Track(
                    local_track_id=int(track_id),
                    bbox_xyxy=bbox_xyxy,
                    confidence=float(confidence),
                )
            )
        return tracks
