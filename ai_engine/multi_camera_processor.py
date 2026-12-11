"""Sequential processing for independent prerecorded camera videos."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import requests

from ai_engine.appearance_extractor import AppearanceExtractor
from ai_engine.local_tracker import TrackerType
from ai_engine.observation import normalize_timestamp_utc
from ai_engine.video_processor import CAMERA_IDS, ProcessingReport, VideoProcessor


@dataclass(frozen=True)
class CameraJob:
    camera_id: str
    input_video_path: str | Path
    output_video_path: str | Path
    observations_json_path: str | Path
    recording_start_timestamp_utc: str | None = None


class MultiCameraProcessor:
    def __init__(
        self,
        backend_url: str = "http://127.0.0.1:8000",
        recording_start_timestamp_utc: str | None = None,
        model_path: str = "yolo11n.pt",
        confidence_threshold: float = 0.25,
        tracker_type: TrackerType = "bytetrack",
        appearance_extractor: AppearanceExtractor | None = None,
        appearance_confidence_threshold: float = 0.6,
        appearance_interval_frames: int = 15,
    ) -> None:
        self.backend_url = backend_url
        self.recording_start_timestamp_utc = (
            normalize_timestamp_utc(recording_start_timestamp_utc)
            if recording_start_timestamp_utc is not None
            else None
        )
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.tracker_type = tracker_type
        self.appearance_extractor = appearance_extractor
        self.appearance_confidence_threshold = appearance_confidence_threshold
        self.appearance_interval_frames = appearance_interval_frames

    def process(self, jobs: Iterable[CameraJob]) -> dict[str, ProcessingReport]:
        jobs = tuple(jobs)
        prepared_jobs = self._validate_jobs(jobs)

        reports: dict[str, ProcessingReport] = {}
        for job, timestamp_utc in prepared_jobs:
            try:
                processor = VideoProcessor(
                    camera_id=job.camera_id,
                    model_path=self.model_path,
                    confidence_threshold=self.confidence_threshold,
                    tracker_type=self.tracker_type,
                    backend_url=self.backend_url,
                    recording_start_timestamp_utc=timestamp_utc,
                    appearance_extractor=self.appearance_extractor,
                    appearance_confidence_threshold=(
                        self.appearance_confidence_threshold
                    ),
                    appearance_interval_frames=self.appearance_interval_frames,
                )
                reports[job.camera_id] = processor.process_video(
                    job.input_video_path,
                    job.output_video_path,
                    job.observations_json_path,
                )
            except (
                OSError,
                RuntimeError,
                TypeError,
                ValueError,
                cv2.error,
                requests.RequestException,
            ) as error:
                reports[job.camera_id] = ProcessingReport(
                    camera_id=job.camera_id,
                    processing_status="failed",
                    frames_processed=0,
                    observations_generated=0,
                    processing_fps=0.0,
                    video_width=None,
                    video_height=None,
                    detections_found=0,
                    error=(
                        f"{type(error).__name__}: {error}; "
                        "partial processing metrics are unavailable"
                    ),
                )
        return reports

    def _validate_jobs(
        self, jobs: tuple[CameraJob, ...]
    ) -> list[tuple[CameraJob, str]]:
        camera_ids: set[str] = set()
        prepared_jobs: list[tuple[CameraJob, str]] = []
        input_paths: dict[str, str] = {}

        for job in jobs:
            if not isinstance(job, CameraJob):
                raise TypeError("jobs must contain CameraJob instances")
            if job.camera_id not in CAMERA_IDS:
                raise ValueError(
                    f"camera_id must be one of {', '.join(CAMERA_IDS)}"
                )
            if job.camera_id in camera_ids:
                raise ValueError(f"duplicate camera_id: {job.camera_id}")
            camera_ids.add(job.camera_id)

            recording_start = (
                job.recording_start_timestamp_utc
                if job.recording_start_timestamp_utc is not None
                else self.recording_start_timestamp_utc
            )
            if recording_start is None:
                raise ValueError(
                    f"camera {job.camera_id} needs a recording start timestamp; "
                    "processing time is not used for multi-camera jobs"
                )
            normalized_start = normalize_timestamp_utc(recording_start)
            prepared_jobs.append((job, normalized_start))
            input_paths[self._path_key(job.input_video_path)] = job.camera_id

        output_paths: dict[str, str] = {}
        for job, _ in prepared_jobs:
            for output_path in (
                job.output_video_path,
                job.observations_json_path,
            ):
                path_key = self._path_key(output_path)
                if path_key in output_paths:
                    raise ValueError(
                        f"output path conflict between cameras "
                        f"{output_paths[path_key]} and {job.camera_id}: {output_path}"
                    )
                if path_key in input_paths:
                    raise ValueError(
                        f"output path for camera {job.camera_id} conflicts with "
                        f"input path for camera {input_paths[path_key]}: {output_path}"
                    )
                output_paths[path_key] = job.camera_id
        return prepared_jobs

    @staticmethod
    def _path_key(path: str | Path) -> str:
        if not isinstance(path, (str, Path)) or not str(path).strip():
            raise ValueError("camera job paths must be non-empty strings or Paths")
        return os.path.normcase(str(Path(path).expanduser().resolve()))
