import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from math import isfinite
from pathlib import Path
from time import perf_counter
from typing import Literal

import cv2
import numpy as np

from ai_engine.appearance_extractor import AppearanceExtractor, crop_from_bbox
from ai_engine.embedding_quality import QualityConfig, evaluate_embedding_quality
from ai_engine.backend_client import BackendClient
from ai_engine.detector import Detection
from ai_engine.local_tracker import LocalTracker, Track, TrackerType
from ai_engine.observation import (
    Observation,
    normalize_timestamp_utc,
    observations_from_tracks,
)
from ai_engine.visualizer import draw_detections


CAMERA_IDS = ("CAM_01", "CAM_02", "CAM_03", "CAM_04", "CAM_05")


@dataclass(frozen=True)
class ProcessingReport:
    camera_id: str
    processing_status: Literal["completed", "failed"]
    frames_processed: int
    observations_generated: int
    processing_fps: float
    video_width: int | None
    video_height: int | None
    detections_found: int
    error: str | None = None


class VideoProcessor:
    def __init__(
        self,
        camera_id: str,
        model_path: str = "yolo11n.pt",
        confidence_threshold: float = 0.25,
        tracker_type: TrackerType = "botsort",
        tracker: LocalTracker | None = None,
        backend_url: str | None = None,
        recording_start_timestamp_utc: str | None = None,
        appearance_extractor: AppearanceExtractor | None = None,
        appearance_confidence_threshold: float = 0.6,
        appearance_interval_frames: int = 15,
        appearance_quality_config: QualityConfig | None = None,
    ) -> None:
        if camera_id not in CAMERA_IDS:
            raise ValueError(f"camera_id must be one of {', '.join(CAMERA_IDS)}")
        if tracker is not None and tracker.camera_id != camera_id:
            raise ValueError("tracker camera_id must match the configured camera_id")
        if not 0.0 <= appearance_confidence_threshold <= 1.0:
            raise ValueError(
                "appearance_confidence_threshold must be between 0.0 and 1.0"
            )
        if (
            isinstance(appearance_interval_frames, bool)
            or not isinstance(appearance_interval_frames, int)
            or appearance_interval_frames < 1
        ):
            raise ValueError("appearance_interval_frames must be a positive integer")

        self.camera_id = camera_id
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.tracker_type = tracker_type
        self.tracker = tracker
        self.recording_start_timestamp_utc = (
            normalize_timestamp_utc(recording_start_timestamp_utc)
            if recording_start_timestamp_utc is not None
            else None
        )
        self.recording_start_datetime = (
            datetime.fromisoformat(
                self.recording_start_timestamp_utc.replace("Z", "+00:00")
            )
            if self.recording_start_timestamp_utc is not None
            else None
        )
        self.appearance_extractor = appearance_extractor
        self.appearance_confidence_threshold = appearance_confidence_threshold
        self.appearance_interval_frames = appearance_interval_frames
        self.appearance_quality_config = appearance_quality_config
        self._appearance_embeddings: dict[int, list[float]] = {}
        self._appearance_last_attempt_frame: dict[int, int] = {}
        self.backend_client = (
            BackendClient(base_url=backend_url) if backend_url is not None else None
        )

    def _get_tracker(self) -> LocalTracker:
        if self.tracker is None:
            self.tracker = LocalTracker(
                camera_id=self.camera_id,
                model_path=self.model_path,
                confidence_threshold=self.confidence_threshold,
                tracker_type=self.tracker_type,
            )
        return self.tracker

    def process_video(
        self,
        input_video_path: str | Path,
        output_video_path: str | Path,
        observations_json_path: str | Path,
    ) -> ProcessingReport:
        input_path = Path(input_video_path)
        output_path = Path(output_video_path)
        observations_path = Path(observations_json_path)
        processing_started = perf_counter()
        if input_path.resolve() in (output_path.resolve(), observations_path.resolve()):
            return self._report(
                "failed",
                0,
                0,
                0,
                None,
                None,
                "input and output paths must differ",
                processing_started,
            )
        if output_path.resolve() == observations_path.resolve():
            return self._report(
                "failed",
                0,
                0,
                0,
                None,
                None,
                "video and JSON output paths must differ",
                processing_started,
            )

        capture = None
        writer = None
        frames_processed = 0
        detections_found = 0
        observations: list[Observation] = []
        video_width: int | None = None
        video_height: int | None = None
        self._appearance_embeddings.clear()
        self._appearance_last_attempt_frame.clear()
        try:
            capture = cv2.VideoCapture(str(input_path))
            if not capture.isOpened():
                return self._report(
                    "failed",
                    frames_processed,
                    len(observations),
                    detections_found,
                    video_width,
                    video_height,
                    f"could not open input video: {input_path}",
                    processing_started,
                )

            source_fps = float(capture.get(cv2.CAP_PROP_FPS))
            raw_width = float(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            raw_height = float(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if (
                not all(
                    isfinite(value)
                    for value in (source_fps, raw_width, raw_height)
                )
                or source_fps <= 0
                or raw_width <= 0
                or raw_height <= 0
            ):
                return self._report(
                    "failed",
                    frames_processed,
                    len(observations),
                    detections_found,
                    video_width,
                    video_height,
                    "input video has invalid FPS or dimensions",
                    processing_started,
                )
            video_width = int(raw_width)
            video_height = int(raw_height)

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(
                str(output_path),
                fourcc,
                source_fps,
                (video_width, video_height),
            )
            if not writer.isOpened():
                return self._report(
                    "failed",
                    frames_processed,
                    len(observations),
                    detections_found,
                    video_width,
                    video_height,
                    f"could not create output video: {output_path}",
                    processing_started,
                )

            tracker = self._get_tracker()
            processing_started = perf_counter()
            while True:
                has_frame, frame = capture.read()
                if not has_frame:
                    break

                tracks = tracker.track(frame)
                detections_found += len(tracks)
                frame_timestamp_utc = None
                if self.recording_start_datetime is not None:
                    frame_timestamp_utc = normalize_timestamp_utc(
                        (
                            self.recording_start_datetime
                            + timedelta(seconds=frames_processed / source_fps)
                        ).isoformat()
                    )
                appearance_embeddings = self._appearance_embeddings_for_frame(
                    frame,
                    tracks,
                    frames_processed,
                )
                frame_observations = observations_from_tracks(
                    tracks,
                    camera_id=self.camera_id,
                    frame_id=frames_processed,
                    timestamp_utc=frame_timestamp_utc,
                    appearance_embeddings=appearance_embeddings,
                )
                observations.extend(frame_observations)
                if self.backend_client is not None:
                    for observation in frame_observations:
                        self.backend_client.send_observation(observation)

                tracked_detections = [
                    Detection(track.bbox_xyxy, track.confidence) for track in tracks
                ]
                annotated_frame = draw_detections(frame, tracked_detections)
                for track in tracks:
                    x1, y1, _, _ = (
                        int(round(coordinate)) for coordinate in track.bbox_xyxy
                    )
                    cv2.putText(
                        annotated_frame,
                        f"ID {track.local_track_id}",
                        (x1, max(y1 + 20, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA,
                    )

                writer.write(annotated_frame)
                frames_processed += 1

            if frames_processed == 0:
                return self._report(
                    "failed",
                    frames_processed,
                    len(observations),
                    detections_found,
                    video_width,
                    video_height,
                    "input video contains no readable frames",
                    processing_started,
                )

            with observations_path.open("w", encoding="utf-8") as output_file:
                json.dump(
                    [observation.to_dict() for observation in observations],
                    output_file,
                    indent=2,
                )

            return self._report(
                "completed",
                frames_processed,
                len(observations),
                detections_found,
                video_width,
                video_height,
                processing_started=processing_started,
            )
        except (OSError, cv2.error) as error:
            return self._report(
                "failed",
                frames_processed,
                len(observations),
                detections_found,
                video_width,
                video_height,
                str(error),
                processing_started,
            )
        finally:
            try:
                if capture is not None:
                    capture.release()
            finally:
                if writer is not None:
                    writer.release()

    def _appearance_embeddings_for_frame(
        self,
        frame: np.ndarray,
        tracks: list[Track],
        frame_id: int,
    ) -> dict[int, list[float]]:
        if self.appearance_extractor is None:
            return {}

        eligible = set()
        for track in tracks:
            if self.appearance_quality_config is not None:
                try:
                    quality = evaluate_embedding_quality(
                        frame, track.bbox_xyxy, track.confidence,
                        [other.bbox_xyxy for other in tracks if other is not track],
                        config=self.appearance_quality_config,
                    )
                except (TypeError, ValueError):
                    continue
                if not quality.accepted:
                    continue
            eligible.add(track.local_track_id)
            if (
                not isfinite(track.confidence)
                or track.confidence < self.appearance_confidence_threshold
            ):
                continue
            last_attempt = self._appearance_last_attempt_frame.get(
                track.local_track_id
            )
            if (
                last_attempt is not None
                and frame_id - last_attempt < self.appearance_interval_frames
            ):
                continue
            self._appearance_last_attempt_frame[track.local_track_id] = frame_id

            crop = crop_from_bbox(frame, track.bbox_xyxy)
            if crop is None:
                continue
            embedding = self.appearance_extractor.extract(crop)
            if embedding is not None:
                self._appearance_embeddings[track.local_track_id] = (
                    np.asarray(embedding, dtype=np.float32).tolist()
                )

        return {
            track.local_track_id: self._appearance_embeddings[track.local_track_id]
            for track in tracks
            if (
                track.confidence >= self.appearance_confidence_threshold
                and track.local_track_id in self._appearance_embeddings
                and track.local_track_id in eligible
            )
        }

    def _report(
        self,
        status: Literal["completed", "failed"],
        frames_processed: int,
        observations_generated: int,
        detections_found: int,
        video_width: int | None,
        video_height: int | None,
        error: str | None = None,
        processing_started: float | None = None,
    ) -> ProcessingReport:
        elapsed = (
            perf_counter() - processing_started
            if processing_started is not None
            else 0.0
        )
        processing_fps = frames_processed / elapsed if elapsed > 0 else 0.0
        return ProcessingReport(
            camera_id=self.camera_id,
            processing_status=status,
            frames_processed=frames_processed,
            observations_generated=observations_generated,
            processing_fps=processing_fps,
            video_width=video_width,
            video_height=video_height,
            detections_found=detections_found,
            error=error,
        )
