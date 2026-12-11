import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import torch

from ai_engine.detector import Detection
from ai_engine.local_tracker import Track
from ai_engine.video_processor import CAMERA_IDS, VideoProcessor


class VideoProcessorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.directory = Path(self.temp_dir.name)

    def create_video(self, path: Path, frame_count: int = 3) -> None:
        writer = cv2.VideoWriter(
            str(path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            10.0,
            (64, 48),
        )
        self.assertTrue(writer.isOpened(), "OpenCV MP4 writer is unavailable")
        for index in range(frame_count):
            writer.write(np.full((48, 64, 3), index * 30, dtype=np.uint8))
        writer.release()

    def create_processor(
        self,
        tracks: list[list[Track]],
        backend_url: str | None = None,
    ) -> tuple[VideoProcessor, Mock]:
        tracker = Mock()
        tracker.camera_id = "CAM_01"
        tracker.track.side_effect = tracks
        processor = VideoProcessor(
            camera_id="CAM_01",
            tracker=tracker,
            backend_url=backend_url,
        )
        return processor, tracker

    def test_processes_video_saves_annotations_and_observations(self) -> None:
        input_path = self.directory / "input.mp4"
        output_path = self.directory / "annotated.mp4"
        observations_path = self.directory / "observations.json"
        self.create_video(input_path)
        first_track = Track(7, (5.0, 5.0, 30.0, 40.0), 0.91)
        second_track = Track(8, (32.0, 5.0, 60.0, 40.0), 0.88)
        processor, tracker = self.create_processor(
            [[first_track], [], [first_track, second_track]]
        )

        report = processor.process_video(input_path, output_path, observations_path)

        self.assertEqual(report.processing_status, "completed")
        self.assertEqual(report.frames_processed, 3)
        self.assertEqual(report.observations_generated, 3)
        self.assertEqual(report.detections_found, 3)
        self.assertEqual((report.video_width, report.video_height), (64, 48))
        self.assertGreater(report.processing_fps, 0)
        self.assertIsNone(report.error)
        self.assertEqual(tracker.track.call_count, 3)

        payload = json.loads(observations_path.read_text(encoding="utf-8"))
        self.assertEqual(len(payload), 3)
        self.assertEqual(
            [(item["frame_id"], item["local_track_id"]) for item in payload],
            [(0, 7), (2, 7), (2, 8)],
        )
        self.assertTrue(all(item["camera_id"] == "CAM_01" for item in payload))
        self.assertTrue(all(item["event_type"] == "observation" for item in payload))
        self.assertTrue(all(item["timestamp_utc"].endswith("Z") for item in payload))

        annotated_video = cv2.VideoCapture(str(output_path))
        self.assertTrue(annotated_video.isOpened())
        self.assertEqual(int(annotated_video.get(cv2.CAP_PROP_FRAME_COUNT)), 3)
        ok, annotated_frame = annotated_video.read()
        annotated_video.release()
        self.assertTrue(ok)
        self.assertFalse(np.array_equal(annotated_frame, np.zeros_like(annotated_frame)))

    def test_derives_observation_timestamps_from_recording_start_and_source_fps(self) -> None:
        input_path = self.directory / "input.mp4"
        self.create_video(input_path)
        track = Track(7, (5.0, 5.0, 30.0, 40.0), 0.91)
        tracker = Mock()
        tracker.camera_id = "CAM_01"
        tracker.track.side_effect = [[track], [track], [track]]
        processor = VideoProcessor(
            camera_id="CAM_01",
            tracker=tracker,
            recording_start_timestamp_utc="2026-12-01T09:30:00Z",
        )

        report = processor.process_video(
            input_path,
            self.directory / "annotated.mp4",
            self.directory / "observations.json",
        )

        payload = json.loads(
            (self.directory / "observations.json").read_text(encoding="utf-8")
        )
        self.assertEqual(report.processing_status, "completed")
        self.assertEqual(
            [item["timestamp_utc"] for item in payload],
            [
                "2026-12-01T09:30:00Z",
                "2026-12-01T09:30:00.100000Z",
                "2026-12-01T09:30:00.200000Z",
            ],
        )
        self.assertEqual([item["frame_id"] for item in payload], [0, 1, 2])

    def test_samples_and_reuses_track_appearance_embeddings(self) -> None:
        input_path = self.directory / "input.mp4"
        self.create_video(input_path)
        track = Track(7, (5.0, 5.0, 30.0, 40.0), 0.91)
        tracker = Mock()
        tracker.camera_id = "CAM_01"
        tracker.track.side_effect = [[track], [track], [track]]
        extractor = Mock()
        extractor.extract.return_value = np.asarray([0.6, 0.8], dtype=np.float32)
        processor = VideoProcessor(
            camera_id="CAM_01",
            tracker=tracker,
            appearance_extractor=extractor,
            appearance_confidence_threshold=0.8,
            appearance_interval_frames=2,
        )

        report = processor.process_video(
            input_path,
            self.directory / "annotated.mp4",
            self.directory / "observations.json",
        )

        payload = json.loads(
            (self.directory / "observations.json").read_text(encoding="utf-8")
        )
        self.assertEqual(report.processing_status, "completed")
        self.assertEqual(extractor.extract.call_count, 2)
        self.assertEqual(extractor.extract.call_args_list[0].args[0].shape, (35, 25, 3))
        for item in payload:
            np.testing.assert_allclose(
                item["appearance_embedding"],
                [0.6, 0.8],
                rtol=1e-6,
            )
        self.assertTrue(all(item["local_track_id"] == 7 for item in payload))
        self.assertTrue(all(item["camera_id"] == "CAM_01" for item in payload))

    def test_skips_appearance_extraction_for_low_confidence_tracks(self) -> None:
        input_path = self.directory / "input.mp4"
        self.create_video(input_path, frame_count=1)
        track = Track(7, (5.0, 5.0, 30.0, 40.0), 0.4)
        tracker = Mock()
        tracker.camera_id = "CAM_01"
        tracker.track.return_value = [track]
        extractor = Mock()
        processor = VideoProcessor(
            camera_id="CAM_01",
            tracker=tracker,
            appearance_extractor=extractor,
            appearance_confidence_threshold=0.6,
        )

        report = processor.process_video(
            input_path,
            self.directory / "annotated.mp4",
            self.directory / "observations.json",
        )

        payload = json.loads(
            (self.directory / "observations.json").read_text(encoding="utf-8")
        )
        self.assertEqual(report.processing_status, "completed")
        extractor.extract.assert_not_called()
        self.assertIsNone(payload[0]["appearance_embedding"])

    def test_rejects_non_utc_recording_start_timestamp(self) -> None:
        with self.assertRaisesRegex(ValueError, "UTC"):
            VideoProcessor(
                camera_id="CAM_01",
                recording_start_timestamp_utc="2026-12-01T10:30:00+01:00",
            )

    def test_uses_one_yolo_tracking_inference_per_frame(self) -> None:
        input_path = self.directory / "input.mp4"
        self.create_video(input_path)
        boxes = SimpleNamespace(
            id=torch.tensor([7.0]),
            cls=torch.tensor([0.0]),
            xyxy=torch.tensor([[5.0, 5.0, 30.0, 40.0]]),
            conf=torch.tensor([0.91]),
        )
        model = Mock()
        model.track.return_value = [SimpleNamespace(boxes=boxes)]

        with patch("ai_engine.local_tracker.YOLO", return_value=model) as yolo:
            processor = VideoProcessor(camera_id="CAM_01")
            report = processor.process_video(
                input_path,
                self.directory / "annotated.mp4",
                self.directory / "observations.json",
            )

        yolo.assert_called_once_with("yolo11n.pt")
        self.assertEqual(model.track.call_count, 3)
        model.predict.assert_not_called()
        self.assertEqual(report.processing_status, "completed")
        self.assertEqual(report.detections_found, 3)
        self.assertEqual(report.observations_generated, 3)

    def test_sends_observations_using_one_configured_backend_client(self) -> None:
        input_path = self.directory / "input.mp4"
        output_path = self.directory / "annotated.mp4"
        observations_path = self.directory / "observations.json"
        backend_url = "http://localhost:9000"
        self.create_video(input_path)
        first_track = Track(7, (5.0, 5.0, 30.0, 40.0), 0.91)
        second_track = Track(8, (32.0, 5.0, 60.0, 40.0), 0.88)
        backend_client = Mock()

        with patch(
            "ai_engine.video_processor.BackendClient",
            return_value=backend_client,
        ) as client_factory:
            processor, _ = self.create_processor(
                [[first_track], [], [first_track, second_track]],
                backend_url=backend_url,
            )
            report = processor.process_video(
                input_path,
                output_path,
                observations_path,
            )

        client_factory.assert_called_once_with(base_url=backend_url)
        self.assertIs(processor.backend_client, backend_client)
        self.assertEqual(report.processing_status, "completed")
        self.assertEqual(backend_client.send_observation.call_count, 3)
        sent_observations = [
            call.args[0]
            for call in backend_client.send_observation.call_args_list
        ]
        self.assertEqual(
            [(item.frame_id, item.local_track_id) for item in sent_observations],
            [(0, 7), (2, 7), (2, 8)],
        )
        self.assertEqual(
            len(json.loads(observations_path.read_text(encoding="utf-8"))),
            3,
        )

    def test_backend_is_disabled_by_default(self) -> None:
        input_path = self.directory / "input.mp4"
        self.create_video(input_path)
        processor, _ = self.create_processor([[], [], []])

        with patch("ai_engine.video_processor.BackendClient") as client_factory:
            report = processor.process_video(
                input_path,
                self.directory / "annotated.mp4",
                self.directory / "observations.json",
            )

        client_factory.assert_not_called()
        self.assertIsNone(processor.backend_client)
        self.assertEqual(report.processing_status, "completed")

    def test_rejects_camera_ids_outside_configured_set(self) -> None:
        self.assertEqual(CAMERA_IDS, ("CAM_01", "CAM_02", "CAM_03", "CAM_04", "CAM_05"))
        self.assertEqual(VideoProcessor(camera_id="CAM_05").camera_id, "CAM_05")
        for camera_id in ("CAM_00", "CAM_06", ""):
            with self.subTest(camera_id=camera_id):
                with self.assertRaises(ValueError):
                    VideoProcessor(camera_id=camera_id)

    def test_invalid_and_unreadable_videos_return_failed_reports(self) -> None:
        missing_path = self.directory / "missing.mp4"
        unreadable_path = self.directory / "unreadable.mp4"
        unreadable_path.write_text("not a video", encoding="utf-8")
        processor, tracker = self.create_processor([])

        for input_path in (missing_path, unreadable_path):
            with self.subTest(input_path=input_path):
                report = processor.process_video(
                    input_path,
                    self.directory / f"{input_path.stem}_out.mp4",
                    self.directory / f"{input_path.stem}.json",
                )
                self.assertEqual(report.processing_status, "failed")
                self.assertEqual(report.frames_processed, 0)
                self.assertIn("could not open input video", report.error)

        tracker.track.assert_not_called()

    def test_releases_capture_and_writer_if_tracking_raises(self) -> None:
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        capture = Mock()
        capture.isOpened.return_value = True
        capture.get.side_effect = lambda prop: {
            cv2.CAP_PROP_FPS: 10.0,
            cv2.CAP_PROP_FRAME_WIDTH: 64.0,
            cv2.CAP_PROP_FRAME_HEIGHT: 48.0,
        }[prop]
        capture.read.return_value = (True, frame)
        writer = Mock()
        writer.isOpened.return_value = True
        processor, tracker = self.create_processor([])
        tracker.track.side_effect = RuntimeError("test tracking error")

        with (
            patch("ai_engine.video_processor.cv2.VideoCapture", return_value=capture),
            patch("ai_engine.video_processor.cv2.VideoWriter", return_value=writer),
        ):
            with self.assertRaisesRegex(RuntimeError, "test tracking error"):
                processor.process_video(
                    "input.mp4",
                    self.directory / "annotated.mp4",
                    self.directory / "observations.json",
                )

        capture.release.assert_called_once()
        writer.release.assert_called_once()

    def test_invalid_video_metadata_returns_failed_report(self) -> None:
        capture = Mock()
        capture.isOpened.return_value = True
        capture.get.side_effect = lambda prop: {
            cv2.CAP_PROP_FPS: float("nan"),
            cv2.CAP_PROP_FRAME_WIDTH: 64.0,
            cv2.CAP_PROP_FRAME_HEIGHT: 48.0,
        }[prop]
        processor, tracker = self.create_processor([])

        with (
            patch("ai_engine.video_processor.cv2.VideoCapture", return_value=capture),
            patch("ai_engine.video_processor.cv2.VideoWriter") as writer_factory,
        ):
            report = processor.process_video(
                "input.mp4",
                self.directory / "annotated.mp4",
                self.directory / "observations.json",
            )

        self.assertEqual(report.processing_status, "failed")
        self.assertIn("invalid FPS or dimensions", report.error)
        capture.release.assert_called_once()
        writer_factory.assert_not_called()
        tracker.track.assert_not_called()

    def test_rejects_output_paths_that_would_overwrite_inputs(self) -> None:
        input_path = self.directory / "same.mp4"
        processor, tracker = self.create_processor([])

        report = processor.process_video(
            input_path,
            input_path,
            self.directory / "observations.json",
        )

        self.assertEqual(report.processing_status, "failed")
        self.assertIn("paths must differ", report.error)
        tracker.track.assert_not_called()


if __name__ == "__main__":
    unittest.main()
