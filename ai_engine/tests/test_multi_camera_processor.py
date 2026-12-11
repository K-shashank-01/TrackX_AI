import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from ai_engine.multi_camera_processor import CameraJob, MultiCameraProcessor
from ai_engine.video_processor import ProcessingReport, VideoProcessor


class MultiCameraProcessorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.directory = Path(self.temp_dir.name)
        self.start = "2026-12-01T09:30:00Z"

    def job(
        self,
        camera_id: str,
        *,
        output_video_path: str | Path | None = None,
        observations_json_path: str | Path | None = None,
        recording_start_timestamp_utc: str | None = None,
    ) -> CameraJob:
        return CameraJob(
            camera_id=camera_id,
            input_video_path=self.directory / f"{camera_id}_input.mp4",
            output_video_path=output_video_path
            or self.directory / f"{camera_id}_annotated.mp4",
            observations_json_path=observations_json_path
            or self.directory / f"{camera_id}_observations.json",
            recording_start_timestamp_utc=recording_start_timestamp_utc,
        )

    @staticmethod
    def report(camera_id: str) -> ProcessingReport:
        return ProcessingReport(
            camera_id=camera_id,
            processing_status="completed",
            frames_processed=3,
            observations_generated=2,
            processing_fps=10.0,
            video_width=64,
            video_height=48,
            detections_found=2,
        )

    def test_creates_separate_processors_and_passes_shared_start_and_backend_url(self) -> None:
        camera_one_processor = Mock()
        camera_two_processor = Mock()
        camera_one_processor.process_video.return_value = self.report("CAM_01")
        camera_two_processor.process_video.return_value = self.report("CAM_02")
        jobs = [self.job("CAM_01"), self.job("CAM_02")]
        backend_url = "http://127.0.0.1:8000"
        appearance_extractor = Mock()

        with patch(
            "ai_engine.multi_camera_processor.VideoProcessor",
            side_effect=[camera_one_processor, camera_two_processor],
        ) as processor_factory:
            reports = MultiCameraProcessor(
                backend_url=backend_url,
                recording_start_timestamp_utc=self.start,
                appearance_extractor=appearance_extractor,
            ).process(jobs)

        self.assertEqual(
            {camera_id: report.camera_id for camera_id, report in reports.items()},
            {"CAM_01": "CAM_01", "CAM_02": "CAM_02"},
        )
        self.assertEqual(processor_factory.call_count, 2)
        self.assertIsNot(camera_one_processor, camera_two_processor)
        self.assertEqual(
            [call.kwargs["camera_id"] for call in processor_factory.call_args_list],
            ["CAM_01", "CAM_02"],
        )
        self.assertTrue(
            all(
                call.kwargs["backend_url"] == backend_url
                for call in processor_factory.call_args_list
            )
        )
        self.assertTrue(
            all(
                call.kwargs["recording_start_timestamp_utc"] == self.start
                for call in processor_factory.call_args_list
            )
        )
        self.assertTrue(
            all(
                call.kwargs["appearance_extractor"] is appearance_extractor
                for call in processor_factory.call_args_list
            )
        )
        camera_one_processor.process_video.assert_called_once()
        camera_two_processor.process_video.assert_called_once()

    def test_real_processors_create_separate_camera_trackers(self) -> None:
        trackers = [Mock(camera_id="CAM_01"), Mock(camera_id="CAM_02")]
        created_trackers = []

        def process_with_tracker(processor, *_paths):
            created_trackers.append(processor._get_tracker())
            return self.report(processor.camera_id)

        with patch(
            "ai_engine.video_processor.LocalTracker",
            side_effect=trackers,
        ) as tracker_factory:
            with patch.object(
                VideoProcessor,
                "process_video",
                autospec=True,
                side_effect=process_with_tracker,
            ):
                reports = MultiCameraProcessor(
                    recording_start_timestamp_utc=self.start
                ).process([self.job("CAM_01"), self.job("CAM_02")])

        self.assertEqual(set(reports), {"CAM_01", "CAM_02"})
        self.assertEqual(tracker_factory.call_count, 2)
        self.assertEqual(
            [
                call.kwargs["camera_id"]
                for call in tracker_factory.call_args_list
            ],
            ["CAM_01", "CAM_02"],
        )
        self.assertIsNot(created_trackers[0], created_trackers[1])

    def test_five_cameras_use_independent_trackers(self) -> None:
        camera_ids = [f"CAM_0{i}" for i in range(1, 6)]
        trackers = [Mock(camera_id=camera_id) for camera_id in camera_ids]
        created_trackers = []

        def process_with_tracker(processor, *_paths):
            created_trackers.append(processor._get_tracker())
            return self.report(processor.camera_id)

        with patch("ai_engine.video_processor.LocalTracker", side_effect=trackers):
            with patch.object(VideoProcessor, "process_video", autospec=True, side_effect=process_with_tracker):
                reports = MultiCameraProcessor(recording_start_timestamp_utc=self.start).process(
                    [self.job(camera_id) for camera_id in camera_ids]
                )

        self.assertEqual(set(reports), set(camera_ids))
        self.assertEqual(created_trackers, trackers)
        self.assertEqual(len({id(tracker) for tracker in created_trackers}), 5)

    def test_per_camera_recording_start_overrides_common_start(self) -> None:
        camera_one_processor = Mock()
        camera_two_processor = Mock()
        jobs = [
            self.job("CAM_01"),
            self.job(
                "CAM_02",
                recording_start_timestamp_utc="2026-12-01T09:31:00Z",
            ),
        ]

        with patch(
            "ai_engine.multi_camera_processor.VideoProcessor",
            side_effect=[camera_one_processor, camera_two_processor],
        ) as processor_factory:
            MultiCameraProcessor(
                recording_start_timestamp_utc=self.start
            ).process(jobs)

        self.assertEqual(
            [
                call.kwargs["recording_start_timestamp_utc"]
                for call in processor_factory.call_args_list
            ],
            [self.start, "2026-12-01T09:31:00Z"],
        )

    def test_requires_recording_start_for_every_camera_before_processing(self) -> None:
        with patch(
            "ai_engine.multi_camera_processor.VideoProcessor"
        ) as processor_factory:
            with self.assertRaisesRegex(ValueError, "recording start timestamp"):
                MultiCameraProcessor().process([self.job("CAM_01")])

        processor_factory.assert_not_called()

    def test_rejects_duplicate_camera_ids_before_processing(self) -> None:
        with patch(
            "ai_engine.multi_camera_processor.VideoProcessor"
        ) as processor_factory:
            with self.assertRaisesRegex(ValueError, "duplicate camera_id"):
                MultiCameraProcessor(
                    recording_start_timestamp_utc=self.start
                ).process([self.job("CAM_01"), self.job("CAM_01")])

        processor_factory.assert_not_called()

    def test_rejects_conflicting_output_paths_before_processing(self) -> None:
        shared_output = self.directory / "shared.mp4"
        jobs = [
            self.job("CAM_01", output_video_path=shared_output),
            self.job("CAM_02", output_video_path=shared_output),
        ]

        with patch(
            "ai_engine.multi_camera_processor.VideoProcessor"
        ) as processor_factory:
            with self.assertRaisesRegex(ValueError, "output path conflict"):
                MultiCameraProcessor(
                    recording_start_timestamp_utc=self.start
                ).process(jobs)

        processor_factory.assert_not_called()

    def test_rejects_output_path_that_conflicts_with_another_camera_input(self) -> None:
        camera_two_input = self.directory / "CAM_02_input.mp4"
        jobs = [
            self.job("CAM_01", output_video_path=camera_two_input),
            self.job("CAM_02"),
        ]

        with patch(
            "ai_engine.multi_camera_processor.VideoProcessor"
        ) as processor_factory:
            with self.assertRaisesRegex(ValueError, "conflicts with input path"):
                MultiCameraProcessor(
                    recording_start_timestamp_utc=self.start
                ).process(jobs)

        processor_factory.assert_not_called()

    def test_records_camera_failure_and_continues_processing_other_jobs(self) -> None:
        failing_processor = Mock()
        succeeding_processor = Mock()
        succeeding_processor.process_video.return_value = self.report("CAM_02")

        with patch(
            "ai_engine.multi_camera_processor.VideoProcessor",
            side_effect=[failing_processor, succeeding_processor],
        ):
            failing_processor.process_video.side_effect = RuntimeError(
                "tracking failed"
            )
            reports = MultiCameraProcessor(
                recording_start_timestamp_utc=self.start
            ).process([self.job("CAM_01"), self.job("CAM_02")])

        self.assertEqual(reports["CAM_01"].processing_status, "failed")
        self.assertIn("RuntimeError: tracking failed", reports["CAM_01"].error)
        self.assertEqual(reports["CAM_02"].processing_status, "completed")
        succeeding_processor.process_video.assert_called_once()

    def test_rejects_invalid_common_timestamp(self) -> None:
        with self.assertRaisesRegex(ValueError, "UTC"):
            MultiCameraProcessor(
                recording_start_timestamp_utc="2026-12-01T10:30:00+01:00"
            )


if __name__ == "__main__":
    unittest.main()
