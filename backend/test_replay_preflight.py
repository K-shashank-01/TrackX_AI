"""Synthetic and mocked video metadata checks; no recording is real."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from backend.replay_preflight import inspect_recording, inspect_session


class ReplayPreflightTests(unittest.TestCase):
    def test_reads_generated_video_metadata_and_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (64, 48))
            if not writer.isOpened():
                self.skipTest("MJPG encoder unavailable")
            try:
                for _ in range(10):
                    writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
            finally:
                writer.release()
            report = inspect_recording(path, {"image_size": [64, 48], "duration_ms": 1000})
            self.assertEqual(report["status"], "passed", report)
            self.assertEqual(report["frame_count"], 10)

    def test_missing_and_external_video_are_not_reported_as_verified(self):
        session = SimpleNamespace(manifest={"session_id": "synthetic", "cameras": [
            {"camera_id": "CAM_01", "image_size": [100, 100], "duration_ms": 1000},
            {"camera_id": "CAM_02", "image_size": [100, 100], "duration_ms": 1000}]},
            video_paths={"CAM_01": Path("missing-test-video.mp4")}, by_camera={})
        report = inspect_session(session)
        self.assertEqual(report["cameras"][0]["media"]["status"], "failed")
        self.assertEqual(report["cameras"][1]["media"]["status"], "unverified")
        self.assertEqual(report["sync"], "not_verified")

    def test_detects_dimension_and_duration_mismatch_and_releases_capture(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.mp4"
            path.write_bytes(b"synthetic")
            capture = Mock()
            capture.isOpened.return_value = True
            values = {cv2.CAP_PROP_FRAME_WIDTH: 200, cv2.CAP_PROP_FRAME_HEIGHT: 100,
                      cv2.CAP_PROP_FPS: 25, cv2.CAP_PROP_FRAME_COUNT: 50}
            capture.get.side_effect = lambda prop: values[prop]
            capture.read.return_value = (True, SimpleNamespace(shape=(100, 200, 3)))
            with patch("backend.replay_preflight.cv2.VideoCapture", return_value=capture):
                report = inspect_recording(path, {"image_size": [100, 100], "duration_ms": 1000})
            self.assertEqual(report["status"], "failed")
            self.assertEqual(report["estimated_duration_ms"], 2000)
            self.assertGreaterEqual(len(report["issues"]), 2)
            capture.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
