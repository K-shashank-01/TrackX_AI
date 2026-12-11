import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from ai_engine.local_tracker import (
    DEFAULT_BOTSORT_REID_CONFIG,
    LocalTracker,
)


def tracking_result(
    track_ids: list[int] | None,
    boxes: list[list[float]] | None = None,
    confidences: list[float] | None = None,
    class_ids: list[int] | None = None,
) -> SimpleNamespace:
    boxes = boxes or []
    confidences = confidences or []
    class_ids = class_ids or []
    ids_tensor = torch.tensor(track_ids, dtype=torch.float32) if track_ids else None
    return SimpleNamespace(
        boxes=SimpleNamespace(
            id=ids_tensor,
            cls=torch.tensor(class_ids, dtype=torch.float32),
            xyxy=torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            conf=torch.tensor(confidences, dtype=torch.float32),
        )
    )


class LocalTrackerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.yolo_patcher = patch("ai_engine.local_tracker.YOLO")
        self.yolo = self.yolo_patcher.start()
        self.addCleanup(self.yolo_patcher.stop)
        self.model = self.yolo.return_value
        self.frame = np.zeros((32, 32, 3), dtype=np.uint8)

    def test_returns_multiple_people_with_persistent_local_ids(self) -> None:
        first_frame = tracking_result(
            [4, 9],
            [[1, 2, 10, 20], [12, 3, 25, 29]],
            [0.91, 0.82],
            [0, 0],
        )
        second_frame = tracking_result(
            [4, 9],
            [[2, 2, 11, 20], [13, 3, 26, 29]],
            [0.93, 0.84],
            [0, 0],
        )
        self.model.track.side_effect = [[first_frame], [second_frame]]
        tracker = LocalTracker(camera_id="CAM_01")

        first_tracks = tracker.track(self.frame)
        second_tracks = tracker.track(self.frame)

        self.assertEqual(
            [track.local_track_id for track in first_tracks],
            [4, 9],
        )
        self.assertEqual(
            [track.bbox_xyxy for track in first_tracks],
            [(1.0, 2.0, 10.0, 20.0), (12.0, 3.0, 25.0, 29.0)],
        )
        self.assertAlmostEqual(first_tracks[0].confidence, 0.91)
        self.assertAlmostEqual(first_tracks[1].confidence, 0.82)
        self.assertEqual(
            [track.local_track_id for track in second_tracks],
            [4, 9],
        )
        self.assertEqual(self.yolo.call_count, 1)
        self.assertEqual(self.model.track.call_count, 2)
        for call in self.model.track.call_args_list:
            self.assertTrue(call.kwargs["persist"])
            self.assertEqual(call.kwargs["tracker"], tracker.tracker_config)
            self.assertEqual(call.kwargs["classes"], [0])

    def test_camera_trackers_use_independent_model_and_tracker_states(self) -> None:
        camera_one_model = MagicMock()
        camera_two_model = MagicMock()
        self.yolo.side_effect = [camera_one_model, camera_two_model]
        result = tracking_result([1], [[1, 2, 10, 20]], [0.9], [0])
        camera_one_model.track.return_value = [result]
        camera_two_model.track.return_value = [result]

        camera_one = LocalTracker(camera_id="CAM_01")
        camera_two = LocalTracker(camera_id="CAM_02")
        camera_one_tracks = camera_one.track(self.frame)
        camera_two_tracks = camera_two.track(self.frame)

        self.assertIsNot(camera_one.model, camera_two.model)
        self.assertEqual(camera_one_tracks[0].local_track_id, 1)
        self.assertEqual(camera_two_tracks[0].local_track_id, 1)
        camera_one_model.track.assert_called_once()
        camera_two_model.track.assert_called_once()

    def test_custom_tracker_config_is_passed_to_ultralytics(self) -> None:
        self.model.track.return_value = [tracking_result(None)]
        config_path = "custom_bytetrack.yaml"
        tracker = LocalTracker(camera_id="CAM_01", tracker_config=config_path)

        tracker.track(self.frame)

        self.assertEqual(self.model.track.call_args.kwargs["tracker"], config_path)

    def test_custom_inference_size_is_passed_to_ultralytics(self) -> None:
        self.model.track.return_value = [tracking_result(None)]
        tracker = LocalTracker(camera_id="CAM_01")

        tracker.track(self.frame, inference_size=416)

        self.assertEqual(self.model.track.call_args.kwargs["imgsz"], 416)

    def test_rejects_invalid_inference_size(self) -> None:
        tracker = LocalTracker(camera_id="CAM_01")

        with self.assertRaises(ValueError):
            tracker.track(self.frame, inference_size=0)

    def test_botsort_type_selects_reid_config(self) -> None:
        self.model.track.return_value = [tracking_result(None)]
        tracker = LocalTracker(camera_id="CAM_01", tracker_type="botsort")

        tracker.track(self.frame)

        self.assertEqual(tracker.tracker_type, "botsort")
        self.assertEqual(tracker.tracker_config, DEFAULT_BOTSORT_REID_CONFIG)
        self.assertEqual(
            self.model.track.call_args.kwargs["tracker"],
            DEFAULT_BOTSORT_REID_CONFIG,
        )

    def test_unknown_tracker_type_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LocalTracker(camera_id="CAM_01", tracker_type="unknown")

    def test_empty_frame_results_without_track_ids_return_no_tracks(self) -> None:
        self.model.track.return_value = [tracking_result(None)]
        tracker = LocalTracker(camera_id="CAM_01")

        self.assertEqual(tracker.track(self.frame), [])

    def test_rejects_invalid_frames(self) -> None:
        tracker = LocalTracker(camera_id="CAM_01")

        with self.assertRaises(TypeError):
            tracker.track(None)
        with self.assertRaises(ValueError):
            tracker.track(np.zeros((32, 32), dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
