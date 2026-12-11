import unittest
from unittest.mock import patch

from backend.main import PlaybackObservation, app, recording_positions


class RecordedPlaybackTests(unittest.TestCase):
    def test_localhost_dashboard_origins_are_allowed(self):
        cors = next(middleware for middleware in app.user_middleware if middleware.cls.__name__ == "CORSMiddleware")
        self.assertIn("http://localhost:5173", cors.kwargs["allow_origins"])
        self.assertIn("http://127.0.0.1:5173", cors.kwargs["allow_origins"])

    def test_simultaneous_linked_cameras_produce_one_marker(self):
        observations = [
            PlaybackObservation(camera_id="CAM_02", bbox_xyxy=[0, 0, 20, 30], global_track_id="PERSON_0001"),
            PlaybackObservation(camera_id="CAM_03", bbox_xyxy=[0, 0, 20, 30], global_track_id="PERSON_0001"),
        ]
        with patch("backend.main.floor_plan_store.map_ground_point", return_value={"x": 100, "y": 200, "status": "calibrated"}):
            result = recording_positions(observations)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["global_track_id"], "PERSON_0001")

    def test_missing_calibration_produces_no_marker(self):
        observation = PlaybackObservation(camera_id="CAM_02", bbox_xyxy=[0, 0, 20, 30], global_track_id="PERSON_0001")
        with patch("backend.main.floor_plan_store.map_ground_point", return_value=None):
            self.assertEqual(recording_positions([observation]), [])

if __name__ == "__main__":
    unittest.main()
