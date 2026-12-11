import json
import unittest
from datetime import datetime

from ai_engine.local_tracker import Track
from ai_engine.observation import Observation, observations_from_tracks


class ObservationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.track = Track(
            local_track_id=5,
            bbox_xyxy=(120.0, 80.0, 260.0, 420.0),
            confidence=0.94,
        )
        self.timestamp = "2026-12-01T09:30:00Z"

    def test_from_track_creates_camera_scoped_observation(self) -> None:
        observation = Observation.from_track(
            self.track,
            camera_id="CAM_01",
            frame_id=150,
            timestamp_utc=self.timestamp,
        )

        self.assertEqual(observation.event_type, "observation")
        self.assertEqual(observation.camera_id, "CAM_01")
        self.assertEqual(observation.local_track_id, 5)
        self.assertEqual(observation.bbox_xyxy, (120.0, 80.0, 260.0, 420.0))
        self.assertEqual(observation.detector_confidence, 0.94)
        self.assertEqual(observation.frame_id, 150)
        self.assertEqual(observation.timestamp_utc, self.timestamp)

        other_camera = Observation.from_track(
            self.track,
            camera_id="CAM_02",
            frame_id=150,
            timestamp_utc=self.timestamp,
        )
        self.assertEqual(other_camera.local_track_id, observation.local_track_id)
        self.assertNotEqual(other_camera.camera_id, observation.camera_id)
        self.assertNotIn("global_track_id", observation.to_dict())

    def test_batch_conversion_shares_frame_timestamp(self) -> None:
        tracks = [
            self.track,
            Track(6, (10.0, 20.0, 30.0, 40.0), 0.8),
        ]

        observations = observations_from_tracks(
            tracks,
            camera_id="CAM_01",
            frame_id=151,
            timestamp_utc=self.timestamp,
        )

        self.assertEqual(len(observations), 2)
        self.assertEqual(
            [observation.local_track_id for observation in observations],
            [5, 6],
        )
        self.assertEqual(
            {observation.timestamp_utc for observation in observations},
            {self.timestamp},
        )

    def test_to_dict_is_json_serializable_and_matches_proposed_contract(self) -> None:
        observation = Observation.from_track(
            self.track,
            camera_id="CAM_01",
            frame_id=150,
            timestamp_utc=self.timestamp,
        )

        serialized = json.dumps(observation.to_dict())
        payload = json.loads(serialized)

        self.assertEqual(
            payload,
            {
                "event_type": "observation",
                "camera_id": "CAM_01",
                "timestamp_utc": self.timestamp,
                "local_track_id": 5,
                "bbox_xyxy": [120.0, 80.0, 260.0, 420.0],
                "detector_confidence": 0.94,
                "frame_id": 150,
                "appearance_embedding": None,
            },
        )

    def test_to_dict_serializes_a_valid_appearance_embedding(self) -> None:
        observation = Observation.from_track(
            self.track,
            camera_id="CAM_01",
            frame_id=150,
            timestamp_utc=self.timestamp,
            appearance_embedding=(0.6, 0.8),
        )

        payload = json.loads(json.dumps(observation.to_dict()))

        self.assertEqual(payload["appearance_embedding"], [0.6, 0.8])

    def test_rejects_invalid_appearance_embeddings(self) -> None:
        for embedding in ((), (float("nan"),), (float("inf"),), (True, 0.5)):
            with self.subTest(embedding=embedding):
                with self.assertRaises(ValueError):
                    Observation.from_track(
                        self.track,
                        camera_id="CAM_01",
                        frame_id=150,
                        timestamp_utc=self.timestamp,
                        appearance_embedding=embedding,
                    )

    def test_default_timestamp_is_utc_iso8601(self) -> None:
        observation = Observation.from_track(
            self.track,
            camera_id="CAM_01",
            frame_id=0,
        )

        parsed = datetime.fromisoformat(observation.timestamp_utc.replace("Z", "+00:00"))
        self.assertEqual(parsed.utcoffset().total_seconds(), 0)
        self.assertTrue(observation.timestamp_utc.endswith("Z"))

    def test_rejects_invalid_bounding_boxes(self) -> None:
        invalid_boxes = (
            (-1.0, 0.0, 10.0, 10.0),
            (0.0, 0.0, 0.0, 10.0),
            (5.0, 0.0, 4.0, 10.0),
            (0.0, 8.0, 10.0, 7.0),
            (0.0, 0.0, float("inf"), 10.0),
            (0.0, 0.0, float("nan"), 10.0),
            (0.0, 0.0, 10.0),
            (0.0, 0.0, "10.0", 10.0),
        )
        for bbox_xyxy in invalid_boxes:
            with self.subTest(bbox_xyxy=bbox_xyxy):
                with self.assertRaises(ValueError):
                    Observation(
                        camera_id="CAM_01",
                        local_track_id=5,
                        bbox_xyxy=bbox_xyxy,
                        detector_confidence=0.94,
                        frame_id=150,
                        timestamp_utc=self.timestamp,
                    )

    def test_rejects_invalid_confidence_and_missing_camera_id(self) -> None:
        for confidence in (-0.01, 1.01, float("inf"), float("nan")):
            with self.subTest(confidence=confidence):
                with self.assertRaises(ValueError):
                    Observation(
                        camera_id="CAM_01",
                        local_track_id=5,
                        bbox_xyxy=self.track.bbox_xyxy,
                        detector_confidence=confidence,
                        frame_id=150,
                        timestamp_utc=self.timestamp,
                    )

        for camera_id in ("", "   ", None):
            with self.subTest(camera_id=camera_id):
                with self.assertRaises(ValueError):
                    Observation.from_track(
                        self.track,
                        camera_id=camera_id,
                        frame_id=150,
                        timestamp_utc=self.timestamp,
                    )

    def test_rejects_non_utc_timestamp(self) -> None:
        for timestamp in ("not-a-timestamp", "2026-12-01T09:30:00"):
            with self.subTest(timestamp=timestamp):
                with self.assertRaises(ValueError):
                    Observation.from_track(
                        self.track,
                        camera_id="CAM_01",
                        frame_id=150,
                        timestamp_utc=timestamp,
                    )


if __name__ == "__main__":
    unittest.main()
