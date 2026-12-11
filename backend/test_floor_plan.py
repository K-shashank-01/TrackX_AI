import tempfile
import unittest
from pathlib import Path

from backend.floor_plan import FloorPlanStore
from backend.track_registry import TrackRegistry


REFERENCE_POINTS = [
    {"video_x": 0, "video_y": 0, "map_x": 0, "map_y": 0},
    {"video_x": 100, "video_y": 0, "map_x": 1000, "map_y": 0},
    {"video_x": 100, "video_y": 100, "map_x": 1000, "map_y": 1000},
    {"video_x": 0, "video_y": 100, "map_x": 0, "map_y": 1000},
]


class FloorPlanStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.store = FloorPlanStore(Path(self.temp_dir.name) / "floor_plan.json")

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_maps_the_detection_bottom_center_with_a_camera_calibration(self):
        self.store.save_calibration("CAM_01", REFERENCE_POINTS)

        position = self.store.map_ground_point("CAM_01", [40, 10, 60, 50])

        self.assertEqual(position["status"], "calibrated")
        self.assertAlmostEqual(position["x"], 500.0)
        self.assertAlmostEqual(position["y"], 500.0)

    def test_never_invents_a_position_without_calibration(self):
        self.assertIsNone(self.store.map_ground_point("CAM_01", [40, 10, 60, 50]))

    def test_provisional_calibration_only_maps_points_inside_reference_area(self):
        self.store.save_calibration("CAM_01", REFERENCE_POINTS)
        self.store._config["camera_calibrations"]["CAM_01"]["provisional"] = True
        inside = self.store.map_ground_point("CAM_01", [40, 10, 60, 50])
        self.assertEqual(inside["status"], "provisional")
        self.assertIsNone(inside["confidence"])
        self.assertIsNone(self.store.map_ground_point("CAM_01", [110, 10, 130, 50]))

    def test_rejects_mapped_points_outside_configured_walkable_regions(self):
        self.store.save_calibration("CAM_01", REFERENCE_POINTS)
        self.store.update_layout(
            [],
            [{"name": "corridor", "points": [{"x": 0, "y": 0}, {"x": 400, "y": 0}, {"x": 400, "y": 1000}, {"x": 0, "y": 1000}]}],
            [],
        )

        self.assertIsNone(self.store.map_ground_point("CAM_01", [40, 10, 60, 50]))


class TrackRegistryTests(unittest.TestCase):
    def test_reuses_a_global_id_only_for_an_explicit_confirmed_handoff(self):
        registry = TrackRegistry()
        source = registry.get_or_create("CAM_01", 7)
        independent = registry.get_or_create("CAM_02", 3)
        handoff = registry.confirm_handoff("CAM_01", 7, "CAM_02", 9)

        self.assertNotEqual(source.global_track_id, independent.global_track_id)
        self.assertEqual(source.global_track_id, handoff.global_track_id)


if __name__ == "__main__":
    unittest.main()
