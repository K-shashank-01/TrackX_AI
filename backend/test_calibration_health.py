import json
import unittest

from backend.calibration_health import health
from backend.identity.calibration_api import CalibrationRegistry
from backend.test_calibration_export import export


class CalibrationHealthTests(unittest.TestCase):
    def setUp(self):
        self.registry = CalibrationRegistry()
        self.data = export()
        self.camera = self.data["cameras"][0]
        points = [[0,0],[5,0],[5,5],[0,5]]
        self.camera.update(frame_size=[10,10], image_points=points, floor_points=points,
                           H_image_to_meters=[[1,0,0],[0,1,0],[0,0,1]])

    def summary(self, size=(10,10)):
        return health(self.registry, ["CAM_01"], {"CAM_01": size})["cameras"]["CAM_01"]

    def test_missing(self):
        self.assertFalse(health(None, ["CAM_04"], {})["loaded"])
        self.assertEqual(self.summary()["status"], "missing")
        self.registry.load(self.data)
        summary = health(self.registry, ["CAM_04","CAM_06"], {})
        self.assertEqual(summary["geometry"], "valid")
        self.assertEqual([v["status"] for v in summary["cameras"].values()], ["missing"] * 2)
        self.assertEqual(self.summary()["status"], "unverified")

    def test_valid_and_aspect_change_and_reconnect(self):
        self.camera.update(validation_image_points=[[1,1],[3,3]],validation_floor_points=[[1,1],[3,3]])
        self.registry.load(self.data)
        row = self.summary((20,20))
        self.assertEqual((row["status"], row["points"], row["validation_points"]), ("validated",4,2))
        self.assertEqual(row["coverage_pct"], 25.)
        self.assertEqual(row["p95_m"], 0)
        self.assertEqual(self.summary((16,9))["status"], "warning")
        self.assertEqual(self.summary(), row)
        self.registry.floor.statuses["CAM_01"] = "revalidate after reconnect"
        self.registry.error_m.clear()
        reconnected = self.summary()
        self.assertIn("reconnected", reconnected["reason"])
        self.assertIsNone(reconnected["p95_m"])

    def test_validation_failure_and_invalid_replacement(self):
        self.camera.update(validation_image_points=[[1,1],[3,3]],validation_floor_points=[[2,1],[4,3]])
        self.registry.load(self.data)
        row = self.summary()
        self.assertEqual((row["status"], row["p95_m"]), ("warning",1.0))
        self.assertNotIn("CAM_01", self.registry.error_m)
        self.camera["H_image_to_meters"][0][2] = 3
        with self.assertRaises(ValueError):
            self.registry.load(self.data)
        self.assertEqual(self.summary(), row)

    def test_invalid_evidence_is_redacted(self):
        self.camera.update(validation_image_points=[["private",1],[3,3]],validation_floor_points=[[1,1],[3,3]])
        self.registry.load(self.data)
        self.assertNotIn("private", json.dumps(self.summary()))
        self.assertEqual(self.summary()["status"], "warning")
