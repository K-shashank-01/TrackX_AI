"""Metric calculation checks using synthetic coordinates."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from backend.spatial_metrics import main, stationary_jitter


class SpatialMetricTests(unittest.TestCase):
    def test_rms_is_distance_around_mean_not_distance_from_origin(self):
        samples = [{"t_ms": 0, "x_m": 9.9, "y_m": 20}, {"t_ms": 100, "x_m": 10.1, "y_m": 20}]
        report = stationary_jitter(samples)
        self.assertAlmostEqual(report["rms_jitter_m"], 0.1)
        self.assertEqual(report["sample_count"], 2)

    def test_bad_timestamps_and_nonfinite_coordinates_are_rejected(self):
        for samples in ([{"t_ms": 0, "x_m": 1, "y_m": 2}] * 2,
                        [{"t_ms": 0, "x_m": 1, "y_m": 2}, {"t_ms": 1, "x_m": float("nan"), "y_m": 2}]):
            with self.assertRaises(ValueError):
                stationary_jitter(samples)

    def test_cli_reports_failed_calibration_without_discarding_errors(self):
        data = {"homography": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "image_size": [100, 100],
                "held_out_points": [{"image_xy": [1, 1], "floor_xy_m": [2, 1]}]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(main(["calibration", str(path)]), 0)
            report = json.loads(out.getvalue())
            self.assertFalse(report["accepted"])
            self.assertEqual(report["max_error_m"], 1)


if __name__ == "__main__":
    unittest.main()
