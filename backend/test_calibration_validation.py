"""Synthetic examples; these are not measurements of the actual floor."""

import unittest

from backend.calibration_validation import fit_metric_calibration, validate_held_out


class CalibrationValidationTests(unittest.TestCase):
    def test_reports_metric_errors_and_rejects_poor_median(self):
        matrix = [[0.1, 0, 0], [0, 0.1, 0], [0, 0, 1]]
        points = [
            {"image_xy": [10, 20], "floor_xy_m": [1, 2]},
            {"image_xy": [20, 20], "floor_xy_m": [2.8, 2]},
            {"image_xy": [30, 20], "floor_xy_m": [3.4, 2]},
        ]
        result = validate_held_out(matrix, [100, 100], points)
        self.assertAlmostEqual(result["median_error_m"], 0.4)
        self.assertAlmostEqual(result["max_error_m"], 0.8)
        self.assertFalse(result["accepted"])

    def test_rejects_out_of_frame_and_infinite_projection(self):
        identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        with self.assertRaises(ValueError):
            validate_held_out(identity, [100, 100], [{"image_xy": [100, 0], "floor_xy_m": [0, 0]}])
        with self.assertRaises(ValueError):
            validate_held_out([[1, 0, 0], [0, 1, 0], [1, 0, 0]], [100, 100],
                              [{"image_xy": [0, 0], "floor_xy_m": [0, 0]}])

    def test_rejects_empty_validation_set(self):
        with self.assertRaises(ValueError):
            validate_held_out([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [100, 100], [])

    def test_fit_with_independent_synthetic_landmark(self):
        fit = [{"image_xy": [x, y], "floor_xy_m": [x / 10, y / 10]}
               for x, y in [(0, 0), (90, 0), (90, 90), (0, 90)]]
        held = [{"image_xy": [50, 50], "floor_xy_m": [5, 5]}]
        result = fit_metric_calibration([100, 100], fit, held, [0, 0, 10, 10])
        self.assertTrue(result["validation"]["accepted"])
        with self.assertRaises(ValueError):
            fit_metric_calibration([100, 100], fit, [fit[0]], [0, 0, 10, 10])


if __name__ == "__main__":
    unittest.main()
