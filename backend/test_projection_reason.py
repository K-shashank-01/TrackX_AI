"""Projection diagnostics use synthetic boxes and landmarks only."""
import unittest
from dataclasses import replace

from backend.identity.calibration_api import CalibrationRegistry
from backend.test_calibration_export import export


class ProjectionReasonTests(unittest.TestCase):
    def setUp(self):
        self.registry = CalibrationRegistry()
        self.data = export()
        self.camera = self.data['cameras'][0]
        points = [[0, 0], [5, 0], [5, 5], [0, 5]]
        self.camera.update(frame_size=[10, 10], image_points=points, floor_points=points,
                           H_image_to_meters=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                           validation_image_points=[[1, 1], [3, 3]],
                           validation_floor_points=[[1, 1], [3, 3]])

    def reason(self, bbox=(1, 1, 3, 4), size=(10, 10), feet=True):
        args = ('CAM_01', bbox, size, feet)
        before = self.registry.project(*args)
        reason = self.registry.projection_reason(*args)
        self.assertEqual(before, self.registry.project(*args))
        self.assertEqual(reason is None, before is not None)
        return reason

    def test_missing_unvalidated_and_reconnected(self):
        self.assertIn('Import', self.reason())
        self.registry.load(export())
        self.assertIn('camera order', self.reason())
        self.camera.update(validation_floor_points=[[2, 1], [4, 3]])
        self.registry.load(self.data)
        self.assertIn('1.000 m', self.reason())
        self.registry.floor.statuses['CAM_01'] = 'revalidate after reconnect'
        self.assertIn('reconnected', self.reason())

    def test_visible_boundary_hidden_and_scaled_outside(self):
        self.registry.load(self.data)
        self.assertIsNone(self.reason((8, 1, 12, 10), (20, 20)))
        self.assertIn('obscured', self.reason(feet=False))
        self.assertIn('(5, 6) px outside calibrated coverage',
                      self.reason((8, 1, 12, 12), (20, 20), False))
        self.assertIn('aspect ratio', self.reason((1, 1, 3, 8), (16, 10)))

    def test_bad_coverage_warning_does_not_block_valid_positions(self):
        self.camera.update(coverage_image_polygon=[[-1, 0], [5, 0], [5, 5], [0, 5]])
        self.registry.load(self.data)
        self.assertIsNone(self.reason())
        self.assertIn('Redraw', self.reason((1, 1, 3, 6)))

    def test_undefined_projection_and_invalid_inputs(self):
        self.registry.load(self.data)
        cameras = self.registry.floor.calibrations
        cameras['CAM_01'] = replace(cameras['CAM_01'], matrix=((1,0,0),(0,1,0),(0,-.25,1)))
        self.assertIn('undefined', self.reason())
        self.assertIn('Invalid', self.registry.projection_reason('CAM_01', [0,0,0,0], (10,10), True))
