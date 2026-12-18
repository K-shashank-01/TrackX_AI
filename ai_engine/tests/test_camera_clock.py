import unittest
from ai_engine.camera_clock import CameraClock, SyncStatus, temporal_relation


class CameraClockTests(unittest.TestCase):
    def test_unknown_never_invents_zero_offset(self):
        c = CameraClock('PF', 'HallWide', SyncStatus.UNKNOWN)
        self.assertIsNone(c.to_global(3))
        self.assertEqual(temporal_relation(None, (3, .1)), 'unknown')

    def test_affine_conversion_and_bounded_comparison(self):
        c = CameraClock('PF', 'HallWide', SyncStatus.BOUNDED_UNCERTAINTY, .2, 1.001, .1, 'test')
        t, uncertainty = c.to_global(10)
        self.assertAlmostEqual(t, 10.21)
        self.assertEqual(temporal_relation((t, uncertainty), (10.25, .05)), 'compatible')
        self.assertEqual(temporal_relation((t, uncertainty), (11, .05)), 'incompatible')

    def test_inconsistent_parameters_rejected(self):
        with self.assertRaises(ValueError):
            CameraClock('PF', 'HallWide', SyncStatus.UNKNOWN, 0, 1, 0)
        with self.assertRaises(ValueError):
            CameraClock('PF', 'HallWide', SyncStatus.VERIFIED, 0, 1, 0)
        with self.assertRaises(ValueError):
            CameraClock('PF', 'HallWide', SyncStatus.VERIFIED, 0, -1, 0, 'evidence')


if __name__ == '__main__':
    unittest.main()
