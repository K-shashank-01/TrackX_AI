import unittest
from unittest.mock import patch
import numpy as np
from ai_engine.camera_clock import CameraClock, SyncStatus
from ai_engine.async_video import iter_camera_frames


class Capture:
    def __init__(self):
        self.i = 0
        self.released = False
    def isOpened(self): return True
    def get(self, _): return 25.0
    def read(self):
        self.i += 1
        return (True, np.zeros((2, 2, 3), dtype=np.uint8)) if self.i <= 2 else (False, None)
    def release(self): self.released = True


class AsyncVideoTests(unittest.TestCase):
    def test_unknown_clock_and_duplicate(self):
        capture = Capture()
        with patch('ai_engine.async_video.cv2.VideoCapture', return_value=capture):
            frames = list(iter_camera_frames('unused', CameraClock('PF', 'HallWide', SyncStatus.UNKNOWN)))
        self.assertEqual([x.camera_time_s for x in frames], [0, .04])
        self.assertEqual([x.global_time_s for x in frames], [None, None])
        self.assertEqual([x.duplicate for x in frames], [False, True])
        self.assertTrue(capture.released)

    def test_verified_clock_converts(self):
        capture = Capture()
        clock = CameraClock('PF', 'HallWide', SyncStatus.VERIFIED, .2, 1., .01, 'test')
        with patch('ai_engine.async_video.cv2.VideoCapture', return_value=capture):
            frames = list(iter_camera_frames('unused', clock))
        self.assertAlmostEqual(frames[1].global_time_s, .24)
        self.assertEqual(frames[1].time_uncertainty_s, .01)


if __name__ == '__main__': unittest.main()
