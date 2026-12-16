import importlib.util
import tempfile
import unittest
from pathlib import Path
import cv2
import numpy as np
from backend.playback import video_frames


class PTSReaderTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('av'), 'PyAV is required for PTS reading')
    def test_reads_ordered_source_timestamps(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'sample.mp4'
            writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),10,(32,32))
            self.assertTrue(writer.isOpened())
            for i in range(5): writer.write(np.full((32,32,3),i*40,dtype=np.uint8))
            writer.release()
            frames=list(video_frames(path))
            self.assertEqual(len(frames),5)
            self.assertAlmostEqual(frames[0][1],0)
            self.assertAlmostEqual(frames[-1][1],.4,places=2)
