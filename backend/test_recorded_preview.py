import base64
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from backend.identity.target_manager import TargetManager
from backend.playback import PlaybackController
from backend.playback_api import recorded_frame
from backend.test_playback_pipeline import FakeExtractor


class PreviewTests(unittest.TestCase):
    def test_coherent_preview_during_tracking_and_full_resolution_still(self):
        snapshots=[]
        class Tracker:
            def track(self, image):
                views=engine.snapshot()['cameras']
                snapshots.append([v['source_time_s'] for v in views.values()])
                return []

        def frames(path):
            frame=np.zeros((720,1280,3),np.uint8)
            for i in range(11):
                yield i,i/25,frame

        engine=PlaybackController(TargetManager(),lambda *args:Tracker(),FakeExtractor,frames)
        with tempfile.TemporaryDirectory() as directory:
            paths={f'CAM_0{i}':Path(directory)/f'{i}.mp4' for i in range(1,5)}
            for path in paths.values():
                path.touch()
            engine.start(paths,frame_stride=5)
            engine.thread.join(15)
        self.assertEqual(engine.state,'finished',engine.error)
        self.assertEqual(snapshots,[[]]*4+[[0.]*4]*4+[[.2]*4]*4)
        view=engine.snapshot()['cameras']['CAM_01']
        self.assertEqual((view['width'],view['height']),(1280,720))
        def shape(data):
            return cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR).shape[:2]
        self.assertEqual(shape(base64.b64decode(view['image_base64'])),(540,960))
        with patch('backend.playback_api.playback',engine):
            self.assertEqual(shape(recorded_frame('CAM_01').body),(720,1280))
        engine.stop()
        self.assertFalse(engine.calibration_frames)
