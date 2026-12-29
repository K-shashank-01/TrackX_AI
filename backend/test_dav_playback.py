"""Use only synthetic DHAV packets. No recorder files or model downloads."""
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.main import app
from backend.playback import PlaybackController, RecordingError, video_frames
from backend.identity.target_manager import TargetManager
from backend.test_playback_pipeline import FakeExtractor, FakeTracker


def synthetic_dav(times):
    # One 64x48 MJPEG channel with DHAV dimensions, codec and rate extensions.
    packets = []
    for i, ms in enumerate(times):
        image = np.full((48, 64, 3), i * 20, np.uint8)
        jpeg = cv2.imencode('.jpg', image)[1].tobytes()
        size = len(jpeg) + 40
        date = (25 << 26) | (1 << 22) | (1 << 17) | (ms // 1000)
        header = struct.pack('<4s4BIIIHBB', b'DHAV', 253, 0, 0, 0, i+1, size, date, ms, 8, 0)
        packets.append(header + bytes([128,0,8,6,129,0,3,10]) + jpeg + struct.pack('<4sI', b'dhav', size))
    return b''.join(packets)


class DavPlaybackTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch('backend.playback_api.VIDEO_DIR', self.root))

    def test_irregular_dav_pts_across_second_boundary(self):
        path = self.root / 'sample.DAV'
        path.write_bytes(synthetic_dav([0, 100, 210, 305, 1000, 1100]))
        frames = list(video_frames(path))
        self.assertEqual([row[1] for row in frames], [0., .1, .21, .305, 1., 1.1])
        self.assertEqual(frames[-1][2].shape, (48, 64, 3))

    def test_four_dav_channels_in_recorded_pipeline(self):
        engine = PlaybackController(TargetManager(), lambda *args: FakeTracker(), FakeExtractor)
        names = ['1.dav', '2.DAV', '3.dAv', '4.dav']
        for name in names:
            (self.root / name).write_bytes(synthetic_dav([0, 100, 210]))
        with patch('backend.playback_api.playback', engine):
            response = TestClient(app).post('/api/playback/start', json={
                'files': names, 'device': 'cpu', 'frame_stride': 1})
            self.assertEqual(response.status_code, 200, response.text)
            engine.thread.join(20)
            state = engine.snapshot()
            self.assertEqual(state['state'], 'finished', state['error'])
            self.assertFalse(engine.time_verified)
            self.assertEqual(len(state['cameras']), 4)
            for camera in state['cameras'].values():
                self.assertEqual(camera['video_time_s'], .21)

    def test_invalid_file_is_rejected_without_disclosing_path(self):
        bad = self.root / 'private.DAV'
        bad.write_bytes(b'not a video')
        with self.assertRaises(RecordingError) as error:
            list(video_frames(bad))
        self.assertNotIn(bad.name, str(error.exception))

    def test_only_local_filenames_allowed(self):
        client = TestClient(app)
        for name in ('../outside.dav', r'..\outside.DAV', 'absent.dav', 'test.txt', 'x:stream.dav'):
            response = client.post('/api/playback/start', json={'files': [name]})
            self.assertEqual(response.status_code, 422)
            self.assertIn('CAM_01', response.json()['detail'])
