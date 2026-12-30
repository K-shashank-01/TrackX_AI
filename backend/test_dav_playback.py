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
from backend.dav_timing import DavClock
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
        date = ((25 << 26) | (1 << 22) | (1 << 17) | ((ms // 3600000) << 12)
                | ((ms // 60000 % 60) << 6) | (ms // 1000 % 60))
        header = struct.pack('<4s4BIIIHBB', b'DHAV', 253, 0, 0, 0, i+1, size, date, ms % 65536, 8, 0)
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

    def test_duplicate_missing_and_hour_of_recording(self):
        clock = DavClock(25)
        times = [clock.advance(t) for t in [None, 10, 10, None, 10.16]]
        self.assertTrue(all(a < b for a, b in zip(times, times[1:])))
        clock = DavClock(25)
        previous = -1
        for i in range(90001):
            t = clock.advance((i-1 if i == 72000 else i)/25)
            self.assertGreater(t, previous)
            previous = t
        self.assertAlmostEqual(previous, 3600)
        self.assertEqual(clock.repairs, 1)

    def test_dav_wrap_excursion_vs_real_gap(self):
        import av
        path = self.root / 'wrap.dav'
        path.write_bytes(synthetic_dav([0,100,200,100,200,300,1000,1100]))
        stamps = [t for _,t,_ in video_frames(path)]
        self.assertEqual(len(stamps), 8)
        self.assertTrue(all(a < b for a,b in zip(stamps, stamps[1:])))
        self.assertAlmostEqual(stamps[-1], 1.1)
        path.write_bytes(synthetic_dav([0,100,65100,65200,65300,65400,65500,65600,66000]))
        stamps = [t for _,t,_ in video_frames(path)]
        with av.open(str(path),format='dhav') as container:
            raw = [f.pts*f.time_base for f in container.decode(video=0)]
        self.assertGreater(stamps[2]-stamps[1],64.5)
        self.assertEqual(stamps,[float(t-raw[0]) for t in raw])

    def test_reset_during_seek_disables_verified_alignment(self):
        engine = PlaybackController(TargetManager(), lambda *args: FakeTracker(), FakeExtractor)
        path = self.root / 'reset.DAV'
        path.write_bytes(synthetic_dav([0,100,200,1000,1100,0,100]))
        timing = dict(offset_s=0, drift_s=0, duration_s=1.15, evidence='synthetic',
                      skew_start_s=0, skew_end_s=0)
        engine.start({'CAM_01':path}, timing={'CAM_01':timing}, start_time_s=1.25,frame_stride=1)
        engine.thread.join(10)
        state = engine.snapshot()
        self.assertEqual(state['state'], 'finished', state['error'])
        self.assertAlmostEqual(state['cameras']['CAM_01']['video_time_s'],1.3)
        self.assertGreater(state['timing_repairs']['CAM_01'],0)
        self.assertFalse(engine.time_verified)
        self.assertIn('unverified',state['time_quality'])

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

    def test_four_trimmed_dav_streams_batch_without_faking_same_time(self):
        batches=[]
        class Detector:
            def detect(self, images):
                batches.append(len(images))
                return images

            def update_detection(self, image, detection):
                if image is not detection:
                    raise AssertionError("wrong frame assignment")
                return []

        engine=PlaybackController(TargetManager(), lambda *args: Detector(), FakeExtractor)
        paths={f'CAM_0{i+1}':self.root/f'{i}.dav' for i in range(4)}
        for i,path in enumerate(paths.values()):
            path.write_bytes(synthetic_dav([j*100 for j in range(i+3)]))
        engine.start(paths,frame_stride=1,start_offsets_s=[0,.09,.18,.27])
        engine.thread.join(10)
        state=engine.snapshot()
        self.assertEqual(state['state'],'finished',state['error'])
        self.assertEqual(batches,[4,4,4])
        self.assertFalse(engine.time_verified)
        for i,camera in enumerate(paths):
            view=state['cameras'][camera]
            self.assertAlmostEqual(view['video_time_s'],.2+i*.1)
            self.assertAlmostEqual(view['source_time_s'],.2+i*.01)

    def test_reject_ambiguous_manual_alignment(self):
        engine=PlaybackController(TargetManager())
        for offsets,timing in [([],None),([-1],None),([float('nan')],None),([1],{})]:
            with self.assertRaises(ValueError):
                engine.start({'CAM_01':__file__},start_offsets_s=offsets,timing=timing)

    def test_only_local_filenames_allowed(self):
        client = TestClient(app)
        for name in ('../outside.dav', r'..\outside.DAV', 'absent.dav', 'test.txt', 'x:stream.dav'):
            response = client.post('/api/playback/start', json={'files': [name]})
            self.assertEqual(response.status_code, 422)
            self.assertIn('CAM_01', response.json()['detail'])
