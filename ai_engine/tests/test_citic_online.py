import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from ai_engine.citic_online import CAMERAS, run


class FakeTracker:
    instances = []
    def __init__(self, camera, **kwargs):
        self.camera = camera
        self.calls = 0
        FakeTracker.instances.append(self)
    def track(self, image):
        self.calls += 1
        return [SimpleNamespace(local_track_id=1, bbox_xyxy=(1, 2, 3, 4), confidence=.9)]


def frames(path, clock):
    for i in range(3):
        yield SimpleNamespace(frame_index=i, camera_time_s=i/25, duplicate=(i==1), image=None)


class CiticRunnerTests(unittest.TestCase):
    def test_independent_trackers_unknown_timing_and_duplicate_skip(self):
        FakeTracker.instances = []
        with tempfile.TemporaryDirectory() as d:
            for name in CAMERAS: (Path(d)/(name+'.mp4')).touch()
            events = []
            with patch('ai_engine.citic_online.iter_camera_frames', side_effect=frames):
                report = run(d, 'model.pt', events.append, tracker_factory=FakeTracker)
        self.assertEqual(len(FakeTracker.instances), 5)
        self.assertEqual([t.calls for t in FakeTracker.instances], [2]*5)
        self.assertEqual(len([e for e in events if e['type']=='observations']), 10)
        self.assertTrue(all(e['global_time_s'] is None for e in events if e['type']=='observations'))
        self.assertEqual(report['sync_status'], 'UNKNOWN')
        self.assertEqual(len([e for e in events if e['type']=='end_of_stream']), 5)

    def test_missing_camera_fails_before_loading_tracker(self):
        FakeTracker.instances = []
        with tempfile.TemporaryDirectory() as d, self.assertRaises(FileNotFoundError):
            run(d, 'model.pt', lambda _: None, tracker_factory=FakeTracker)
        self.assertEqual(FakeTracker.instances, [])
