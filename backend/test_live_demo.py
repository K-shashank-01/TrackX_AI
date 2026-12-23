import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from threading import Event
from unittest.mock import patch

from ai_engine.local_tracker import Track
from backend.identity.calibration import Calibration
from backend.identity.target_manager import TargetManager
from backend.playback import PlaybackController
from backend.test_playback_pipeline import FakeExtractor, fake_frames
from backend.test_selected_target import evidence


class LiveDemoTests(unittest.TestCase):
    def test_unscored_people_block_recovery_unless_provably_out_of_reach(self):
        from backend.playback import unscored_excluded
        item=dict(local_track_id=2,bbox_xyxy=(1,2,3,4),feet_visible=True)
        def excluded(point):
            return unscored_excluded([item],{1},lambda box:point,(0,0),.5,.2)
        self.assertFalse(excluded(None))
        self.assertFalse(excluded((1,0)))
        self.assertTrue(excluded((8,0)))
        item['feet_visible']=False
        self.assertFalse(excluded((8,0)))

    def test_click_rejected_after_same_id_changes_appearance(self):
        m = TargetManager()
        m.record(evidence())
        m.record(evidence('new', frame=2, time=1.1, embedding=[0.,1.]+[0.]*510))
        with self.assertRaisesRegex(ValueError, 'Appearance changed'):
            m.select('1', 1, 1.)
        self.assertIsNone(m.global_id)

    def test_lookalikes_interrupt_same_camera_recovery(self):
        from backend.identity.association import Candidate, CandidateAssociator
        a = CandidateAssociator()
        vector = evidence().embedding
        for i in range(1, 6):
            people = [Candidate(('r','C1','s',j,0),vector,(1,1),i/10,1.)
                      for j in range(2 if i == 3 else 1)]
            result = a.evaluate('C1',people,(vector,),(1,1),0.,.1,True,True,local_return=True)
            self.assertNotEqual(result['status'], 'eligible')
            if i == 3: self.assertEqual(result['status'], 'unresolved')

    def test_retained_click_uses_exact_observation(self):
        m = TargetManager()
        e = replace(evidence(), embedding=None)
        m.record(e, pending=(object(), FakeExtractor()))
        m.record(evidence('2', frame=2, time=1.1))
        m.prepare_reference('1')
        with self.assertRaises(ValueError):
            m.select('1', 1, 1.1)
        m.select('1', 1, 1.)
        self.assertEqual(m.last_by_camera['C1'].frame_id, 1)
        m.clear()
        with self.assertRaises(ValueError):
            m.select('1', 1, 1.)

    def test_live_click_gap_changed_id_and_simultaneous_possible_match(self):
        displayed, resume = Event(), Event()
        def frames(path):
            _, _, image = next(fake_frames(path))
            for i in range(26):
                if i == 1 and path.stem == '1':
                    displayed.set()
                    resume.wait(5)
                yield i, i/20, image

        class Tracker:
            def __init__(self, camera, *_):
                self.camera, self.i = camera, -1

            def track(self, frame):
                self.i += 1
                if self.camera == 'CAM_01' and 2 <= self.i < 12:
                    return []
                return [Track(3 if self.i < 12 or self.camera == 'CAM_02' else 8,
                              (20, 20, 100, 180), .99)]

        class Registry:
            error_m = {'CAM_01': {'p95': .1}}
            def snapshot(self):
                return {'cameras': {'CAM_01': 'validated by supplied points'}}
            def project(self, *args):
                return (1., 2.)

        with tempfile.TemporaryDirectory() as folder, patch('backend.identity.calibration_api.registry', Registry()):
            paths = {f'CAM_0{i}': Path(folder)/f'{i}.mp4' for i in (1, 2)}
            for path in paths.values():
                path.touch()
            m = TargetManager()
            player = PlaybackController(m, Tracker, FakeExtractor, frames)
            player.start(paths, frame_stride=1)
            self.assertTrue(displayed.wait(10))
            state = player.snapshot()
            t = state['cameras']['CAM_01']['tracks'][0]
            m.select(t['observation_id'], 0, 0.)
            self.assertFalse(player.pause_flag.is_set())
            resume.set()
            player.thread.join(8)
            self.assertEqual(player.state, 'finished', player.error)
            self.assertEqual(m.members['CAM_01'][3], 8)
            self.assertEqual(m.membership_methods['CAM_01'], 'reacquired')
            self.assertEqual(player.cameras['CAM_02']['shadow_match']['status'], 'candidate')
            self.assertNotIn('CAM_02', m.members)
            self.assertEqual(len(m.original_references), 1)

    def test_scaled_foot_point_and_coverage(self):
        calibration = Calibration('C1', 'test', ((1,0,0),(0,1,0),(0,0,1)),
                                  (100,200), ((0,0),(80,0),(80,100),(0,100)), 1., True)
        self.assertEqual(calibration.project((20,30,60,160),(200,400)), (20.,80.))
        self.assertIsNone(calibration.project((20,30,60,240),(200,400)))
