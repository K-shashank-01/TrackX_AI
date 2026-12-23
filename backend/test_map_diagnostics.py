import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.identity.fusion import PositionFilter
from backend.identity.target_manager import TargetManager
from backend.identity.calibration_export import normalize_camera_id
from backend.playback import PlaybackController
from backend.test_playback_pipeline import FakeTracker, FakeExtractor, fake_frames
from backend.test_selected_target import evidence


class Registry:
    error_m = {'CAM_01': {'p95': .1}}
    def __init__(self, allowed=True): self.allowed = allowed
    def snapshot(self): return {'cameras': {'CAM_01': 'validated by supplied points'}}
    def project(self, camera, box, size, feet):
        return (1., 2.) if self.allowed and feet else None


class MapDiagnosticTests(unittest.TestCase):
    def test_moving_possible_match_preserves_confirmed_history(self):
        controller=self.controller(True)
        registry=Registry()
        with patch('backend.identity.calibration_api.registry',registry):
            first=controller.snapshot()['position']
            controller.target.invalidate_camera('CAM_01')
            track=dict(local_track_id=7,feet_visible=True,bbox_xyxy=[1,2,3,4])
            controller.cameras['CAM_02']=dict(width=100,height=100,tracks=[track],
                _updated_monotonic=time.monotonic(),shadow_match=dict(key=('run','CAM_02','s',7,0),
                status='candidate',score=.92,observations=4))
            registry.project=lambda *args:(track['source_time_s'],2.)
            for stamp in (3.,3.1,3.2,3.3):
                track['source_time_s']=stamp
                state=controller.snapshot()
                self.assertEqual(state['last_known_position'],first)
                self.assertIsNone(state['position'])
                self.assertEqual(state['trajectory'],[first])
                if stamp<3.2: self.assertIsNone(state['provisional_position'])
            self.assertGreater(state['provisional_position']['x_m'],3.2)
            self.assertEqual(state['target']['memberships'],[])
            view=controller.cameras['CAM_02']
            view.update(tracks=[],shadow_match=None,source_time_s=3.5)
            lost=controller.snapshot()
            self.assertIsNone(lost['provisional_position'])
            self.assertEqual(lost['held_estimate']['x_m'],state['provisional_position']['x_m'])
            self.assertEqual(lost['last_known_position'],first)
            view['source_time_s']=4.1
            older=controller.snapshot()
            self.assertAlmostEqual(older['held_estimate']['age_s'],.8)
            self.assertEqual(older['held_estimate']['x_m'],lost['held_estimate']['x_m'])
            self.assertEqual(older['last_known_position'],first)
            self.assertEqual(older['trajectory'],[first])

    def test_short_gap_keeps_filter_and_jump_holds_last(self):
        controller=self.controller(True)
        view=controller.cameras['CAM_01']
        track=view['tracks'][0]
        registry=Registry()
        with patch('backend.identity.calibration_api.registry',registry):
            first=controller.snapshot()['position']
            view['tracks']=[]
            self.assertEqual(controller.snapshot()['last_known_position'],first)
            view['tracks']=[track]
            track['source_time_s']=1.2
            registry.project=lambda *args:(1.1,2.)
            new=controller.snapshot()['position']
            self.assertTrue(new['break_before'])
            self.assertTrue(1 < new['x_m'] < 1.1)
            track['source_time_s']=1.3
            registry.project=lambda *args:(12.,2.)
            state=controller.snapshot()
            self.assertIsNone(state['position'])
            self.assertEqual(state['last_known_position'],new)
            self.assertEqual(len(state['trajectory']),2)

    def test_camera_switch_needs_distinct_consistent_samples(self):
        from backend.identity.fusion import MotionGate
        gate=MotionGate()
        last=dict(camera_id='A',source_time_s=8.,raw_x_m=1.,raw_y_m=1.)
        for t in (1.,1.,1.1,1.1):
            self.assertFalse(gate.accept(last,'B',(4.,3.),t,False))
        self.assertTrue(gate.accept(last,'B',(4.1,3.),1.2,False))
        self.assertFalse(gate.accept(last,'B',(12.,3.),8.1,True))

    def controller(self, feet, age=0):
        manager = TargetManager(); manager.record(evidence(camera='CAM_01')); manager.select('1',1,1.)
        controller = PlaybackController(manager); controller.filter = PositionFilter()
        controller.camera_ids = ('CAM_01',); controller.state='running'
        controller.cameras = {'CAM_01': {'width':100,'height':100,'tracks':[{'local_track_id':1,'bbox_xyxy':[1,2,3,4],'feet_visible':feet,'source_time_s':1.}], '_updated_monotonic':time.monotonic()-age}}
        return controller
    def test_uncertain_feet_show_only_provisional(self):
        with patch('backend.identity.calibration_api.registry', Registry()):
            state=self.controller(False).snapshot()
        self.assertIsNone(state['position']); self.assertEqual(state['provisional_position']['x_m'],1.)
        self.assertEqual(state['trajectory'],[])
    def test_outside_coverage_is_not_projected(self):
        with patch('backend.identity.calibration_api.registry', Registry(False)):
            state=self.controller(False).snapshot()
        self.assertIsNone(state['provisional_position']); self.assertIn('coverage',state['position_reason'])
    def test_last_position_does_not_hide_current_coverage_failure(self):
        controller=self.controller(True)
        with patch('backend.identity.calibration_api.registry', Registry()):
            observed=controller.snapshot()['position']
        with patch('backend.identity.calibration_api.registry', Registry(False)):
            state=controller.snapshot()
        self.assertIsNotNone(observed)
        self.assertEqual(state['last_known_position'],observed)
        self.assertIn('coverage',state['position_reason'])

    def test_stale_first_observation_is_last_seen(self):
        with patch('backend.identity.calibration_api.registry', Registry()):
            state=self.controller(True,10).snapshot()
        self.assertIsNone(state['position']); self.assertEqual(state['last_known_position']['x_m'],1.)
        self.assertEqual(state['trajectory'],[])
    def test_camera_ids_above_nine(self):
        self.assertEqual(normalize_camera_id('cam10'),'CAM_10')
        self.assertEqual(normalize_camera_id('CAM_010'),'CAM_10')
    def test_twelve_camera_sources(self):
        with tempfile.TemporaryDirectory() as folder:
            paths={f'CAM_{i:02d}':Path(folder)/f'{i}.mp4' for i in range(1,13)}
            for path in paths.values(): path.touch()
            controller=PlaybackController(TargetManager(),lambda *args:FakeTracker(),FakeExtractor,fake_frames)
            controller.start(paths); controller.thread.join(20)
            self.assertEqual(controller.snapshot()['state'],'finished',controller.error)
            self.assertEqual(len(controller.cameras),12)

if __name__ == '__main__': unittest.main()
