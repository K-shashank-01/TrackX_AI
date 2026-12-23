import time
import unittest
from unittest.mock import patch
from backend.identity.association import Candidate, CandidateAssociator
from backend.identity.target_manager import TargetManager
from backend.playback import PlaybackController
from backend.test_selected_target import evidence

V = [1.] + [0.] * 511

class RecoveryTests(unittest.TestCase):
    def test_single_reference_can_suggest_but_never_confirm(self):
        a=CandidateAssociator()
        for t in (1.,1.1,1.2):
            result=a.evaluate('C2',[Candidate(('run','C2','s',1,0),V,(1,1),t,.9)],(V,),
                              (1,1),0,.1,True,True)
        self.assertEqual(result['status'],'candidate')
        self.assertEqual(result['observations'],3)
        self.assertIn('five verified references',result['reason'])
    def test_ambiguous_appearance_never_suggests(self):
        a=CandidateAssociator(); candidates=[Candidate(('r','C2','s',i,0),V,(1,1),1,.9) for i in (1,2)]
        result=a.evaluate('C2',candidates,(V,))
        self.assertEqual(result['status'],'unresolved')
        self.assertIn('competing',result['reason'])
        weak=a.evaluate('C2',candidates,([0.,1.]+[0.]*510,))
        self.assertIn('below',weak['reason'])
    def test_possible_map_marker_is_not_confirmed_or_recorded(self):
        manager=TargetManager(); manager.record(evidence(camera='CAM_01')); manager.select('1',1,1.)
        manager.invalidate_camera('CAM_01')
        controller=PlaybackController(manager); controller.state='running'; controller.camera_ids=('CAM_01','CAM_02')
        key=('run','CAM_02','stream',7,0)
        controller.cameras={'CAM_02':{'width':100,'height':100,'_updated_monotonic':time.monotonic(),
            'tracks':[{'local_track_id':7,'bbox_xyxy':[1,2,3,4],'source_time_s':2.,'feet_visible':True}],
            'shadow_match':{'status':'candidate','key':key,'score':.9,'observations':3,'reason':'timing unverified'}}}
        class Registry:
            error_m={}
            def snapshot(self): return {'cameras':{}}
            def project(self,*args): return (1.,2.)
        with patch('backend.identity.calibration_api.registry',Registry()): state=controller.snapshot()
        self.assertEqual(state['provisional_position']['status'],'possible identity match')
        self.assertIsNone(state['position']); self.assertEqual(state['trajectory'],[])
        self.assertEqual(state['target']['memberships'],[])
        controller.cameras['CAM_02']['tracks'][0]['feet_visible']=False
        with patch('backend.identity.calibration_api.registry',Registry()):
            self.assertIsNone(controller.snapshot()['provisional_position'])
    def test_stale_outside_coverage_explains_both_failures(self):
        manager=TargetManager(); manager.record(evidence(camera='CAM_01')); manager.select('1',1,1.)
        controller=PlaybackController(manager); controller.state='running'; controller.camera_ids=('CAM_01',)
        controller.cameras={'CAM_01':{'width':100,'height':100,'_updated_monotonic':time.monotonic()-10,
            'tracks':[{'local_track_id':1,'bbox_xyxy':[1,2,3,4],'source_time_s':1.,'feet_visible':True}]}}
        class Registry:
            error_m={}
            def snapshot(self): return {'cameras':{'CAM_01':'validated by supplied points'}}
            def project(self,*args): return None
        with patch('backend.identity.calibration_api.registry',Registry()): state=controller.snapshot()
        self.assertIsNone(state['position']); self.assertIsNone(state['last_known_position'])
        self.assertIn('frame is old',state['position_reason'])
        self.assertIn('outside calibrated coverage',state['position_reason'])

if __name__=='__main__': unittest.main()
