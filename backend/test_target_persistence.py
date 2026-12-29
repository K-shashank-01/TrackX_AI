"""Regressions for losing, missing or failing to correct the followed person."""
import tempfile
import types
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ai_engine.local_tracker import Track
from backend.identity.association import Candidate, CandidateAssociator
from backend.identity.target_manager import TargetManager
from backend.playback import PlaybackController, resolve_device, video_frames
from backend.test_playback_pipeline import AutoVerifiedTarget, DiverseExtractor, FakeExtractor, many_frames
from backend.test_selected_target import evidence

IMAGE=np.random.default_rng(42).integers(0,256,(200,160,3),dtype=np.uint8)
CLEAR=(20,20,100,180)


def similar(score):
    return [score,(1-score*score)**.5]+[0.]*510


class AutoSelect(TargetManager):
    """Selects the first clear CAM_01 observation, as an operator would."""
    def record(self,e,pending=None):
        accepted=super().record(e,pending)
        if e.camera_id=='CAM_01' and self.global_id is None and e.embedding is not None:
            self.select(e.observation_id,e.frame_id,e.source_time_s)
        return accepted


def play(tracks,stride,frames,fps=100.):
    """tracks(camera, frame index) -> list of Track."""
    best=[0]
    class Tracker:
        def __init__(self,camera,*_): self.camera=camera; self.index=-stride
        def track(self,frame):
            self.index+=stride
            return tracks(self.camera,self.index)
    def source(path):
        for i in range(frames): yield i,i/fps,IMAGE
    class NoCalibration:
        error_m={}
        def snapshot(self): return {'cameras':{}}
        def project(self,*args): return None
    with tempfile.TemporaryDirectory() as folder, patch('backend.identity.calibration_api.registry',NoCalibration()):
        paths={c:Path(folder)/f'{c}.mp4' for c in ('CAM_01','CAM_02')}
        for path in paths.values(): path.touch()
        target=AutoSelect(); player=PlaybackController(target,Tracker,FakeExtractor,source)
        original=player.snapshot
        def snapshot():
            state=original()
            match=(state['cameras'].get('CAM_02') or {}).get('shadow_match') or {}
            best[0]=max(best[0],match.get('observations',0))
            return state
        player.snapshot=snapshot
        player.start(paths,frame_stride=stride); player.thread.join(20)
        members=dict(target.members)
        assert player.state=='finished',player.error
    return members,best[0]


def person(box=CLEAR,confidence=.99): return [Track(3,box,confidence)]


class PersistenceTests(unittest.TestCase):
    def test_matching_works_at_strides_that_skip_multiples_of_five(self):
        for stride in (7,9,11):
            with self.subTest(stride=stride):
                self.assertGreaterEqual(play(lambda *_:person(),stride,60)[1],3)

    def test_matching_works_on_low_frame_rate_recordings(self):
        self.assertGreaterEqual(play(lambda *_:person(),1,6,fps=2.)[1],3)

    def test_missed_detection_then_unclear_crop_keeps_the_person(self):
        def tracks(camera,index):
            if camera=='CAM_01' and index==20: return []
            if camera=='CAM_01' and index in (25,30): return person((0,20,80,180))
            return person()
        self.assertIn('CAM_01',play(tracks,5,80)[0])

    def test_return_that_is_never_verified_is_released(self):
        def tracks(camera,index):
            if camera=='CAM_01' and index==20: return []
            return person((0,20,80,180)) if camera=='CAM_01' and index>20 else person()
        self.assertNotIn('CAM_01',play(tracks,5,150)[0])

    def test_brief_similarity_dip_keeps_person_but_persistent_doubt_does_not(self):
        def follow(scores):
            m=TargetManager(); m.record(evidence()); m.select('1',1,1.)
            for i,score in enumerate(scores,2):
                m.record(evidence(str(i),frame=i,time=1+(i-1)*.4,embedding=similar(score)))
            return m
        self.assertIn('C1',follow([.9,.55,.9,.55,.9]).members)
        doubtful=follow([.55])
        self.assertEqual(doubtful.last_reliable_by_camera['C1'].observation_id,'1')
        self.assertNotIn('C1',follow([.55,.55,.55,.55]).members)
        self.assertNotIn('C1',follow([.30]).members)

    def test_operator_can_correct_a_wrong_track(self):
        m=TargetManager(); m.record(evidence()); chosen=m.select('1',1,1.)['global_track_id']
        m.record(replace(evidence('2'),local_track_id=9))
        with self.assertRaises(ValueError): m.confirm_gated_candidate('2')
        state=m.confirm_operator_match('2',1,1.)
        self.assertEqual(state['global_track_id'],chosen)
        self.assertEqual([x['local_track_id'] for x in state['memberships']],[9])
        m.record(replace(evidence('3',quality=.1),local_track_id=4))
        with self.assertRaises(ValueError): m.confirm_operator_match('3',1,1.)
        self.assertEqual(m.members['C1'][3],9)

    def test_confirmed_match_survives_normal_cross_camera_difference(self):
        # .50 between cameras is common for the same person; the track itself is stable.
        m=TargetManager(); m.record(evidence()); m.select('1',1,1.)
        m.record(evidence('b1',camera='C2',embedding=similar(.50))); m.confirm_operator_match('b1',1,1.)
        for i in range(2,8): m.record(evidence(f'b{i}',camera='C2',frame=i,time=1+i*.4,embedding=similar(.52)))
        self.assertIn('C2',m.members)
        m.record(evidence('swap',camera='C2',frame=9,time=5.,embedding=[0.,0.,1.]+[0.]*509))
        self.assertNotIn('C2',m.members)

    def test_operator_confirmation_adds_a_view_that_improves_matching(self):
        m=TargetManager(); m.record(evidence()); m.select('1',1,1.)
        def suggested():
            a=CandidateAssociator()
            for t in (1.,1.1,1.2):
                r=a.evaluate('C3',[Candidate(('r','C3','s',1,0),tuple(similar(.45)),None,t,.9)],m.original_references)
            return r['status']
        self.assertEqual(suggested(),'unresolved')
        m.record(evidence('b',camera='C2',embedding=similar(.50)))
        self.assertEqual(m.confirm_operator_match('b',1,1.)['reference_count'],2)
        self.assertEqual(suggested(),'candidate')

    def test_only_new_operator_confirmed_views_are_added(self):
        m=TargetManager(); m.record(evidence()); m.select('1',1,1.)
        m.record(evidence('auto',camera='C2',embedding=similar(.50))); m.confirm_gated_candidate('auto')
        self.assertEqual(len(m.original_references),1)
        m.record(evidence('same',camera='C3',embedding=similar(.97)))
        self.assertEqual(m.confirm_operator_match('same',1,1.)['reference_count'],1)
        for i in range(12):
            view=[0.]*512; view[0]=.5; view[i+2]=.75**.5
            m.record(evidence(f'v{i}',camera=f'D{i}',embedding=view)); m.confirm_operator_match(f'v{i}',1,1.)
        self.assertEqual(len(m.original_references),10)

    def test_correcting_a_confirmation_removes_its_wrong_view(self):
        m=TargetManager(); m.record(evidence()); m.select('1',1,1.); original=m.original_references[0]
        wrong=[0.,0.,1.]+[0.]*509
        m.record(evidence('wrong',camera='C2',embedding=wrong)); m.confirm_operator_match('wrong',1,1.)
        self.assertEqual(len(m.original_references),2)
        m.record(replace(evidence('right',camera='C2',embedding=similar(.5)),local_track_id=9))
        m.confirm_operator_match('right',1,1.)
        self.assertEqual(m.original_references,(original,m.observations['right'].embedding))
        # A later confirmation after losing them is another view, not a correction.
        m.invalidate_camera('C2')
        m.record(replace(evidence('later',camera='C2',frame=2,time=2.,embedding=[.7,0.,0.,.51**.5]+[0.]*508),local_track_id=12))
        self.assertEqual(m.confirm_operator_match('later',2,2.)['reference_count'],3)

    def test_moderate_similarity_suggests_but_does_not_confirm(self):
        refs=tuple(tuple(similar(1.)) for _ in range(5)); a=CandidateAssociator()
        for t in (1.,1.1,1.2,1.3):
            result=a.evaluate('C2',[Candidate(('r','C2','s',1,0),tuple(similar(.67)),(1,1),t,.9)],refs,
                              (1,1),0,.1,True,True)
        self.assertEqual(result['status'],'candidate')
        self.assertIn('needed for confirmation',result['reason'])

    def handoff(self, bystander_x_m, camera_offset_m=.3):
        """Full evidence, plus an unclear bystander in the second camera."""
        class Tracker:
            def __init__(self,camera,*_): self.camera=camera
            def track(self,frame):
                people=person()
                if self.camera=='CAM_02': people.append(Track(4,(110,20,150,180),.5))
                return people
        class Registry:
            error_m={c:{'p95':.05} for c in ('CAM_01','CAM_02')}
            def snapshot(self): return {'cameras':{c:'validated by supplied points' for c in self.error_m}}
            def project(self,camera,bbox,size,feet):
                if not feet: return None
                if bbox[0]>105: return (bystander_x_m,0.)
                return (camera_offset_m if camera=='CAM_02' else 0.,0.)
        with tempfile.TemporaryDirectory() as folder, patch('backend.identity.calibration_api.registry',Registry()):
            paths={c:Path(folder)/f'{c}.mp4' for c in Registry.error_m}
            for path in paths.values(): path.touch()
            timing={c:dict(offset_s=0,drift_s=0,duration_s=2,evidence='test',skew_start_s=0,skew_end_s=0) for c in paths}
            target=AutoVerifiedTarget(); player=PlaybackController(target,Tracker,DiverseExtractor,many_frames)
            player.start(paths,timing=timing,frame_stride=1); player.thread.join(20)
            self.assertEqual(player.state,'finished',player.error)
            return target.members.get('CAM_02',(None,)*4)[3]

    def test_far_unclear_bystander_does_not_block_automatic_handoff(self):
        self.assertEqual(self.handoff(20.),3)

    def test_near_unclear_bystander_still_blocks_automatic_handoff(self):
        self.assertIsNone(self.handoff(.6))

    def test_inconsistent_floor_positions_block_automatic_handoff(self):
        self.assertIsNone(self.handoff(20.,camera_offset_m=5.))

    def test_one_damaged_timestamp_is_skipped(self):
        class Frame:
            time_base=1/30
            def __init__(self,pts): self.pts=pts
            def to_ndarray(self,format): return IMAGE
        class Container:
            streams=types.SimpleNamespace(video=[0])
            def __enter__(self): return self
            def __exit__(self,*_): pass
            def decode(self,_): return iter([Frame(p) for p in (0,1,1,2)])
        with patch('av.open',lambda path:Container()):
            self.assertEqual([i for i,_,_ in video_frames('x.mp4')],[0,1,3])

    def test_automatic_device_falls_back_to_cpu(self):
        with patch('torch.cuda.is_available',return_value=False):
            self.assertEqual(resolve_device('auto'),'cpu')
        self.assertEqual(resolve_device('cuda:0'),'cuda:0')


if __name__=='__main__': unittest.main()
