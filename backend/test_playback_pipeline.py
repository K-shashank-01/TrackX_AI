import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from ai_engine.local_tracker import Track
from backend.identity.fusion import PositionFilter
from backend.identity.target_manager import TargetManager
from backend.playback import PlaybackController
from backend.test_selected_target import evidence


class FakeTracker:
    def track(self,frame): return [Track(3,(20,20,100,180),.99)]


class FakeExtractor:
    def extract(self,crop): return np.array([1.0]+[0.0]*511,dtype=np.float32)


def fake_frames(path):
    rng=np.random.default_rng(42)
    yield 0,0.0,rng.integers(0,256,(200,160,3),dtype=np.uint8)


def many_frames(path):
    frame=np.random.default_rng(42).integers(0,256,(200,160,3),dtype=np.uint8)
    # Model a 20 FPS recording long enough for five time-spaced reference checks.
    for i in range(40): yield i,i/20,frame


class DiverseExtractor:
    def __init__(self): self.count=0
    def extract(self,crop):
        self.count+=1
        vector=np.zeros(512,dtype=np.float32); vector[0]=1; vector[1]=self.count*.0001
        return vector


class AutoVerifiedTarget(TargetManager):
    """Test-only operator simulates selecting and verifying distinct references."""
    def record(self,e):
        accepted=super().record(e)
        if e.camera_id=='CAM_01' and e.embedding is not None:
            if self.global_id is None: self.select(e.observation_id,e.frame_id,e.source_time_s)
            elif self.members.get(e.camera_id)==e.member and len(self.original_references)<5:
                self.add_verified_reference(e.observation_id)
        return accepted


class PlaybackPipelineTests(unittest.TestCase):
    def test_one_miss_at_two_updates_per_second_rechecks_identity(self):
        class Occlusion(FakeTracker):
            count=0

            def track(self, frame):
                self.count+=1
                return [] if self.count==2 else super().track(frame)

        def frames(path):
            image=next(fake_frames(path))[2]
            for i in range(21):
                yield i,i/20,image

        class SelectFirst(TargetManager):
            def record(self, evidence):
                super().record(evidence)
                if self.global_id is None:
                    self.select(evidence.observation_id,evidence.frame_id,evidence.source_time_s)

        class Appearance:
            def __init__(self,match):
                self.match=match
                self.calls=0

            def extract(self,crop):
                self.calls+=1
                return ([1.,0.] if self.calls==1 or self.match else [0.,1.])+[0.]*510

        for match in (True,False):
            extractor=Appearance(match)
            engine=PlaybackController(SelectFirst(),lambda *args:Occlusion(),lambda:extractor,frames)
            engine.start({'CAM_01':__file__}, frame_stride=10)
            engine.thread.join(10)
            self.assertEqual(engine.state,'finished',engine.error)
            self.assertEqual(extractor.calls,2)
            self.assertEqual('CAM_01' in engine.target.members,match)

    def test_rejects_five_camera_names_for_one_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'single.mp4'; path.touch()
            controller=PlaybackController(TargetManager())
            with self.assertRaises(ValueError):
                controller.start({f'CAM_0{i}':path for i in range(1,6)})

    def test_five_camera_frames_feed_selected_target_without_automatic_handoffs(self):
        with tempfile.TemporaryDirectory() as directory:
            paths={f'CAM_0{i}':Path(directory)/f'{i}.mp4' for i in range(1,6)}
            for p in paths.values(): p.touch()
            target=TargetManager()
            controller=PlaybackController(target,lambda *args:FakeTracker(),FakeExtractor,fake_frames)
            controller.start(paths)
            controller.thread.join(10)
            snapshot=controller.snapshot()
            self.assertEqual(snapshot['state'],'finished',snapshot['error'])
            self.assertEqual(len(snapshot['cameras']),5)
            item=snapshot['cameras']['CAM_01']['tracks'][0]
            self.assertTrue(item['reference_available'])
            result=target.select(item['observation_id'],item['frame_id'],item['source_time_s'])
            self.assertEqual(len(result['memberships']),1)
            self.assertFalse(result['cross_camera_auto_confirmation'])
            self.assertIsNone(controller.snapshot()['position'])
            controller.stop()
            self.assertIsNone(target.snapshot()['global_track_id'])
            self.assertEqual(target.snapshot()['reference_count'],0)

    def test_operator_timing_shifts_streams_without_claiming_verification(self):
        with tempfile.TemporaryDirectory() as directory:
            paths={f'CAM_0{i}':Path(directory)/f'{i}.mp4' for i in range(1,6)}
            for p in paths.values(): p.touch()
            timing={camera:{'offset_s':(-.1 if camera=='CAM_01' else 0.0),'drift_s':0.0,
                            'duration_s':2.0,'evidence':'operator supplied'} for camera in paths}
            controller=PlaybackController(TargetManager(),lambda *args:FakeTracker(),FakeExtractor,fake_frames)
            controller.start(paths,timing=timing); controller.thread.join(10)
            result=controller.snapshot()
            self.assertEqual(result['state'],'finished',result['error'])
            self.assertIn('not independently verified',result['time_quality'])
            self.assertAlmostEqual(result['cameras']['CAM_01']['source_time_s'],0)
            self.assertAlmostEqual(result['cameras']['CAM_02']['source_time_s'],.1)

    def test_confirmed_cameras_fuse_only_with_valid_timing(self):
        target=TargetManager(); first=evidence('one'); second=evidence('two',camera='C2')
        target.record(first); target.record(second); target.select('one',1,1)
        target.confirm_gated_candidate('two')
        controller=PlaybackController(target); controller.filter=PositionFilter(); controller.time_verified=True
        for camera in ('C1','C2'):
            controller.cameras[camera]={'width':100,'height':100,'tracks':[{'local_track_id':1,
                'bbox_xyxy':[10,10,20,30],'feet_visible':True,'source_time_s':1.0}]}
        class Registry:
            error_m={'C1':{'p95':.1},'C2':{'p95':.1}}
            def snapshot(self): return {'cameras':{}}
            def project(self,camera,bbox,size,feet): return (0,0) if camera=='C1' else (.2,0)
        with patch('backend.identity.calibration_api.registry',Registry()):
            result=controller.snapshot()
            self.assertEqual(result['position']['status'],'fused observation')
            self.assertEqual(len(result['position']['source_camera_ids']),2)
            controller.time_verified=False
            single=controller.snapshot()['position']
            self.assertEqual(single['status'],'single-camera observed')
            self.assertEqual(len(single['source_camera_ids']),1)

    def test_association_is_enabled_only_after_all_evidence_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            paths={f'CAM_0{i}':Path(directory)/f'{i}.mp4' for i in range(1,6)}
            for path in paths.values(): path.touch()
            timing={camera:{'offset_s':0,'drift_s':0,'duration_s':2,'evidence':'synthetic',
                            'skew_start_s':0,'skew_end_s':0} for camera in paths}
            class Registry:
                error_m={camera:{'p95':.1} for camera in paths}
                def snapshot(self): return {'cameras':{camera:'validated by supplied points' for camera in paths}}
                def project(self,camera,bbox,size,feet): return (1.,1.) if feet else None
            target=AutoVerifiedTarget()
            controller=PlaybackController(target,lambda *args:FakeTracker(),DiverseExtractor,many_frames)
            with patch('backend.identity.calibration_api.registry',Registry()):
                controller.start(paths,timing=timing); controller.thread.join(20)
                self.assertEqual(controller.state,'finished',controller.error)
                self.assertGreaterEqual(len(target.snapshot()['memberships']),2)
                self.assertEqual(len(target.original_references),5)
            controller.stop()

    def test_five_clear_galleries_do_not_bypass_unknown_timing(self):
        with tempfile.TemporaryDirectory() as directory:
            paths={f'CAM_0{i}':Path(directory)/f'{i}.mp4' for i in range(1,6)}
            for path in paths.values(): path.touch()
            class Registry:
                error_m={camera:{'p95':.1} for camera in paths}
                def snapshot(self): return {'cameras':{camera:'validated by supplied points' for camera in paths}}
                def project(self,camera,bbox,size,feet): return (1.,1.) if feet else None
            target=AutoVerifiedTarget()
            controller=PlaybackController(target,lambda *args:FakeTracker(),DiverseExtractor,many_frames)
            with patch('backend.identity.calibration_api.registry',Registry()):
                controller.start(paths); controller.thread.join(20)
                self.assertEqual(controller.state,'finished',controller.error)
                self.assertEqual(len(target.snapshot()['memberships']),1)
            controller.stop()
