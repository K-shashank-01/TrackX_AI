import tempfile
import unittest
from pathlib import Path
from backend.identity.calibration_api import CalibrationRegistry
from backend.identity.target_manager import TargetManager
from backend.playback import PlaybackController,foot_point_is_usable
from backend.test_playback_pipeline import FakeTracker,FakeExtractor,fake_frames,many_frames
from backend.test_selected_target import evidence
from backend.test_calibration_export import export


class FourCameraTests(unittest.TestCase):
    def test_four_sources_start_and_no_auto_sync(self):
        with tempfile.TemporaryDirectory() as folder:
            paths={f'CAM_0{i}':Path(folder)/f'{i}.mp4' for i in range(1,5)}
            for path in paths.values(): path.touch()
            controller=PlaybackController(TargetManager(),lambda *args:FakeTracker(),FakeExtractor,fake_frames)
            controller.start(paths); controller.thread.join(15)
            state=controller.snapshot()
            self.assertEqual(state['state'],'finished',state['error'])
            self.assertEqual(len(state['cameras']),4)
            self.assertFalse(state['target']['cross_camera_auto_confirmation'])

    def test_manual_match_preserves_id_and_gallery(self):
        manager=TargetManager(); manager.record(evidence('a')); selected=manager.select('a',1,1)
        manager.record(evidence('b',camera='C2'))
        linked=manager.confirm_operator_match('b',1,1)
        self.assertEqual(linked['global_track_id'],selected['global_track_id'])
        self.assertEqual(linked['reference_count'],1)
        self.assertEqual(linked['memberships'][1]['association_method'],'operator-confirmed')

    def test_embedded_validation_and_coverage_import(self):
        data=export(); camera=data['cameras'][0]
        camera.update(frame_size=[100,100],image_points=[[0,0],[10,0],[10,10],[0,10]],
            floor_points=[[0,0],[10,0],[10,10],[0,10]],H_image_to_meters=[[1,0,0],[0,1,0],[0,0,1]],
            coverage_image_polygon=[[0,0],[20,0],[20,20],[0,20]],
            validation_image_points=[[2,2],[15,15]],validation_floor_points=[[2,2],[15,15]])
        registry=CalibrationRegistry(); state=registry.load(data)
        self.assertEqual(state['cameras']['CAM_01'],'validated by supplied points')
        self.assertEqual(state['validation']['CAM_01']['inside_coverage'],2)
        self.assertEqual(registry.project('CAM_01',(14,10,16,15),(100,100),True),(15.0,15.0))

    def test_start_time_begins_new_trackers_at_requested_source_time(self):
        with tempfile.TemporaryDirectory() as folder:
            paths={f'CAM_0{i}':Path(folder)/f'{i}.mp4' for i in range(1,5)}
            for path in paths.values(): path.touch()
            controller=PlaybackController(TargetManager(),lambda *args:FakeTracker(),FakeExtractor,many_frames)
            controller.start(paths,start_time_s=.2); controller.thread.join(15)
            state=controller.snapshot()
            self.assertEqual(state['state'],'finished',state['error'])
            self.assertGreaterEqual(state['cameras']['CAM_01']['video_time_s'],.2)

    def test_foot_visibility_is_separate_from_upper_body_overlap(self):
        person=(20,10,100,180)
        self.assertTrue(foot_point_is_usable(person,[(30,10,90,80)],(160,200)))
        self.assertFalse(foot_point_is_usable(person,[(30,150,90,190)],(160,200)))
        self.assertFalse(foot_point_is_usable((20,10,100,200),[],(160,200)))
