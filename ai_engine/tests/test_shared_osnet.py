"""Synthetic ReID inputs only. No downloads or recorded people."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from ai_engine.boxmot_tracker import BoxMOTTracker
from ai_engine.shared_osnet import SharedOSNet


class SharedOSNetTests(unittest.TestCase):
    def setUp(self):
        self.session = Mock()
        self.session.get_inputs.return_value = [SimpleNamespace(name='crops', shape=['batch',3,256,128])]
        self.session.get_outputs.return_value = [SimpleNamespace(name='features')]

        def run(outputs, inputs):
            # A descriptor tied to each input's own red/blue balance.
            batch = inputs['crops']
            values = np.zeros((len(batch), 512), dtype=np.float32)
            values[:, :3] = batch.mean(axis=(2,3))
            return [values]

        self.session.run.side_effect = run
        self.load = self.enterContext(patch('onnxruntime.InferenceSession', return_value=self.session))
        self.shared = SharedOSNet(model_path=Path(__file__))
        self.image = np.zeros((100,100,3), np.uint8)
        self.image[:,:50,0] = 255
        self.image[:,50:,2] = 255
        self.boxes = [[0,0,50,100],[50,0,100,100]]

    def test_bucket_and_click_use_same_session_and_preprocessing(self):
        data = self.shared.detection_features(self.image,self.boxes*3)
        self.assertEqual([len(c.args[1]['crops']) for c in self.session.run.call_args_list], [4,2])
        self.load.assert_called_once()
        self.assertEqual(data.shape,(6,512))
        np.testing.assert_allclose(np.linalg.norm(data,axis=1), 1., atol=1e-6)
        for index, crop in enumerate((self.image[:,:50],self.image[:,50:])):
            np.testing.assert_allclose(data[index],self.shared.extract(crop),atol=1e-5)
        self.load.assert_called_once()

    def test_empty_and_invalid_embeddings(self):
        self.assertEqual(self.shared.detection_features(self.image,[]).shape,(0,512))
        self.session.run.assert_not_called()
        self.session.run.side_effect = None
        self.session.run.return_value = [np.zeros((2,512),np.float32)]
        with self.assertRaises(RuntimeError):
            self.shared.detection_features(self.image,self.boxes)

    def test_low_rows_reach_motion_pass_without_costing_an_embedding(self):
        import torch
        class Tracker:
            track_low_thresh=.1
            track_high_thresh=.4

            def update(self, enriched, frame):
                self.features=enriched.embeddings
                return SimpleNamespace(to_aabb_rows=lambda:torch.tensor([
                    [0,0,50,100,1,.2,0,0],[50,0,100,100,2,.9,0,1]]))
        structures=SimpleNamespace(Boxes=lambda x:x,Detections=SimpleNamespace)
        self.enterContext(patch.dict('sys.modules',{'boxmot.structures':structures}))
        tracker=BoxMOTTracker('C1',tracker_factory=Tracker,shared_osnet=self.shared)
        tracks=tracker.update(self.image,[[0,0,50,100,.2,0],[50,0,100,100,.9,0]],0)
        self.assertEqual(len(tracks),2)
        self.assertEqual(len(self.session.run.call_args.args[1]['crops']),1)
        self.assertIsNone(tracker.appearance_for(1))
        self.assertIsNotNone(tracker.appearance_for(2))

    def test_detection_index_is_local_to_camera_and_update(self):
        import torch

        class Tracker:
            track_low_thresh = .15

            def update(self, enriched, frame):
                rows = []
                if len(enriched.embeddings):
                    # Reorder matches, mutate the tracker's local features,
                    # and include a prediction without any current detection.
                    enriched.embeddings.zero_()
                    rows = [[50,0,100,100,7,.97,0,1],
                            [0,0,50,100,3,.92,0,0],
                            [0,0,50,100,8,.8,0,-1]]
                return SimpleNamespace(to_aabb_rows=lambda:torch.tensor(rows))

        structures = SimpleNamespace(Boxes=lambda x:x, Detections=SimpleNamespace)
        self.enterContext(patch.dict('sys.modules', {'boxmot.structures':structures}))
        one,two = (BoxMOTTracker(camera, tracker_factory=Tracker, shared_osnet=self.shared)
                   for camera in ('C1','C2'))
        rows = [[0,0,50,100,.10,0], [0,0,50,100,.92,0], [50,0,100,100,.97,0]]
        one.update(self.image,rows,0)
        two.update(self.image[:,::-1],rows,0)
        self.assertEqual(self.session.run.call_count,2)
        self.assertEqual(len(self.session.run.call_args.args[1]['crops']),2)
        self.assertGreater(one.appearance_for(7)[0],0)
        self.assertLess(two.appearance_for(7)[0],0)
        self.assertIsNone(one.appearance_for(8))
        one.update(self.image,[],1)
        self.assertIsNone(one.appearance_for(7))
        self.assertIsNotNone(two.appearance_for(7))
        two.reset()
        self.assertIsNone(two.appearance_for(7))
