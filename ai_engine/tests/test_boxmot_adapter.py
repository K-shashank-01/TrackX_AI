import unittest
import numpy as np
from ai_engine.boxmot_tracker import BoxMOTTracker


class FakeTracker:
    def update(self, detections, frame):
        if not len(detections): return np.empty((0,8))
        return np.array([[1,2,10,20,7,.9,0,0]])


class BoxmotAdapterTests(unittest.TestCase):
    def test_order_reset_and_empty_frames(self):
        adapter=BoxMOTTracker('C1',tracker_factory=FakeTracker)
        frame=np.zeros((20,20,3),np.uint8)
        tracks=adapter.update(frame,[[1,2,10,20,.9,0]],0)
        self.assertEqual(tracks[0].local_track_id,7)
        self.assertEqual(adapter.update(frame,[],1),[])
        with self.assertRaises(ValueError): adapter.update(frame,[],1)
        adapter.reset(); self.assertEqual(adapter.update(frame,[],0),[])


if __name__=='__main__': unittest.main()
