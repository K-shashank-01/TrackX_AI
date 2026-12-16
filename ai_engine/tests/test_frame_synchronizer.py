import unittest
from ai_engine.frame_synchronizer import FrameSynchronizer,TimedFrame


class FrameSynchronizerTests(unittest.TestCase):
    def test_reorders_and_times_out_on_missing_camera(self):
        s=FrameSynchronizer(['a','b'],missing_timeout_s=1)
        s.push(TimedFrame('a',0,2,'a'),0)
        self.assertIsNone(s.pop_ready(.5))
        s.push(TimedFrame('b',0,1,'b'),.5)
        self.assertEqual(s.pop_ready(.5).payload,'b')
        self.assertIsNone(s.pop_ready(.9))
        self.assertEqual(s.pop_ready(1.1).payload,'a')
        with self.assertRaises(ValueError): s.push(TimedFrame('b',1,1.5,'late'),1.2)

    def test_queue_limit_and_session_order(self):
        s=FrameSynchronizer(['a','b'],max_queue=1)
        s.push(TimedFrame('a',0,0,None),0)
        with self.assertRaises(BufferError): s.push(TimedFrame('a',1,1,None),0)
        self.assertIsNotNone(s.pop_ready(0,end_of_stream=['b']))
        with self.assertRaises(ValueError): s.push(TimedFrame('a',0,0,None),0)
