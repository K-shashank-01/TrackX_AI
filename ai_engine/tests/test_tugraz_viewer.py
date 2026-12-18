import sys
import unittest
from contextlib import ExitStack
from unittest.mock import Mock, patch
import numpy as np
from ai_engine import tugraz_viewer
from ai_engine.local_tracker import Track


class ViewerTests(unittest.TestCase):
    def test_selection_compares_both_other_cameras(self):
        track=Track(1,(10.,10.,100.,150.),.95)
        frame=np.full((288,384,3),127,dtype=np.uint8)
        cap=Mock(); cap.isOpened.return_value=True; cap.read.return_value=(True,frame)
        tracker=Mock(); tracker.track.return_value=[track]
        extractor=Mock(); extractor.extract.return_value=np.array([1.,0.])
        callback={}; shown=[]; calls={'n':0}
        def register(name, fn): callback['fn']=fn
        def wait(_):
            calls['n']+=1
            if calls['n']==1: callback['fn'](tugraz_viewer.cv2.EVENT_LBUTTONDOWN,50,50,0,None)
            return ord('q') if calls['n']==16 else -1
        with ExitStack() as stack:
            stack.enter_context(patch.object(sys,'argv',['viewer','--session-dir','unused','--model','x','--reid-model','y']))
            stack.enter_context(patch('pathlib.Path.is_file', return_value=True))
            stack.enter_context(patch.object(tugraz_viewer.cv2,'VideoCapture',return_value=cap))
            stack.enter_context(patch.object(tugraz_viewer,'LocalTracker',return_value=tracker))
            stack.enter_context(patch.object(tugraz_viewer,'AppearanceExtractor',return_value=extractor))
            stack.enter_context(patch.object(tugraz_viewer.cv2,'namedWindow'))
            stack.enter_context(patch.object(tugraz_viewer.cv2,'setMouseCallback',side_effect=register))
            stack.enter_context(patch.object(tugraz_viewer.cv2,'imshow'))
            stack.enter_context(patch.object(tugraz_viewer.cv2,'destroyAllWindows'))
            stack.enter_context(patch.object(tugraz_viewer.cv2,'waitKey',side_effect=wait))
            original=tugraz_viewer.cv2.putText
            def record(*args,**kwargs):
                shown.append(args[1]); return original(*args,**kwargs)
            stack.enter_context(patch.object(tugraz_viewer.cv2,'putText',side_effect=record))
            tugraz_viewer.main()
        self.assertGreaterEqual(sum('POSSIBLE' in label for label in shown),2)
        self.assertGreaterEqual(extractor.extract.call_count,3)


if __name__=='__main__': unittest.main()
