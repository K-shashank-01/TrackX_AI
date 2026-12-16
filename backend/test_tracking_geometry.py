import tempfile
import unittest
from pathlib import Path
from backend.identity.calibration import Calibration
from ai_engine.run_manifest import RecordedStream, RunManifest


class GeometryAndTimingTests(unittest.TestCase):
    def test_calibration_requires_validation_and_ground_polygon(self):
        args=dict(camera_id='C1',version='v1',matrix=((1,0,0),(0,1,0),(0,0,1)),
                  source_size=(100,100),ground_polygon=((0,0),(100,0),(100,100),(0,100)),map_meters_per_unit=.1)
        self.assertIsNone(Calibration(**args).project((10,10,20,40),(100,100)))
        calibration=Calibration(**args,validated=True)
        self.assertEqual(calibration.project((10,10,20,40),(100,100)),(1.5,4.0))
        self.assertEqual(calibration.project((5,5,10,20),(50,50)),(1.5,4.0))
        self.assertIsNone(calibration.project((100,100,120,130),(100,100)))
        self.assertIsNone(calibration.project((10,10,20,40),(100,100),feet_visible=False))

    def test_timing_unknown_and_verified_constant_rate(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'cam.mp4'; path.touch()
            stream=RecordedStream('C1',str(path),'s1','pts')
            self.assertIsNone(stream.aligned_time(1))
            self.assertFalse(RunManifest('r1',(stream,)).alignment_verified)
            with self.assertRaises(ValueError): RecordedStream('C1',str(path),'s1','frame_index')
            with self.assertRaises(ValueError): RecordedStream('C1',str(path),'s1','pts',offset_s=1)
            stream=RecordedStream('C1',str(path),'s1','pts',offset_s=.1,offset_evidence='shared event',drift_s=.01,drift_evidence='two events',source_duration_s=10)
            self.assertTrue(RunManifest('r2',(stream,)).alignment_verified)
            self.assertAlmostEqual(stream.aligned_time(1),1.101)


if __name__=='__main__': unittest.main()
