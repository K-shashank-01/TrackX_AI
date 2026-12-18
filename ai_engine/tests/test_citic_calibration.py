import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from ai_engine.citic_calibration import load_node


class CiticCalibrationTests(unittest.TestCase):
    def write_node(self, path, calibration):
        path.write_text(json.dumps({'name':'test','position':[0,0,2], 'image':{'width':100,'height':100}, 'calibration':calibration}), encoding='utf-8')

    def test_homography_candidate_not_validated(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'node.json'; self.write_node(p, {'homography':np.eye(3).tolist()})
            c=load_node(p)
            self.assertFalse(c.validated)
            self.assertEqual(c.project_candidate((20,30)), (20.,30.))
            self.assertIsNone(c.project_candidate((100,30)))

    def test_extrinsics_not_silently_interpreted(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'node.json'; self.write_node(p, {'intr_mtx':np.eye(3).tolist()})
            self.assertIsNone(load_node(p).project_candidate((20,30)))

    def test_degenerate_matrix_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'node.json'; self.write_node(p, {'homography':np.zeros((3,3)).tolist()})
            with self.assertRaises(ValueError): load_node(p)
