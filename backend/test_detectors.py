import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ai_engine import detectors
from backend.identity.target_manager import TargetManager
from backend.test_selected_target import evidence
from dataclasses import replace


class DetectorTests(unittest.TestCase):
    def test_reject_unavailable_and_invalid_settings(self):
        for options in [('other','pytorch','cpu'),('yolo11n','fp16','cpu'),
                        ('yolo11s','pytorch','cuda:0','bytetrack'),
                        ('yolo11s','tensorrt','cpu'),('yolo11n','int8','cuda:0')]:
            with self.assertRaises(ValueError):
                detectors.validate(*options)
        with tempfile.TemporaryDirectory() as folder, patch.object(detectors,'ROOT',Path(folder)), \
                patch.object(detectors,'STORE',Path(folder)):
            self.assertFalse(detectors.availability()['yolo11s']['pytorch'])
            with self.assertRaises(ValueError):
                detectors.load_detector('yolo11s','pytorch','cuda:0')
            with self.assertRaises(ValueError):
                detectors.load_detector('yolo11s','tensorrt','cuda:0')
            (Path(folder)/'yolo11s.pt').touch()
            self.assertTrue(detectors.availability()['yolo11s']['pytorch'])

    def test_click_reuses_matching_observation(self):
        target=TargetManager()
        sample=evidence()
        target.record(replace(sample,embedding=None),pending=(sample.embedding,None))
        target.prepare_reference('1')
        self.assertEqual(target.observations['1'].embedding,sample.embedding)
        self.assertEqual(target.select('1',1,1)['reference_count'],1)
        self.assertFalse(target.pending_crops)
