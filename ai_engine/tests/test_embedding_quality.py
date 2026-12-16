import unittest
import cv2
import numpy as np
from ai_engine.embedding_quality import QualityConfig, evaluate_embedding_quality


class EmbeddingQualityTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4)
        self.frame = rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)
        self.box = (50, 30, 110, 180)

    def test_clear_valid_crop_accepted(self):
        self.assertTrue(evaluate_embedding_quality(self.frame, self.box, .9).accepted)

    def test_confidence_boundary_small_and_switch_rejected(self):
        q = evaluate_embedding_quality(self.frame, (0, 2, 20, 60), .5, association_confidence=.4, suspicious_switch=True)
        self.assertTrue({'low_detection_confidence', 'image_boundary', 'crop_too_small', 'low_association_confidence', 'possible_id_switch'} <= set(q.reasons))

    def test_overlap_uses_both_iou_and_fraction_of_person(self):
        q = evaluate_embedding_quality(self.frame, self.box, .9, [(50, 30, 200, 200)])
        self.assertIn('overlap_iou', q.reasons)
        self.assertIn('overlap_person_fraction', q.reasons)
        self.assertAlmostEqual(q.max_intersection_over_person, 1.)

    def test_blurred_crop_rejected(self):
        frame = cv2.GaussianBlur(self.frame, (31, 31), 20)
        self.assertIn('blurred_or_empty_crop', evaluate_embedding_quality(frame, self.box, .9).reasons)

    def test_invalid_boxes_and_confidence_are_rejected(self):
        for box in ((3, 4, 2, 5), (1, 2, float('nan'), 4), (1, 2, 3)):
            with self.subTest(box=box), self.assertRaises(ValueError):
                evaluate_embedding_quality(self.frame, box, .9)
        with self.assertRaises(ValueError):
            evaluate_embedding_quality(self.frame, self.box, float('nan'))

    def test_thresholds_are_configurable(self):
        result = evaluate_embedding_quality(self.frame, self.box, .65, config=QualityConfig(min_confidence=.6))
        self.assertTrue(result.accepted)


if __name__ == '__main__':
    unittest.main()
