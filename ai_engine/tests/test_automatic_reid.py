import unittest
import numpy as np
from ai_engine.automatic_reid import IdentityManager


def item(track, feature, box=(0, 0, 20, 50)):
    return {'track': track, 'feature': np.array(feature, dtype=float), 'box': box, 'confidence': .9}


class IdentityManagerTests(unittest.TestCase):
    def test_unique_ids_and_reidentification(self):
        m = IdentityManager()
        out = m.update(0, [item(1, [1, 0]), item(2, [0, 1], (50, 0, 70, 50))])
        self.assertEqual(out, {0: 'LOCAL_001', 1: 'LOCAL_002'})
        self.assertEqual(m.update(5, [item(9, [0, 1]), item(8, [1, 0], (50, 0, 70, 50))]), {0: 'LOCAL_002', 1: 'LOCAL_001'})

    def test_ambiguous_same_appearance_never_duplicates_identity(self):
        m = IdentityManager()
        m.update(0, [item(1, [1, 0])])
        self.assertEqual(m.update(5, [item(2, [1, 0]), item(3, [1, 0], (50, 0, 70, 50))]), {0: None, 1: None})

    def test_overlapping_new_people_remain_uncertain(self):
        m = IdentityManager()
        self.assertEqual(m.update(0, [item(1, [1, 0]), item(2, [0, 1], (2, 0, 22, 50))]), {0: None, 1: None})

    def test_weak_near_match_does_not_create_id(self):
        m = IdentityManager()
        m.update(0, [item(1, [1, 0])])
        self.assertEqual(m.update(5, [item(2, [.65, .76])]), {0: None})

    def test_gallery_is_not_updated_when_boxes_overlap(self):
        m = IdentityManager()
        m.update(0, [item(1, [1, 0])])
        before = len(m.identities['LOCAL_001'].gallery)
        m.update(5, [item(1, [1, 0]), item(2, [0, 1], (2, 0, 22, 50))])
        self.assertEqual(len(m.identities['LOCAL_001'].gallery), before)


if __name__ == '__main__':
    unittest.main()
