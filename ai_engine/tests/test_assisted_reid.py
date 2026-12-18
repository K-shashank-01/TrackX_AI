import unittest

import numpy as np

from ai_engine.assisted_reid import associate


class AssociationTests(unittest.TestCase):
    def test_distinct_candidates_match_once_each(self):
        refs = {'A': np.array([1., 0.]), 'B': np.array([0., 1.])}
        matches = associate(refs, {10: np.array([1., 0.]), 11: np.array([0., 1.])})
        self.assertEqual({k: v[0] for k, v in matches.items()}, {10: 'A', 11: 'B'})

    def test_ambiguous_detection_is_not_assigned(self):
        refs = {'A': np.array([1., 0.]), 'B': np.array([1., 0.])}
        self.assertEqual(associate(refs, {10: np.array([1., 0.])}), {})

    def test_close_competing_candidates_are_not_assigned(self):
        refs = {'A': np.array([1., 0.])}
        self.assertEqual(associate(refs, {10: np.array([1., 0.]), 11: np.array([.98, .2])}), {})

    def test_weak_or_missing_candidates_are_unmatched(self):
        self.assertEqual(associate({'A': np.array([1., 0.])}, {10: np.array([0., 1.])}), {})
        self.assertEqual(associate({}, {}), {})


if __name__ == '__main__':
    unittest.main()
