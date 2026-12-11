import unittest

import numpy as np

from ai_engine.cross_camera_matcher import CosineMatcher, select_track_at_point
from ai_engine.local_tracker import Track


class CrossCameraMatcherTests(unittest.TestCase):
    def test_selects_best_candidate_only_above_threshold(self) -> None:
        matcher = CosineMatcher(similarity_threshold=0.8)
        result = matcher.best_match(
            np.asarray([1.0, 0.0]),
            {
                5: np.asarray([0.6, 0.8]),
                9: np.asarray([0.9, 0.1]),
            },
        )

        self.assertEqual(result.status, "MATCH")
        self.assertEqual(result.matched_track_id, 9)
        self.assertEqual(result.best_candidate_track_id, 9)
        self.assertGreaterEqual(result.similarity, 0.8)

    def test_below_threshold_reports_best_candidate_without_matching_it(self) -> None:
        matcher = CosineMatcher(similarity_threshold=0.9)

        result = matcher.best_match([1.0, 0.0], {7: [0.8, 0.6]})

        self.assertEqual(result.status, "NO MATCH")
        self.assertIsNone(result.matched_track_id)
        self.assertEqual(result.best_candidate_track_id, 7)
        self.assertAlmostEqual(result.similarity, 0.8)

    def test_invalid_or_incompatible_embeddings_are_not_matched(self) -> None:
        matcher = CosineMatcher()

        invalid_query = matcher.best_match([0.0, 0.0], {1: [1.0, 0.0]})
        invalid_candidate = matcher.best_match(
            [1.0, 0.0],
            {
                1: [float("nan"), 0.0],
                2: [1.0, 0.0, 0.0],
            },
        )

        self.assertEqual(invalid_query.status, "NO MATCH")
        self.assertIsNone(invalid_query.similarity)
        self.assertEqual(invalid_candidate.status, "NO MATCH")
        self.assertIsNone(invalid_candidate.similarity)

    def test_rejects_invalid_threshold(self) -> None:
        with self.assertRaises(ValueError):
            CosineMatcher(1.1)

    def test_click_selects_the_smallest_containing_track(self) -> None:
        outer = Track(1, (5.0, 5.0, 50.0, 50.0), 0.9)
        inner = Track(8, (15.0, 15.0, 30.0, 35.0), 0.8)

        selected = select_track_at_point([outer, inner], 20, 20)
        outside = select_track_at_point([outer, inner], 50, 20)

        self.assertIs(selected, inner)
        self.assertIsNone(outside)


if __name__ == "__main__":
    unittest.main()
