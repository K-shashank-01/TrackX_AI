import unittest
from unittest.mock import Mock
import numpy as np
from ai_engine.embedding_quality import QualityConfig
from ai_engine.local_tracker import Track
from ai_engine.video_processor import VideoProcessor


class QualityIntegrationTests(unittest.TestCase):
    def test_overlap_blocks_extraction_and_cached_feature_without_removing_tracks(self):
        rng = np.random.default_rng(2)
        frame = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
        extractor = Mock()
        extractor.extract.return_value = np.array([1., 0.])
        processor = VideoProcessor('CAM_01', appearance_extractor=extractor,
                                   appearance_interval_frames=1,
                                   appearance_quality_config=QualityConfig())
        person = Track(1, (50., 30., 110., 180.), .9)
        other = Track(2, (50., 30., 120., 180.), .9)
        self.assertIn(1, processor._appearance_embeddings_for_frame(frame, [person], 0))
        call_count = extractor.extract.call_count
        self.assertEqual(processor._appearance_embeddings_for_frame(frame, [person, other], 1), {})
        self.assertEqual(extractor.extract.call_count, call_count)
        self.assertEqual(len([person, other]), 2)
