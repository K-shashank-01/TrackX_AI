import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from ai_engine.appearance_extractor import (
    DEFAULT_MODEL_PATH,
    EMBEDDING_DIM,
    AppearanceExtractor,
    crop_from_bbox,
)


class AppearanceExtractorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.model_path = Path(self.temp_dir.name) / "osnet.onnx"
        self.model_path.write_bytes(b"test model")
        self.session = Mock()
        self.session.get_inputs.return_value = [SimpleNamespace(name="crops")]
        self.session.get_outputs.return_value = [SimpleNamespace(name="embeddings")]
        vector = np.zeros((1, EMBEDDING_DIM), dtype=np.float32)
        vector[0, :2] = (3.0, 4.0)
        self.session.run.return_value = [vector]

    def make_extractor(self) -> tuple[AppearanceExtractor, Mock]:
        with patch(
            "onnxruntime.InferenceSession",
            return_value=self.session,
        ) as session_factory:
            extractor = AppearanceExtractor(self.model_path)
        return extractor, session_factory

    def test_crops_bbox_with_clipping_and_rejects_invalid_boxes(self) -> None:
        frame = np.zeros((4, 5, 3), dtype=np.uint8)

        crop = crop_from_bbox(frame, (-1.0, -1.0, 3.2, 2.4))

        self.assertEqual(crop.shape, (3, 4, 3))
        for bbox in (
            (1, 1, 1, 3),
            (5, 1, 8, 3),
            (0, 0, float("nan"), 2),
            (0, 0, 3),
        ):
            with self.subTest(bbox=bbox):
                self.assertIsNone(crop_from_bbox(frame, bbox))
        self.assertIsNone(crop_from_bbox(np.zeros((0, 4, 3), dtype=np.uint8), (0, 0, 1, 1)))

    def test_extracts_512_dimensional_l2_normalized_embedding(self) -> None:
        extractor, session_factory = self.make_extractor()
        crop = np.zeros((40, 20, 3), dtype=np.uint8)

        embedding = extractor.extract(crop)

        self.assertEqual(embedding.shape, (EMBEDDING_DIM,))
        self.assertEqual(embedding.dtype, np.float32)
        self.assertAlmostEqual(float(np.linalg.norm(embedding)), 1.0)
        self.assertAlmostEqual(float(embedding[0]), 0.6)
        self.assertAlmostEqual(float(embedding[1]), 0.8)
        session_factory.assert_called_once_with(
            str(self.model_path),
            providers=["CPUExecutionProvider"],
        )
        self.session.run.assert_called_once()
        input_tensor = self.session.run.call_args.args[1]["crops"]
        self.assertEqual(input_tensor.shape, (1, 3, 256, 128))
        self.assertEqual(input_tensor.dtype, np.float32)

    def test_reuses_one_session_for_multiple_crops(self) -> None:
        extractor, session_factory = self.make_extractor()

        first = extractor.extract(np.zeros((32, 24, 3), dtype=np.uint8))
        second = extractor.extract(np.full((32, 24, 3), 127, dtype=np.uint8))

        session_factory.assert_called_once()
        self.assertEqual(self.session.run.call_count, 2)
        self.assertTrue(np.allclose(first, second))

    def test_invalid_and_empty_crops_return_none_without_inference(self) -> None:
        extractor, _ = self.make_extractor()

        for crop in (
            None,
            np.zeros((0, 20, 3), dtype=np.uint8),
            np.zeros((20, 20), dtype=np.uint8),
            np.zeros((20, 20, 4), dtype=np.uint8),
            np.zeros((20, 20, 3), dtype=np.float32),
        ):
            with self.subTest(shape=getattr(crop, "shape", None)):
                self.assertIsNone(extractor.extract(crop))

        self.session.run.assert_not_called()

    def test_zero_norm_or_nonfinite_model_output_is_not_emitted(self) -> None:
        extractor, _ = self.make_extractor()
        self.session.run.return_value = [
            np.zeros((1, EMBEDDING_DIM), dtype=np.float32)
        ]
        self.assertIsNone(extractor.extract(np.zeros((20, 20, 3), dtype=np.uint8)))

        invalid = np.zeros((1, EMBEDDING_DIM), dtype=np.float32)
        invalid[0, 0] = np.nan
        self.session.run.return_value = [invalid]
        self.assertIsNone(extractor.extract(np.zeros((20, 20, 3), dtype=np.uint8)))

    def test_missing_model_has_clear_error(self) -> None:
        with self.assertRaisesRegex(FileNotFoundError, "OSNet ONNX weights not found"):
            AppearanceExtractor(Path(self.temp_dir.name) / "missing.onnx")

    def test_missing_onnxruntime_has_clear_error(self) -> None:
        with patch(
            "ai_engine.appearance_extractor.importlib.import_module",
            side_effect=ImportError("not installed"),
        ):
            with self.assertRaisesRegex(ImportError, "onnxruntime is required"):
                AppearanceExtractor(self.model_path)

    def test_cuda_request_requires_cuda_provider(self) -> None:
        runtime = Mock()
        runtime.get_available_providers.return_value = ["CPUExecutionProvider"]
        with patch(
            "ai_engine.appearance_extractor.importlib.import_module",
            return_value=runtime,
        ):
            with self.assertRaisesRegex(RuntimeError, "CUDAExecutionProvider"):
                AppearanceExtractor(self.model_path, device="cuda")
        runtime.InferenceSession.assert_not_called()

    @unittest.skipUnless(
        DEFAULT_MODEL_PATH.is_file(),
        "pretrained OSNet model file is not present",
    )
    def test_pretrained_model_runs_on_cpu(self) -> None:
        extractor = AppearanceExtractor(device="cpu")
        embedding = extractor.extract(np.full((96, 48, 3), 127, dtype=np.uint8))

        self.assertEqual(embedding.shape, (EMBEDDING_DIM,))
        self.assertAlmostEqual(float(np.linalg.norm(embedding)), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
