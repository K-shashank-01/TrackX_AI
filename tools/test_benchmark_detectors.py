"""Regression tests use in-memory marker frames and fake detector results."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tools import benchmark_detectors as bench


class FakeModel:
    def __init__(self):
        self.batch_sizes = []

    def predict(self, images, **kwargs):
        self.batch_sizes.append(len(images))
        for image in images:
            rows = np.array([[0.,0.,10.,10.,.9,0.], [0.,0.,10.,10.,.5,0.]])
            data = SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: rows))
            yield SimpleNamespace(boxes=SimpleNamespace(data=data) if image[0,0,0] else None)


class DetectorBenchmarkTests(unittest.TestCase):
    def test_matching_and_partial_batch(self):
        samples = [(np.full((8,8,3), marker), [(0,0,10,10)]) for marker in [0,1,1]]
        model = FakeModel()
        with patch.object(bench, "perf_counter", side_effect=[0, .1, .1, .3]):
            result = bench.measure(model, samples, "cpu", 2, 1, .1)
        self.assertEqual(model.batch_sizes, [2,2,1])
        self.assertEqual(result["fps"], 10.)
        self.assertEqual(result["batch_ms_p50"], 150.)
        self.assertEqual(result["batch_ms_p95"], 195.)
        self.assertEqual(result["quality"], dict(true_positives=2, false_positives=2,
                         missed=1, precision=.5, recall=2/3, mean_matched_iou=1.))

    def test_greedy_matching_prioritizes_high_confidence(self):
        rows = [[0,0,10,10,.5], [0,0,5,10,.9]]
        self.assertEqual(list(bench.matches(rows, [(0,0,10,10)])), [.5])

    def test_synthetic_determinism_and_cuda_memory(self):
        self.assertTrue(np.array_equal(next(bench.frames(None,1))[0], next(bench.frames(None,1))[0]))
        cuda = Mock()
        cuda.mem_get_info.return_value = 2*2**20, 5*2**20
        cuda.max_memory_allocated.return_value = 2**20
        result = bench.measure(FakeModel(), bench.frames(None,1), "cuda:0", 1, 0, .1, cuda)
        self.assertIsNone(result["quality"])
        self.assertEqual(result["peak_torch_mib"], 1)
        self.assertEqual(result["peak_sampled_device_mib"], 3)
        self.assertGreaterEqual(cuda.synchronize.call_count, 2)

    def test_coco_person_filter_crowd_and_path_guard(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            labels = folder/"synthetic.json"
            data = dict(categories=[dict(name="person",id=5)],
                        images=[dict(id=i, file_name=f"{i}.jpg",width=30,height=40) for i in range(3)],
                        annotations=[dict(image_id=0, category_id=5, bbox=[2,3,10,20]),
                                     dict(image_id=1, category_id=5, iscrowd=1),
                                     dict(image_id=2, category_id=3)])
            labels.write_text(json.dumps(data))
            rows, ignored = bench.labelled_samples(labels,folder)
            self.assertEqual(ignored, 1)
            self.assertEqual([row[2] for row in rows], [[(2,3,12,23)], []])
            data["images"][0]["file_name"] = "../outside.jpg"
            labels.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                bench.labelled_samples(labels,folder)

    def test_missing_model_does_not_hide_available_results(self):
        load = Mock(side_effect=[ValueError("missing model"), FakeModel()])
        with patch.dict("sys.modules", {"ai_engine.detectors":SimpleNamespace(load_detector=load)}), \
                redirect_stdout(StringIO()) as captured:
            code = bench.main(["--device","cpu","--frames","2","--warmup","0"])
        self.assertEqual(code, 0)
        first, second = json.loads(captured.getvalue())["results"]
        self.assertEqual(first["error"], "missing model")
        self.assertEqual(second["frames"], 2)
        self.assertIsNone(second["quality"])


if __name__ == "__main__":
    unittest.main()
