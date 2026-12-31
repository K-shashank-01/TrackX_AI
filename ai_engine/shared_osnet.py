"""One run-scoped OSNet session for detection rows and operator-selected crops."""
from threading import Lock

import cv2
import numpy as np

from ai_engine.appearance_extractor import (
    AppearanceExtractor, DEFAULT_MODEL_PATH, EMBEDDING_DIM, INPUT_HEIGHT, INPUT_WIDTH,
    _PIXEL_MEAN, _PIXEL_STD, crop_from_bbox,
)


class SharedOSNet(AppearanceExtractor):
    """Feed batched BGR crops to the same ONNX weights used by the identity manager."""

    def __init__(self, device='cpu', model_path=DEFAULT_MODEL_PATH):
        if device not in ('cpu', 'cuda', 'cuda:0'):
            raise ValueError('Shared OSNet expects cpu or cuda:0')
        super().__init__(model_path, device='cpu' if device == 'cpu' else 'cuda')
        if device != 'cpu' and self.session.get_providers()[:1] != ['CUDAExecutionProvider']:
            raise RuntimeError('OSNet could not start on CUDA. Check ONNX Runtime GPU and CUDA libraries or select CPU.')
        self._lock = Lock()
        # Bound activation memory independently of scene density. Older local
        # exports may have a fixed batch axis of one.
        batch = self.session.get_inputs()[0].shape[0]
        if isinstance(batch, int) and batch != 1:
            raise ValueError('OSNet must accept dynamic batches or batch size 1')
        self._batch_size = 1 if batch == 1 else 4

    def extract(self, crop):
        # Click requests may run concurrently with tracking on a request thread.
        with self._lock:
            return super().extract(crop)

    def detection_features(self, frame, boxes):
        """Return [N,512] unit descriptors in the exact supplied detection order."""
        features = np.empty((len(boxes), EMBEDDING_DIM), dtype=np.float32)
        for start in range(0, len(boxes), self._batch_size):
            group = boxes[start:start+self._batch_size]
            pixels = np.empty((len(group), INPUT_HEIGHT, INPUT_WIDTH, 3), dtype=np.uint8)
            for i, box in enumerate(group):
                crop = crop_from_bbox(frame, box)
                if crop is None:
                    raise ValueError('OSNet requires a nonempty detection crop')
                cv2.resize(crop, (INPUT_WIDTH, INPUT_HEIGHT), dst=pixels[i], interpolation=cv2.INTER_LINEAR)
            rgb = pixels[:, :, :, ::-1].astype(np.float32) / 255.0
            rgb = (rgb - _PIXEL_MEAN) / _PIXEL_STD
            tensor = np.ascontiguousarray(rgb.transpose(0, 3, 1, 2))
            with self._lock:
                values = self.session.run([self.output_name], {self.input_name: tensor})[0]
            if values.shape != (len(group), EMBEDDING_DIM):
                raise RuntimeError('OSNet did not return one 512-vector per detection')
            norms = np.linalg.norm(values.astype(np.float64), axis=1, keepdims=True)
            if not np.isfinite(norms).all() or (norms <= 1e-12).any():
                raise RuntimeError('Invalid OSNet descriptors')
            features[start:start+len(group)] = values / norms
        return features
