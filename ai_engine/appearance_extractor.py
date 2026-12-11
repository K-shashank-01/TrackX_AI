"""Pretrained OSNet appearance feature extraction for person crops."""

import importlib
from math import ceil, floor, isfinite
from numbers import Real
from pathlib import Path
from typing import Literal

import cv2
import numpy as np


EMBEDDING_DIM = 512
INPUT_HEIGHT = 256
INPUT_WIDTH = 128
DEFAULT_MODEL_PATH = (
    Path(__file__).parent / "models" / "osnet_ain_x1_0_msmt17.onnx"
)

_PIXEL_MEAN = np.asarray((0.485, 0.456, 0.406), dtype=np.float32)
_PIXEL_STD = np.asarray((0.229, 0.224, 0.225), dtype=np.float32)


def crop_from_bbox(
    frame: np.ndarray,
    bbox_xyxy: tuple[float, float, float, float],
) -> np.ndarray | None:
    """Return a clipped BGR crop, or None for invalid/out-of-frame boxes."""
    if (
        not isinstance(frame, np.ndarray)
        or frame.ndim != 3
        or frame.shape[2] != 3
        or frame.shape[0] == 0
        or frame.shape[1] == 0
    ):
        return None

    try:
        coordinates = tuple(bbox_xyxy)
    except TypeError:
        return None
    if len(coordinates) != 4 or any(
        isinstance(value, bool) or not isinstance(value, Real)
        for value in coordinates
    ):
        return None

    x1, y1, x2, y2 = (float(value) for value in coordinates)
    if not all(isfinite(value) for value in (x1, y1, x2, y2)):
        return None
    if x2 <= x1 or y2 <= y1:
        return None

    left = max(0, floor(x1))
    top = max(0, floor(y1))
    right = min(frame.shape[1], ceil(x2))
    bottom = min(frame.shape[0], ceil(y2))
    if right <= left or bottom <= top:
        return None

    crop = frame[top:bottom, left:right]
    return crop if crop.size else None


class AppearanceExtractor:
    """Run a cached CPU or optional CUDA ONNX Runtime OSNet session."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        device: Literal["cpu", "cuda"] = "cpu",
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"OSNet ONNX weights not found: {self.model_path}. "
                "Download the pretrained model described in the POC handoff."
            )
        if device not in ("cpu", "cuda"):
            raise ValueError("device must be 'cpu' or 'cuda'")

        try:
            onnxruntime = importlib.import_module("onnxruntime")
        except ImportError as error:
            raise ImportError(
                "onnxruntime is required for appearance extraction; "
                "install ai_engine/requirements.txt"
            ) from error

        available_providers = onnxruntime.get_available_providers()
        if device == "cuda":
            if "CUDAExecutionProvider" not in available_providers:
                raise RuntimeError(
                    "CUDA was requested, but ONNX Runtime has no "
                    "CUDAExecutionProvider; use device='cpu' or install "
                    "onnxruntime-gpu with a compatible CUDA runtime"
                )
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        self.session = onnxruntime.InferenceSession(
            str(self.model_path),
            providers=providers,
        )
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if not inputs or not outputs:
            raise RuntimeError("OSNet ONNX model must have inputs and outputs")
        self.input_name = inputs[0].name
        self.output_name = outputs[0].name
        self.device = device

    def extract(self, crop: np.ndarray | None) -> np.ndarray | None:
        """Return a unit-length float32 embedding, or None for an invalid crop."""
        if (
            not isinstance(crop, np.ndarray)
            or crop.dtype != np.uint8
            or crop.ndim != 3
            or crop.shape[2] != 3
            or crop.shape[0] == 0
            or crop.shape[1] == 0
        ):
            return None

        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(
            rgb,
            (INPUT_WIDTH, INPUT_HEIGHT),
            interpolation=cv2.INTER_LINEAR,
        )
        normalized = resized.astype(np.float32) / 255.0
        normalized = (normalized - _PIXEL_MEAN) / _PIXEL_STD
        tensor = np.ascontiguousarray(normalized.transpose(2, 0, 1)[None, ...])

        output = self.session.run(
            [self.output_name],
            {self.input_name: tensor},
        )[0]
        features = np.asarray(output, dtype=np.float32)
        if features.shape != (1, EMBEDDING_DIM):
            raise RuntimeError(
                f"OSNet returned shape {features.shape}; expected "
                f"(1, {EMBEDDING_DIM})"
            )

        embedding = features[0]
        if not np.isfinite(embedding).all():
            return None
        norm = float(np.linalg.norm(embedding.astype(np.float64)))
        if not isfinite(norm) or norm <= 1e-12:
            return None
        return np.ascontiguousarray(embedding / norm, dtype=np.float32)
