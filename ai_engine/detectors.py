"""Allowlisted detector artifacts. No downloads when serving the dashboard."""
from pathlib import Path
import importlib.util
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
STORE = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local")) / "TrackX-AI" / "detectors"
MODELS = ("yolo11n", "yolo11s")
MODES = ("pytorch", "fp16", "tensorrt")


def weights(name):
    if name not in MODELS:
        raise ValueError("Unsupported detector")
    local = ROOT / f"{name}.pt"
    return local if local.is_file() else STORE / local.name


def runtime_path():
    runtime = STORE / "runtime"
    if runtime.is_dir() and str(runtime) not in sys.path:
        sys.path.append(str(runtime))


def availability():
    runtime_path()
    installed = importlib.util.find_spec("tensorrt") is not None
    return {name: {"pytorch": weights(name).is_file(),
                   "tensorrt": installed and (STORE / f"{name}.engine").is_file()}
            for name in MODELS}


def validate(name, inference, device, tracker="botsort"):
    if name not in MODELS or inference not in MODES:
        raise ValueError("Unsupported detector or inference mode")
    if device != "cuda:0" and inference != "pytorch":
        raise ValueError("Select NVIDIA GPU for FP16 or TensorRT")
    if tracker == "bytetrack" and (name, inference) != ("yolo11n", "pytorch"):
        raise ValueError("ByteTrack uses YOLO11n PyTorch")


class Detector:
    def __init__(self, model, inference):
        self.model = model
        self.inference = inference

    def predict(self, frames, **options):
        from ultralytics.cfg import DEFAULT_CFG_DICT
        if self.inference == "fp16":
            if "quantize" in DEFAULT_CFG_DICT:
                options["quantize"] = 16
            else:
                options["half"] = True
        # TensorRT has fixed spatial dimensions. PyTorch can skip unused padding
        # on equal-sized landscape frames (e.g. 384x640 instead of 640x640).
        options["rect"] = self.inference != "tensorrt"
        return self.model.predict(frames, **options)


def load_detector(detector, inference, device):
    validate(detector, inference, device)
    path = weights(detector)
    if inference == "tensorrt":
        if not availability()[detector]["tensorrt"]:
            raise ValueError(f"Build {detector} TensorRT on this GPU first.")
        path = STORE / f"{detector}.engine"
        try:
            import torch
            torch.cuda.init()
            import tensorrt
        except (ImportError, OSError) as exc:
            raise ValueError("TensorRT runtime unavailable. Check CUDA or use PyTorch.") from exc
    if not path.is_file():
        raise ValueError(f"Install the local {detector}.pt weights first.")
    from ultralytics import YOLO
    return Detector(YOLO(str(path), task="detect"), inference)
