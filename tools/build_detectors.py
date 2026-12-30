"""Build local YOLO TensorRT FP16 engines with a bounded dynamic batch profile."""
import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

from ai_engine.detectors import MODELS, STORE, runtime_path, weights


def build(name):
    runtime_path()
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import torch
    torch.cuda.init()
    import tensorrt as trt
    from ultralytics import YOLO
    if not trt.__version__.startswith("10."):
        raise RuntimeError("This builder requires TensorRT 10.")
    STORE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=STORE) as tmp:
        source = Path(tmp) / f"{name}.pt"
        shutil.copyfile(weights(name), source)
        model = YOLO(str(source), task="detect")
        onnx = model.export(format="onnx", device=0, imgsz=640, batch=4, dynamic=True,
                            simplify=False, opset=17)
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        if not builder.platform_has_fast_fp16:
            raise RuntimeError("FP16 unavailable on this GPU.")
        network = builder.create_network(0)
        parser = trt.OnnxParser(network, logger)
        if not parser.parse_from_file(str(onnx)):
            raise RuntimeError(str([str(parser.get_error(i)) for i in range(parser.num_errors)]))
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
        config.builder_optimization_level = 2
        config.set_flag(trt.BuilderFlag.FP16)
        profile = builder.create_optimization_profile()
        profile.set_shape(network.get_input(0).name, (1,3,640,640), (4,3,640,640), (4,3,640,640))
        config.add_optimization_profile(profile)
        engine = builder.build_serialized_network(network, config)
        if engine is None:
            raise RuntimeError("TensorRT could not build the engine")
        output = source.with_suffix(".engine")
        metadata = json.dumps(dict(names=model.names, stride=32, imgsz=[640,640],
                                   task="detect", batch=4, dynamic=True,
                                   args=dict(dynamic=True, nms=False))).encode()
        with output.open("wb") as file:
            file.write(len(metadata).to_bytes(4, "little"))
            file.write(metadata)
            file.write(engine)
        # Verify variable batch sizes before replacing an existing working engine.
        import numpy as np
        test = YOLO(str(output), task="detect")
        for size in (1,4,2,3):
            images = [np.zeros((360,640,3),dtype=np.uint8)] * size
            results = test.predict(images, device=0, imgsz=640, rect=False, verbose=False)
            if len(results) != size:
                raise RuntimeError("TensorRT batch verification failed")
        output.replace(STORE / output.name)
        print(f"Verified {name} on {torch.cuda.get_device_name(0)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=MODELS)
    for model_name in parser.parse_args().models:
        build(model_name)
