"""Prepare optional local YOLO weights and the isolated Windows TensorRT runtime."""
import argparse
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen

from ai_engine.detectors import MODELS, STORE, weights


DIGESTS = {
    'yolo11n': '0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1',
    'yolo11s': '85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5',
}


def prepare_weights(name):
    target = weights(name)
    if target.exists():
        print(f'Keeping existing {target.name}')
        return
    with tempfile.TemporaryDirectory(dir=STORE) as tmp:
        path = Path(tmp) / target.name
        url = f'https://github.com/ultralytics/assets/releases/download/v8.3.0/{target.name}'
        with urlopen(url, timeout=90) as response:
            path.write_bytes(response.read(32 * 1024 * 1024))
        if hashlib.sha256(path.read_bytes()).hexdigest() != DIGESTS[name]:
            raise ValueError(f'Unexpected weights for {name}. No file installed.')
        path.rename(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights-only',action='store_true')
    args = parser.parse_args()
    STORE.mkdir(parents=True,exist_ok=True)
    for name in MODELS:
        prepare_weights(name)
    if args.weights_only:
        return
    runtime = STORE / 'runtime'
    if not runtime.exists():
        with tempfile.TemporaryDirectory(dir=STORE) as tmp:
            staged = Path(tmp) / 'runtime'
            subprocess.run([sys.executable, '-m', 'pip', 'install', '--target', str(staged),
                            '--no-deps', '--extra-index-url', 'https://pypi.nvidia.com',
                            'tensorrt-cu12==10.13.3.9', 'tensorrt-cu12-libs==10.13.3.9',
                            'tensorrt-cu12-bindings==10.13.3.9', 'onnx==1.19.1',
                            'protobuf==5.29.5', 'ml_dtypes==0.5.3'], check=True)
            staged.rename(runtime)
    subprocess.run([sys.executable, '-m', 'tools.build_detectors', *MODELS], check=True)


if __name__ == '__main__':
    main()
