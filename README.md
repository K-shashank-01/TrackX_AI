# TrackX AI

TrackX AI is a recorded multi-camera tracking prototype. It detects people with YOLO, tracks them within each camera, and lets an operator select a person and show an estimated position on a calibrated floor map. The dashboard supports one to five recordings; the current sample calibration covers four cameras.

**Status:** This is a proof of concept. Cross-camera identity, synchronization and map accuracy have not been validated over the complete recordings. Automatic matching and multi-camera fusion require the documented timing and calibration gates; an operator can explicitly confirm a visible match. BoxMOT is distributed under the AGPL-3.0 license.

## Setup on Windows

Requirements: Python 3.11, Node.js and npm. From the repository root:

```powershell
py -3.11 -m venv .venv-boxmot
.\.venv-boxmot\Scripts\python.exe -m pip install --upgrade pip
.\.venv-boxmot\Scripts\python.exe -m pip install -r ai_engine\requirements.txt -r backend\requirements.txt -r ai_engine\requirements-boxmot.txt
New-Item -ItemType Directory -Force ai_engine\models | Out-Null
curl.exe -L --fail -o ai_engine\models\osnet_ain_x1_0_msmt17.onnx "https://huggingface.co/mprib/osnet-ain-x1-0-msmt17-onnx/resolve/306c3dca7875c91a7cbffe48dadc673de73fbb1b/osnet_ain_x1_0_msmt17.onnx?download=true"
Get-FileHash ai_engine\models\osnet_ain_x1_0_msmt17.onnx -Algorithm SHA256
```

The expected SHA-256 for the OSNet file is `f11a8fa82c3980f13f563210ddf197346bbd8d1bd0dca364c4ad6c4e39794116`. The YOLO11n weights (`yolo11n.pt`) are downloaded by Ultralytics on first use if absent. For CUDA, compatible NVIDIA drivers, CUDA-enabled PyTorch and ONNX Runtime are required; the CPU setup does not guarantee real-time throughput.

In a second terminal, install the frontend:

```powershell
cd frontend
npm ci
```

## Run

From the project root, start the backend:

```powershell
.\.venv-boxmot\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

In another terminal:

```powershell
cd frontend
npm run dev
```

Open the Vite URL, normally <http://127.0.0.1:5173>. Recordings are **not included** in the repository. Place consented recordings in `sample-videos/`, named `camera_1.mp4` through `camera_4.mp4`, or change the names under **Playback & calibration settings**. Camera 1 maps to `camera_1.mp4`, independently of any camera name burned into the video.

Start playback, pause at a clear person and click their box. To share the selected ID with another camera, visually verify the person and click that box; the match is marked as operator-confirmed and its crop is saved as another view of that person (up to ten), which improves later matching. If you confirm the wrong person, click the correct one in the same camera while the wrong one is still followed: this also removes the wrong view. Otherwise, clear the target. Clear the target to select someone else. The floor marker is estimated from the bottom of a detected box and may be absent where visibility or calibration is insufficient. The dashboard processes every frame by default; on a CPU, choose one in five under **Playback & calibration settings**. The device is chosen automatically: a GPU when PyTorch and ONNX Runtime can both use it, otherwise the CPU.

The sample floor plan and calibration export are included. The recorded videos, model weights, downloaded datasets and generated outputs are excluded. Do not assume the sample calibration applies to different footage or camera positions. Provide measured synchronization and validation evidence before relying on automatic cross-camera confirmation or position fusion.

## Project folders

- `ai_engine/`: detection, local tracking, appearance and video processing.
- `backend/`: FastAPI, target identity, playback, calibration and map positions.
- `frontend/`: React dashboard.
- `config/` and `sample-videos/`: camera configuration and sample floor calibration; add recordings locally.
- `tools/`: tracker benchmark and labelled identity evaluation.
- `docs/`: architecture checklist, handoff and [four-camera demo instructions](docs/FOUR_CAMERA_DEMO.md).

## Tests

```powershell
.\.venv-boxmot\Scripts\python.exe -m unittest discover -s backend -p 'test_*.py'
.\.venv-boxmot\Scripts\python.exe -m unittest discover -s ai_engine\tests -p 'test_*.py'
cd frontend
npm run build
```

Tests and synthetic demos do not establish real-world tracking accuracy. See [the architecture checklist](docs/ARCHITECTURE_CHECKLIST.md) for completed work and remaining validation, and [the ReID evaluation](docs/REID_EVALUATION.md) for measured matching and mapping results.
