# TrackX AI

**Daily use on the configured laptop** — Double-click [Start-TrackX.cmd](Start-TrackX.cmd). It opens one dashboard with **Recorded**, **Live** and **Calibration**. If the [phone setup](streaming/README.md) is available the launcher starts the private gateway and MediaMTX. Pairing and tracking require operator action. Without that setup you can still use recordings and calibration. To skip phone services explicitly, run `Start-TrackX.cmd --recorded` in a fresh session. The older live shortcut calls the same launcher.

## Measure performance and check calibration

Open **System diagnostics** in Recorded or Live. It works before tracking starts for checking calibration and available hardware. On the configured laptop, CPU and RAM readings use psutil. NVIDIA readings use nvidia-ml-py and NVML device 0. Both packages are in `backend/requirements.txt`. A dash means that a sensor or measurement is unavailable.

1. Start tracking and wait until all intended cameras are updating. For a realistic test, select someone before measuring.
2. Expand **System diagnostics**, choose **Start benchmark** and run a representative scene. The benchmark continues with the panel collapsed. Pauses and outages count toward elapsed time.
3. Choose **Stop benchmark**, then **Export JSON**. Ending tracking also finishes the benchmark. The latest completed report stays in backend memory until the next benchmark, reset or backend shutdown. **Reset metrics** clears the report and counters while leaving tracking and calibration alone.

Active FPS uses a five-second window. Session timing summaries use samples since launch or reset. Exported rates and counts cover only the benchmark interval. Input frames, detector batches and completed previews are counted at different times, so an in-flight batch may span a measurement boundary. The report includes calibration health at the start, tracking settings, frame sizes where available, and system-wide mean and peak resource use sampled about once per second. It excludes images, names, embeddings, stream URLs and map coordinates.

**Reading the results**

- Live latency starts when a decoded image arrives and ends when the preview is ready. Measure capture, network and browser delay separately. Recorded latency measures processing after scheduling. The two measures are different.
- Detection time is per batch. Tracking can include the bundled detector or internal appearance model. ReID time covers separate appearance extraction on sampled frames. Times are wall-clock measures. Median and P95 are nearest-rank estimates from a bounded histogram.
- Live decode covers packet decoding and BGR conversion. Recorded input time includes file reads. Recorded stride and seek exclusions are intentional. Live drops count discarded decoded frames. Jitter measures variation in decoded arrival spacing within connections.
- Calibration health lists missing matrices, validation pair counts, P95 error in metres, image coverage and warnings for changed aspect ratios or reconnects. Coverage is the fraction of the camera image within the calibrated polygon. It does not measure the building area covered. Warnings are advisory. Fix the indicated issue in Calibration and reimport the export.

## Import your own floor plan

1. Open **Calibration**. Draw the outline and rooms in metres and choose **Apply drawing to calibration**. An uploaded reference image is a tracing aid. The export contains the vector drawing.
2. Select the matching camera number. Upload a frame, or start a recording or a live session and click **Use dashboard frame**. Pause recorded playback to choose a precise frame. Switching to Calibration keeps tracking active.
3. Match at least four non-collinear image landmarks to their floor positions. Calculate the matrix. In **Validation pairs**, use at least two different, independently measured points inside the coverage area. Repeat for each mounted camera.
4. Download **Export all calibration JSON**. This file includes the floor outline, rooms, camera matrices and validation pairs. **Export floor SVG** is optional. Keep a copy before refreshing or closing the browser.
5. In **Recorded** or an active **Live** session, choose **Import map**. Select the JSON alone or select the JSON and its matching SVG together. Expand the validation count to check each camera. An unvalidated camera cannot place people on the map.

Recorded imports stay in backend memory until replaced or the backend restarts. Live imports last for the current tracking session. Revalidate after reconnection and recalibrate after moving a camera. Use separate exports when the recordings and phones have different viewpoints. Stop tracking to switch between Recorded and Live.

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

The expected SHA-256 for the OSNet file is `f11a8fa82c3980f13f563210ddf197346bbd8d1bd0dca364c4ad6c4e39794116`. Place trusted YOLO11n weights in the project root or use the setup command below. For CUDA, compatible NVIDIA drivers, CUDA-enabled PyTorch and ONNX Runtime are required.

### Optional detector acceleration for Windows NVIDIA desktops

Run once on the destination PC, with TrackX stopped, from the repository root. The tested setup uses the existing TrackX Python 3.11 CUDA 12 environment, Ultralytics 8.4.251, BoxMOT 26 and ONNX Runtime GPU. Allow several GB for NVIDIA libraries and build files. No camera inputs are needed. Use only trusted model files.

```powershell
$py = "$env:LOCALAPPDATA\TrackX-AI\venv311\Scripts\python.exe"
& $py -m tools.setup_detectors
```

The setup downloads missing official Nano and Small weights and checks their hashes. It keeps existing weights, installs optional TensorRT 10 and ONNX packages under `%LOCALAPPDATA%\TrackX-AI\detectors\runtime` and builds FP16 engines locally for 640×640 with batches of 1–4. For PyTorch only, use `--weights-only`. Engines are specific to the GPU and runtime. Rebuild on each machine and after changing weights or runtime with `& $py -m tools.build_detectors yolo11n yolo11s`. No weights or engines are committed to Git.

Restart TrackX, open **Recorded → Playback settings**, select **NVIDIA GPU**, then choose the detector and inference mode. Stop playback before changing settings. ByteTrack uses Nano PyTorch. BoT-SORT and Deep OC-SORT share one OSNet session and reuse current detection features when available. Tracking time includes this work. Separate ReID time counts additional appearance calls.

To compare six detector configurations locally using generated inputs, run the command below. Use a new filename for each report.

```powershell
& $py -m tools.benchmark_detectors --models yolo11n yolo11s --inference pytorch fp16 tensorrt --batch 4 --frames 160 --warmup 5 --output benchmark-reports/detectors.json
```

This measures detector throughput only. For local detection precision and recall at IoU 0.5, supply `--annotations D:\Labels\people.json --images D:\Labels\images` using COCO person boxes and omit `--frames` to evaluate all eligible images. Keep private data outside synced folders. Use the same confidence and inputs for each comparison. Check identity switches and reacquisition separately using recorded playback. The dashboard benchmark includes the selected detector and inference mode.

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

Open the Vite URL, normally <http://127.0.0.1:5173>. Recordings are **not included** in the repository. The default folder is `sample-videos/` and the default filenames are `camera_1.mp4` through `camera_4.mp4`. Change the names under **Recorded → Recording sources**. Input order determines camera IDs independently of any camera name burned into the video.

### Four private CCTV recordings on Windows

Keep sensitive files in an approved local folder outside the repository and cloud sync. Git ignore rules cannot prevent OneDrive uploads. Close any previous TrackX launcher and backend. In PowerShell at the project root, point the launcher at the existing folder containing your recordings, replacing the example path.

```powershell
$env:TRACKX_RECORDINGS_DIR = 'D:\CCTV\Exports'
.\Start-TrackX.cmd --recorded
```

This setting applies to launches from this shell. The recorded option skips phone and streaming service startup. The files stay on disk and are decoded locally. No DVR connection is required.

1. In **Recorded**, use **Import recordings** beside **Add camera** to replace the list with one or more DAV or MP4 files. **Browse** replaces a single camera. The picker opens on the PC running TrackX and requires Python Tk. It reads the selected files in place without copying them. You can skip the folder setting above when using the picker. Alternatively, enter filenames from the configured folder. Use one channel per export and check the camera order against your calibration. Reselect files after a restart.
2. Select **Start playback**. Check each feed and select a clearly visible person. A calibration is optional for video tracking. Use site-specific calibration for map positions.
3. Under **Import map**, select the calibration JSON alone or with the matching SVG. Selecting only an SVG previews it until you import its matching JSON or dismiss the preview. A failed import leaves the active map unchanged. Recheck any numbered fit pairs shown in the error, recalculate and export again. Check the same visible event across recordings before relying on alignment. Each file starts at relative time zero. Export overlapping clips with matching start times. TrackX preserves valid presentation intervals. When DAV timestamps repeat, go backward or disappear, TrackX estimates playback times from recent frame intervals or the declared rate (25 FPS fallback). It flags affected cameras and disables automatic cross-camera confirmation and position fusion for that run. The original files remain unchanged. MP4 timestamp checks remain strict.
4. If a channel fails, check the camera number in the error. Try that file alone. If the recorder uses an encrypted or unsupported DAV variant, use its authorized local export tool to create a single-channel MP4. Renaming a file does not convert it. Keep originals, screenshots and diagnostic exports private.

### Align and evaluate recorded cameras

- In **Recording sources → Align recording starts**, enter the seconds from the beginning of each file to the same event. For example, if a light turns on at 12.3 s in Camera 1 and 8.1 s in Camera 2, enter 12.3 and 8.1. Each feed displays its aligned playback time. Hover over the timestamp for the original file time. Check a second event later for drift. Manual offsets do not verify capture synchronization. Use measured timing JSON instead when available.
- **Playback speed** measures video seconds per wall-clock second after warm-up. At 1× with 25 FPS sources and 1 in 5 sampling, each feed updates five times per second. **Timeline spread** measures the difference between the newest and oldest displayed playback times across active cameras. Check a shared visual event even when the spread is zero. Recorded previews are capped at 960 pixels on the long edge. Detection inputs and calibration captures retain their original source resolution.
- Start with **Every frame** for a short accuracy check. Compare **1 in 2 frames** for throughput on the same interval. Sampling one in five or ten frames can break track continuity. Recorded playback can slow down to process all requested samples.
- Compare the regular tracker with **BoT-SORT (fixed CCTV)** for stationary cameras. This optional profile disables camera motion compensation and admits weaker detections, which may increase false tracks. It keeps the same appearance quality checks.
- Pause on a clear person and click their box. Add a verified view from another angle when available. Green boxes are suggestions. Confirm the correct person visually before clicking in another feed. Clear the target to select someone else.
- The map estimates location from the bottom of a tracked box. Check the reason under the map when no point appears. Check camera order, visible feet, aspect ratio and measured floor coverage. A box alone does not establish a valid ground position.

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

Tests and synthetic demos do not establish real-world tracking accuracy. See [the architecture checklist](docs/ARCHITECTURE_CHECKLIST.md) for completed work and remaining validation.
