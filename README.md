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

Open the Vite URL, normally <http://127.0.0.1:5173>. Recordings are **not included** in the repository. The default folder is `sample-videos/` and the default filenames are `camera_1.mp4` through `camera_4.mp4`. Change the names under **Recorded → Recording sources**. Input order determines camera IDs independently of any camera name burned into the video.

### Four private CCTV recordings on Windows

Keep sensitive files in an approved local folder outside the repository and cloud sync. Git ignore rules cannot prevent OneDrive uploads. Close any previous TrackX launcher and backend. In PowerShell at the project root, point the launcher at the existing folder containing your recordings, replacing the example path.

```powershell
$env:TRACKX_RECORDINGS_DIR = 'D:\CCTV\Exports'
.\Start-TrackX.cmd --recorded
```

This setting applies to launches from this shell. The recorded option skips phone and streaming service startup. The files stay on disk and are decoded locally. No DVR connection is required.

1. In **Recorded**, enter one filename per camera, including the extension, for example `entrance.DAV`. Use one channel per export. MP4 and compatible DHAV recordings can be mixed. Keep the same camera order as your calibration.
2. Select **Start playback**. Check each feed and select a clearly visible person. A calibration is optional for video tracking. Use site-specific calibration for map positions.
3. Check the same visible event across recordings before relying on alignment. Each file starts at relative time zero. Export overlapping clips with matching start times. TrackX retains presentation intervals and rejects missing or non-increasing timestamps.
4. If a channel fails, check the camera number in the error. Try that file alone. If the recorder uses an encrypted or unsupported DAV variant, use its authorized local export tool to create a single-channel MP4. Renaming a file does not convert it. Keep originals, screenshots and diagnostic exports private.

Start playback, pause at a clear person and click their box. To share the selected ID with another camera, visually verify the person and click that box; the match is marked as operator-confirmed. Clear the target to select someone else. The floor marker is estimated from the bottom of a detected box and may be absent where visibility or calibration is insufficient. The default preview samples one frame in five; full-frame processing is available in settings.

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
