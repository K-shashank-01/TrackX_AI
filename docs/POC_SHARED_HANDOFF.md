# TrackVision AI — Shared POC Handoff

**Purpose:** Shared working reference for both developers during the 3-day POC. Keep implementation status evidence-based; update this document when the team confirms an interface or completes a test.

## 1. Project overview

TrackVision AI is a prototype for detecting people in multiple camera feeds, tracking them within each feed, and experimenting with cross-camera association. The backend owns final global identities; this POC does not promise reliable real-world identity matching.

## 2. Three-day POC objectives

- [ ] Detect people in prerecorded video using a pretrained YOLO model.
- [ ] Maintain local person track IDs independently for each camera.
- [ ] Process two prerecorded camera videos and show annotated output.
- [ ] Generate structured observations and agree on the backend integration contract.
- [ ] Demonstrate the integrated system; keep cross-camera matches unresolved when ambiguous.
- [ ] Attempt appearance features only if the core pipeline is working and time remains.

## 3. Team responsibilities

| Owner | Area | Responsibilities |
|---|---|---|
| Person 1 — AI/ML Engineer | `ai_engine/` | YOLO detection, ByteTrack local tracking, video processing, crops, optional appearance features, observation generation, and AI tests. |
| Person 2 — Backend + Frontend Engineer | `backend/`, `frontend/` | FastAPI, WebSocket communication, camera management/orchestration, global IDs, final cross-camera association, dashboard, and system integration. |

Person 1 owns camera-local IDs only. Person 2 owns global IDs and final association. Avoid editing the other owner's modules unless both agree it is needed for integration.

## 4. Repository folder structure

Current top-level structure and relevant files:

```text
ai_engine/
  detector.py
  local_tracker.py
  observation.py
  appearance_extractor.py
  backend_client.py
  video_processor.py
  multi_camera_processor.py
  visualizer.py
  requirements.txt
  tests/
    test_detector.py
    test_local_tracker.py
    test_observation.py
    test_backend_client.py
    test_video_processor.py
    test_appearance_extractor.py
    test_multi_camera_processor.py
  tracking_demo.py
config/
docs/
  event-contract.md
frontend/
  src/
sample-videos/
```

`local_tracker.py` implements camera-specific ByteTrack and experimental BoT-SORT tracking. `video_processor.py` processes one prerecorded video for one configured camera and saves an annotated video and local observation JSON. It can optionally upload observations through `backend_client.py`. Person crops are clipped from tracked boxes in memory and are not persisted.

## 5. Git branching workflow

| Developer | Working branch |
|---|---|
| Person 1 | `feature/ai-engine` |
| Person 2 | `feature/backend` |

- Keep work on the appropriate feature branch; do not push unfinished code directly to `main`.
- Commit and push to the feature branch, then coordinate integration through the team's agreed review/merge process.
- Agree on interface changes before either owner modifies the other's module.

## 6. Technology stack

| Technology | POC use | Current evidence/status |
|---|---|---|
| Python 3.11 | AI runtime | `.venv` runs Python 3.11.9. |
| OpenCV, NumPy | Frame/image handling | Installed in `.venv`; OpenCV is used by the detector's caller. |
| Ultralytics YOLO11n | Person detection | Implemented and exercised with pretrained weights. |
| PyTorch | YOLO runtime | Installed in `.venv` as CPU build. |
| ONNX Runtime | Optional OSNet appearance features | CPU provider tested; CUDA requires an optional `onnxruntime-gpu` installation. |
| ByteTrack | Per-camera tracking | Implemented and covered by AI tests; BoT-SORT + native ReID is experimental. |
| FastAPI, WebSocket | Backend API and communication | Listed in `backend/requirements.txt`; runtime behavior not verified in this handoff. |
| React + TypeScript | Dashboard | Declared in `frontend/package.json`; build/runtime not verified in this handoff. |

## 7. AI engine architecture

**Implemented:** `PersonDetector` in `ai_engine/detector.py` loads YOLO11n once per instance, requests class ID 0, and returns `Detection` values containing an XYXY box and confidence. Its confidence threshold is configurable. `LocalTracker` keeps independent tracker state per camera and supports ByteTrack and experimental BoT-SORT + native ReID. BoT-SORT's `model: auto` uses YOLO-native features internally, but `Track` does not expose those features. Optional `AppearanceExtractor` therefore uses a separate pretrained OSNet-AIN x1.0 ONNX session to produce observation embeddings; with BoT-SORT enabled this adds appearance inference, while ByteTrack remains the default. `Observation` converts camera-local tracks into JSON-serializable events.

**AI pipeline:**

```text
video frame -> camera-specific LocalTracker (YOLO detection + tracking)
            -> sampled OSNet feature (optional) -> observation
```

`VideoProcessor` processes one selected camera (`CAM_01`–`CAM_04`) and uses `LocalTracker` for one-pass YOLO detection and tracking, then generates observations and annotated video. `PersonDetector` remains available for detection-only use such as image demos. It always writes observations locally as JSON on successful processing. HTTP upload is disabled by default; passing `backend_url` enables synchronous posting through one reused `BackendClient` instance. Request failures are surfaced. A local track ID is meaningful only with its camera ID. `Observation.to_dict()` keeps `appearance_embedding` null unless a valid extracted vector is available; do not assign global IDs in `ai_engine/`.

`MultiCameraProcessor` accepts `CameraJob` entries and creates a separate
`VideoProcessor` (and therefore an independent `LocalTracker`) for each camera.
It processes prerecorded jobs sequentially, not simultaneously, and constructs
one processor at a time rather than retaining a processor per camera. Each job
must have a UTC recording-start timestamp, supplied either once for the
synchronized set or per camera for recordings with different starts. Frame
timestamps derive from recording start plus zero-based
`frame_id / source FPS`. The processor does not substitute its processing wall
clock for missing recording time. Per-camera starts override the common start.
Alignment is only as trustworthy as the recording-start metadata and constant
FPS reported by the source videos, and assumes frame zero corresponds to that
start; this does not synchronize unsynchronized recordings or live cameras.

When enabled, `VideoProcessor` extracts an appearance vector only for tracker
outputs with a local ID and confidence >= 0.6, initially and every 15 frames
per track by default. The latest valid vector is reused for that track's other
observations; it is held in memory and crops are not persisted. One
`AppearanceExtractor` may be shared across sequential `MultiCameraProcessor`
jobs. The vector is a visual feature, not a guaranteed identity or a Global ID.

## 8. Backend architecture

Person 2 owns camera orchestration, global ID assignment, final cross-camera association, and frontend integration. The confirmed observation upload endpoint is HTTP `POST /api/observations`; `/ws/events` is for backend-to-client broadcasts, not AI uploads. A standalone `VideoProcessor` defaults to no HTTP upload; `MultiCameraProcessor` defaults to `http://127.0.0.1:8000` and accepts a configurable backend URL.

## 9. Observation JSON contract

> **Confirmed core contract:** Person 2 confirmed the event type, UTC timestamp, camera IDs, camera-scoped local IDs, and HTTP upload route. The processor currently serializes the following fields; confirm any remaining field semantics with Person 2 before full integration.

```json
{
  "event_type": "observation",
  "camera_id": "CAM_01",
  "timestamp_utc": "2026-12-01T09:30:00Z",
  "local_track_id": 5,
  "bbox_xyxy": [120, 80, 260, 420],
  "detector_confidence": 0.94,
  "frame_id": 150,
  "appearance_embedding": null
}
```

- Person 1 generates one observation per tracked person per processed frame; Person 2 consumes it.
- Upload observations with HTTP `POST /api/observations`. Do not use `/ws/events` for AI uploads.
- `camera_id` scopes `local_track_id`. Identical local ID numbers from different cameras do **not** identify the same person.
- Person 2 assigns global tracking IDs and decides whether a cross-camera association is valid. Ambiguous matches remain unresolved.
- `timestamp_utc` is ISO 8601 UTC. A standalone `VideoProcessor` without a recording start retains its UTC processing-time default. Multi-camera jobs require source recording-start timestamps and derive time from that start plus zero-based `frame_id / source FPS`.
- `bbox_xyxy` is serialized as source-frame pixel coordinates in `[x1, y1, x2, y2]` order.
- `appearance_embedding` remains `null` when extraction is disabled or no valid feature is available; otherwise it is a numeric vector. The OSNet-AIN x1.0 model emits 512 values, L2-normalized by the extractor. No Global ID is generated.

### 9.1 Optional appearance model

The local model file is intentionally ignored by Git. Install the CPU runtime
with the AI requirements, then download the pretrained OSNet-AIN x1.0 MSMT17
ONNX export:

```powershell
New-Item -ItemType Directory -Force ai_engine\models | Out-Null
curl.exe -L --fail -o ai_engine\models\osnet_ain_x1_0_msmt17.onnx "https://huggingface.co/mprib/osnet-ain-x1-0-msmt17-onnx/resolve/306c3dca7875c91a7cbffe48dadc673de73fbb1b/osnet_ain_x1_0_msmt17.onnx?download=true"
Get-FileHash ai_engine\models\osnet_ain_x1_0_msmt17.onnx -Algorithm SHA256
```

Expected SHA-256:
`f11a8fa82c3980f13f563210ddf197346bbd8d1bd0dca364c4ad6c4e39794116`.
The ONNX export is MIT-licensed and documents provenance to Kaiyang Zhou et
al.'s Torchreid OSNet-AIN model trained on MSMT17. The expected output is
`(N, 512)`; each returned vector is normalized to unit L2 length. No model is
downloaded automatically. Missing weights or ONNX Runtime raise clear errors.

Pass one shared extractor to processing:

```python
from ai_engine.appearance_extractor import AppearanceExtractor
from ai_engine.video_processor import VideoProcessor

extractor = AppearanceExtractor(device="cpu")
processor = VideoProcessor("CAM_01", appearance_extractor=extractor)
```

### 9.2 Interactive two-camera ReID demo

The recorded clips are present at `sample-videos\CAM_1.mp4` and
`sample-videos\CAM_2.mp4` (their filenames use `1`/`2`, not `01`/`02`).
`CAM_1.mp4` is 13.83 seconds, 29.93 FPS, 1024x576, 414 frames;
`CAM_2.mp4` is 19.37 seconds, 29.95 FPS, 1024x576, 580 frames. Both open
and decode successfully. Run the OpenCV dashboard from the repository root:

```powershell
.\.venv\Scripts\python.exe -m ai_engine.two_camera_demo --cam01 "sample-videos\CAM_1.mp4" --cam02 "sample-videos\CAM_2.mp4" --similarity-threshold 0.70
```

The demo reads one frame from each video per loop, uses independent ByteTrack
instances, and keeps both panels visible. Frames are displayed at up to
640x360; YOLO uses a 320px inference size and updates tracking every third
decoded frame by default. The dashboard renders every decoded frame and carries
the latest boxes between tracker updates. This is a speed/track-update tradeoff,
not real-time playback. The loop is uncapped by default; optional
`--playback-fps N` can impose a cap.

Click a CAM_01 box to assign a temporary `PERSON_###` label. OSNet embeddings
are cached and refreshed every 5 source frames by default (not every frame);
CAM_02 candidates are compared using cosine similarity. The dashboard shows
the selected CAM_01 ID, best CAM_02 candidate ID, actual cosine score,
threshold, and MATCH/NO MATCH. Unselected boxes are yellow, the selected box
is green, and only a threshold-confirmed candidate is cyan. SPACE pauses/resumes,
R resets the selection and in-memory feature cache, and Q exits. No backend
requests or persistent embeddings are produced.
If CAM_01 ends while a selected CAM_02 candidate is still visible, the dashboard
keeps the CAM_01 selection frame visible and labels it `[END - SELECTED FRAME]`.
Expired CAM_02 tracks and failed feature refreshes are removed from the candidate
cache rather than compared using an old embedding.

The loop pairs frames by index; it does not resample by source timestamps.
Different source FPS values or unknown recording starts mean the displayed
pair is not guaranteed to represent the same instant. The clips have similar
FPS but different durations, so CAM_01 reaches EOF first.

**Recorded-video verification (2026-12-02):** On the full clips, the previous
640px/every-frame path measured 5.08 FPS for CAM_01 and 5.67 FPS for CAM_02
against ~30 FPS source, with YOLO/ByteTrack inference taking most of the run.
With the current 320px/every-third-frame settings and an automated click event
at the actual detected box, the full loop processed 414 CAM_01 and 580 CAM_02
frames and rendered 580 paired dashboards. It selected CAM_01 local track 1
at frame 105 (confidence 0.881) and confirmed CAM_02 local track 4 for 64
frames. The first confirmed score was 0.7007; the highest was 0.7747 at
CAM_02 frame 576, against the unchanged 0.70 threshold. Exact BGR pixels
verified green selection and cyan matching on all 64 confirmed frames.
The instrumented full pass measured 8.96 FPS for CAM_01 and 9.26 FPS for
CAM_02 (~30% and ~31% of source rate); it remains slower than real time. A
separate OpenCV-window smoke test was run. This demonstrates a likely
appearance match on these clips, not verified identity accuracy. All 76 AI
engine unit tests passed.

## 10. Integration workflow

1. Person 1 runs `VideoProcessor` for one camera and verifies the annotated video and local JSON output.
2. To enable upload, configure `backend_url` on `VideoProcessor`; it sends each observation through one `BackendClient` and continues to save the local JSON output.
3. Person 2 owns global ID assignment and cross-camera decisions; `/ws/events` remains backend-to-client.
4. Verify delivery against the running backend, then test two prerecorded videos for independent local tracker state and backend handling of observations.
5. Keep uncertain cross-camera associations unresolved; do not equate appearance similarity with identity.

To process multiple prerecorded cameras, use a shared UTC start only when the
clips share that recording start. Supply different per-camera starts in
`CameraJob` for recordings that began at different times. Replace the example
input paths with the actual recordings; the repository's `walking.mp4` is only
a single-camera sample.

```powershell
python -c "from ai_engine.multi_camera_processor import CameraJob, MultiCameraProcessor; p=MultiCameraProcessor(backend_url='http://127.0.0.1:8000', recording_start_timestamp_utc='2026-12-01T09:30:00Z'); jobs=[CameraJob('CAM_01', r'sample-videos\cam_01.mp4', r'sample-videos\annotated_cam_01.mp4', r'sample-videos\observations_cam_01.json'), CameraJob('CAM_02', r'sample-videos\cam_02.mp4', r'sample-videos\annotated_cam_02.mp4', r'sample-videos\observations_cam_02.json')]; print(p.process(jobs))"
```

The shared start is an explicit assumption about the source recordings, not a
claim that the cameras were synchronized. If actual recording starts differ,
set `recording_start_timestamp_utc` on each affected `CameraJob`; without a
known start for every job, multi-camera processing is rejected rather than
assigning processing-time timestamps.

**Still confirm during integration:** backend expectations for zero-based `frame_id`, bounding-box pixel coordinates, and whether/when appearance embeddings should be added.

## 11. Environment setup

On Windows, from the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r ai_engine\requirements.txt
```

The current `.venv` is Python 3.11.9 and has the AI requirements installed. On first YOLO use, Ultralytics may download `yolo11n.pt`; this POC is also using a local weights file. Backend and frontend use separate manifests (`backend/requirements.txt` and `frontend/package.json`); their environments are managed by Person 2.

## 12. Commands to run and test the AI engine

From the repository root with `.venv` active:

```powershell
python -m unittest discover -s ai_engine\tests -v
```

Run the current detector on a local image (replace the path with an existing image):

```powershell
python -c "import cv2; from ai_engine.detector import PersonDetector; frame=cv2.imread(r'C:\path\to\image.jpg'); print(PersonDetector().detect(frame))"
```

Run the video processor for a local MP4 (adjust paths and camera ID):

```powershell
python -c "from ai_engine.video_processor import VideoProcessor; p=VideoProcessor('CAM_01'); print(p.process_video(r'sample-videos\walking.mp4', r'sample-videos\annotated_cam_01.mp4', r'sample-videos\observations_cam_01.json'))"
```

This command leaves HTTP upload disabled. To enable it, pass a backend URL:

```powershell
python -c "from ai_engine.video_processor import VideoProcessor; p=VideoProcessor('CAM_01', backend_url='http://127.0.0.1:8000'); print(p.process_video(r'sample-videos\walking.mp4', r'sample-videos\annotated_cam_01.mp4', r'sample-videos\observations_cam_01.json'))"
```

The report includes processing status, frame and observation counts, processing FPS, dimensions, and an error message on failure. Uploads are synchronous; omit `backend_url` to keep processing local.

## 13. Completed tasks

- [x] Python 3.11.9 virtual environment and required AI packages are available.
- [x] YOLO11n person detector implemented with configurable confidence and invalid-frame checks.
- [x] Four detector unit tests pass with `unittest`.
- [x] Real-image inference returned four person detections; a blank-frame inference returned no detections.
- [x] ByteTrack and BoT-SORT tracker options and camera-isolated tracker instances are covered by AI tests.
- [x] Tracking demo processed the sample MP4 and saved annotated videos for both tracker options.
- [x] Camera-scoped observation generation and JSON serialization are implemented and covered by AI unit tests; the backend-confirmed core contract is documented.
- [x] `VideoProcessor` reads prerecorded video, saves annotated output and observations JSON, and reports processing status and metrics.
- [x] Optional `BackendClient` upload is integrated into `VideoProcessor`, with mocked tests for sending, client reuse, and disabled mode.
- [x] `VideoProcessor` uses one YOLO tracking inference per frame; the regression test checks one model initialization and one tracking call per frame.
- [x] Optional pretrained OSNet-AIN appearance extraction is integrated with confidence gating, 15-frame sampling, per-track embedding reuse, and JSON serialization.
- [x] Two-camera demo processed the provided `CAM_1.mp4` and `CAM_2.mp4` recordings with separate ByteTrack instances and a real OSNet-based appearance match.

The image-inference results above were verified on 2026-12-01. The real pretrained OSNet ONNX model was loaded with ONNX Runtime's CPU provider and produced finite 512-dimensional output; unit tests also cover mocked inference and missing model/dependency behavior. No cross-camera ReID accuracy or backend delivery is claimed.

## 14. Pending tasks

- [ ] Verify observation delivery against the running backend.
- [ ] Confirm `frame_id` and bbox interpretation with Person 2 during integration.

## 15. Known issues and limitations

- Backend upload is synchronous and may reduce processing FPS; network and HTTP errors are surfaced.
- `ProcessingReport.detections_found` counts tracked person results returned by `LocalTracker`, not raw detector candidates that may fail to receive a track ID.
- `walking.mp4` remains the single-camera sample. The local two-camera appearance demo was exercised on `CAM_1.mp4` and `CAM_2.mp4`; its score is not ground-truth identity validation.
- `MultiCameraProcessor` processes clips sequentially. Source-time timestamps do not imply simultaneous processing or prove that recordings are synchronized; frame-time derivation assumes a constant, accurate source FPS and known recording starts.
- Appearance extraction is optional and disabled by default. It requires the separately downloaded, Git-ignored ONNX model file; confidence gating and frame sampling reduce inference frequency but do not validate cross-camera identity.
- First-use YOLO weight download requires access to the model host when the local weights file is unavailable.
- Backend upload is implemented and mock-tested, but delivery to a running backend is not yet verified.
- A successful AI processing run does not establish backend, frontend, or system integration status.

## 16. Daily progress log

Update this table at the end of each workday. Keep planned work distinct from verified completion.

| Day | Verified progress | Next focus / blockers |
|---|---|---|
| 1 — 2026-12-01 | YOLO detection, visualization, camera-specific ByteTrack/BoT-SORT, annotated tracking demo, observation generation, and AI unit tests. | Add separate HTTP upload integration and run the two-camera end-to-end acceptance test. |
| 2 — 2026-12-02 | Optional HTTP observation upload integrated into `VideoProcessor`; duplicate per-frame inference removed; all 38 AI tests pass. No live backend delivery verified. | Verify live backend upload and run the two-camera end-to-end acceptance test. |
| 3 — 2026-12-02 | Two-camera POC run on supplied clips: 414/580 frames, real OSNet match at threshold 0.70, green/cyan dashboard evidence, and 73 AI tests passing. | Live backend delivery and end-to-end backend/frontend integration remain unverified. |

## 17. Final POC acceptance criteria

- [x] Pretrained YOLO detects people in an image.
- [x] ByteTrack maintains camera-specific local IDs (unit-tested).
- [x] Two prerecorded camera videos are processed in a lockstep local demo with independent trackers.
- [x] Bounding boxes and local IDs are visible in annotated output.
- [x] Person crops can be extracted from tracker bounding boxes.
- [x] Structured observations include confirmed core fields and are JSON serializable.
- [ ] Backend consumes observations and owns global ID assignment.
- [ ] Integrated POC runs in the Python 3.11 environment.

The single-camera AI processing path, local observation output, mocked backend-client integration, and local two-camera demo are tested. Live backend delivery and integrated backend/frontend behavior remain unverified.
