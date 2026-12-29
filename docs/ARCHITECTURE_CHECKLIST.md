# TrackX AI architecture checklist

Based on `arch (1).md`. Status records implementation and synthetic tests; it is not a claim of accuracy on real recordings.

## Phase 0: audit and baseline

- [x] Inspected the repository, shared handoff, event contract and calibration website export.
- [x] Kept existing FastAPI, React, YOLO11, OSNet, calibration UI and ByteTrack fallback.
- [ ] Inspect the separate recording website export and document its timestamp format; it was not provided.
- [ ] Complete a labelled ByteTrack baseline on the intended consented recordings.

## Phase 1: local tracking

- [x] Added per-camera BoxMOT BoT-SORT and Deep OC-SORT adapters; ByteTrack is available as a fallback.
- [x] Smoke-tested both BoxMOT trackers with the existing OSNet ONNX model on a synthetic frame.
- [x] Added a benchmark runner that supplies the same YOLO detections to BoxMOT's ByteTrack, BoT-SORT and Deep OC-SORT, and an identity-metrics tool for labelled CSVs. The older Ultralytics ByteTrack implementation is a separate fallback and has not been compared by this runner.
- [ ] Compare on labelled footage, assess IDF1, switches and fragmentation, and select a winner. No tracker is currently benchmark-selected.

## Phase 2: recording and calibration

- [x] Five-camera recorded playback uses PyAV presentation timestamps and independent tracker state; optional operator-supplied offsets and drift are supported.
- [x] Added bounded reorder/timeout utility and tests. Playback currently uses its own bounded one-frame-per-camera merge; the standalone timeout queue is not wired into playback.
- [x] Imported the calibration website's actual metre-coordinate format, with matrix/point consistency checks and a separate independent-point validation step.
- [ ] Measure camera offsets and drift using common events. Operator-supplied timing values are not independently audited by the application.
- [ ] Complete the actual five calibrations and measure validation error and overlap agreement. The supplied `calibration.json` has a floor polygon but **no image points, frame sizes or homographies for any camera**.
- [ ] Verify lens distortion, camera topology and feasible walking routes against measurements.

## Phase 3: selected target

- [x] Run-scoped in-memory target manager, session-scoped global ID, selection by observation and frame/time, deduplication, stale-frame rejection, local membership and clear/reset.
- [x] Immutable original reference values; manually verified samples up to ten, including each match the operator confirms; automatic matches never update the gallery. A minimum of five references is required before cross-camera candidate evaluation.
- [x] The five-camera dashboard selects a clear detected person in any view and displays backend-owned selected ID. Synthetic API tests exercise selection and reset.
- [x] Conflicting sampled appearance can invalidate the current local membership.
- [ ] Measure gallery diversity, crop quality, selection latency, local-ID recovery and wrong-target rejection with labelled consented clips.

## Phase 4: association

- [x] Appearance similarity, ambiguity margin, spatial reachability and repeated-observation candidate gates are implemented; shadow candidates are labelled POSSIBLE.
- [x] Automatic confirmation requires five original references, measured start/end skew <=50 ms, five independently validated calibrations, repeated high-score samples, a valid metric position gate and joint consistency checks. Missing evidence keeps the candidate unresolved.
- [ ] Validate C1/C2 and C4/C5 overlap, non-overlap transitions, same-camera ID recovery and distractor rejection with labelled footage. Thresholds are experimental and must be tuned.
- [ ] Implement and validate measured topology/route constraints; unknown topology is not treated as impossible.

## Phase 5: fusion and dashboard

- [x] Confirmed calibrated observations can feed one quality-gated, variance-weighted position and timestamp-aware filter; unaligned streams are never fused. Trajectory breaks after gaps or unsynchronized camera changes.
- [x] Dashboard displays five camera views, selected target, identity state, reference count, floor outline, calibration status and at most one observed marker. Camera images and reference gallery are held in memory.
- [x] Target selection/clear/reference actions publish WebSocket snapshots; reconnect receives the current target. Dashboard also polls playback state.
- [ ] Validate all-camera replay, 2D error, occlusion/loss/re-entry, synchronized fusion and smoothing lag on the real site.
- [ ] Complete replay seeking/checkpoint support. Current playback starts a fresh run; it does not implement seek.

## Phase 6: measurement and profiling

- [x] Added a labelled one-camera identity evaluation tool. It reports trajectory-assignment IDF1, frame-assignment switches and fragmentation, with its matching method described in the output.
- [ ] Measure selected-target precision/recall, handoff precision/recall, wrong-target and lost duration, duplicate markers, recovery latency, median/p95 map error and synchronization skew on separate tuning/evaluation clips.
- [ ] Profile five concurrent streams, GPU model/VRAM, per-camera FPS, queues and end-to-end latency on actual NVIDIA hardware. No throughput or accuracy claim has been verified.

## Tests run

The backend suite passed 39 tests. Ten additional synchronizer, BoxMOT-adapter, crop-quality and identity-metric tests passed. The frontend production build passed. A two-frame synthetic benchmark exercised the three tracker interfaces; it is not an accuracy comparison. These do not establish real-world accuracy.

## Run locally

From the project root, in one PowerShell terminal:

```powershell
.venv-boxmot\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```powershell
cd frontend
npm run dev
```

Open the Vite URL printed in the second terminal. The isolated environment needs `ai_engine/requirements.txt`, `backend/requirements.txt` and `ai_engine/requirements-boxmot.txt`; the latter pins BoxMOT, ONNX Runtime and PyAV. The existing `.venv-boxmot` uses packages from the existing `.venv` on this machine. YOLO and OSNet weights must exist locally. On CPU, five-stream processing may be much slower than real time.

Place consented recordings under `sample-videos` with names `cam_1f.mp4` through `cam_5f.mp4`, or enter different filenames in the dashboard. Start playback, pause at a clear person and click their box. Add verified references for that confirmed local track as different views become available. The target will not be automatically confirmed across cameras unless all timing and calibration gates pass.

The dashboard can import a calibration website JSON file. To validate a camera, provide independent image-to-ground measurement pairs in the UI, different from its calibration points. This is an operator-supplied check, not independently audited. Without those measurements no map marker is asserted.

Optional timing JSON is a mapping for every `CAM_01` through `CAM_05`, with `offset_s`, `drift_s` (correction accumulated over the recording), `duration_s`, and `evidence`. For gated automatic association, also provide measured `skew_start_s` and `skew_end_s` for each camera, each at most 0.05. These are claims supplied by the operator and must be derived from real shared events, not assumed from equal FPS or playback timestamps.

For a labelled benchmark, run `python -m tools.benchmark_trackers --video <clip> --output-dir <new-folder>` with `.venv-boxmot` and then `python -m tools.evaluate_identity --ground-truth <labels.csv> --predictions <tracker.csv>`. A recorded result is not a benchmark until labels are independently prepared.

## Rollback

Use the legacy dashboard components and `LocalTracker` ByteTrack if needed. The new endpoints are additive. Start a new run or stop the current run to clear the in-memory target and reference gallery. Existing uncommitted files and recordings were preserved.
