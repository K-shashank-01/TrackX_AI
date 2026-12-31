# TrackX AI handoff · 31 December 2026

Use **`feature/live-streaming`** for the unified dashboard and four-camera recorded CCTV work. The application revision at handoff is [9a3e4ac](https://github.com/K-shashank-01/TrackX_AI/commit/9a3e4ac60768e477ca1932e9a80ab95149eb77fa). The following documentation commit adds this handoff.

At handoff, `main` points to `e842483` and includes [PR #1](https://github.com/K-shashank-01/TrackX_AI/pull/1). The feature branch diverged at `36bed36`. None of the five PR commits or their patch equivalents appeared on this branch. Keep the two histories separate until the tracking changes have been compared.

## Resume on Windows

In an existing clone, run `git status --short` first. If it lists work, save it before switching branches. Then run in PowerShell from the repository root.

```powershell
git fetch origin
git switch feature/live-streaming
git pull --ff-only origin feature/live-streaming
git log -1 --oneline
git branch --contains 9a3e4ac
```

For a fresh checkout use the following instead.

```powershell
git clone --branch feature/live-streaming https://github.com/K-shashank-01/TrackX_AI.git
Set-Location TrackX_AI
git log -1 --oneline
```

1. Follow the [README](../README.md) for Python 3.11, CUDA dependencies, Node and frontend setup. Check the OSNet model at `ai_engine/models/osnet_ain_x1_0_msmt17.onnx` against the documented SHA-256. Prepare dependencies and weights before going offline.
2. Build missing TensorRT engines on the destination GPU. With the standard environment, run `& "$env:LOCALAPPDATA\TrackX-AI\venv311\Scripts\python.exe" -m tools.setup_detectors`. Rebuild incompatible engines after a GPU or runtime change.
3. Set `TRACKX_RECORDINGS_DIR` to the approved local footage directory outside cloud sync. Start a fresh session with `.\Start-TrackX.cmd --recorded`. Use `.\Start-TrackX.cmd` for the full launcher. Phone services have [separate setup instructions](../streaming/README.md).
4. Open **Recorded**, choose the files in camera order, then import the calibration JSON and optional matching SVG. An SVG supplies the drawing only. Check each camera ID, image dimensions and coverage before interpreting a location.

## What changed

| Milestone | Capabilities |
| --- | --- |
| `v0.2-recorded-tracking` | Recorded playback, detection, local tracks, selected-person matching and floor projection. |
| `v0.3-live-camera-baseline` | QR pairing, private HTTPS gateway, WebRTC and MediaMTX, bounded live queues and reconnection. Phone support remains available. |
| `v0.4-unified-dashboard` | One launcher for Recorded, Live and Calibration. Map and camera calibration export and import. |
| `18044c8` and subsequent updates | Performance diagnostics, benchmark reporting, calibration health, camera configuration and selected-person recovery improvements. |
| `04e9156` through `a2347c6` | DAV support, timestamp recovery, file picker, start alignment, concurrent prefetch, dynamic batching, fixed-camera BoT-SORT, shared OSNet, YOLO11n and 11s evaluation with PyTorch and TensorRT. Added metre grid, snap, pan, zoom and calibration error feedback. |
| `9a3e4ac` | Publish nearby recorded previews together, show playback speed and timeline spread, cap previews at 960 px while preserving source detail for detection and calibration, and avoid redundant appearance work. |

## Known problems and next checks

| Reported symptom | How to investigate |
| --- | --- |
| Feeds show different moments or DAV timestamps fail | Under **Align recording starts**, enter each file's time in seconds for the same visible event. Compare another shared event near the end. Growing drift needs timing investigation. Zero dashboard spread alone cannot prove capture sync. Preserve original exports if decoding fails. |
| Slow or jerky playback | Start with YOLO11n, TensorRT FP16, NVIDIA CUDA, fixed-camera BoT-SORT and 1 in 5. At 25 source FPS and 1× playback this gives only five AI updates per second per camera. Check actual engine, speed, batch size and per-camera timings after warm-up. Compare 1 in 2 on the same segment if speed allows. |
| Missing side views, flickering boxes or lost local track | Check whether the person has a detection before comparing trackers. Compare YOLO11s with nano on the same frames and count missed detections and ID switches. |
| Similar uniforms, missing green suggestions or wrong handoffs | Start on a clear frame and add verified views from other angles. Confirm candidates manually. OSNet compares appearance. It cannot guarantee identity. Check timing and calibration before relying on cross-camera matches. |
| Selected person has no map marker | Check the projected foot point, camera order, resolution, valid floor area and coverage polygon. Redraw out-of-frame coverage and validate with independent points. A selection alone does not establish a valid floor position. |

## Verification and remaining work

The synthetic four-camera preview test showed mixed timestamps in 57 of 81 polls before the fix and 0 of 82 after. Preview payload fell from about 6.6 MB to 1.13 MB. The test used synthetic detections. It measures display consistency and cannot establish CCTV detection accuracy or long-run synchronization.

**Next priority** is an offline four-camera trial on the destination PC. Use the same short interval for each configuration, then run the full hour. Start a benchmark after warm-up. Record speed, per-camera AI FPS, timing drift at start/middle/end, lost tracks, false handoffs and map errors against known points. Keep reports local. Investigate hardware decoding if decode timings justify it. Direct DVR/NVR live integration remains separate work.

## Before returning the laptop

Verify the desktop can launch and process a permitted sample offline. Git does not back up private footage, local calibration exports, timing files, environment variables, model caches, engines or TLS secrets. Preserve required site assets only through approved storage. Keep credentials and footage out of GitHub. Follow the device owner's return process for account sign-out and local data handling.
