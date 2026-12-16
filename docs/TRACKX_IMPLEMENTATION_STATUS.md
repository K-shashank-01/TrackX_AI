# TrackX selected-target implementation status

This is an incremental implementation, not an end-to-end validated POC. It keeps the existing dashboard and old observation interface available.

## Implemented

- `backend/identity/target_manager.py` stores one selected identity in bounded in-memory state. Selection resolves an existing observation by ID and frame/time, rejects stale selection and requires a clear 512-dimensional reference. Explicitly verified additional reference samples can be added up to ten; initial samples are not overwritten, and automatic gallery updates are disabled. The `gallery_ready` flag means at least five samples have been collected; it does not prove diversity or correctness.
- `backend/identity/api.py` adds `/api/target` snapshot/clear, `/observations`, `/select`, `/verified-references`, and `/candidate/{observation_id}`. Candidates are scores only, never confirmed automatically. Session state is lost on process restart. This API is a POC and does not implement authentication or access control; use only in an appropriately restricted environment with consented data.
- `/api/observations` accepts additive run-scoped metadata; those events do not assign a global ID to distractors. Payloads without that metadata use the pre-existing legacy behavior, which assigns global IDs per track. The old UI and AI producer have not yet been migrated to the run-scoped path.
- `backend/identity/fusion.py`, `gating.py` and `calibration.py` provide independent, tested metric-coordinate building blocks. They are not yet wired to the dashboard, and real calibration, alignment, spatial thresholds and independent position error have not been verified.
- `ai_engine/boxmot_tracker.py` supplies separate per-camera BoT-SORT and Deep OC-SORT trackers with OSNet and an update-from-detections interface, plus a LocalTracker-compatible wrapper. `ai_engine/requirements-boxmot.txt` pins the optional BoxMOT and ONNX Runtime versions. Existing ByteTrack remains available. Both BoxMOT trackers have been smoke-tested with the local ONNX model; there is no labelled comparison or chosen winner yet.
- `ai_engine/run_manifest.py` validates supplied recording and timing metadata. It does not read PTS, inspect the recording website export, measure offsets or perform synchronization. A nonzero drift correction is interpolated linearly only when measured duration is supplied.

## Required integration and validation

1. Inspect the recording website export; ingest actual PTS and verify start/end alignment with shared events. Add bounded reorder queues and timeout handling.
2. Integrate the BoxMOT adapter and run-scoped observations with recorded multi-camera processing. Benchmark ByteTrack, BoxMOT BoT-SORT and Deep OC-SORT on identical detections and labelled consented clips before selecting a tracker.
3. Import real calibrated camera-to-map transforms and measured uncertainty from the existing calibration UI/export; verify source resolutions, ground polygons and independent points. Actual map scale and overlap are unknown.
4. Integrate temporal candidate confirmation, conflict handling, loss and recovery, and wrong-local-ID-switch detection. Do not enable automatic confirmed cross-camera association until timing and calibration are validated. Gallery update remains manual.
5. Connect confirmed memberships to metric fusion and smoothing, publish a single authoritative marker and gap-aware trajectory, and update dashboard selection for all five cameras and replay reset. The existing recording dashboard uses old three-camera analysis and client-side links; it is not the required target workflow.
6. Run real five-camera, two-person evaluation and GPU profiling, including identity and position metrics. No throughput, ID accuracy or calibration error has been established.

## Rollback

Legacy clients continue to use `/api/observations` without run metadata. The selected-target API is additive and can be disabled by removing its router and the run-scoped branch from `backend/main.py`. Continue to use `LocalTracker` with ByteTrack if BoxMOT is unavailable. Do not remove a user's existing recordings or calibration files.
