# Tracking audit and baseline

Audit date: 2026-12-14. Base commit: `90e556075921fa9f1d02c3575086d7d33b7c6b1a`; BoT-SORT defaults and experimental files were uncommitted during this audit. This is a preliminary audit, not a multi-camera acceptance report.

## Existing flow and failure risks

- `LocalTracker` delegates person detection and tracking to Ultralytics, with separate model/tracker objects per instance. Current configuration uses BoT-SORT native detector features (`with_reid: true`, `model: auto`), not the separately loaded OSNet model. The abstraction accepts ByteTrack and BoT-SORT; Deep OC-SORT and cached-detection benchmarking are not implemented.
- `VideoProcessor` writes camera-local observations and optionally uploads them. Local IDs are scoped by camera but not by a unique session, so reusing an ID after a restart can cause identity reuse downstream. `MultiCameraProcessor` processes each camera sequentially with separate instances and requires recording-start metadata; frame times derive from start plus `frame_id / reported FPS`, an assumption rather than verified synchronization.
- Optional `AppearanceExtractor` runs OSNet-AIN x1.0 ONNX, resizes RGB crops to 128x256, applies ImageNet normalization and L2-normalizes 512 features. `VideoProcessor` samples on confidence and interval only; it does not gate overlap, truncation, blur, crop size, association ambiguity or ID changes. Reuse of a cached embedding by local ID risks feature contamination after a switch. OSNet outputs are not used by BoT-SORT local association.
- Backend `TrackRegistry` creates an in-memory global ID for `(camera_id, local_track_id)` and changes a target mapping on explicit handoff. No persistent identity history, session namespace, association revision, merge conflict handling or locking is implemented. Shared `active_tracks` and `track_history` are process-local mutable state; concurrent clients/workers and restarts can create inconsistent or lost state. Cross-camera candidate generation uses topology rather than measured identity evidence. The untracked `automatic_reid.py` is a local experiment, not an integrated global identity manager.
- Backend floor-plan calibration fits image-to-map homography with OpenCV RANSAC. Destination units are a normalized 0-1000 map plane, not metres. It maps the box bottom-centre, lacks held-out error reporting and returns confidence 1.0 for non-provisional calibration without independent validation. Real image sizes, lens distortion and physical dimensions are not established by the current config.
- Recorded playback is hardcoded to three cameras, calculates links and temporary IDs in the browser, and sends selected boxes for mapping. It is not the backend global identity registry or a synchronized five-camera data contract. Backend camera config currently contains four camera IDs; AI processor accepts five.
- Existing JSON per tracked detection omits frames with no detections and is not the proposed per-frame JSONL replay contract. Standalone `VideoProcessor` may use processing time when no recording start is supplied. No verification of five-video offsets, multi-camera associations, or measured metric calibration is available.

## Measured preliminary baseline

- Crossing video: 555 frames, 1024x576, approximately 29.946 FPS, approximately 18.53 seconds. It is a single-camera exploratory clip, not the five-camera dataset.
- Earlier runs on the same clip: ByteTrack processed 555 frames and 1,765 tracked observations at approximately 18.96 processing FPS; BoT-SORT processed 555 frames and 1,810 tracked observations at approximately 17.32 FPS. Times reflect individual runs, not repeated performance benchmarks. These runs did not use cached common detections, so detection results must not be treated as identical.
- Both produced visibly inconsistent local IDs through crossings. The experimental OSNet layer emitted 1,089 assigned and 721 uncertain detection records in one run; this is coverage only, not identity accuracy. Zero duplicate labels in a single frame is not a measure of correct identity.
- Python 3.11.9, Torch 2.15.0+cpu, OpenCV 5.1.0, ONNX Runtime 1.32.0, Ultralytics 8.4.233. CUDA unavailable in this environment. CPU and graphics model were not independently verified.
- AI unit suite: 86 tests run, 85 passed and one model-dependent test skipped. Synthetic tests do not establish tracking accuracy.
- Local/global IDF1, HOTA, switch counts, false merges, recovery, multi-camera alignment and spatial RMSE: **NOT MEASURED**. No independent track annotations, calibrated metric ground truth, synchronized five-camera recordings or measured landmarks were supplied in the clone.

## Reference and license review

- NVIDIA MV3DT describes synchronized tracklet overlap, ground-plane RMSE, peer association and multi-view fusion. Use as conceptual reference; DeepStream/CUDA is not required: https://docs.nvidia.com/deepstream/text/DS_MV3DT
- BoxMOT advertises AGPL-3.0; detectors and model weights have separate terms. Do not copy or integrate until its license and Windows CPU compatibility are reviewed: https://github.com/mikel-brostrom/boxmot
- BoT-SORT, OC-SORT and Deep OC-SORT repositories identify MIT licenses, subject to their bundled dependencies and model weights: https://github.com/NirAharon/BoT-SORT ; https://github.com/noahcao/OC_SORT ; https://github.com/GerardMaggiolino/Deep-OC-SORT
- Torchreid has its own license and model/dataset terms requiring review: https://github.com/KaiyangZhou/deep-person-reid
- `multicam_persistent_id` is AGPL-3.0; MTMCT identifies MIT. No code was copied: https://github.com/matus012/multicam_persistent_id ; https://github.com/nolanzzz/mtmct

## Dependency-ordered plan and gates

1. Produce independent frame-level single-camera identity annotations, freeze clip/config/weights and measure IDF1, switches, misses and throughput before choosing a tracker. Benchmark ByteTrack, BoT-SORT and a license-reviewed Deep OC-SORT implementation on the same cached detections. Existing Ultralytics interfaces need adaptation to accept cached detections; no such benchmark is claimed yet.
2. Add a testable, configurable embedding-quality evaluator; preserve all valid detections and gate only feature extraction/gallery updates. Add clean feature provenance and bounded galleries; ensure ambiguous local IDs cannot contaminate an identity. Validate against both synthetic cases and annotated crossings.
3. Obtain five private videos, camera-to-file mapping, shared-event offsets and measured calibration/held-out points. Validate common timestamps and homographies in metres; never fabricate measurements. Mark unavailable geometry and estimated footpoints uncertain.
4. Implement two-camera association with explicit timestamp/geometry/appearance gates, per-camera one-to-one constraints and no forced matches. Measure false merges and coverage. Then add lifecycle, revisions and offline tracklet reconciliation, with tests, before expanding to five cameras.
5. Coordinate a versioned shared contract and only then integrate backend/frontend; preserve existing endpoints. Require reproducible five-camera run and measured acceptance results before calling the system complete.

This audit does not authorize publishing private recordings or embeddings. The current clone's video files and `output-videos/` are not ignored by its tracked `.gitignore`; do not stage them.
