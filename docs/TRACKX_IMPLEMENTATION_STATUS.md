# TrackX implementation status

The five-camera recorded-video path now connects PTS-based playback, independent local trackers, backend-selected identity, protected reference gallery, guarded candidate association, calibration import, a single map marker and the React dashboard. Its integration has been exercised with synthetic videos and mock trackers, not the intended consented recordings. See [ARCHITECTURE_CHECKLIST.md](ARCHITECTURE_CHECKLIST.md) for the phase-by-phase status and commands.

The user's supplied calibration website export contains the floor outline and scale but no frame sizes, image points or homographies for any of the five cameras. It therefore cannot project a person onto the floor yet. Camera alignment and five-camera identity accuracy also remain unmeasured. Automatic cross-camera confirmation requires five verified references, operator-provided start/end skew at most 50 ms for every camera, independently validated camera calibration for all five cameras, repeated high-quality matching, valid spatial evidence and joint consistency. Without those conditions, candidates remain unconfirmed.

The alignment/skew and calibration validation measurements are operator-supplied: the software checks their consistency but does not independently establish the physical event or measurement. Association thresholds and crop-quality checks are initial hypotheses. Position fusion and trajectories must be validated on labelled site data before relying on them.

The dashboard's legacy recording view remains in the repository but is not used for the new path. Existing clients that send observation payloads without run metadata retain their older global-registry behavior. The new run-scoped path assigns a global ID only to the selected target.

On this machine, PyTorch reports a CPU-only build and ONNX Runtime has no CUDA provider. No NVIDIA GPU throughput has been measured. Local CPU inference across five feeds may be significantly slower than real time.

The bounded synchronizer utility is tested separately but is not wired into playback; playback currently maintains a bounded single-frame-per-camera PTS merge. Actual recording-website export adaptation, replay seek/checkpoints, measured topology and real-data benchmark selection remain open.
