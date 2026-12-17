# Four-camera TrackX demo

The demo uses `sample-videos/camera_1.mp4` through `camera_4.mp4`, `sample-videos/calibration (3).json`, and `sample-videos/floorplan (2).svg`. The user confirmed that calibration `cam1` corresponds to filename `camera_1.mp4`, and similarly for the other files. Burned-in video camera labels differ from these filenames.

## Run

Start the backend from the project root:

```powershell
.venv-boxmot\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```powershell
cd frontend
npm run dev
```

Open the Vite address. In **Playback & calibration settings**, the four filenames are filled in. CPU preview processes one in five frames by default; choose every frame for a more complete run or one in ten for a faster but less reliable preview. The **Start at** setting begins a fresh run from a chosen video-relative time; it resets tracker and target state. A useful crossing is around 20 seconds.

Click **Start playback**. Pause and click a clear person box to select them. To link another camera's box, click that box only after visually checking that it shows the same person: it is an **operator-confirmed** link, not an automatic identification. Resume to continue. Add verified reference samples for the selected person using the button beneath the camera when a suitable sample is available. Clear target starts a new selection.

The supplied floor SVG is displayed when the imported floor geometry matches the sample export. An observed single-camera position is shown only within a supplied coverage polygon. It uses the estimated bottom-center of the detection box; it is not a measured foot location. A dashed marker means last seen, not currently observed. The application does not fuse simultaneous observations unless timing gates are satisfied.

## Data and evidence

- All four files report 406 × 720 pixels, 30 fps and 1,295 frames (about 43.17 seconds). Matching duration or burned-in seconds alone does not prove frame-level synchronization.
- A person in a light-blue shirt is visible in `camera_2.mp4` and `camera_3.mp4` around 20.3 seconds. During the initial demo this person was selected in Camera 2 and visually confirmed in Camera 3; the same session ID appeared in both. This is one manual observation, not a measured automatic handoff or a guarantee of continuing ID accuracy.
- The export contains four calibration matrices and four independent point pairs per camera. Recomputed validation residual p95 values are approximately 0.194 m, 0.049 m, 0.155 m and 0.101 m for cameras 1–4 respectively. These describe agreement with the user-provided validation points; their physical survey accuracy is not independently verified.
- Calibration frame sizes differ from actual recording sizes. Projection scales coordinates to the supplied calibration dimensions; the small aspect-ratio differences mean real-site position error must be checked independently.
- The user said the recordings were made together with a shared event. A precise start/end offset or drift measurement within the 50 ms threshold is not yet established. Consequently automatic cross-camera confirmation and multi-camera position fusion remain gated unless real timing evidence is supplied. Equal-time playback is provisional.
- The separate `output-videos/four-camera-selected-snapshot.png` is an actual paused demo screenshot. It does not establish continuous tracking or measured position accuracy.

## Tests and limits

The four-camera path, embedded calibration validation, manual linking, start time and existing backend behavior are covered by synthetic tests. The actual four recordings have been run far enough to select and map a person and manually confirm one cross-camera view. Full-clip ID stability, automatic handoffs, smoothing error, true synchronization and GPU performance have not been measured. No NVIDIA GPU is available in the current CPU environment; processing may be considerably slower than video time.
