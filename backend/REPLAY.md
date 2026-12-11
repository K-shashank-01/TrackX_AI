# Recorded replay backend (proposed integration)

This implementation follows the handbook's page 5 proposal; the three owners
still need to agree on the integration contract. It is separate from the
existing live endpoints and browser playback. It never invents participant
links or floor measurements. Keep recordings, real observations, participant
links and manifests in private storage outside Git.

From the repository root, create `backend\.venv` and install
`backend\requirements.txt` as shown in the root README. Then set the path to
your private manifest and start the existing entry point:

```powershell
$env:TRACKVISION_REPLAY_MANIFEST = 'C:\private\manifest.json'
.\backend\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

`GET /health` reports replay readiness and version; without a valid manifest,
`GET /manifest` and `/floorplan` return 503 and `/ws/replay` reports an error.
The existing `/` health route and other endpoints remain available. A bad
manifest is not silently replaced with sample data. Restart after changing it.

## Private manifest format

The following is a **synthetic format example**, not a real floor or participant.
Replace all values with measurements and independently confirmed links. The
homography maps original image pixels to metres. Each camera's held-out points
must be independent of fitting points. Generate the homography and validation
report with `backend.calibration_validation.fit_metric_calibration`; preserve
its output as the camera's `calibration`. The helper rejects a median held-out
error over 0.30 m. More than one held-out point is strongly recommended; a
single point cannot characterize accuracy.

```json
{
  "schema_version": 1, "session_id": "synthetic-example", "identity_mode": "assisted",
  "duration_ms": 10000, "observations_file": "observations.jsonl",
  "floorplan": {"bounds_m": [0, 0, 10, 10], "walkable_regions": [[[0,0],[10,0],[10,10],[0,10]]]},
  "cameras": [{"camera_id": "CAM_02", "video_url": "/api/recordings/CAM_02",
    "duration_ms": 9000, "offset_ms": 1000, "image_size": [100, 100],
    "calibration": {"homography": [[0.1,0,0],[0,0.1,0],[0,0,1]],
      "bounds_m": [0,0,10,10],
      "fit_points": [{"image_xy":[0,0],"floor_xy_m":[0,0]}, {"image_xy":[90,0],"floor_xy_m":[9,0]}, {"image_xy":[90,90],"floor_xy_m":[9,9]}, {"image_xy":[0,90],"floor_xy_m":[0,9]}],
      "held_out_points": [{"image_xy": [50,50], "floor_xy_m": [5,5]}]}}],
  "participants": [{"id": "P001", "tracks": [{"camera_id": "CAM_02", "local_track_id": 7}]}]
}
```

The JSONL path is relative to the manifest, one object per line per camera
frame, including empty detections. The following example is **synthetic**:

```json
{"schema_version":1,"camera_id":"CAM_02","frame_id":0,"t_ms":1000,"image_size":[100,100],"detections":[{"local_track_id":7,"bbox_xyxy":[10,10,20,50],"confidence":0.9}]}
```

`t_ms` is shared media time, as in the handbook: the exporter converts each
camera timestamp once as `shared_t_ms = camera_t_ms + offset_ms`. The backend
does not add the offset again; clients use `camera_t_ms = shared_t_ms - offset_ms`.
Camera offsets and durations are integer milliseconds. Images and boxes must use the
original recording dimensions. Participant links must be independently
confirmed; set `identity_mode` to `assisted` for manual confirmation. The
backend does not perform identity matching. A track may belong to only one
participant. Unlinked observations do not create participant records.

`GET /floorplan` returns the manifest's metric geometry. `GET /manifest` exposes
only session metadata and camera video URLs, dimensions, durations and offsets.
For local files, set each camera's `video_file` to its private path, absolute or
relative to the manifest directory. The public manifest then advertises
`/replay/videos/{camera_id}` without exposing the file path. The endpoint serves
only explicitly configured camera files and supports byte ranges for seeking.
Missing files return 404 without stopping other cameras. Alternatively, omit
`video_file` and provide a `video_url` hosted elsewhere. Camera IDs may contain
only letters, digits, underscores and hyphens. The old three-camera recording
endpoint remains available. This service does not create recordings.

## WebSocket behavior

`/ws/replay` sends a complete page 5 floor-state snapshot on connection and
approximately every 200 ms. The session is shared by connected clients and is
in memory. Commands are `{"type":"play"}`, `{"type":"pause"}`,
`{"type":"reset"}`, and `{"type":"seek","t_ms":1000}`. Invalid commands
receive an explicit error. Seek preserves play/pause state, rejects values
outside the session, and recomputes state without retained trails. Reset pauses
and returns to zero. Reconnect receives the current authoritative snapshot;
server restart resets the session. Clients should clear trails on seek/reset.
Each snapshot includes `timeline_revision`, incremented on every successful
seek or reset. All clients should clear trails when this value changes, even if
another client issued the command. It is in-memory and resets on server restart;
on any reconnect, clear local trails before applying the initial snapshot.

Positions are projected from box bottom centres only for confirmed links and
validated metric calibrations. Missing, stale, outside-bounds or outside
configured walkable regions yield no coordinate. Simultaneous camera positions
more than 0.5 m apart (configurable as `overlap_tolerance_m`) produce one
uncertain record with null coordinates. Default observation freshness is
1000 ms (`stale_after_ms`). Lost records retain the last confirmed position and
its `last_seen_ms`; uncertain records have null coordinates. A causal moving
average can be enabled with `smoothing_samples` (1–10, default 1, meaning no
smoothing). Its history clears across lost or uncertain intervals. States are
recomputed from observations for deterministic seek and reconnect; smoothing
does not establish identity. Validate thresholds, stationary jitter and delay
against real recordings before using them in the demonstration.

## Measuring spatial accuracy

Before an integration run, inspect a private manifest and its local recordings:

```powershell
.\backend\.venv\Scripts\python.exe -B -m backend.replay_preflight C:\private\manifest.json
```

The preflight validates the manifest and observations, counts frames, reports
whether each camera has a calibration, opens each configured local video and
checks its first frame, dimensions and estimated duration. Exit code 1 means a
local media check failed; 2 means the replay input could not be loaded. External
URLs are marked unverified. A successful check does not establish sync, identity
or calibration accuracy. Duration is estimated from reported FPS and frame
count, so variable-frame-rate recordings need timestamp-level verification.

The following commands read private JSON inputs and print reports; they do not
create ground truth or prove that a participant was stationary:

```powershell
.\backend\.venv\Scripts\python.exe -B -m backend.spatial_metrics calibration C:\private\calibration.json
.\backend\.venv\Scripts\python.exe -B -m backend.spatial_metrics jitter C:\private\stationary.json
```

For calibration, provide `homography`, original `image_size`, and independent
`held_out_points` in the format shown above. The report includes all Euclidean
errors, median and maximum in metres, and comparison with the proposed 0.30 m
median target. The operator must ensure the held-out measurements were never
used for fitting. A valid report is printed even if the target fails.

For jitter, provide `{"samples":[{"t_ms":0,"x_m":1.0,"y_m":2.0},
{"t_ms":100,"x_m":1.02,"y_m":2.01}]}` using a separately verified stationary
interval. This example is **synthetic**. The tool reports RMS 2-D displacement
around the sample mean against the proposed 0.10 m target. Use actual distinct
observation times rather than repeated 200 ms WebSocket snapshots, and record
the interval and smoothing setting with the result. Jitter alone does not measure
absolute accuracy or smoothing delay; assess delay using an independent motion
reference. A target comparison is not a substitute for a representative sample.

Tests: install `httpx` in the backend environment for FastAPI's test client,
then run `.\backend\.venv\Scripts\python.exe -B -m unittest discover -s backend -t . -v`.
