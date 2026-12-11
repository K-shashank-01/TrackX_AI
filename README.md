# TrackVision-AI
TrackVision AI is an intelligent multi-camera monitoring prototype that uses YOLO for person detection, ByteTrack for tracking, and AI-assisted camera handoff to follow selected individuals across camera feeds through a real-time dashboard.

## Run locally

Start the backend from the repository root in one PowerShell terminal:

```powershell
.\backend\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

If the backend virtual environment has not been created yet:

```powershell
py -m venv backend\.venv
.\backend\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

Start the frontend from the `frontend` directory in a second terminal:

```powershell
Set-Location frontend
npm install
npm run dev
```

Open the local URL printed by Vite (normally http://localhost:5173). The backend health endpoint is http://127.0.0.1:8000/.
`config/cameras.json` configures five camera slots for testing. They remain offline placeholders until their video sources are configured.

## Recorded playback

In Recorded Camera Replay, use **Add MP4 video** on a camera slot to upload a
local MP4 to the local backend. The backend stores files as
`sample-videos/cam1-new.mp4` through `cam5-new.mp4`; these recordings are
ignored by Git. Uploads are limited to 2 GB each. Video for cameras without
matching analysis is shown as video only; it does not create detections or
participant tracks. For cameras with existing analysis, detections stay hidden
until you confirm that the uploaded video matches the analyzed recording.

Generate sampled YOLO/ByteTrack observations and OSNet appearance candidates
with the AI environment from the project root:

```powershell
.\.venv\Scripts\python.exe -m ai_engine.analyze_recordings --output sample-videos\three-camera-analysis-dense-reid.json
```

The command refuses to overwrite an existing analysis. To reprocess the videos,
move or rename the old analysis first. The local OSNet model described in
`docs/POC_SHARED_HANDOFF.md` is required. Analysis samples every sixth frame;
boxes and matches are estimates, not identity verification.

The replay UI provides five camera slots and a shared offset-aware clock. The
included analysis currently covers only three cameras. Missing local recordings
can be added through the dashboard; no footage or trajectories are synthesized.
Keep recordings in local/private storage and do not commit them. The floor-plan
service currently maps to image-relative coordinates from 0 to 1000, not
measured metres, so it cannot support claims of metric accuracy without a
backend contract and physical calibration.

In Recorded Camera Replay, enter known recording start offsets, play or pause the
recordings, and click the person’s box in Camera 1. Only this selected person
and likely appearance matches can appear on the map. Likely matches are
automatically linked only when the appearance evidence is sufficiently strong
and unambiguous; they are not verified identities. Review each appearance
candidate and confirm only tracks that show the same person. You can also click
the person's box in Camera 2 or 3, or use the manual track-link controls, after
verifying it is the same person. Selecting a new person clears prior links.
The
resulting playback IDs and links are browser-session state, separate from the
backend's live Global Track ID registry. Play together starts the recordings
using the entered offsets. Equal offsets do not prove synchronization.

The included building plan is displayed by default. Calibrate each camera using
at least four matching ground-plane reference points in the floor-plan panel.
Without valid calibration, the map intentionally shows no position. When linked
cameras have valid positions at the same playback instant, the first valid
camera observation is used for one marker; this is not multi-camera sensor
fusion. Walls are not automatically interpreted and paths are not guaranteed
to avoid them. Playback identity links do not persist after a page reload.

The clean-route view simplifies observed samples into straighter segments. For
the bundled floor plan, dashed links connect gaps using manually configured wall
and doorway geometry; these are estimates and are not observed movements. An
uploaded replacement plan has no such geometry, so gaps are left disconnected.
Use **Show raw trail** to inspect the original sampled history instead.
