from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import json
import asyncio
import os
from pydantic import BaseModel

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware

from backend.camera_manager import camera_manager
from backend.event_manager import event_manager
from backend.floor_plan import floor_plan_store
from backend.models import (
    CalibrationPoint,
    CameraCalibration,
    ConfirmHandoff,
    FloorPlanLayout,
    FloorPlanUpload,
    ObservationEvent,
    TrackSelection,
)
from backend.track_registry import track_registry
from backend.replay import load_session, ReplayError


app = FastAPI(
    title="TrackVision AI Backend",
    description="Backend API for multi-camera person tracking",
    version="0.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5173",
        "http://127.0.0.1:5174"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

active_tracks = {}
track_history = defaultdict(list)
selected_track = None
replay_session = None
replay_error = None


@app.on_event("startup")
def load_replay():
    global replay_session, replay_error
    replay_session, replay_error = None, None
    path = os.environ.get("TRACKVISION_REPLAY_MANIFEST")
    if path:
        try:
            replay_session = load_session(path)
        except (OSError, ValueError, KeyError, TypeError) as error:
            replay_error = str(error)


@app.get("/health")
def replay_health():
    return {"status": "ready" if replay_session else "not_ready", "version": app.version,
            "replay_configured": replay_session is not None, "error": replay_error}


def require_replay():
    if replay_session is None:
        raise HTTPException(status_code=503, detail="Replay is not configured or failed validation")
    return replay_session


@app.get("/floorplan")
def replay_floorplan():
    return require_replay().manifest.get("floorplan", {})


@app.get("/manifest")
def replay_manifest():
    manifest = require_replay().manifest
    return {"schema_version": 1, "session_id": manifest["session_id"],
            "duration_ms": manifest["duration_ms"], "identity_mode": manifest["identity_mode"],
            "cameras": [{key: camera[key] for key in ("camera_id", "video_url", "offset_ms", "image_size", "duration_ms") if key in camera}
                        for camera in manifest["cameras"]]}


@app.get("/replay/videos/{camera_id}")
def replay_video(camera_id: str):
    path = require_replay().video_paths.get(camera_id)
    if path is None or not path.is_file():
        raise HTTPException(status_code=404, detail="Recording unavailable")
    return FileResponse(path, headers={"Cache-Control": "no-store"})


@app.websocket("/ws/replay")
async def replay_socket(websocket: WebSocket):
    await websocket.accept()
    if replay_session is None:
        await websocket.send_json({"type": "error", "message": "Replay is not configured or failed validation"})
        await websocket.close(code=1013)
        return
    await websocket.send_json(replay_session.snapshot())
    try:
        while True:
            try:
                raw = await asyncio.wait_for(websocket.receive_text(), timeout=0.2)
                try:
                    command = json.loads(raw)
                    snapshot = replay_session.command(command)
                    await websocket.send_json(snapshot)
                except (ValueError, TypeError) as error:
                    await websocket.send_json({"type": "error", "message": str(error)})
            except asyncio.TimeoutError:
                await websocket.send_json(replay_session.snapshot())
    except WebSocketDisconnect:
        pass


class PlaybackObservation(BaseModel):
    camera_id: str
    bbox_xyxy: list[float]
    global_track_id: str


@app.get("/api/recordings/analysis")
def recording_analysis():
    path = Path(__file__).resolve().parent.parent / "sample-videos" / "three-camera-analysis-dense-reid.json"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Recording analysis has not been generated")
    return json.loads(path.read_text(encoding="utf-8"))


@app.post("/api/recordings/positions")
def recording_positions(observations: list[PlaybackObservation]):
    positions = {}
    for observation in observations:
        if len(observation.bbox_xyxy) != 4:
            continue
        position = floor_plan_store.map_ground_point(observation.camera_id, observation.bbox_xyxy)
        if position is not None and observation.global_track_id not in positions:
            positions[observation.global_track_id] = {**position, "camera_id": observation.camera_id, "global_track_id": observation.global_track_id}
    return list(positions.values())


@app.get("/api/recordings/{camera_id}")
def get_recording(camera_id: str):
    files = {f"CAM_0{i}": Path(__file__).resolve().parent.parent / "sample-videos" / f"cam{i}-new.mp4" for i in range(1, 4)}
    path = files.get(camera_id)
    if path is None or not path.is_file():
        raise HTTPException(status_code=404, detail="Recording not found")
    return FileResponse(path, media_type="video/mp4")


@app.get("/")
def health_check():
    return {
        "message": "TrackVision AI Backend is running",
        "status": "online",
        "timestamp_utc": datetime.now(timezone.utc).isoformat()
    }


@app.get("/api/cameras")
def get_cameras():
    return {
        "count": len(camera_manager.get_all_cameras()),
        "cameras": camera_manager.get_all_cameras()
    }


@app.get("/api/tracks/active")
def get_active_tracks():
    return {
        "count": len(active_tracks),
        "tracks": list(active_tracks.values())
    }


@app.get("/api/tracks/{global_id}/history")
def get_track_history(global_id: str):
    return {
        "global_track_id": global_id,
        "history": track_history.get(global_id, [])
    }


@app.post("/api/tracks/select")
def select_track(selection: TrackSelection):
    global selected_track

    selected_track = selection.global_track_id

    return {
        "message": "Track selected",
        "global_track_id": selected_track
    }


@app.get("/api/events")
def get_events():
    return {
        "count": len(event_manager.get_recent_events()),
        "events": event_manager.get_recent_events()
    }


@app.get("/api/floor-plan")
def get_floor_plan():
    config = floor_plan_store.get_config()
    default_image = Path(__file__).resolve().parent.parent / "config" / "building-floor-plan.png"
    if not config["image_url"] and default_image.is_file():
        config["image_url"] = "/api/floor-plan/image"
        config["image_name"] = default_image.name
    else:
        # Geometry below describes the bundled plan, never an uploaded replacement.
        config["route_geometry"] = None
    return config


@app.get("/api/floor-plan/image")
def get_floor_plan_image():
    image_path = floor_plan_store.get_image_path()
    if image_path is None:
        default_image = Path(__file__).resolve().parent.parent / "config" / "building-floor-plan.png"
        if default_image.is_file():
            image_path = default_image
    if image_path is None:
        raise HTTPException(status_code=404, detail="No floor-plan image has been uploaded")
    return FileResponse(image_path)


@app.post("/api/floor-plan/upload")
def upload_floor_plan(upload: FloorPlanUpload):
    try:
        return floor_plan_store.save_image(upload.filename, upload.content_type, upload.content_base64)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.put("/api/floor-plan/layout")
def update_floor_plan_layout(layout: FloorPlanLayout):
    return floor_plan_store.update_layout(layout.rooms, layout.walkable_regions, layout.connections)


@app.put("/api/floor-plan/calibrations")
def save_camera_calibration(calibration: CameraCalibration):
    if camera_manager.get_camera(calibration.camera_id) is None:
        raise HTTPException(status_code=404, detail="Unknown camera_id")
    try:
        return floor_plan_store.save_calibration(
            calibration.camera_id,
            [point.model_dump() for point in calibration.reference_points],
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.post("/api/tracks/confirm-handoff")
async def confirm_handoff(handoff: ConfirmHandoff):
    for camera_id in (handoff.source_camera_id, handoff.target_camera_id):
        if camera_manager.get_camera(camera_id) is None:
            raise HTTPException(status_code=404, detail=f"Unknown camera_id: {camera_id}")
    track = track_registry.confirm_handoff(
        handoff.source_camera_id,
        handoff.source_local_track_id,
        handoff.target_camera_id,
        handoff.target_local_track_id,
    )
    event = {
        "event_type": "camera_switch",
        "global_track_id": track.global_track_id,
        "camera_id": handoff.target_camera_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "confirmed",
        "reason": "explicit_confirmed_handoff",
    }
    await event_manager.publish(event)
    return event


@app.post("/api/observations")
async def receive_observation(observation: ObservationEvent):
    camera = camera_manager.get_camera(observation.camera_id)

    if camera is None:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail="Unknown camera_id")

    registered_track = track_registry.get_or_create(
        observation.camera_id, observation.local_track_id
    )
    event_data = observation.model_dump(mode="json")
    event_data["global_track_id"] = registered_track.global_track_id
    active_tracks[registered_track.global_track_id] = {
        "global_track_id": registered_track.global_track_id,
        "camera_id": observation.camera_id,
        "local_track_id": observation.local_track_id,
        "timestamp_utc": event_data["timestamp_utc"],
        "tracking_status": "observed",
    }

    await event_manager.publish(event_data)

    mapped_position = floor_plan_store.map_ground_point(
        observation.camera_id, observation.bbox_xyxy
    )
    position_event = {
        "event_type": "floor_position",
        "global_track_id": registered_track.global_track_id,
        "camera_id": observation.camera_id,
        "timestamp_utc": event_data["timestamp_utc"],
        "x": mapped_position["x"] if mapped_position is not None else None,
        "y": mapped_position["y"] if mapped_position is not None else None,
        "position_confidence": mapped_position["confidence"] if mapped_position is not None else 0.0,
        "tracking_status": mapped_position["status"] if mapped_position is not None else "unavailable",
        "room": mapped_position["room"] if mapped_position is not None else None,
    }
    active_tracks[registered_track.global_track_id].update(position_event)
    if mapped_position is not None:
        track_history[registered_track.global_track_id].append(position_event)
    await event_manager.publish(position_event)

    return {
        "message": "Observation received",
        "camera_id": observation.camera_id,
        "local_track_id": observation.local_track_id,
        "global_track_id": registered_track.global_track_id,
        "event_type": observation.event_type
    }


@app.websocket("/ws/events")
async def websocket_events(websocket: WebSocket):
    await event_manager.connect(websocket)

    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        event_manager.disconnect(websocket)
