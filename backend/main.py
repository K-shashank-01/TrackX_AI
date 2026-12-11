from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import tempfile
from pydantic import BaseModel

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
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
RECORDINGS_DIR = Path(__file__).resolve().parent.parent / "sample-videos"
RECORDING_CAMERA_IDS = tuple(f"CAM_0{index}" for index in range(1, 6))
MAX_RECORDING_BYTES = 2 * 1024 * 1024 * 1024


class PlaybackObservation(BaseModel):
    camera_id: str
    bbox_xyxy: list[float]
    global_track_id: str


def recording_path(camera_id: str) -> Path:
    if camera_id not in RECORDING_CAMERA_IDS:
        raise HTTPException(status_code=404, detail="Unknown recording camera")
    camera_number = int(camera_id[-2:])
    return RECORDINGS_DIR / f"cam{camera_number}-new.mp4"


@app.get("/api/recordings/analysis")
def recording_analysis():
    path = RECORDINGS_DIR / "three-camera-analysis-dense-reid.json"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Recording analysis has not been generated")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/recordings/manifest")
def recordings_manifest():
    return {
        "recordings": [
            {"camera_id": camera_id, "available": recording_path(camera_id).is_file()}
            for camera_id in RECORDING_CAMERA_IDS
        ]
    }


@app.put("/api/recordings/{camera_id}")
async def upload_recording(camera_id: str, request: Request):
    destination = recording_path(camera_id)
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if content_type != "video/mp4":
        raise HTTPException(status_code=415, detail="Upload an MP4 video (video/mp4)")

    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > MAX_RECORDING_BYTES:
                raise HTTPException(status_code=413, detail="Video exceeds the 2 GB upload limit")
        except ValueError as error:
            raise HTTPException(status_code=400, detail="Invalid Content-Length header") from error

    RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
    file_descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{camera_id}-", suffix=".upload", dir=RECORDINGS_DIR
    )
    temporary_path = Path(temporary_name)
    total_bytes = 0
    header = bytearray()
    uploaded = False

    try:
        with os.fdopen(file_descriptor, "wb") as temporary_file:
            async for chunk in request.stream():
                total_bytes += len(chunk)
                if total_bytes > MAX_RECORDING_BYTES:
                    raise HTTPException(status_code=413, detail="Video exceeds the 2 GB upload limit")
                if len(header) < 12:
                    header.extend(chunk[:12 - len(header)])
                temporary_file.write(chunk)

        if len(header) < 12 or header[4:8] != b"ftyp":
            raise HTTPException(status_code=415, detail="The uploaded file is not a valid MP4 container")

        os.replace(temporary_path, destination)
        uploaded = True
    finally:
        if not uploaded and temporary_path.exists():
            temporary_path.unlink()

    return {
        "camera_id": camera_id,
        "available": True,
        "size_bytes": total_bytes,
    }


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
    path = recording_path(camera_id)
    if not path.is_file():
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
