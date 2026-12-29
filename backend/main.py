from collections import defaultdict
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
import json
from pydantic import BaseModel

from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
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
from backend.identity.api import router as selected_target_router
from backend.identity.api import target_manager
from backend.identity.target_manager import Evidence
from backend.playback_api import router as playback_router
from backend.identity.calibration_api import router as calibration_router
from backend import diagnostics, live_api, live_gateway


@asynccontextmanager
async def lifespan(app):
    live_gateway.start_gateway()
    try:
        with diagnostics.monitoring():
            yield
    finally:
        if live_api.active():
            live_api.playback.stop()
        live_gateway.stop_gateway()


app = FastAPI(
    lifespan=lifespan,
    title="TrackX AI Backend",
    description="Backend API for multi-camera person tracking",
    version="0.1.0"
)

app.include_router(selected_target_router)
app.include_router(playback_router)
app.include_router(calibration_router)
app.include_router(live_gateway.router)
app.include_router(live_api.router)
app.include_router(diagnostics.router)


@app.middleware("http")
async def local_live_dashboard(request: Request, call_next):
    # Shared playback/selection routes can also carry live images and identity data.
    private = live_gateway.enabled() or live_api.playback.live_calibration is not None
    if private and request.method != "OPTIONS":
        try:
            live_gateway.dashboard_only(request)
        except HTTPException:
            return Response(status_code=403)
    response = await call_next(request)
    if private:
        response.headers["Cache-Control"] = "no-store"
    return response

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
        "message": "TrackX AI Backend is running",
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
        raise HTTPException(status_code=404, detail="Unknown camera_id")

    # New run-scoped observations take the selected-target path. Legacy clients
    # continue to receive the existing registry behaviour below.
    metadata=(observation.observation_id, observation.run_id,
              observation.stream_session_id, observation.source_time_s)
    if any(value is not None for value in metadata):
        if any(value is None for value in metadata):
            raise HTTPException(status_code=422, detail='Incomplete run-scoped observation metadata')
        try:
            evidence=Evidence(observation_id=observation.observation_id,run_id=observation.run_id,
                stream_session_id=observation.stream_session_id,camera_id=observation.camera_id,
                local_track_id=observation.local_track_id,segment_id=observation.segment_id,
                frame_id=observation.frame_id,source_time_s=observation.source_time_s,
                bbox=tuple(observation.bbox_xyxy),embedding=observation.appearance_embedding,
                crop_quality=observation.crop_quality)
            accepted=target_manager.record(evidence)
        except (ValueError,TypeError) as error:
            raise HTTPException(status_code=422,detail=str(error)) from error
        snapshot=target_manager.snapshot()
        member=any(m['camera_id']==evidence.camera_id and m['stream_session_id']==evidence.stream_session_id
                   and m['local_track_id']==evidence.local_track_id and m['segment_id']==evidence.segment_id
                   for m in snapshot['memberships']) and snapshot['run_id']==evidence.run_id
        event=observation.model_dump(mode='json',exclude={'appearance_embedding'})
        event['global_track_id']=snapshot['global_track_id'] if member else None
        event['identity_status']=snapshot['identity_status'] if member else 'unresolved'
        if accepted:
            await event_manager.publish(event)
        return {'message':'Observation received','accepted':accepted,'camera_id':observation.camera_id,
                'local_track_id':observation.local_track_id,'global_track_id':event['global_track_id'],
                'event_type':observation.event_type}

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
    if live_gateway.enabled() or live_api.playback.live_calibration is not None:
        try:
            live_gateway.dashboard_only(websocket)
        except HTTPException:
            await websocket.close(code=1008)
            return
    await event_manager.connect(websocket)
    await websocket.send_json({'event_type':'target_state',**target_manager.snapshot()})

    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        event_manager.disconnect(websocket)
