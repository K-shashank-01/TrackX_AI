"""Loopback controls for the shared engine. No client-supplied stream URLs."""
import cv2
from fastapi import APIRouter, Depends, HTTPException, Response
from fastapi.responses import FileResponse

from backend import live_gateway as gateway
from backend.identity.calibration_api import ValidationRequest
from backend.live_source import LiveSource
from backend.playback_api import playback

router = APIRouter(prefix="/api/live", dependencies=[Depends(gateway.dashboard_only)])
_source = None


@router.post("/start")
def start():
    global _source
    if not gateway.enabled():
        raise HTTPException(503, "Configure the HTTPS gateway first. See streaming/README.md")
    with playback.lock:
        source = LiveSource({cam: gateway.rtsp_url(cam) for cam in gateway.CAMERAS})
        try:
            run = playback.start_live(gateway.CAMERAS, source)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        _source = source
        return {"run_id": run, "status": "starting"}


def active():
    return bool(_source and not _source.closed.is_set() and playback.live_calibration is not None
                and playback.thread and playback.thread.is_alive())


@router.get("/status")
def status():
    with playback.lock:
        if not active():
            return {"active": False, "cameras": {}}
        cameras = _source.status()
        for key, health in cameras.items():
            view = playback.cameras.get(key)
            if health["state"] == "live" and (
                not view or view["stream_epoch"] != health["epoch"]
                or _source.now() - view["source_time_s"] > 1
            ):
                health["state"] = "processing"
        return {"active": True, "cameras": cameras}


@router.get("/frame/{camera}")
def frame(camera: str):
    with playback.lock:
        item = _source.current(camera) if active() and camera in gateway.CAMERAS else None
    if item is None:
        raise HTTPException(404, "No fresh frame")
    ok, jpeg = cv2.imencode(".jpg", item.image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise HTTPException(503, "Cannot encode frame")
    return Response(jpeg.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})


def registry():
    if not active():
        raise HTTPException(409, "Start a live session first")
    return playback.live_calibration


@router.get("/calibration")
def calibration():
    with playback.lock:
        return registry().snapshot() if active() else {"loaded": False, "cameras": {}}


@router.post("/calibration/import")
def load(data: dict):
    with playback.lock:
        try:
            return registry().load(data)
        except (ValueError, TypeError, KeyError) as exc:
            raise HTTPException(422, str(exc)) from exc


@router.post("/calibration/validate")
def validate(data: ValidationRequest):
    with playback.lock:
        try:
            return registry().validate(data.camera_id, [p.model_dump() for p in data.points],
                                       data.evidence, data.max_error_m)
        except (ValueError, TypeError, KeyError) as exc:
            raise HTTPException(422, str(exc)) from exc


@router.get("/calibration/floor-image")
def floor_image():
    with playback.lock:
        path = registry().floor_image_path
        if not path or not path.is_file():
            raise HTTPException(404, "Floor plan unavailable")
        return FileResponse(path, media_type="image/svg+xml")
