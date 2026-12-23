"""Opt-in LAN publisher. Only the phone app is served on the private network."""
import logging
import os
import re
import secrets
import threading
import time
from dataclasses import dataclass, field
from ipaddress import IPv4Address, IPv4Network
from pathlib import Path

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, StringConstraints
from typing import Annotated

LOG = logging.getLogger(__name__)
PAGE = Path(__file__).resolve().parents[1] / "camera-client" / "index.html"
PAIR_TTL = 120
SESSION_TTL = 8 * 3600
PHONE_PORT = 8443
MTX = "http://127.0.0.1:8889"
CAMERAS = ("CAM_01", "CAM_02", "CAM_03")
DASHBOARD_ORIGINS = {
    f"http://{host}:{port}"
    for host in ("127.0.0.1", "localhost")
    for port in (5173, 5174, 8000)
}


def dashboard_only(request: Request):
    """Require a local connection and defend against DNS rebinding and cross-site forms."""
    origin = request.headers.get("origin")
    if (not request.client or request.client.host not in ("127.0.0.1", "::1")
            or request.headers.get("host") not in ("127.0.0.1:8000", "localhost:8000")
            or (origin is not None and origin not in DASHBOARD_ORIGINS)
            or (request.scope.get("method") == "POST" and origin is None and
                request.headers.get("content-type", "").split(";")[0] != "application/json")):
        raise HTTPException(403, "Local dashboard required")


router = APIRouter(prefix="/api/live", dependencies=[Depends(dashboard_only)])
phone = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)


@dataclass
class Slot:
    # A camera can have one outstanding invitation and one active publisher.
    lock: threading.Lock = field(default_factory=threading.Lock)
    code: str = ""
    code_until: float = 0
    name: str = ""
    token: str = ""
    until: float = 0
    location: str = ""
    retry_after: float = 0


_slots = {camera: Slot() for camera in CAMERAS}
_server = None
_thread = None
_sweeper = None
_stop = threading.Event()
_origin = ""


def enabled() -> bool:
    return bool(_server and _server.started and _thread.is_alive() and not _stop.is_set())


def rtsp_url(camera: str) -> str:
    if camera not in CAMERAS:
        raise ValueError("Unknown camera")
    return f"rtsp://reader:{os.environ['TRACKX_READ_PASSWORD']}@127.0.0.1:8554/{camera}"


def _upstream(method, path, body=None):
    # No ambient proxies, redirects or URLs supplied by phones.
    import httpx
    try:
        return httpx.request(method, MTX + path, content=body,
                             headers={"Content-Type": "application/sdp"},
                             auth=("gateway", os.environ["TRACKX_PUBLISH_PASSWORD"]),
                             trust_env=False, follow_redirects=False, timeout=6)
    except httpx.HTTPError:
        raise HTTPException(503, "MediaMTX unavailable") from None


def _disconnect(slot):
    if slot.location:
        result = _upstream("DELETE", slot.location)
        if result.status_code not in (200, 204, 404, 410):
            raise HTTPException(502, "MediaMTX could not close this stream")
        slot.location = ""


def _revoke(slot):
    slot.code = slot.token = ""
    slot.until = slot.retry_after = 0
    _disconnect(slot)


class Camera(BaseModel):
    camera: str = Field(pattern=r"^CAM_0[123]$")


class Invitation(Camera):
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)]


class Exchange(BaseModel):
    code: str = Field(pattern=r"^[A-Za-z0-9_-]{43}$")


@router.get("/config")
def config():
    return {"enabled": enabled()}


@router.post("/pair")
def invite(data: Invitation, response: Response):
    if not enabled():
        raise HTTPException(503, "Configure and start the TrackX HTTPS gateway")
    slot = _slots[data.camera]
    with slot.lock:
        _revoke(slot)
        slot.name = data.name
        slot.code = secrets.token_urlsafe(32)
        slot.code_until = time.monotonic() + PAIR_TTL
        response.headers["Cache-Control"] = "no-store"
        return {"url": f"{_origin}/#{slot.code}", "expires_in": PAIR_TTL}


@router.post("/revoke")
def revoke(data: Camera):
    slot = _slots[data.camera]
    with slot.lock:
        _revoke(slot)
    return {"revoked": True}


@phone.middleware("http")
async def secure(request: Request, call_next):
    if (not enabled() or "https://" + request.headers.get("host", "") != _origin
            or request.url.scheme != "https"
            or request.headers.get("origin", _origin) != _origin):
        return Response(status_code=403)
    if request.method == "POST":
        size = request.headers.get("content-length", "")
        limit = 65536 if request.url.path == "/whip" else 512
        if not re.fullmatch(r"[0-9]{1,5}", size) or int(size) > limit:
            return Response(status_code=413)
    response = await call_next(request)
    response.headers.update({
        "Cache-Control": "no-store",
        "Referrer-Policy": "no-referrer",
        "X-Content-Type-Options": "nosniff",
        "Permissions-Policy": "camera=(self), microphone=(), geolocation=()",
        "Content-Security-Policy": (
            "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
            "connect-src 'self'; media-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'"
        ),
    })
    return response


@phone.get("/")
def index():
    return FileResponse(PAGE, media_type="text/html")


@phone.post("/pair")
def exchange(data: Exchange):
    for camera, slot in _slots.items():
        if not secrets.compare_digest(data.code, slot.code):
            continue
        with slot.lock:
            if secrets.compare_digest(data.code, slot.code) and time.monotonic() < slot.code_until:
                slot.code = ""
                slot.token = secrets.token_urlsafe(32)
                slot.until = time.monotonic() + SESSION_TTL
                return {"token": slot.token, "camera": camera, "name": slot.name,
                        "expires_in": SESSION_TTL}
    raise HTTPException(401, "Scan a new QR code")


async def _offer(request: Request):
    if request.method == "POST":
        if request.headers.get("content-type", "").split(";")[0] != "application/sdp":
            raise HTTPException(415, "Expected SDP")
        return await request.body()


@phone.api_route("/whip", methods=["POST", "DELETE"])
def whip(request: Request, offer: bytes | None = Depends(_offer)):
    auth = re.fullmatch(r"Bearer ([A-Za-z0-9_-]{43})", request.headers.get("authorization", ""))
    if auth:
        for camera, slot in _slots.items():
            if not secrets.compare_digest(slot.token, auth[1]):
                continue
            with slot.lock:
                now = time.monotonic()
                if not secrets.compare_digest(slot.token, auth[1]) or now >= slot.until:
                    break
                if request.method == "DELETE":
                    _disconnect(slot)
                    return Response(status_code=204)
                if now < slot.retry_after:
                    raise HTTPException(429, "Retry shortly")
                slot.retry_after = now + 1
                _disconnect(slot)
                path = f"/{camera}/whip"
                result = _upstream("POST", path, offer)
                location = result.headers.get("location", "")
                if result.status_code != 201 or not re.fullmatch(path + r"/[a-fA-F0-9-]{36}", location):
                    raise HTTPException(502, "MediaMTX rejected the offer")
                slot.location = location
                return Response(result.content, 201, media_type="application/sdp",
                                headers={"Location": "/whip"})
    raise HTTPException(401, "Scan a new QR code")


def _expire(shutdown=False):
    for slot in _slots.values():
        with slot.lock:
            if shutdown or (slot.until <= time.monotonic() and (slot.token or slot.location)):
                try:
                    _revoke(slot)
                except HTTPException:
                    LOG.warning("Stream termination unconfirmed. Stop MediaMTX if this persists.")


def _watch():
    while not _stop.wait(1):
        _expire()


def start_gateway():
    global _server, _thread, _origin, _sweeper
    if not os.getenv("TRACKX_LAN_IP") or enabled():
        return
    try:
        import httpx  # Optional until live mode is enabled.
        import uvicorn
        ip = IPv4Address(os.environ["TRACKX_LAN_IP"])
        if not any(ip in IPv4Network(net) for net in ("10.0.0.0/8", "192.168.0.0/16", "172.16.0.0/12")):
            raise ValueError("Use a private LAN IPv4 address")
        passwords = [os.environ[f"TRACKX_{role}_PASSWORD"] for role in ("PUBLISH", "READ")]
        if len(set(passwords)) != 2 or not all(re.fullmatch("[a-zA-Z0-9]{32,128}", p) for p in passwords):
            raise ValueError("Use distinct 32-128 character alphanumeric passwords")
        if not PAGE.is_file():
            raise ValueError("Phone client missing")
        _origin = f"https://{ip}:{PHONE_PORT}"
        cfg = uvicorn.Config(phone, host=str(ip), port=PHONE_PORT,
                             ssl_certfile=os.environ["TRACKX_CERT"], ssl_keyfile=os.environ["TRACKX_KEY"],
                             proxy_headers=False, access_log=False, log_config=None, ws="none",
                             limit_concurrency=32, timeout_graceful_shutdown=8)
        cfg.load()
        _server = uvicorn.Server(cfg)
        _stop.clear()
        _thread = threading.Thread(target=_server.run, daemon=True, name="trackx-https")
        _thread.start()
        _sweeper = threading.Thread(target=_watch, daemon=True, name="trackx-expiry")
        _sweeper.start()
    except (ImportError, KeyError, ValueError, OSError):
        LOG.exception("Live gateway disabled. Check streaming/README.md")


def stop_gateway():
    if _server:
        _stop.set()
        _server.should_exit = True
        _thread.join(timeout=10)
        _sweeper.join(timeout=2)
        _expire(shutdown=True)
