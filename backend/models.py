from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


def utc_now():
    return datetime.now(timezone.utc)


class Camera(BaseModel):
    camera_id: str
    name: str
    location: str
    source: Optional[str] = None
    status: str = "offline"


class ObservationEvent(BaseModel):
    event_type: Literal["observation"] = "observation"
    camera_id: str
    timestamp_utc: datetime = Field(default_factory=utc_now)
    local_track_id: int
    bbox_xyxy: list[float] = Field(min_length=4, max_length=4)
    detector_confidence: float = Field(ge=0, le=1)
    frame_id: int
    appearance_embedding: Optional[list[float]] = None
    # Optional session metadata activates the isolated single-target path.
    observation_id: Optional[str] = None
    run_id: Optional[str] = None
    stream_session_id: Optional[str] = None
    segment_id: int = Field(default=0, ge=0)
    source_time_s: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)
    capture_time_utc: Optional[datetime] = None
    ingest_time_utc: Optional[datetime] = None
    time_quality: Optional[str] = None
    crop_quality: Optional[float] = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    crop_bbox_visibility: Optional[float] = Field(default=None, ge=0, le=1, allow_inf_nan=False)


class CameraSwitchEvent(BaseModel):
    event_type: Literal["camera_switch"] = "camera_switch"
    global_track_id: str
    camera_id: str
    timestamp_utc: datetime = Field(default_factory=utc_now)
    status: Literal["confirmed", "candidate", "unresolved"]
    reason: str


class TrackSelection(BaseModel):
    global_track_id: str


class FloorPlanUpload(BaseModel):
    filename: str
    content_type: str
    content_base64: str


class CalibrationPoint(BaseModel):
    video_x: float
    video_y: float
    map_x: float = Field(ge=0, le=1000)
    map_y: float = Field(ge=0, le=1000)


class CameraCalibration(BaseModel):
    camera_id: str
    reference_points: list[CalibrationPoint] = Field(min_length=4)


class FloorPlanLayout(BaseModel):
    rooms: list[dict[str, Any]] = Field(default_factory=list)
    walkable_regions: list[dict[str, Any]] = Field(default_factory=list)
    connections: list[dict[str, Any]] = Field(default_factory=list)


class ConfirmHandoff(BaseModel):
    source_camera_id: str
    source_local_track_id: int
    target_camera_id: str
    target_local_track_id: int
