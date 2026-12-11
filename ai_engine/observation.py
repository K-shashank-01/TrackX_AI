from dataclasses import dataclass, field
from datetime import datetime, timezone
from math import isfinite
from numbers import Real
from typing import Iterable, Literal, Mapping

from ai_engine.detector import BoundingBox
from ai_engine.local_tracker import Track


def _utc_now_iso8601() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace(
        "+00:00", "Z"
    )


def _validate_camera_id(camera_id: str) -> str:
    if not isinstance(camera_id, str) or not camera_id.strip():
        raise ValueError("camera_id must be a non-empty string")
    return camera_id.strip()


def _validate_frame_id(frame_id: int) -> int:
    if isinstance(frame_id, bool) or not isinstance(frame_id, int) or frame_id < 0:
        raise ValueError("frame_id must be a non-negative integer")
    return frame_id


def normalize_timestamp_utc(timestamp_utc: str) -> str:
    """Validate a UTC ISO 8601 timestamp and return its canonical Z form."""
    if not isinstance(timestamp_utc, str):
        raise ValueError("timestamp_utc must be an ISO 8601 UTC string")
    try:
        parsed = datetime.fromisoformat(timestamp_utc.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError("timestamp_utc must be an ISO 8601 UTC string") from error
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise ValueError("timestamp_utc must include the UTC timezone")
    return parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _validate_appearance_embedding(
    appearance_embedding: Iterable[float] | None,
) -> tuple[float, ...] | None:
    if appearance_embedding is None:
        return None
    try:
        values = tuple(appearance_embedding)
    except TypeError as error:
        raise ValueError(
            "appearance_embedding must be a non-empty sequence of finite numbers"
        ) from error
    if not values or any(
        isinstance(value, bool) or not isinstance(value, Real)
        for value in values
    ):
        raise ValueError(
            "appearance_embedding must be a non-empty sequence of finite numbers"
        )
    embedding = tuple(float(value) for value in values)
    if not all(isfinite(value) for value in embedding):
        raise ValueError(
            "appearance_embedding must be a non-empty sequence of finite numbers"
        )
    return embedding


@dataclass(frozen=True)
class Observation:
    camera_id: str
    local_track_id: int
    bbox_xyxy: BoundingBox
    detector_confidence: float
    frame_id: int
    timestamp_utc: str = field(default_factory=_utc_now_iso8601)
    event_type: Literal["observation"] = "observation"
    appearance_embedding: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "camera_id", _validate_camera_id(self.camera_id))
        if (
            isinstance(self.local_track_id, bool)
            or not isinstance(self.local_track_id, int)
            or self.local_track_id < 0
        ):
            raise ValueError("local_track_id must be a non-negative integer")
        object.__setattr__(self, "frame_id", _validate_frame_id(self.frame_id))
        object.__setattr__(
            self, "timestamp_utc", normalize_timestamp_utc(self.timestamp_utc)
        )

        try:
            raw_coordinates = tuple(self.bbox_xyxy)
        except TypeError as error:
            raise ValueError("bbox_xyxy must contain four finite coordinates") from error
        if len(raw_coordinates) != 4 or any(
            isinstance(value, bool) or not isinstance(value, Real)
            for value in raw_coordinates
        ):
            raise ValueError("bbox_xyxy must contain four finite coordinates")
        coordinates = tuple(float(value) for value in raw_coordinates)
        if not all(isfinite(value) for value in coordinates):
            raise ValueError("bbox_xyxy must contain four finite coordinates")
        x1, y1, x2, y2 = coordinates
        if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
            raise ValueError("bbox_xyxy must be non-negative with positive area")
        object.__setattr__(self, "bbox_xyxy", coordinates)

        if (
            isinstance(self.detector_confidence, bool)
            or not isinstance(self.detector_confidence, Real)
            or not isfinite(float(self.detector_confidence))
            or not 0.0 <= float(self.detector_confidence) <= 1.0
        ):
            raise ValueError("detector_confidence must be between 0.0 and 1.0")
        object.__setattr__(self, "detector_confidence", float(self.detector_confidence))
        if self.event_type != "observation":
            raise ValueError("event_type must be 'observation'")
        object.__setattr__(
            self,
            "appearance_embedding",
            _validate_appearance_embedding(self.appearance_embedding),
        )

    @classmethod
    def from_track(
        cls,
        track: Track,
        camera_id: str,
        frame_id: int,
        timestamp_utc: str | None = None,
        appearance_embedding: Iterable[float] | None = None,
    ) -> "Observation":
        if not isinstance(track, Track):
            raise TypeError("track must be a Track")
        return cls(
            camera_id=camera_id,
            local_track_id=track.local_track_id,
            bbox_xyxy=track.bbox_xyxy,
            detector_confidence=track.confidence,
            frame_id=frame_id,
            timestamp_utc=(
                timestamp_utc if timestamp_utc is not None else _utc_now_iso8601()
            ),
            appearance_embedding=appearance_embedding,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "event_type": self.event_type,
            "camera_id": self.camera_id,
            "timestamp_utc": self.timestamp_utc,
            "local_track_id": self.local_track_id,
            "bbox_xyxy": list(self.bbox_xyxy),
            "detector_confidence": self.detector_confidence,
            "frame_id": self.frame_id,
            "appearance_embedding": (
                list(self.appearance_embedding)
                if self.appearance_embedding is not None
                else None
            ),
        }


def observations_from_tracks(
    tracks: Iterable[Track],
    camera_id: str,
    frame_id: int,
    timestamp_utc: str | None = None,
    appearance_embeddings: Mapping[int, Iterable[float]] | None = None,
) -> list[Observation]:
    camera_id = _validate_camera_id(camera_id)
    frame_id = _validate_frame_id(frame_id)
    frame_timestamp = normalize_timestamp_utc(
        timestamp_utc if timestamp_utc is not None else _utc_now_iso8601()
    )
    return [
        Observation.from_track(
            track,
            camera_id,
            frame_id,
            frame_timestamp,
            appearance_embeddings.get(track.local_track_id)
            if appearance_embeddings is not None
            else None,
        )
        for track in tracks
    ]
