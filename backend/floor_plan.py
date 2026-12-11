"""Persisted floor-plan configuration and camera-to-map position mapping."""

import base64
import json
from pathlib import Path
from threading import RLock
from typing import Any

import cv2
import numpy as np


CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "floor_plan.json"
UPLOAD_DIR = Path(__file__).resolve().parent.parent / "config" / "floor_plan_uploads"
MAP_COORDINATE_SIZE = 1000.0
SUPPORTED_IMAGE_TYPES = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}


def _empty_config() -> dict[str, Any]:
    return {
        "image_url": None,
        "image_name": None,
        "rooms": [],
        "walkable_regions": [],
        "connections": [],
        "camera_calibrations": {},
        "route_geometry": None,
    }


class FloorPlanStore:
    """Small JSON store. Map coordinates are always in a 1000 x 1000 plane."""

    def __init__(self, config_path: Path = CONFIG_PATH) -> None:
        self.config_path = config_path
        self._lock = RLock()
        self._config = self._load()

    def _load(self) -> dict[str, Any]:
        if not self.config_path.exists():
            return _empty_config()
        try:
            with self.config_path.open("r", encoding="utf-8") as file:
                raw = json.load(file)
        except (OSError, json.JSONDecodeError):
            return _empty_config()
        config = _empty_config()
        if isinstance(raw, dict):
            config.update({key: raw[key] for key in config if key in raw})
        return config

    def _save(self) -> None:
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        with self.config_path.open("w", encoding="utf-8") as file:
            json.dump(self._config, file, indent=2)

    def get_config(self) -> dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._config))

    def save_image(self, filename: str, content_type: str, content_base64: str) -> dict[str, Any]:
        if content_type not in SUPPORTED_IMAGE_TYPES:
            raise ValueError("Upload a PNG, JPEG, or WebP image. Export PowerPoint slides as an image first.")
        try:
            content = base64.b64decode(content_base64, validate=True)
        except (ValueError, TypeError) as error:
            raise ValueError("Floor-plan upload is not valid base64 image data") from error
        if not content or len(content) > 10 * 1024 * 1024:
            raise ValueError("Floor-plan image must be between 1 byte and 10 MB")
        decoded = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
        if decoded is None:
            raise ValueError("The uploaded file is not a readable image")
        suffix = SUPPORTED_IMAGE_TYPES[content_type]
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        target = UPLOAD_DIR / f"floor-plan{suffix}"
        for old_file in UPLOAD_DIR.glob("floor-plan.*"):
            if old_file != target:
                old_file.unlink(missing_ok=True)
        target.write_bytes(content)
        with self._lock:
            self._config["image_url"] = f"/api/floor-plan/image?version={target.stat().st_mtime_ns}"
            self._config["image_name"] = Path(filename).name or target.name
            self._save()
            return self.get_config()

    def get_image_path(self) -> Path | None:
        with self._lock:
            matches = list(UPLOAD_DIR.glob("floor-plan.*"))
            return matches[0] if matches else None

    def save_calibration(self, camera_id: str, reference_points: list[dict[str, float]]) -> dict[str, Any]:
        if len(reference_points) < 4:
            raise ValueError("At least four reference-point pairs are required for reliable mapping")
        source = np.asarray(
            [[point["video_x"], point["video_y"]] for point in reference_points], dtype=np.float32
        )
        destination = np.asarray(
            [[point["map_x"], point["map_y"]] for point in reference_points], dtype=np.float32
        )
        matrix, mask = cv2.findHomography(source, destination, cv2.RANSAC)
        if matrix is None or mask is None or int(mask.sum()) < 4:
            raise ValueError("Reference points do not produce a reliable camera-to-map calibration")
        with self._lock:
            self._config["camera_calibrations"][camera_id] = {
                "reference_points": reference_points,
                "homography": matrix.tolist(),
            }
            self._save()
            return self.get_config()

    def update_layout(self, rooms: list[dict[str, Any]], walkable_regions: list[dict[str, Any]], connections: list[dict[str, Any]]) -> dict[str, Any]:
        with self._lock:
            self._config["rooms"] = rooms
            self._config["walkable_regions"] = walkable_regions
            self._config["connections"] = connections
            self._save()
            return self.get_config()

    def map_ground_point(self, camera_id: str, bbox_xyxy: list[float]) -> dict[str, Any] | None:
        calibration = self.get_config()["camera_calibrations"].get(camera_id)
        if not calibration or not calibration.get("homography"):
            return None
        x1, _, x2, y2 = bbox_xyxy
        if calibration.get("provisional"):
            points = calibration.get("reference_points", [])
            if len(points) < 4:
                return None
            hull = cv2.convexHull(np.asarray([[point["video_x"], point["video_y"]] for point in points], dtype=np.float32))
            if cv2.pointPolygonTest(hull, ((x1 + x2) / 2, y2), False) < 0:
                return None
        ground_point = np.asarray([[[((x1 + x2) / 2), y2]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(ground_point, np.asarray(calibration["homography"], dtype=np.float64))[0][0]
        map_x, map_y = float(mapped[0]), float(mapped[1])
        if not np.isfinite((map_x, map_y)).all() or not (0 <= map_x <= MAP_COORDINATE_SIZE and 0 <= map_y <= MAP_COORDINATE_SIZE):
            return None
        config = self.get_config()
        allowed_regions = config["walkable_regions"]
        if allowed_regions and not any(_point_in_region(map_x, map_y, region) for region in allowed_regions):
            return None
        room = next((room.get("name") for room in config["rooms"] if _point_in_region(map_x, map_y, room)), None)
        return {"x": map_x, "y": map_y, "confidence": None if calibration.get("provisional") else 1.0, "status": "provisional" if calibration.get("provisional") else "calibrated", "room": room}


def _point_in_region(x: float, y: float, region: dict[str, Any]) -> bool:
    points = region.get("points") if isinstance(region, dict) else None
    if not isinstance(points, list) or len(points) < 3:
        return False
    try:
        polygon = np.asarray([[point["x"], point["y"]] for point in points], dtype=np.float32)
    except (KeyError, TypeError, ValueError):
        return False
    return cv2.pointPolygonTest(polygon, (x, y), False) >= 0


floor_plan_store = FloorPlanStore()
