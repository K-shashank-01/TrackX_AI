"""Server-owned recorded replay. Input files are private, never fabricated."""

import json
import math
import re
import time
from bisect import bisect_right
from collections import deque
from itertools import combinations
from pathlib import Path

from backend.calibration_validation import fit_metric_calibration


class ReplayError(ValueError):
    pass


class ReplaySession:
    def __init__(self, manifest, frames, clock=time.monotonic):
        self.manifest, self.frames, self.clock = manifest, frames, clock
        self.by_camera = {}
        for frame in frames:
            self.by_camera.setdefault(frame["camera_id"], []).append(frame)
        self.frame_times = {camera: [f["shared_t_ms"] for f in items] for camera, items in self.by_camera.items()}
        self.time_ms = 0
        self.playing = False
        self.anchor = clock()
        self.timeline_revision = 0
        self._build_history()

    def current_time(self):
        if self.playing:
            t = self.time_ms + int((self.clock() - self.anchor) * 1000)
            if t >= self.manifest["duration_ms"]:
                self.time_ms, self.playing = self.manifest["duration_ms"], False
            return min(t, self.manifest["duration_ms"])
        return self.time_ms

    def command(self, command):
        if not isinstance(command, dict):
            raise ReplayError("command must be an object")
        action = command.get("type")
        now = self.current_time()
        if action == "play":
            self.time_ms, self.anchor = now, self.clock()
            self.playing = now < self.manifest["duration_ms"]
        elif action == "pause":
            self.time_ms, self.playing = now, False
        elif action == "reset":
            self.time_ms, self.playing = 0, False
            self.timeline_revision += 1
        elif action == "seek":
            target = command.get("t_ms")
            if isinstance(target, bool) or not isinstance(target, int) or not 0 <= target <= self.manifest["duration_ms"]:
                raise ReplayError("seek t_ms must be an integer within the replay duration")
            self.time_ms, self.anchor = target, self.clock()
            self.timeline_revision += 1
            if target == self.manifest["duration_ms"]:
                self.playing = False
        else:
            raise ReplayError("unknown replay command")
        return self.snapshot()

    def _measure(self, now):
        # Only explicitly supplied associations can create participant records.
        participants = []
        for person in self.manifest.get("participants", []):
            candidates = []
            for link in person["tracks"]:
                camera = next(c for c in self.manifest["cameras"] if c["camera_id"] == link["camera_id"])
                if not camera["offset_ms"] <= now <= camera["offset_ms"] + camera["duration_ms"]:
                    continue
                index = bisect_right(self.frame_times.get(link["camera_id"], []), now) - 1
                if index < 0:
                    continue
                frame = self.by_camera[link["camera_id"]][index]
                if now - frame["shared_t_ms"] > self.manifest.get("stale_after_ms", 1000):
                    continue
                detection = next((d for d in frame["detections"] if d["local_track_id"] == link["local_track_id"]), None)
                if detection and camera.get("calibration"):
                    pos = project(camera["calibration"], detection["bbox_xyxy"])
                    regions = self.manifest.get("floorplan", {}).get("walkable_regions", [])
                    if pos is not None and regions and not any(in_polygon(pos, region) for region in regions):
                        pos = None
                    if pos is not None:
                        candidates.append((camera["camera_id"], frame["shared_t_ms"], pos))
            x = y = None
            status = "lost"
            if candidates:
                x, y = candidates[0][2]
                status = "confirmed"
                if any(math.dist(a[2], b[2]) > self.manifest.get("overlap_tolerance_m", 0.5)
                       for a, b in combinations(candidates, 2)):
                    x = y = None
                    status = "uncertain"
            participants.append({"id": person["id"], "x_m": x, "y_m": y, "status": status,
                                 "source_cameras": [c[0] for c in candidates],
                                 "last_seen_ms": max((c[1] for c in candidates), default=None)})
        return participants

    def _build_history(self):
        """Derive state from media time, independent of socket polling and seeks."""
        stale = self.manifest.get("stale_after_ms", 1000)
        duration = self.manifest["duration_ms"]
        times = {0}
        for frame in self.frames:
            times.add(frame["shared_t_ms"])
            expiry = frame["shared_t_ms"] + stale + 1
            if expiry <= duration:
                times.add(expiry)
        for camera in self.manifest["cameras"]:
            end = camera["offset_ms"] + camera["duration_ms"] + 1
            if 0 <= end <= duration:
                times.add(end)
        self.state_times = sorted(times)
        self.states = []
        windows = {person["id"]: deque(maxlen=self.manifest.get("smoothing_samples", 1))
                   for person in self.manifest.get("participants", [])}
        last_known, last_measurement = {}, {}
        regions = self.manifest.get("floorplan", {}).get("walkable_regions", [])
        for t in self.state_times:
            records = self._measure(t)
            for record in records:
                pid = record["id"]
                window = windows[pid]
                if record["status"] == "confirmed":
                    measurement = (record["last_seen_ms"], tuple(record["source_cameras"]), record["x_m"], record["y_m"])
                    if last_measurement.get(pid) != measurement:
                        window.append((record["x_m"], record["y_m"]))
                        last_measurement[pid] = measurement
                    x = sum(p[0] for p in window) / len(window)
                    y = sum(p[1] for p in window) / len(window)
                    # Never smooth a marker into an excluded part of the floor.
                    if regions and not any(in_polygon((x, y), region) for region in regions):
                        window.clear()
                        window.append((record["x_m"], record["y_m"]))
                        x, y = window[0]
                    record["x_m"], record["y_m"] = x, y
                    last_known[pid] = (x, y, record["last_seen_ms"])
                else:
                    window.clear()
                    last_measurement.pop(pid, None)
                    if record["status"] == "lost" and pid in last_known:
                        record["x_m"], record["y_m"], record["last_seen_ms"] = last_known[pid]
            self.states.append(records)

    def snapshot(self):
        now = self.current_time()
        participants = self.states[bisect_right(self.state_times, now) - 1]
        return {"schema_version": 1, "type": "floor_state", "session_id": self.manifest["session_id"],
                "t_ms": now, "mode": "replay", "identity_mode": self.manifest["identity_mode"],
                "playing": self.playing, "timeline_revision": self.timeline_revision, "participants": participants}


def project(calibration, bbox):
    matrix = calibration["homography"]
    x, y = (bbox[0] + bbox[2]) / 2, bbox[3]
    den = matrix[2][0] * x + matrix[2][1] * y + matrix[2][2]
    if abs(den) < 1e-12:
        return None
    px = (matrix[0][0] * x + matrix[0][1] * y + matrix[0][2]) / den
    py = (matrix[1][0] * x + matrix[1][1] * y + matrix[1][2]) / den
    bounds = calibration["bounds_m"]
    if not all(map(math.isfinite, (px, py))) or not (bounds[0] <= px <= bounds[2] and bounds[1] <= py <= bounds[3]):
        return None
    return px, py


def in_polygon(point, polygon):
    """Return whether a metric point lies within a simple polygon."""
    x, y = point
    inside = False
    for i, (x1, y1) in enumerate(polygon):
        x2, y2 = polygon[(i + 1) % len(polygon)]
        cross = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
        if abs(cross) < 1e-9 and min(x1, x2) <= x <= max(x1, x2) and min(y1, y2) <= y <= max(y1, y2):
            return True
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def load_session(manifest_path):
    """Load validated private manifest and JSONL with shared media timestamps."""
    path = Path(manifest_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or manifest.get("identity_mode") not in ("assisted", "camera_only"):
        raise ReplayError("invalid schema version or identity mode")
    if not isinstance(manifest.get("session_id"), str) or not manifest["session_id"]:
        raise ReplayError("session_id is required")
    if type(manifest.get("duration_ms")) is not int or manifest["duration_ms"] <= 0:
        raise ReplayError("duration_ms must be a positive integer")
    if type(manifest.get("stale_after_ms", 1000)) is not int or manifest.get("stale_after_ms", 1000) < 0:
        raise ReplayError("stale_after_ms must be a non-negative integer")
    if type(manifest.get("smoothing_samples", 1)) is not int or not 1 <= manifest.get("smoothing_samples", 1) <= 10:
        raise ReplayError("smoothing_samples must be an integer from 1 to 10")
    tolerance = manifest.get("overlap_tolerance_m", 0.5)
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or not math.isfinite(tolerance) or tolerance <= 0:
        raise ReplayError("overlap_tolerance_m must be a positive finite number")
    cameras = {c["camera_id"]: c for c in manifest["cameras"]}
    if len(cameras) != len(manifest["cameras"]) or not cameras or any(
        not isinstance(camera_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", camera_id)
        for camera_id in cameras
    ):
        raise ReplayError("camera IDs must be unique and nonempty")
    video_paths = {}
    for camera in cameras.values():
        if type(camera.get("offset_ms")) is not int:
            raise ReplayError("camera offset_ms must be an integer")
        video_file = camera.pop("video_file", None)
        if video_file is not None:
            if not isinstance(video_file, str) or not video_file.strip():
                raise ReplayError("video_file must be a nonempty path")
            video_paths[camera["camera_id"]] = (path.parent / video_file).resolve()
            camera["video_url"] = f"/replay/videos/{camera['camera_id']}"
        if type(camera.get("duration_ms")) is not int or camera["duration_ms"] <= 0 or not isinstance(camera.get("video_url"), str) or not camera["video_url"]:
            raise ReplayError("camera duration and video URL are required")
        size = camera.get("image_size")
        if not isinstance(size, list) or len(size) != 2 or any(type(n) is not int or n <= 0 for n in size):
            raise ReplayError("camera image_size must be positive integer dimensions")
        calibration = camera.get("calibration")
        if calibration:
            camera["calibration"] = fit_metric_calibration(camera["image_size"], calibration["fit_points"],
                                                           calibration["held_out_points"], calibration["bounds_m"])
    seen_ids, seen_tracks = set(), set()
    for person in manifest.get("participants", []):
        if not person.get("id") or person["id"] in seen_ids or not person.get("tracks"):
            raise ReplayError("participants need unique IDs and confirmed tracks")
        seen_ids.add(person["id"])
        for link in person["tracks"]:
            key = (link["camera_id"], link["local_track_id"])
            if key[0] not in cameras or type(key[1]) is not int or key[1] < 0 or key in seen_tracks:
                raise ReplayError("unknown or multiply assigned track")
            seen_tracks.add(key)
    frames, last = [], {}
    with (path.parent / manifest["observations_file"]).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            frame = json.loads(line)
            camera = cameras.get(frame.get("camera_id"))
            if not camera or frame.get("schema_version") != 1 or frame.get("image_size") != camera["image_size"]:
                raise ReplayError(f"invalid camera, schema or image size on line {line_no}")
            t, frame_id = frame.get("t_ms"), frame.get("frame_id")
            if type(t) is not int or t < 0 or type(frame_id) is not int or frame_id < 0:
                raise ReplayError(f"invalid timestamp or frame ID on line {line_no}")
            if not camera["offset_ms"] <= t <= camera["offset_ms"] + camera["duration_ms"] or t > manifest["duration_ms"]:
                raise ReplayError(f"frame outside camera or replay duration on line {line_no}")
            prior = last.get(frame["camera_id"], (-1, -1))
            if t < prior[0] or frame_id <= prior[1]:
                raise ReplayError(f"non-monotonic frame on line {line_no}")
            last[frame["camera_id"]] = (t, frame_id)
            if not isinstance(frame.get("detections"), list):
                raise ReplayError(f"detections must be a list on line {line_no}")
            frame_track_ids = set()
            for det in frame["detections"]:
                box = det["bbox_xyxy"]
                track_id = det.get("local_track_id")
                confidence = det.get("confidence")
                if type(track_id) is not int or track_id < 0 or track_id in frame_track_ids or not isinstance(box, list) or len(box) != 4 or not all(type(v) in (int, float) and math.isfinite(v) for v in box) or not (0 <= box[0] < box[2] <= camera["image_size"][0] and 0 <= box[1] < box[3] <= camera["image_size"][1]) or type(confidence) not in (int, float) or not math.isfinite(confidence) or not 0 <= confidence <= 1:
                    raise ReplayError(f"invalid detection on line {line_no}")
                frame_track_ids.add(track_id)
            frame["shared_t_ms"] = t
            frames.append(frame)
    frames.sort(key=lambda f: f["shared_t_ms"])
    session = ReplaySession(manifest, frames)
    session.video_paths = video_paths
    return session
