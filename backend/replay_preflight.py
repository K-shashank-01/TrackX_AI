"""Inspect replay inputs without claiming synchronization or identity accuracy."""
import argparse
import json
import math
import sys
from pathlib import Path

import cv2

from backend.replay import load_session


def inspect_recording(path, camera, duration_tolerance_ms=100):
    if not path.is_file():
        return {"status": "failed", "issues": ["recording file is missing"]}
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            return {"status": "failed", "issues": ["recording could not be opened"]}
        width = capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        ok, frame = capture.read()
        issues = []
        if not ok or frame is None:
            issues.append("first frame could not be decoded")
        if not all(math.isfinite(v) and v > 0 for v in (width, height, fps, count)):
            return {"status": "failed", "issues": issues + ["video metadata is missing or invalid"]}
        if [int(width), int(height)] != camera["image_size"]:
            issues.append("video dimensions differ from the manifest")
        if ok and frame is not None and [frame.shape[1], frame.shape[0]] != camera["image_size"]:
            issues.append("decoded frame dimensions differ from the manifest")
        duration = count * 1000 / fps
        if abs(duration - camera["duration_ms"]) > duration_tolerance_ms:
            issues.append("estimated duration differs from the manifest by more than tolerance")
        return {"status": "failed" if issues else "passed", "issues": issues,
                "width": int(width), "height": int(height), "fps": fps, "frame_count": int(count),
                "estimated_duration_ms": round(duration), "duration_tolerance_ms": duration_tolerance_ms}
    finally:
        capture.release()


def inspect_session(session):
    cameras = []
    for camera in session.manifest["cameras"]:
        camera_id = camera["camera_id"]
        path = session.video_paths.get(camera_id)
        media = inspect_recording(path, camera) if path is not None else {
            "status": "unverified", "issues": ["external video URL was not checked"]}
        cameras.append({"camera_id": camera_id, "media": media,
                        "observation_frames": len(session.by_camera.get(camera_id, [])),
                        "calibration": "validated_against_supplied_points" if camera.get("calibration") else "missing"})
    return {"session_id": session.manifest["session_id"], "manifest_and_observations": "loaded",
            "cameras": cameras, "sync": "not_verified", "identity": "not_verified",
            "note": "Duration uses frame count / reported FPS; variable-frame-rate media requires timestamp inspection."}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check a private TrackVision replay session")
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args(argv)
    try:
        session = load_session(args.manifest)
        report = inspect_session(session)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Replay input invalid: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, allow_nan=False))
    return 1 if any(c["media"]["status"] == "failed" for c in report["cameras"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
