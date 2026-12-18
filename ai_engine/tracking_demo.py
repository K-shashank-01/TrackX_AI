import argparse
from collections import defaultdict
from time import perf_counter

import cv2

from ai_engine.detector import Detection
from ai_engine.local_tracker import LocalTracker
from ai_engine.visualizer import draw_detections


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Track people in an MP4 and save an annotated video."
    )
    parser.add_argument("input_video", help="Path to a prerecorded MP4 video")
    parser.add_argument(
        "--output",
        default="tracked_output.mp4",
        help="Output video path (default: tracked_output.mp4)",
    )
    parser.add_argument(
        "--camera-id",
        default="CAM_01",
        help="Camera ID for this independent tracker (default: CAM_01)",
    )
    parser.add_argument(
        "--tracker-type",
        choices=("bytetrack", "botsort"),
        default="botsort",
        help="Tracker preset to use (default: botsort)",
    )
    parser.add_argument(
        "--tracker-config",
        help="Optional custom Ultralytics tracker YAML path",
    )
    args = parser.parse_args()

    capture = cv2.VideoCapture(args.input_video)
    if not capture.isOpened():
        capture.release()
        raise SystemExit(f"Could not open video: {args.input_video}")

    writer = None
    frame_count = 0
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if fps <= 0 or width <= 0 or height <= 0:
            raise ValueError("Input video has invalid FPS or frame dimensions")

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.output, fourcc, fps, (width, height))
        if not writer.isOpened():
            raise OSError(f"Could not create output video: {args.output}")

        tracker = LocalTracker(
            camera_id=args.camera_id,
            tracker_config=args.tracker_config,
            tracker_type=args.tracker_type,
        )
        observed_frames: dict[int, int] = defaultdict(int)
        started = perf_counter()
        while True:
            has_frame, frame = capture.read()
            if not has_frame:
                break

            tracks = tracker.track(frame)
            for track in tracks:
                observed_frames[track.local_track_id] += 1
            detections = [
                Detection(track.bbox_xyxy, track.confidence) for track in tracks
            ]
            annotated = draw_detections(frame, detections)
            for track in tracks:
                x1, y1, _, _ = (
                    int(round(coordinate)) for coordinate in track.bbox_xyxy
                )
                cv2.putText(
                    annotated,
                    f"ID {track.local_track_id}",
                    (x1, max(y1 + 20, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

            writer.write(annotated)
            frame_count += 1
        elapsed = perf_counter() - started
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    if frame_count == 0:
        raise ValueError("Input video contains no readable frames")
    short_track_cutoff = max(1, round(fps * 0.5))
    short_track_count = sum(
        count < short_track_cutoff for count in observed_frames.values()
    )
    processing_fps = frame_count / elapsed
    print(
        f"Tracker: {tracker.tracker_type}; processed {frame_count} frames; "
        f"unique IDs: {len(observed_frames)}"
    )
    print(
        f"Short-lived IDs (<{short_track_cutoff} observed frames): "
        f"{short_track_count} (fragmentation proxy, not ground truth)"
    )
    print(
        f"Processing FPS (decode/inference/annotation/write; model setup excluded): "
        f"{processing_fps:.2f}"
    )
    print(f"Saved annotated video to {args.output}")


if __name__ == "__main__":
    main()
