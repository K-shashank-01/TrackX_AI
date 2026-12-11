"""Interactive lockstep two-camera tracking and appearance-matching demo."""

import argparse
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from time import perf_counter
from typing import Sequence

import cv2
import numpy as np

from ai_engine.appearance_extractor import AppearanceExtractor, crop_from_bbox
from ai_engine.cross_camera_matcher import (
    CosineMatcher,
    MatchResult,
    select_track_at_point,
)
from ai_engine.local_tracker import LocalTracker, Track


CAMERA_ONE = "CAM_01"
CAMERA_TWO = "CAM_02"
PANEL_WIDTH = 640
PANEL_HEIGHT = 360
HEADER_HEIGHT = 38
FOOTER_HEIGHT = 100
WINDOW_NAME = "TrackVision AI - Two Camera ReID POC"
COLOR_TRACK = (0, 255, 255)
COLOR_SELECTED = (0, 255, 0)
COLOR_MATCHED = (255, 255, 0)


@dataclass
class CameraFeed:
    camera_id: str
    path: Path
    capture: cv2.VideoCapture
    tracker: LocalTracker
    source_fps: float | None
    frame_id: int = 0
    frames_processed: int = 0
    ended: bool = False
    frame: np.ndarray | None = None
    tracks: list[Track] = field(default_factory=list)
    display_offset: tuple[int, int] = (0, 0)
    processing_started_at: float | None = None
    processing_finished_at: float | None = None
    processing_fps: float = 0.0
    tracker_updates: int = 0


def resize_for_tracking(
    frame: np.ndarray,
    max_width: int = PANEL_WIDTH,
    max_height: int = PANEL_HEIGHT,
) -> np.ndarray:
    height, width = frame.shape[:2]
    scale = min(max_width / width, max_height / height, 1.0)
    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    if (resized_width, resized_height) == (width, height):
        return frame
    return cv2.resize(
        frame,
        (resized_width, resized_height),
        interpolation=cv2.INTER_AREA,
    )


def draw_camera_panel(
    frame: np.ndarray | None,
    tracks: Sequence[Track],
    camera_id: str,
    *,
    selected_track_id: int | None = None,
    matched_track_id: int | None = None,
    global_id: str | None = None,
) -> tuple[np.ndarray, tuple[int, int]]:
    panel = np.zeros((PANEL_HEIGHT, PANEL_WIDTH, 3), dtype=np.uint8)
    offset_x = 0
    offset_y = 0
    if frame is not None:
        height, width = frame.shape[:2]
        offset_x = (PANEL_WIDTH - width) // 2
        offset_y = (PANEL_HEIGHT - height) // 2
        panel[offset_y : offset_y + height, offset_x : offset_x + width] = frame

        for track in tracks:
            if camera_id == CAMERA_ONE and track.local_track_id == selected_track_id:
                color = COLOR_SELECTED
            elif camera_id == CAMERA_TWO and track.local_track_id == matched_track_id:
                color = COLOR_MATCHED
            else:
                color = COLOR_TRACK

            x1, y1, x2, y2 = (int(round(value)) for value in track.bbox_xyxy)
            point_one = (x1 + offset_x, y1 + offset_y)
            point_two = (x2 + offset_x, y2 + offset_y)
            cv2.rectangle(panel, point_one, point_two, color, 2, cv2.LINE_AA)
            label = f"{camera_id} ID {track.local_track_id}"
            if color in (COLOR_SELECTED, COLOR_MATCHED) and global_id:
                label += f"  {global_id}"
            cv2.putText(
                panel,
                label,
                (point_one[0], max(18, point_one[1] - 7)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                color,
                2,
                cv2.LINE_AA,
            )
    return panel, (offset_x, offset_y)


def _draw_dashboard(
    camera_one: CameraFeed,
    camera_two: CameraFeed,
    *,
    selected_track_id: int | None,
    selected_snapshot: tuple[np.ndarray, Track, int] | None = None,
    matched_track_id: int | None,
    global_id: str | None,
    match_result: MatchResult,
    status: str,
    similarity_threshold: float,
) -> np.ndarray:
    height = HEADER_HEIGHT + PANEL_HEIGHT + FOOTER_HEIGHT
    dashboard = np.zeros((height, PANEL_WIDTH * 2, 3), dtype=np.uint8)
    camera_one_frame = camera_one.frame
    camera_one_tracks = camera_one.tracks
    camera_one_frame_id = max(camera_one.frames_processed - 1, 0)
    camera_one_last_seen = False

    if (
        camera_one.ended
        and selected_track_id is not None
        and selected_snapshot is not None
        and not any(
            track.local_track_id == selected_track_id
            for track in camera_one.tracks
        )
    ):
        camera_one_frame, last_seen_track, camera_one_frame_id = selected_snapshot
        camera_one_tracks = [last_seen_track]
        camera_one_last_seen = True

    for column, feed in enumerate((camera_one, camera_two)):
        x = column * PANEL_WIDTH
        source_fps_label = (
            f"SRC {feed.source_fps:.2f}"
            if feed.source_fps is not None
            else "SRC unknown"
        )
        fps_label = f"{source_fps_label} | PROC {feed.processing_fps:.2f} FPS"
        end_label = "  [END]" if feed.ended else ""
        frame_id = max(feed.frames_processed - 1, 0)
        if column == 0 and camera_one_last_seen:
            end_label = "  [END - SELECTED FRAME]"
            frame_id = camera_one_frame_id
        cv2.putText(
            dashboard,
            f"{feed.camera_id}  {fps_label}  "
            f"frame {frame_id}{end_label}",
            (x + 12, 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (230, 235, 245),
            1,
            cv2.LINE_AA,
        )

    one_panel, camera_one.display_offset = draw_camera_panel(
        camera_one_frame,
        camera_one_tracks,
        CAMERA_ONE,
        selected_track_id=selected_track_id,
        global_id=global_id,
    )
    two_panel, camera_two.display_offset = draw_camera_panel(
        camera_two.frame,
        camera_two.tracks,
        CAMERA_TWO,
        matched_track_id=matched_track_id,
        global_id=global_id,
    )
    dashboard[
        HEADER_HEIGHT : HEADER_HEIGHT + PANEL_HEIGHT,
        :PANEL_WIDTH,
    ] = one_panel
    dashboard[
        HEADER_HEIGHT : HEADER_HEIGHT + PANEL_HEIGHT,
        PANEL_WIDTH : PANEL_WIDTH * 2,
    ] = two_panel

    best_candidate_label = (
        str(match_result.best_candidate_track_id)
        if match_result.best_candidate_track_id is not None
        else "--"
    )
    selected_label = str(selected_track_id) if selected_track_id is not None else "--"
    score_label = (
        f"{match_result.similarity:.3f}"
        if match_result.similarity is not None
        else "--"
    )
    footer_y = HEADER_HEIGHT + PANEL_HEIGHT + 22
    cv2.putText(
        dashboard,
        f"Global ID: {global_id or '--'}  |  CAM_01 selected local ID: {selected_label}  |  "
        f"CAM_02 best candidate local ID: {best_candidate_label}",
        (12, footer_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.53,
        (235, 240, 250),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        dashboard,
        f"{match_result.status} | {status} | cosine: {score_label} | "
        f"threshold: {similarity_threshold:.2f}",
        (12, footer_y + 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.53,
        COLOR_MATCHED if matched_track_id is not None else (180, 190, 205),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        dashboard,
        "Click a CAM_01 box to select  |  SPACE pause/resume  |  R reset selection  |  Q quit",
        (12, footer_y + 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (160, 175, 195),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        dashboard,
        "Lockstep frame pairs; differing source FPS or recording starts are not time-synchronized.",
        (12, footer_y + 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (130, 150, 175),
        1,
        cv2.LINE_AA,
    )
    return dashboard


def _cosine_candidates(
    feed: CameraFeed,
    embedding_cache: dict[tuple[str, int], np.ndarray],
) -> dict[int, np.ndarray]:
    return {
        track.local_track_id: embedding_cache[(feed.camera_id, track.local_track_id)]
        for track in feed.tracks
        if (feed.camera_id, track.local_track_id) in embedding_cache
    }


def _extract_track_embedding(
    feed: CameraFeed,
    track: Track,
    extractor: AppearanceExtractor,
    embedding_cache: dict[tuple[str, int], np.ndarray],
    last_embedding_frame: dict[tuple[str, int], int],
) -> None:
    key = (feed.camera_id, track.local_track_id)

    def discard_cached_embedding() -> None:
        embedding_cache.pop(key, None)
        last_embedding_frame.pop(key, None)

    if feed.frame is None:
        discard_cached_embedding()
        return
    crop = crop_from_bbox(feed.frame, track.bbox_xyxy)
    if crop is None:
        discard_cached_embedding()
        return
    embedding = extractor.extract(crop)
    if embedding is None:
        discard_cached_embedding()
        return
    vector = np.asarray(embedding, dtype=np.float32)
    if vector.ndim != 1 or vector.size == 0 or not np.isfinite(vector).all():
        discard_cached_embedding()
        return
    norm = float(np.linalg.norm(vector))
    if not isfinite(norm) or norm <= 1e-12:
        discard_cached_embedding()
        return
    embedding_cache[key] = vector / norm
    last_embedding_frame[key] = feed.frame_id


def _update_embedding_cache(
    feed: CameraFeed,
    extractor: AppearanceExtractor,
    embedding_cache: dict[tuple[str, int], np.ndarray],
    last_embedding_frame: dict[tuple[str, int], int],
    *,
    selected_track_id: int | None,
    sample_interval_frames: int,
    confidence_threshold: float,
) -> None:
    if feed.camera_id == CAMERA_TWO:
        eligible_track_ids = {
            track.local_track_id
            for track in feed.tracks
            if track.confidence >= confidence_threshold
        }
        for key in tuple(embedding_cache):
            if key[0] == feed.camera_id and key[1] not in eligible_track_ids:
                embedding_cache.pop(key, None)
                last_embedding_frame.pop(key, None)

    for track in feed.tracks:
        if track.confidence < confidence_threshold:
            continue
        if feed.camera_id == CAMERA_ONE and track.local_track_id != selected_track_id:
            continue
        key = (feed.camera_id, track.local_track_id)
        last_frame = last_embedding_frame.get(key)
        if last_frame is not None and feed.frame_id - last_frame < sample_interval_frames:
            continue
        _extract_track_embedding(
            feed,
            track,
            extractor,
            embedding_cache,
            last_embedding_frame,
        )


def _select_from_dashboard_click(
    x: int,
    y: int,
    frame: np.ndarray | None,
    tracks: Sequence[Track],
    display_offset: tuple[int, int],
) -> Track | None:
    if (
        frame is None
        or not 0 <= x < PANEL_WIDTH
        or not HEADER_HEIGHT <= y < HEADER_HEIGHT + PANEL_HEIGHT
    ):
        return None
    offset_x, offset_y = display_offset
    frame_x = x - offset_x
    frame_y = y - HEADER_HEIGHT - offset_y
    height, width = frame.shape[:2]
    if not 0 <= frame_x < width or not 0 <= frame_y < height:
        return None
    return select_track_at_point(tracks, frame_x, frame_y)


def run_two_camera_demo(
    camera_one_path: str | Path,
    camera_two_path: str | Path,
    *,
    model_path: str = "yolo11n.pt",
    similarity_threshold: float = 0.7,
    embedding_interval_frames: int = 5,
    embedding_confidence_threshold: float = 0.6,
    inference_interval_frames: int = 3,
    inference_size: int = 320,
    playback_fps: float | None = None,
    max_frames: int | None = None,
    display: bool = True,
) -> dict[str, int]:
    if (
        isinstance(embedding_interval_frames, bool)
        or not isinstance(embedding_interval_frames, int)
        or embedding_interval_frames < 1
    ):
        raise ValueError("embedding_interval_frames must be a positive integer")
    if (
        isinstance(inference_interval_frames, bool)
        or not isinstance(inference_interval_frames, int)
        or inference_interval_frames < 1
    ):
        raise ValueError("inference_interval_frames must be a positive integer")
    if (
        isinstance(inference_size, bool)
        or not isinstance(inference_size, int)
        or inference_size < 1
    ):
        raise ValueError("inference_size must be a positive integer")
    if (
        playback_fps is not None
        and (
            isinstance(playback_fps, bool)
            or not isinstance(playback_fps, (int, float))
            or not isfinite(float(playback_fps))
            or playback_fps <= 0
        )
    ):
        raise ValueError("playback_fps must be greater than zero")
    if max_frames is not None and (
        isinstance(max_frames, bool)
        or not isinstance(max_frames, int)
        or max_frames < 1
    ):
        raise ValueError("max_frames must be a positive integer")
    if (
        isinstance(embedding_confidence_threshold, bool)
        or not isinstance(embedding_confidence_threshold, (int, float))
        or not isfinite(float(embedding_confidence_threshold))
        or not 0.0 <= embedding_confidence_threshold <= 1.0
    ):
        raise ValueError("embedding_confidence_threshold must be between 0 and 1")

    matcher = CosineMatcher(similarity_threshold)
    extractor = AppearanceExtractor(device="cpu")
    paths = (Path(camera_one_path), Path(camera_two_path))
    feeds: list[CameraFeed] = []
    captures: list[cv2.VideoCapture] = []
    window_created = False
    selection_click: list[tuple[int, int]] = []

    try:
        for camera_id, path in zip((CAMERA_ONE, CAMERA_TWO), paths):
            capture = cv2.VideoCapture(str(path))
            captures.append(capture)
            if not capture.isOpened():
                raise FileNotFoundError(f"Could not open {camera_id} video: {path}")
            source_fps_value = float(capture.get(cv2.CAP_PROP_FPS))
            source_fps = (
                source_fps_value
                if isfinite(source_fps_value) and source_fps_value > 0
                else None
            )
            feeds.append(
                CameraFeed(
                    camera_id=camera_id,
                    path=path,
                    capture=capture,
                    tracker=LocalTracker(
                        camera_id=camera_id,
                        model_path=model_path,
                        confidence_threshold=0.25,
                        tracker_type="bytetrack",
                    ),
                    source_fps=source_fps,
                )
            )

        camera_one, camera_two = feeds
        embedding_cache: dict[tuple[str, int], np.ndarray] = {}
        last_embedding_frame: dict[tuple[str, int], int] = {}
        selected_track_id: int | None = None
        selected_snapshot: tuple[np.ndarray, Track, int] | None = None
        global_id: str | None = None
        global_id_sequence = 0
        paused = False
        iterations = 0

        if display:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
            window_created = True

            def on_mouse(
                event: int,
                x: int,
                y: int,
                flags: int,
                param: object,
            ) -> None:
                del flags, param
                if event == cv2.EVENT_LBUTTONDOWN:
                    selection_click.append((x, y))

            cv2.setMouseCallback(WINDOW_NAME, on_mouse)

        playback_started_at = perf_counter()
        for feed in feeds:
            feed.processing_started_at = playback_started_at

        while True:
            read_any_frame = False
            if not paused:
                for feed in feeds:
                    if feed.ended:
                        continue
                    has_frame, raw_frame = feed.capture.read()
                    if not has_frame:
                        feed.ended = True
                        feed.processing_finished_at = perf_counter()
                        continue

                    read_any_frame = True
                    feed.frame = resize_for_tracking(raw_frame)
                    feed.frame_id = feed.frames_processed
                    if feed.frame_id % inference_interval_frames == 0:
                        feed.tracks = feed.tracker.track(
                            feed.frame,
                            inference_size=inference_size,
                        )
                        feed.tracker_updates += 1
                        _update_embedding_cache(
                            feed,
                            extractor,
                            embedding_cache,
                            last_embedding_frame,
                            selected_track_id=selected_track_id,
                            sample_interval_frames=embedding_interval_frames,
                            confidence_threshold=embedding_confidence_threshold,
                        )
                    feed.frames_processed += 1
                    elapsed = perf_counter() - feed.processing_started_at
                    if elapsed > 0:
                        feed.processing_fps = feed.frames_processed / elapsed

                if not read_any_frame:
                    break
                iterations += 1

            query_embedding = (
                embedding_cache.get((CAMERA_ONE, selected_track_id))
                if selected_track_id is not None
                else None
            )
            match_result = matcher.best_match(
                query_embedding,
                _cosine_candidates(camera_two, embedding_cache),
            )
            matched_track_id = match_result.matched_track_id
            if selected_track_id is None:
                status = "Select a CAM_01 person to begin"
            elif query_embedding is None:
                status = "Selected OSNet embedding unavailable"
            elif matched_track_id is None:
                status = "No candidate met the threshold"
            else:
                status = "Likely appearance match; identity not verified"

            if display:
                dashboard = _draw_dashboard(
                    camera_one,
                    camera_two,
                    selected_track_id=selected_track_id,
                    selected_snapshot=selected_snapshot,
                    matched_track_id=matched_track_id,
                    global_id=global_id,
                    match_result=match_result,
                    status=status,
                    similarity_threshold=similarity_threshold,
                )
                cv2.imshow(WINDOW_NAME, dashboard)
                wait_ms = (
                    30
                    if paused
                    else (
                        max(1, round(1000 / playback_fps))
                        if playback_fps is not None
                        else 1
                    )
                )
                key = cv2.waitKey(wait_ms) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key == ord(" "):
                    paused = not paused
                elif key in (ord("r"), ord("R")):
                    selected_track_id = None
                    selected_snapshot = None
                    global_id = None
                    global_id_sequence = 0
                    embedding_cache.clear()
                    last_embedding_frame.clear()
                if selection_click:
                    click_x, click_y = selection_click.pop(0)
                    if (
                        0 <= click_x < PANEL_WIDTH
                        and HEADER_HEIGHT <= click_y < HEADER_HEIGHT + PANEL_HEIGHT
                    ):
                        if (
                            camera_one.ended
                            and selected_snapshot is not None
                        ):
                            selection_frame, last_seen_track, _ = selected_snapshot
                            click_frame = selection_frame
                            click_tracks = [last_seen_track]
                        else:
                            click_frame = camera_one.frame
                            click_tracks = camera_one.tracks
                        selected_track = _select_from_dashboard_click(
                            click_x,
                            click_y,
                            click_frame,
                            click_tracks,
                            camera_one.display_offset,
                        )
                        if selected_track is None:
                            selected_track_id = None
                            selected_snapshot = None
                            global_id = None
                        else:
                            if selected_track.local_track_id != selected_track_id:
                                global_id_sequence += 1
                                global_id = f"PERSON_{global_id_sequence:03d}"
                            selected_track_id = selected_track.local_track_id
                            if click_frame is not None:
                                selected_snapshot = (
                                    click_frame.copy(),
                                    selected_track,
                                    camera_one.frame_id,
                                )
                            if selected_track.confidence >= embedding_confidence_threshold:
                                _extract_track_embedding(
                                    camera_one,
                                    selected_track,
                                    extractor,
                                    embedding_cache,
                                    last_embedding_frame,
                                )
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break

            if max_frames is not None and iterations >= max_frames:
                break

        finished_at = perf_counter()
        for feed in feeds:
            started_at = feed.processing_started_at
            ended_at = feed.processing_finished_at or finished_at
            if started_at is not None and ended_at > started_at:
                feed.processing_fps = feed.frames_processed / (ended_at - started_at)
            source_fps = (
                f"{feed.source_fps:.2f}"
                if feed.source_fps is not None
                else "unknown"
            )
            speed_ratio = (
                feed.processing_fps / feed.source_fps
                if feed.source_fps is not None and feed.source_fps > 0
                else None
            )
            ratio_label = (
                f", {speed_ratio:.0%} of source rate"
                if speed_ratio is not None
                else ""
            )
            print(
                f"{feed.camera_id}: {feed.frames_processed} frames, "
                f"processing {feed.processing_fps:.2f} FPS vs source "
                f"{source_fps} FPS{ratio_label}, "
                f"{feed.tracker_updates} YOLO/ByteTrack updates"
            )

        return {
            feed.camera_id: feed.frames_processed
            for feed in feeds
        }
    finally:
        for capture in captures:
            capture.release()
        if display and window_created:
            cv2.destroyWindow(WINDOW_NAME)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Show two lockstep camera videos with YOLO, ByteTrack, and OSNet."
    )
    parser.add_argument(
        "--cam01",
        default="sample-videos/CAM_1.mp4",
        help="CAM_01 MP4 path",
    )
    parser.add_argument(
        "--cam02",
        default="sample-videos/CAM_2.mp4",
        help="CAM_02 MP4 path",
    )
    parser.add_argument("--model", default="yolo11n.pt", help="YOLO weights path")
    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=0.7,
        help="minimum cosine similarity for a likely match (-1 to 1)",
    )
    parser.add_argument(
        "--embedding-every",
        type=int,
        default=5,
        help="refresh candidate OSNet embeddings every N frames",
    )
    parser.add_argument(
        "--inference-every",
        type=int,
        default=3,
        help="run YOLO/ByteTrack every N source frames; boxes remain visible between updates",
    )
    parser.add_argument(
        "--inference-size",
        type=int,
        default=320,
        help="YOLO inference size (smaller values run faster)",
    )
    parser.add_argument(
        "--playback-fps",
        type=float,
        default=None,
        help="optional maximum lockstep playback rate; default runs as fast as processing allows",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="process frames without opening a display window",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="stop after this many paired frame iterations (useful for checks)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        counts = run_two_camera_demo(
            args.cam01,
            args.cam02,
            model_path=args.model,
            similarity_threshold=args.similarity_threshold,
            embedding_interval_frames=args.embedding_every,
            inference_interval_frames=args.inference_every,
            inference_size=args.inference_size,
            playback_fps=args.playback_fps,
            max_frames=args.max_frames,
            display=not args.headless,
        )
    except (FileNotFoundError, RuntimeError, ValueError, cv2.error) as error:
        parser.error(str(error))
    print(
        f"Finished lockstep demo: CAM_01={counts[CAMERA_ONE]} frames, "
        f"CAM_02={counts[CAMERA_TWO]} frames."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
