import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from ai_engine.two_camera_demo import (
    CAMERA_ONE,
    CAMERA_TWO,
    FOOTER_HEIGHT,
    HEADER_HEIGHT,
    PANEL_WIDTH,
    PANEL_HEIGHT,
    WINDOW_NAME,
    COLOR_MATCHED,
    COLOR_SELECTED,
    COLOR_TRACK,
    CameraFeed,
    _draw_dashboard,
    _select_from_dashboard_click,
    _update_embedding_cache,
    draw_camera_panel,
    run_two_camera_demo,
)
from ai_engine.cross_camera_matcher import MatchResult
from ai_engine.local_tracker import Track


class TwoCameraDemoTests(unittest.TestCase):
    def setUp(self) -> None:
        self.track = Track(4, (10.0, 10.0, 30.0, 30.0), 0.95)
        self.frame = np.zeros((100, 100, 3), dtype=np.uint8)

    def test_selected_and_matched_tracks_have_required_box_colors(self) -> None:
        camera_one, one_offset = draw_camera_panel(
            self.frame,
            [self.track],
            "CAM_01",
            selected_track_id=4,
            global_id="PERSON_001",
        )
        camera_two, two_offset = draw_camera_panel(
            self.frame,
            [self.track],
            "CAM_02",
            matched_track_id=4,
            global_id="PERSON_001",
        )

        np.testing.assert_array_equal(
            camera_one[one_offset[1] + 10, one_offset[0] + 20],
            COLOR_SELECTED,
        )
        np.testing.assert_array_equal(
            camera_two[two_offset[1] + 10, two_offset[0] + 20],
            COLOR_MATCHED,
        )

    def test_only_clicks_inside_cam01_video_panel_select_tracks(self) -> None:
        _, display_offset = draw_camera_panel(
            self.frame,
            [self.track],
            "CAM_01",
        )
        selected = _select_from_dashboard_click(
            display_offset[0] + 20,
            38 + display_offset[1] + 20,
            self.frame,
            [self.track],
            display_offset,
        )
        other_camera = _select_from_dashboard_click(
            640,
            38 + 20,
            self.frame,
            [self.track],
            display_offset,
        )
        header = _select_from_dashboard_click(
            20,
            20,
            self.frame,
            [self.track],
            display_offset,
        )

        self.assertIs(selected, self.track)
        self.assertIsNone(other_camera)
        self.assertIsNone(header)

    def test_clicking_cam01_selects_and_renders_the_cam02_match(self) -> None:
        camera_one_track = Track(4, (10.0, 10.0, 30.0, 30.0), 0.95)
        camera_two_track = Track(9, (10.0, 10.0, 30.0, 30.0), 0.94)
        captures = [Mock(), Mock()]
        for capture in captures:
            capture.isOpened.return_value = True
            capture.get.return_value = 30.0
            capture.read.side_effect = [
                (True, self.frame.copy()),
                (True, self.frame.copy()),
                (False, None),
            ]

        camera_one_tracker = Mock()
        camera_one_tracker.track.return_value = [camera_one_track]
        camera_two_tracker = Mock()
        camera_two_tracker.track.return_value = [camera_two_track]
        extractor = Mock()
        extractor.extract.return_value = np.asarray([1.0, 0.0], dtype=np.float32)
        mouse_callbacks = []
        dashboards = []
        key_calls = 0
        _, panel_offset = draw_camera_panel(self.frame, [camera_one_track], "CAM_01")
        click_x = panel_offset[0] + 20
        click_y = HEADER_HEIGHT + panel_offset[1] + 20

        def wait_key(_delay: int) -> int:
            nonlocal key_calls
            self.assertGreaterEqual(_delay, 1)
            key_calls += 1
            if key_calls == 1:
                mouse_callbacks[0](cv2.EVENT_LBUTTONDOWN, click_x, click_y, 0, None)
                return -1
            return ord("q")

        def register_mouse_callback(name: str, callback: object) -> None:
            self.assertEqual(name, WINDOW_NAME)
            mouse_callbacks.append(callback)

        def capture_dashboard(name: str, image: np.ndarray) -> None:
            self.assertEqual(name, WINDOW_NAME)
            dashboards.append(image.copy())

        with (
            patch(
                "ai_engine.two_camera_demo.cv2.VideoCapture",
                side_effect=captures,
            ),
            patch(
                "ai_engine.two_camera_demo.LocalTracker",
                side_effect=[camera_one_tracker, camera_two_tracker],
            ),
            patch(
                "ai_engine.two_camera_demo.AppearanceExtractor",
                return_value=extractor,
            ),
            patch("ai_engine.two_camera_demo.cv2.namedWindow"),
            patch(
                "ai_engine.two_camera_demo.cv2.setMouseCallback",
                side_effect=register_mouse_callback,
            ),
            patch(
                "ai_engine.two_camera_demo.cv2.imshow",
                side_effect=capture_dashboard,
            ),
            patch("ai_engine.two_camera_demo.cv2.waitKey", side_effect=wait_key),
            patch(
                "ai_engine.two_camera_demo.cv2.getWindowProperty",
                return_value=1.0,
            ),
            patch("ai_engine.two_camera_demo.cv2.destroyWindow"),
        ):
            counts = run_two_camera_demo("cam01.mp4", "cam02.mp4")

        self.assertEqual(counts, {"CAM_01": 2, "CAM_02": 2})
        self.assertEqual(len(dashboards), 2)
        dashboard = dashboards[1]
        selected_pixel = dashboard[
            HEADER_HEIGHT + panel_offset[1] + 10,
            panel_offset[0] + 20,
        ]
        matched_pixel = dashboard[
            HEADER_HEIGHT + panel_offset[1] + 10,
            PANEL_WIDTH + panel_offset[0] + 20,
        ]
        self.assertEqual(
            selected_pixel.tolist(),
            list(COLOR_SELECTED),
        )
        self.assertEqual(
            matched_pixel.tolist(),
            list(COLOR_MATCHED),
        )
        self.assertEqual(extractor.extract.call_count, 2)
        self.assertEqual(camera_one_tracker.track.call_count, 1)
        self.assertEqual(camera_two_tracker.track.call_count, 1)
        self.assertEqual(
            camera_one_tracker.track.call_args.kwargs["inference_size"],
            320,
        )

    def test_dashboard_keeps_last_seen_cam01_selection_visible_after_video_ends(self) -> None:
        selected = Track(4, (10.0, 10.0, 30.0, 30.0), 0.95)
        matched = Track(9, (10.0, 10.0, 30.0, 30.0), 0.94)
        camera_one = CameraFeed(
            CAMERA_ONE,
            Path("cam01.mp4"),
            Mock(),
            Mock(),
            30.0,
            frames_processed=50,
            ended=True,
            frame=self.frame,
            tracks=[],
        )
        camera_two = CameraFeed(
            CAMERA_TWO,
            Path("cam02.mp4"),
            Mock(),
            Mock(),
            30.0,
            frames_processed=20,
            frame=self.frame,
            tracks=[matched],
        )

        dashboard = _draw_dashboard(
            camera_one,
            camera_two,
            selected_track_id=selected.local_track_id,
            selected_snapshot=(self.frame, selected, 12),
            matched_track_id=matched.local_track_id,
            global_id="PERSON_001",
            match_result=MatchResult(9, 0.82, "MATCH", 9),
            status="LIKELY APPEARANCE MATCH",
            similarity_threshold=0.7,
        )

        self.assertEqual(
            dashboard[
                HEADER_HEIGHT + camera_one.display_offset[1] + 10,
                camera_one.display_offset[0] + 20,
            ].tolist(),
            list(COLOR_SELECTED),
        )
        self.assertEqual(
            dashboard[
                HEADER_HEIGHT + camera_two.display_offset[1] + 10,
                PANEL_WIDTH + camera_two.display_offset[0] + 20,
            ].tolist(),
            list(COLOR_MATCHED),
        )
        self.assertEqual(
            dashboard.shape,
            (HEADER_HEIGHT + PANEL_HEIGHT + FOOTER_HEIGHT, PANEL_WIDTH * 2, 3),
        )
        np.testing.assert_array_equal(camera_one.frame, self.frame)

    def test_disappeared_cam02_tracks_do_not_keep_stale_embeddings(self) -> None:
        camera_two = CameraFeed(
            CAMERA_TWO,
            Path("cam02.mp4"),
            Mock(),
            Mock(),
            30.0,
            frame_id=20,
            frame=self.frame,
            tracks=[],
        )
        key = (CAMERA_TWO, 9)
        cache = {key: np.asarray([1.0, 0.0], dtype=np.float32)}
        last_frame = {key: 5}

        _update_embedding_cache(
            camera_two,
            Mock(),
            cache,
            last_frame,
            selected_track_id=None,
            sample_interval_frames=15,
            confidence_threshold=0.6,
        )

        self.assertNotIn(key, cache)
        self.assertNotIn(key, last_frame)

    def test_unmatched_best_candidate_stays_yellow_and_is_reported(self) -> None:
        candidate = Track(9, (10.0, 10.0, 30.0, 30.0), 0.95)
        camera_one = CameraFeed(
            CAMERA_ONE,
            Path("cam01.mp4"),
            Mock(),
            Mock(),
            30.0,
            frame=self.frame,
            tracks=[self.track],
        )
        camera_two = CameraFeed(
            CAMERA_TWO,
            Path("cam02.mp4"),
            Mock(),
            Mock(),
            30.0,
            frame=self.frame,
            tracks=[candidate],
        )
        rendered_text = []
        original_put_text = cv2.putText

        def capture_text(image, text, *args, **kwargs):
            rendered_text.append(text)
            return original_put_text(image, text, *args, **kwargs)

        with patch(
            "ai_engine.two_camera_demo.cv2.putText",
            side_effect=capture_text,
        ):
            dashboard = _draw_dashboard(
                camera_one,
                camera_two,
                selected_track_id=self.track.local_track_id,
                matched_track_id=None,
                global_id="PERSON_001",
                match_result=MatchResult(None, 0.69, "NO MATCH", 9),
                status="No candidate met the threshold",
                similarity_threshold=0.7,
            )

        candidate_pixel = dashboard[
            HEADER_HEIGHT + camera_two.display_offset[1] + 10,
            PANEL_WIDTH + camera_two.display_offset[0] + 20,
        ]
        self.assertEqual(candidate_pixel.tolist(), list(COLOR_TRACK))
        self.assertTrue(
            any("CAM_02 best candidate local ID: 9" in text for text in rendered_text)
        )
        self.assertTrue(
            any(
                "NO MATCH" in text
                and "cosine: 0.690" in text
                and "threshold: 0.70" in text
                for text in rendered_text
            )
        )
        self.assertEqual(COLOR_TRACK, (0, 255, 255))
        self.assertEqual(COLOR_SELECTED, (0, 255, 0))
        self.assertEqual(COLOR_MATCHED, (255, 255, 0))

    def test_failed_cam02_embedding_refresh_discards_the_old_feature(self) -> None:
        camera_two = CameraFeed(
            CAMERA_TWO,
            Path("cam02.mp4"),
            Mock(),
            Mock(),
            30.0,
            frame_id=20,
            frame=self.frame,
            tracks=[Track(9, (10.0, 10.0, 30.0, 30.0), 0.95)],
        )
        extractor = Mock()
        extractor.extract.return_value = None
        key = (CAMERA_TWO, 9)
        cache = {key: np.asarray([1.0, 0.0], dtype=np.float32)}
        last_frame = {key: 5}

        _update_embedding_cache(
            camera_two,
            extractor,
            cache,
            last_frame,
            selected_track_id=None,
            sample_interval_frames=15,
            confidence_threshold=0.6,
        )

        self.assertNotIn(key, cache)
        self.assertNotIn(key, last_frame)


if __name__ == "__main__":
    unittest.main()
