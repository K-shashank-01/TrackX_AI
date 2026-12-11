"""Synthetic replay tests; no participant or floor data is real."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.main import app
from backend.replay import ReplayError, load_session


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)
        calibration = {"homography": [[0.1, 0, 0], [0, 0.1, 0], [0, 0, 1]],
                       "bounds_m": [0, 0, 10, 10],
                       "fit_points": [{"image_xy": [x, y], "floor_xy_m": [x / 10, y / 10]} for x, y in [(0, 0), (90, 0), (90, 90), (0, 90)]],
                       "held_out_points": [{"image_xy": [10, 20], "floor_xy_m": [1, 2]}]}
        self.manifest = {"schema_version": 1, "session_id": "synthetic", "identity_mode": "assisted",
                         "duration_ms": 5000, "observations_file": "observations.jsonl", "floorplan": {"bounds_m": [0, 0, 10, 10]},
                         "cameras": [{"camera_id": c, "video_url": "/video", "duration_ms": 4000,
                                      "offset_ms": offset, "image_size": [100, 100], "calibration": calibration}
                                     for c, offset in [("CAM_02", 0), ("CAM_03", 1000)]],
                         "participants": [{"id": "P001", "tracks": [{"camera_id": "CAM_02", "local_track_id": 1}, {"camera_id": "CAM_03", "local_track_id": 2}]}]}
        self.frames = [{"schema_version": 1, "camera_id": c, "frame_id": 0, "t_ms": t,
                        "image_size": [100, 100], "detections": [{"local_track_id": track, "bbox_xyxy": box, "confidence": 0.9}]}
                       for c, track, box, t in [("CAM_02", 1, [10, 10, 20, 20], 0), ("CAM_03", 2, [60, 10, 70, 20], 1000)]]
        self.write_input()

    def write_input(self):
        (self.path / "manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")
        (self.path / "observations.jsonl").write_text("\n".join(map(json.dumps, self.frames)), encoding="utf-8")

    def test_offsets_overlap_disagreement_and_seek(self):
        session = load_session(self.path / "manifest.json")
        self.assertEqual(session.snapshot()["participants"][0]["status"], "confirmed")
        result = session.command({"type": "seek", "t_ms": 1000})
        self.assertEqual(result["participants"][0]["status"], "uncertain")
        self.assertIsNone(result["participants"][0]["x_m"])
        self.assertEqual(session.command({"type": "reset"})["t_ms"], 0)
        with self.assertRaises(ReplayError):
            session.command({"type": "seek", "t_ms": -1})

    def test_all_camera_pairs_are_checked_for_overlap_disagreement(self):
        from copy import deepcopy
        camera = deepcopy(self.manifest["cameras"][0])
        camera["camera_id"] = "CAM_04"
        self.manifest["cameras"].append(camera)
        self.manifest["cameras"][1]["offset_ms"] = 0
        self.manifest["participants"][0]["tracks"].append({"camera_id": "CAM_04", "local_track_id": 3})
        self.frames = [dict(self.frames[0], camera_id=camera_id, t_ms=0,
                            detections=[{"local_track_id": track, "bbox_xyxy": [x, 10, x + 10, 20], "confidence": 0.9}])
                       for camera_id, track, x in [("CAM_02", 1, 20), ("CAM_03", 2, 16), ("CAM_04", 3, 24)]]
        self.write_input()
        participant = load_session(self.path / "manifest.json").snapshot()["participants"][0]
        self.assertEqual(participant["status"], "uncertain")
        self.assertIsNone(participant["x_m"])

    def test_server_clock_pause_and_end(self):
        session = load_session(self.path / "manifest.json")
        now = [10.0]
        session.clock = lambda: now[0]
        session.command({"type": "play"})
        now[0] += 1
        self.assertEqual(session.command({"type": "pause"})["t_ms"], 1000)
        now[0] += 2
        self.assertEqual(session.snapshot()["t_ms"], 1000)
        session.command({"type": "play"})
        now[0] += 9
        self.assertEqual(session.snapshot()["t_ms"], 5000)
        self.assertFalse(session.playing)

    def test_timeline_revision_signals_seek_and_reset_to_reconnecting_clients(self):
        session = load_session(self.path / "manifest.json")
        self.assertEqual(session.snapshot()["timeline_revision"], 0)
        self.assertEqual(session.command({"type": "play"})["timeline_revision"], 0)
        self.assertEqual(session.command({"type": "seek", "t_ms": 1000})["timeline_revision"], 1)
        self.assertEqual(session.snapshot()["timeline_revision"], 1)
        self.assertEqual(session.command({"type": "reset"})["timeline_revision"], 2)
        with self.assertRaises(ReplayError):
            session.command({"type": "seek", "t_ms": -1})
        self.assertEqual(session.snapshot()["timeline_revision"], 2)

    def test_lost_state_retains_only_last_confirmed_position_and_seek_rebuilds(self):
        session = load_session(self.path / "manifest.json")
        lost = session.command({"type": "seek", "t_ms": 3000})["participants"][0]
        self.assertEqual(lost["status"], "lost")
        self.assertAlmostEqual(lost["x_m"], 6.5)
        self.assertEqual(lost["last_seen_ms"], 1000)
        uncertain = session.command({"type": "seek", "t_ms": 1000})["participants"][0]
        self.assertEqual(uncertain["status"], "uncertain")
        self.assertIsNone(uncertain["x_m"])
        initial = session.command({"type": "reset"})["participants"][0]
        self.assertEqual(initial["last_seen_ms"], 0)

    def test_smoothing_is_deterministic_and_clears_after_gap(self):
        self.manifest["participants"][0]["tracks"] = [{"camera_id": "CAM_02", "local_track_id": 1}]
        self.manifest["smoothing_samples"] = 2
        self.frames = [dict(self.frames[0], frame_id=frame, t_ms=t,
                            detections=[{"local_track_id": 1, "bbox_xyxy": [x, 10, x + 10, 20], "confidence": 0.9}])
                       for frame, t, x in [(0, 0, 10), (1, 500, 20), (2, 2000, 30)]]
        self.write_input()
        session = load_session(self.path / "manifest.json")
        state = session.command({"type": "seek", "t_ms": 500})["participants"][0]
        self.assertAlmostEqual(state["x_m"], 2.0)
        self.assertAlmostEqual(session.command({"type": "seek", "t_ms": 2000})["participants"][0]["x_m"], 3.5)
        self.assertAlmostEqual(session.command({"type": "seek", "t_ms": 500})["participants"][0]["x_m"], 2.0)

    def test_rejects_malformed_box(self):
        self.frames[0]["detections"][0]["bbox_xyxy"] = [0, 0, 101, 20]
        self.write_input()
        with self.assertRaises(ReplayError):
            load_session(self.path / "manifest.json")

    def test_rejects_duplicate_tracks_and_invalid_overlap_threshold(self):
        self.frames[0]["detections"].append(dict(self.frames[0]["detections"][0]))
        self.write_input()
        with self.assertRaises(ReplayError):
            load_session(self.path / "manifest.json")
        self.frames[0]["detections"].pop()
        self.manifest["overlap_tolerance_m"] = -1
        self.write_input()
        with self.assertRaises(ReplayError):
            load_session(self.path / "manifest.json")

    def test_routes_and_socket_reconnect(self):
        with patch.dict("os.environ", {"TRACKVISION_REPLAY_MANIFEST": str(self.path / "manifest.json")}):
            with TestClient(app) as client:
                self.assertEqual(client.get("/health").json()["status"], "ready")
                self.assertEqual(client.get("/manifest").json()["session_id"], "synthetic")
                with client.websocket_connect("/ws/replay") as socket:
                    self.assertEqual(socket.receive_json()["t_ms"], 0)
                    socket.send_json({"type": "seek", "t_ms": 1000})
                    self.assertEqual(socket.receive_json()["t_ms"], 1000)
                    socket.send_json({"type": "bogus"})
                    self.assertEqual(socket.receive_json()["type"], "error")
                with client.websocket_connect("/ws/replay") as socket:
                    self.assertEqual(socket.receive_json()["t_ms"], 1000)

    def test_two_websocket_clients_observe_shared_seek_and_reset(self):
        with patch.dict("os.environ", {"TRACKVISION_REPLAY_MANIFEST": str(self.path / "manifest.json")}):
            with TestClient(app) as client:
                with client.websocket_connect("/ws/replay") as first, client.websocket_connect("/ws/replay") as second:
                    first.receive_json()
                    second.receive_json()
                    first.send_json({"type": "seek", "t_ms": 1000})
                    self.assertEqual(first.receive_json()["timeline_revision"], 1)
                    update = second.receive_json()
                    self.assertEqual((update["t_ms"], update["timeline_revision"]), (1000, 1))
                    second.send_json({"type": "reset"})
                    self.assertEqual(second.receive_json()["timeline_revision"], 2)
                    for _ in range(10):
                        update = first.receive_json()
                        if update["timeline_revision"] >= 2:
                            break
                    self.assertEqual((update["t_ms"], update["timeline_revision"]), (0, 2))

    def test_private_video_paths_and_ranges_for_five_cameras(self):
        for i, camera in enumerate(self.manifest["cameras"], 1):
            camera["video_file"] = f"camera{i}.mp4"
        for i in range(3, 6):
            self.manifest["cameras"].append({"camera_id": f"CAM_0{i+1}", "video_file": f"camera{i}.mp4",
                                            "duration_ms": 4000, "offset_ms": 0, "image_size": [100, 100]})
        for i in range(1, 5):
            (self.path / f"camera{i}.mp4").write_bytes(b"synthetic-video-bytes")
        self.write_input()
        with patch.dict("os.environ", {"TRACKVISION_REPLAY_MANIFEST": str(self.path / "manifest.json")}):
            with TestClient(app) as client:
                cameras = client.get("/manifest").json()["cameras"]
                self.assertEqual(len(cameras), 5)
                self.assertTrue(all("video_file" not in camera for camera in cameras))
                self.assertEqual(cameras[0]["video_url"], "/replay/videos/CAM_02")
                response = client.get(cameras[0]["video_url"], headers={"Range": "bytes=0-8"})
                self.assertEqual(response.status_code, 206)
                self.assertEqual(response.content, b"synthetic")
                self.assertEqual(response.headers["content-type"], "video/mp4")
                self.assertEqual(client.get("/replay/videos/CAM_06").status_code, 404)
                self.assertEqual(client.get("/replay/videos/UNKNOWN").status_code, 404)
                self.assertEqual(client.get("/health").json()["status"], "ready")


if __name__ == "__main__":
    unittest.main()
