from functools import partial
import threading
import unittest
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from backend import live_api
from backend.live_source import LiveSource
from backend.main import app
from backend.playback import PlaybackController
from backend.identity.target_manager import TargetManager
from backend.test_playback_pipeline import FakeTracker, FakeExtractor


class CaptureTests(unittest.TestCase):
    def test_latest_only_age_and_freeze(self):
        now = [0.]
        source = LiveSource({"a": "test"}, clock=lambda: now[0])
        image = np.zeros((64, 64, 3), np.uint8)
        for i in range(100):
            source._offer("a", image, i, i == 0)
        self.assertEqual(source.current("a").pts, 99)
        self.assertEqual(source.status()["a"]["dropped"], 99)
        now[0] = .3
        self.assertEqual(source._ready(.3), [])
        self.assertIsNone(source.current("a"))
        now[0] = 4
        source._offer("a", image, 101, False)
        self.assertEqual(source.status()["a"]["state"], "frozen")
        self.assertEqual(source._ready(4), [])
        now[0] = 6
        self.assertEqual(source.status()["a"]["state"], "stalled")

    def test_reconnect_does_not_block_other_cameras(self):
        done = threading.Event()
        consumed = threading.Event()
        image = np.zeros((64, 64, 3), np.uint8)
        def reader(name):
            yield 0., image
            if name == "a" and not consumed.is_set():
                consumed.wait(2)
            else:
                done.wait(2)
        source = LiveSource({k:k for k in "abc"}, reader=reader, window=.1)
        timeout = threading.Timer(5, done.set)
        timeout.start()
        try:
            batches = source.batches(done)
            seen = {}
            for _ in range(2):
                batch = next(batches)
                self.assertEqual(len(batch), len({item.camera for item in batch}))
                seen.update({item.camera:item.epoch for item in batch})
                consumed.set()
            self.assertEqual(seen, {"a":2, "b":1, "c":1})
        finally:
            timeout.cancel()
            done.set()
            source.close()
        self.assertFalse(any(t.is_alive() for t in source.workers))

    def test_local_controls_and_isolation(self):
        client = TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 12345))
        controller = PlaybackController(TargetManager(), lambda *a: FakeTracker(), FakeExtractor)
        with (
            patch.object(controller, "start_live", partial(controller.start_live, device="cpu")),
            patch.object(live_api, "playback", controller),
            patch.object(live_api, "_source", None),
            patch.object(live_api.gateway, "enabled", return_value=False) as enabled,
            patch.object(live_api.gateway, "rtsp_url", side_effect=lambda c: c),
            patch.object(live_api, "LiveSource", side_effect=lambda urls: LiveSource(urls, reader=lambda _: iter(()))),
        ):
            self.assertEqual(client.post("/api/live/start", json={}).status_code, 503)
            enabled.return_value = True
            for invalid in (0, 4, True, 2.5, "2"):
                self.assertEqual(client.post("/api/live/start", json={"camera_count":invalid}).status_code, 422)
            self.assertEqual(client.get("/api/playback", headers={"Host":"untrusted.example"}).status_code, 403)
            self.assertEqual(client.post("/api/live/start", json={}, headers={"Origin":"https://example.org"}).status_code, 403)
            try:
                self.assertEqual(client.post("/api/live/start", json={}).status_code, 200)
                self.assertEqual(controller.camera_ids, ("CAM_01", "CAM_02"))
                self.assertEqual(controller.snapshot()["camera_count"], 2)
                self.assertEqual(set(client.get("/api/live/status").json()["cameras"]), {"CAM_01","CAM_02"})
                self.assertEqual(client.get("/api/live/frame/CAM_03").status_code, 404)
                self.assertEqual(client.post("/api/live/start", json={}).status_code, 409)
                self.assertTrue(client.get("/api/live/status").json()["active"])
                self.assertFalse(client.get("/api/live/calibration").json()["loaded"])
                self.assertEqual(client.get("/api/live/frame/CAM_01").status_code, 404)
            finally:
                controller.stop()
                if controller.thread:
                    controller.thread.join(5)
            self.assertFalse(client.get("/api/live/status").json()["active"])
