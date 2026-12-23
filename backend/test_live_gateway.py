import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import live_gateway as gateway
from streaming.run_mediamtx import render


class GatewayTests(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(gateway.router)
        self.dashboard = TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 5000))
        origin = "https://192.168.1.2:8443"
        self.phone = TestClient(gateway.phone, base_url=origin)
        self.slots = {camera: gateway.Slot() for camera in gateway.CAMERAS}
        self.enterContext(patch.object(gateway, "_slots", self.slots))
        self.enterContext(patch.object(gateway, "_origin", origin))
        self.enterContext(patch.object(gateway, "enabled", return_value=True))
        self.info = {"camera": "CAM_02", "name": "Corridor"}

    def invite(self):
        result = self.dashboard.post("/api/live/pair", json=self.info)
        self.assertEqual(result.status_code, 200, result.text)
        return {"code": result.json()["url"].split("#")[1]}

    def test_invitation_expiry_replacement_and_replay(self):
        original = self.invite()
        self.slots["CAM_02"].code_until = 0
        self.assertEqual(self.phone.post("/pair", json=original).status_code, 401)
        replaced = self.invite()
        valid = self.invite()
        self.assertEqual(self.phone.post("/pair", json=replaced).status_code, 401)
        self.assertEqual(self.phone.post("/pair", json=valid).json()["camera"], "CAM_02")
        self.assertEqual(self.phone.post("/pair", json=valid).status_code, 401)

    def test_desktop_isolation(self):
        for headers in ({"Origin": "http://example.org"}, {"Host": "example.org:8000"}):
            result = self.dashboard.post("/api/live/pair", json=self.info, headers=headers)
            self.assertEqual(result.status_code, 403)
        remote = TestClient(self.dashboard.app, base_url="http://127.0.0.1:8000")
        self.assertEqual(remote.post("/api/live/pair", json=self.info).status_code, 403)
        self.assertEqual(self.phone.get("/api/live/config").status_code, 404)
        self.assertEqual(self.phone.get("/", headers={"Host": "example.org"}).status_code, 403)
        self.assertEqual(self.phone.post("/pair", content=b"x" * 513).status_code, 413)
        self.assertEqual(self.phone.post("/whip", content="sdp",
                                       headers={"Content-Type": "application/sdp"}).status_code, 401)

    @patch.object(gateway, "_upstream")
    def test_whip_is_scoped_and_revoke_terminates(self, upstream):
        token = self.phone.post("/pair", json=self.invite()).json()["token"]
        headers = {"Authorization": "Bearer " + token, "Content-Type": "application/sdp"}
        location = "/CAM_02/whip/" + "a" * 36
        upstream.return_value = SimpleNamespace(status_code=201, headers={"location": location}, content=b"sdp")
        result = self.phone.post("/whip?camera=CAM_03", headers=headers, content="offer")
        self.assertEqual(result.status_code, 201, result.text)
        upstream.assert_called_once_with("POST", "/CAM_02/whip", b"offer")
        self.assertEqual(result.headers["location"], "/whip")
        upstream.return_value = SimpleNamespace(status_code=204)
        self.assertEqual(self.dashboard.post("/api/live/revoke", json=self.info).status_code, 200)
        upstream.assert_called_with("DELETE", location)
        self.assertEqual(self.phone.post("/whip", headers=headers, content="offer").status_code, 401)

    @patch.object(gateway, "_upstream")
    def test_expiry_retries_disconnect(self, upstream):
        self.phone.post("/pair", json=self.invite())
        slot = self.slots["CAM_02"]
        slot.until = 0
        slot.location = "/CAM_02/whip/session"
        upstream.return_value = SimpleNamespace(status_code=503)
        with self.assertLogs(gateway.LOG, "WARNING"):
            gateway._expire()
        self.assertFalse(slot.token)
        self.assertTrue(slot.location)
        upstream.return_value = SimpleNamespace(status_code=404)
        gateway._expire()
        self.assertFalse(slot.location)

    def test_config(self):
        env = dict(TRACKX_LAN_IP="192.168.1.2", TRACKX_PUBLISH_PASSWORD="a"*32, TRACKX_READ_PASSWORD="b"*32)
        config = render(env)
        self.assertIn("192.168.1.2:8189", config)
        self.assertIn("moq: false", config)
        self.assertIn("~^CAM_0[123]$", config)
        self.assertNotIn("${", config)
        with self.assertRaises(ValueError):
            render(dict(env, TRACKX_LAN_IP="0.0.0.0"))
        with self.assertRaises(ValueError):
            render(dict(env, TRACKX_READ_PASSWORD="b"*32+"\n"))
