import unittest

from fastapi.testclient import TestClient

from backend.main import app


class CameraConfigurationTests(unittest.TestCase):
    def test_dashboard_api_lists_all_five_camera_slots(self):
        with TestClient(app) as client:
            response = client.get("/api/cameras")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["count"], 5)
        self.assertEqual(
            [camera["camera_id"] for camera in payload["cameras"]],
            [f"CAM_0{number}" for number in range(1, 6)],
        )


if __name__ == "__main__":
    unittest.main()
