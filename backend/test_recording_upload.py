import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.main import app


VALID_MP4_HEADER = b"\x00\x00\x00\x18ftypisom\x00\x00\x00\x00"


class RecordingUploadTests(unittest.TestCase):
    def test_upload_makes_recording_available_in_manifest_and_video_route(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("backend.main.RECORDINGS_DIR", Path(directory)):
                with TestClient(app) as client:
                    response = client.put(
                        "/api/recordings/CAM_05",
                        content=VALID_MP4_HEADER,
                        headers={"content-type": "video/mp4"},
                    )

                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.json()["camera_id"], "CAM_05")
                    self.assertEqual(response.json()["size_bytes"], len(VALID_MP4_HEADER))
                    manifest = client.get("/api/recordings/manifest").json()
                    self.assertTrue(manifest["recordings"][4]["available"])
                    self.assertEqual(
                        client.get("/api/recordings/CAM_05").content,
                        VALID_MP4_HEADER,
                    )

    def test_upload_rejects_unknown_camera_and_non_mp4_content(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("backend.main.RECORDINGS_DIR", Path(directory)):
                with TestClient(app) as client:
                    unknown_camera = client.put(
                        "/api/recordings/CAM_06",
                        content=VALID_MP4_HEADER,
                        headers={"content-type": "video/mp4"},
                    )
                    invalid_video = client.put(
                        "/api/recordings/CAM_01",
                        content=b"not an mp4 file",
                        headers={"content-type": "video/mp4"},
                    )

                    self.assertEqual(unknown_camera.status_code, 404)
                    self.assertEqual(invalid_video.status_code, 415)
                    self.assertEqual(list(Path(directory).iterdir()), [])

    def test_upload_enforces_size_limit_and_cleans_temporary_file(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("backend.main.RECORDINGS_DIR", Path(directory)):
                with patch("backend.main.MAX_RECORDING_BYTES", 8):
                    with TestClient(app) as client:
                        response = client.put(
                            "/api/recordings/CAM_01",
                            content=VALID_MP4_HEADER,
                            headers={"content-type": "video/mp4"},
                        )

                    self.assertEqual(response.status_code, 413)
                    self.assertEqual(list(Path(directory).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
