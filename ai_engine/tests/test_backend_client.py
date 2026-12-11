import unittest
from unittest.mock import Mock, patch

import requests

from ai_engine.backend_client import (
    BackendClient,
    BackendConnectionError,
    BackendTimeoutError,
)
from ai_engine.observation import Observation


class BackendClientTests(unittest.TestCase):
    def setUp(self) -> None:
        self.observation = Observation(
            camera_id="CAM_01",
            local_track_id=5,
            bbox_xyxy=(120.0, 80.0, 260.0, 420.0),
            detector_confidence=0.94,
            frame_id=150,
            timestamp_utc="2026-12-01T09:30:00Z",
        )

    def test_posts_observation_to_configured_endpoint(self) -> None:
        response = Mock()
        response.json.return_value = {"status": "received"}
        client = BackendClient(base_url="http://localhost:9000/")

        with patch(
            "ai_engine.backend_client.requests.post", return_value=response
        ) as post:
            result = client.send_observation(self.observation)

        post.assert_called_once_with(
            "http://localhost:9000/api/observations",
            json=self.observation.to_dict(),
            timeout=5.0,
        )
        response.raise_for_status.assert_called_once_with()
        self.assertEqual(result, {"status": "received"})

    def test_uses_default_endpoint_and_timeout(self) -> None:
        response = Mock()
        response.json.return_value = {"ok": True}

        with patch(
            "ai_engine.backend_client.requests.post", return_value=response
        ) as post:
            BackendClient().send_observation(self.observation)

        post.assert_called_once_with(
            "http://127.0.0.1:8000/api/observations",
            json=self.observation.to_dict(),
            timeout=5.0,
        )

    def test_http_error_is_propagated(self) -> None:
        response = Mock()
        http_error = requests.HTTPError("backend returned an error")
        response.raise_for_status.side_effect = http_error

        with patch(
            "ai_engine.backend_client.requests.post", return_value=response
        ):
            with self.assertRaises(requests.HTTPError) as raised:
                BackendClient().send_observation(self.observation)

        self.assertIs(raised.exception, http_error)
        response.json.assert_not_called()

    def test_connection_error_has_clear_context(self) -> None:
        connection_error = requests.ConnectionError("connection refused")
        with patch(
            "ai_engine.backend_client.requests.post",
            side_effect=connection_error,
        ):
            with self.assertRaises(BackendConnectionError) as raised:
                BackendClient().send_observation(self.observation)

        self.assertIn("http://127.0.0.1:8000/api/observations", str(raised.exception))
        self.assertIs(raised.exception.__cause__, connection_error)

    def test_timeout_has_clear_context(self) -> None:
        timeout_error = requests.Timeout("request timed out")
        with patch(
            "ai_engine.backend_client.requests.post",
            side_effect=timeout_error,
        ):
            with self.assertRaises(BackendTimeoutError) as raised:
                BackendClient(timeout=2.5).send_observation(self.observation)

        self.assertIn("after 2.5 seconds", str(raised.exception))
        self.assertIs(raised.exception.__cause__, timeout_error)


if __name__ == "__main__":
    unittest.main()
