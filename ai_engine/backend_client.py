"""HTTP client for sending AI observations to the TrackVision backend."""

from typing import Any

import requests

from ai_engine.observation import Observation


class BackendClientError(RuntimeError):
    """Base exception for backend communication failures."""


class BackendConnectionError(BackendClientError):
    """Raised when the backend cannot be reached."""


class BackendTimeoutError(BackendClientError):
    """Raised when the backend request times out."""


class BackendClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        timeout: float = 5.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def send_observation(self, observation: Observation) -> Any:
        url = f"{self.base_url}/api/observations"
        try:
            response = requests.post(
                url,
                json=observation.to_dict(),
                timeout=self.timeout,
            )
        except requests.exceptions.Timeout as error:
            raise BackendTimeoutError(
                f"Timed out posting observation to {url} after "
                f"{self.timeout} seconds"
            ) from error
        except requests.exceptions.ConnectionError as error:
            raise BackendConnectionError(
                f"Could not connect to backend at {url}: {error}"
            ) from error

        response.raise_for_status()
        return response.json()
