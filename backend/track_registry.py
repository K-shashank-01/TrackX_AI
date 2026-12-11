"""Conservative backend-owned Global Track ID allocation."""

from dataclasses import dataclass


@dataclass
class RegisteredTrack:
    global_track_id: str
    camera_id: str
    local_track_id: int


class TrackRegistry:
    def __init__(self) -> None:
        self._by_local: dict[tuple[str, int], RegisteredTrack] = {}
        self._next_id = 1

    def get_or_create(self, camera_id: str, local_track_id: int) -> RegisteredTrack:
        key = (camera_id, local_track_id)
        if key not in self._by_local:
            self._by_local[key] = RegisteredTrack(
                global_track_id=f"PERSON_{self._next_id:04d}",
                camera_id=camera_id,
                local_track_id=local_track_id,
            )
            self._next_id += 1
        return self._by_local[key]

    def confirm_handoff(
        self, source_camera_id: str, source_local_track_id: int, target_camera_id: str, target_local_track_id: int
    ) -> RegisteredTrack:
        source = self.get_or_create(source_camera_id, source_local_track_id)
        target_key = (target_camera_id, target_local_track_id)
        self._by_local[target_key] = RegisteredTrack(
            global_track_id=source.global_track_id,
            camera_id=target_camera_id,
            local_track_id=target_local_track_id,
        )
        return self._by_local[target_key]


track_registry = TrackRegistry()
