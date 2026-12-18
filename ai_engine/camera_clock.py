"""Camera clock conversion with explicit unknown and bounded timing states."""
from dataclasses import dataclass
from enum import Enum
from math import isfinite


class SyncStatus(str, Enum):
    VERIFIED = 'VERIFIED'
    BOUNDED_UNCERTAINTY = 'BOUNDED_UNCERTAINTY'
    UNKNOWN = 'UNKNOWN'


@dataclass(frozen=True)
class CameraClock:
    camera_id: str
    reference_camera: str
    status: SyncStatus
    offset_s: float | None = None
    rate: float | None = None
    uncertainty_s: float | None = None
    evidence: str | None = None

    def __post_init__(self):
        if not self.camera_id or not self.reference_camera:
            raise ValueError('camera and reference are required')
        if not isinstance(self.status, SyncStatus):
            raise ValueError('invalid synchronization status')
        if self.status == SyncStatus.UNKNOWN:
            if any(x is not None for x in (self.offset_s, self.rate, self.uncertainty_s)):
                raise ValueError('unknown clock must not assume timing parameters')
        else:
            if any(x is None or not isfinite(x) for x in (self.offset_s, self.rate, self.uncertainty_s)):
                raise ValueError('known clocks require finite offset, rate and uncertainty')
            if self.rate <= 0 or self.uncertainty_s < 0 or not self.evidence:
                raise ValueError('known clocks require positive rate, nonnegative uncertainty and evidence')

    def to_global(self, camera_time_s):
        if not isfinite(camera_time_s) or camera_time_s < 0:
            raise ValueError('camera time must be finite and nonnegative')
        if self.status == SyncStatus.UNKNOWN:
            return None
        return self.rate * camera_time_s + self.offset_s, self.uncertainty_s


def temporal_relation(left, right):
    """Return compatible/incompatible/unknown; unknown cannot prove simultaneity."""
    if left is None or right is None:
        return 'unknown'
    t1, uncertainty1 = left
    t2, uncertainty2 = right
    return 'compatible' if abs(t1 - t2) <= uncertainty1 + uncertainty2 else 'incompatible'
