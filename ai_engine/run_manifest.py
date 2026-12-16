"""Validate recording metadata without assuming FPS implies synchronization."""
from dataclasses import dataclass
from math import isfinite
from pathlib import Path


@dataclass(frozen=True)
class RecordedStream:
    """drift_s is the correction added at the end of source_duration_s."""
    camera_id: str
    path: str
    stream_session_id: str
    timestamp_source: str
    offset_s: float | None = None
    offset_evidence: str | None = None
    drift_s: float | None = None
    drift_evidence: str | None = None
    constant_fps_verified: bool = False
    source_duration_s: float | None = None

    def __post_init__(self):
        if not self.camera_id or not self.stream_session_id or not Path(self.path).is_file():
            raise ValueError('camera ID, stream session and existing recording are required')
        if self.timestamp_source not in ('pts','frame_index'):
            raise ValueError('timestamp_source must be pts or frame_index')
        if self.timestamp_source=='frame_index' and not self.constant_fps_verified:
            raise ValueError('frame-index timestamps require verified constant frame rate')
        for value,evidence in ((self.offset_s,self.offset_evidence),(self.drift_s,self.drift_evidence)):
            if value is not None and (not isfinite(value) or not evidence):
                raise ValueError('timing estimates require finite values and evidence')
            if value is None and evidence:
                raise ValueError('timing evidence requires an estimate')
        if self.source_duration_s is not None and (not isfinite(self.source_duration_s) or self.source_duration_s<=0):
            raise ValueError('source duration must be finite and positive')
        if self.drift_s not in (None, 0) and self.source_duration_s is None:
            raise ValueError('nonzero drift correction requires a measured source duration')

    def aligned_time(self, source_time_s):
        if not isfinite(source_time_s) or source_time_s < 0:
            raise ValueError('source time must be finite and nonnegative')
        if self.offset_s is None or self.drift_s is None:
            return None
        if self.source_duration_s is not None and source_time_s > self.source_duration_s:
            raise ValueError('source time exceeds measured duration')
        correction = self.drift_s*source_time_s/self.source_duration_s if self.drift_s else 0.0
        return source_time_s+self.offset_s+correction


@dataclass(frozen=True)
class RunManifest:
    run_id: str
    streams: tuple[RecordedStream,...]

    def __post_init__(self):
        if not self.run_id or not self.streams:
            raise ValueError('run ID and recording streams are required')
        cameras=[stream.camera_id for stream in self.streams]
        if len(cameras)!=len(set(cameras)):
            raise ValueError('each camera must appear only once in a run')

    @property
    def alignment_verified(self):
        return all(s.offset_s is not None and s.drift_s is not None and abs(s.drift_s)<=.05 for s in self.streams)
