"""Bounded timestamp reorderer; timeout prevents an idle stream from blocking."""
from collections import deque
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class TimedFrame:
    camera_id: str
    frame_id: int
    source_time_s: float
    payload: object


class FrameSynchronizer:
    def __init__(self, camera_ids, max_queue=32, missing_timeout_s=1.0):
        ids=tuple(camera_ids)
        if not ids or len(ids)!=len(set(ids)) or max_queue<1 or missing_timeout_s<=0:
            raise ValueError('unique cameras and positive queue/timeout required')
        self.queues={camera:deque() for camera in ids}
        self.max_queue=max_queue
        self.timeout=missing_timeout_s
        self.last_frame={}
        self.last_emit=None

    def push(self, frame, arrival_time_s):
        if frame.camera_id not in self.queues or not isfinite(frame.source_time_s) or not isfinite(arrival_time_s):
            raise ValueError('unknown camera or invalid time')
        if frame.frame_id<0 or frame.source_time_s<0:
            raise ValueError('frame IDs and source time must be nonnegative')
        last=self.last_frame.get(frame.camera_id)
        if last and (frame.frame_id<=last[0] or frame.source_time_s<=last[1]):
            raise ValueError('frames must increase within each stream')
        if self.last_emit is not None and frame.source_time_s < self.last_emit:
            raise ValueError('late frame arrived after reorder window')
        queue=self.queues[frame.camera_id]
        if len(queue)>=self.max_queue:
            raise BufferError('camera queue is full; apply backpressure')
        queue.append((frame,arrival_time_s))
        self.last_frame[frame.camera_id]=(frame.frame_id,frame.source_time_s)

    def pop_ready(self, now_s, end_of_stream=()):
        if not isfinite(now_s): raise ValueError('now must be finite')
        active=[camera for camera in self.queues if camera not in end_of_stream]
        available=[q[0] for q in self.queues.values() if q]
        if not available: return None
        earliest=min(available,key=lambda pair:pair[0].source_time_s)
        all_have_data=all(self.queues[camera] for camera in active)
        if not all_have_data and now_s-earliest[1]<self.timeout:
            return None
        frame,_=self.queues[earliest[0].camera_id].popleft()
        self.last_emit=frame.source_time_s
        return frame
