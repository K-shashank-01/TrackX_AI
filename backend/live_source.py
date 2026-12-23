"""Concurrent RTSP capture. Only this module knows how to open a stream."""
from collections import deque
from dataclasses import dataclass, field
from threading import Condition, Event, Thread
from time import monotonic

import numpy as np


@dataclass(frozen=True)
class Frame:
    camera: str
    image: np.ndarray
    timestamp: float  # laptop monotonic time relative to session start
    sequence: int
    epoch: int
    pts: float | None  # stream-relative seconds, never a common clock


@dataclass
class Slot:
    latest: Frame | None = None
    consumed: int = 0
    sequence: int = 0
    epoch: int = 0
    dropped: int = 0
    state: str = "connecting"
    next_due: float = 0
    changed: float = 0
    sample: np.ndarray | None = None
    processed: deque = field(default_factory=lambda: deque(maxlen=120))


def decode(url):
    import av
    # Bound blocking I/O, including when a publisher disappears mid-stream.
    with av.open(url, options={"rtsp_transport": "tcp", "fflags": "nobuffer"},
                 timeout=(4.0, 2.0)) as container:
        stream = container.streams.video[0]
        for frame in container.decode(stream):
            if frame.width * frame.height > 1920 * 1080:
                raise ValueError("Live input exceeds 1080p")
            yield frame.time, frame.to_ndarray(format="bgr24")


class LiveSource:
    def __init__(self, urls, reader=decode, fps=10, window=.012, max_age=.25, clock=monotonic):
        self.urls = dict(urls)
        if not urls or not 0 < fps <= 60 or not 0 <= window < max_age:
            raise ValueError("Invalid live source settings")
        self.reader, self.clock = reader, clock
        self.interval, self.window, self.max_age = 1 / fps, window, max_age
        self.origin = clock()
        self.slots = {key: Slot() for key in urls}
        self.condition = Condition()
        self.closed = Event()
        self.workers = []

    def now(self):
        return self.clock() - self.origin

    def _offer(self, camera, image, pts, first):
        with self.condition:
            if self.closed.is_set():
                return
            slot = self.slots[camera]
            now = self.now()
            if first:
                slot.epoch += 1
                slot.sample = None
            sample = image[::16, ::16]
            if not np.array_equal(sample, slot.sample):
                slot.sample = sample.copy()
                slot.changed = now
            if slot.sequence > slot.consumed:
                slot.dropped += 1
            slot.sequence += 1
            slot.latest = Frame(camera, image, now, slot.sequence, slot.epoch, pts)
            slot.state = "live"
            self.condition.notify_all()

    def _capture(self, camera):
        delay = .5
        while not self.closed.is_set():
            first = True
            try:
                for pts, image in self.reader(self.urls[camera]):
                    if self.closed.is_set():
                        return
                    self._offer(camera, image, pts, first)
                    first = False
                    delay = .5
            except Exception:
                # Decoder exceptions can contain credentials. Never send them to clients.
                pass
            with self.condition:
                slot = self.slots[camera]
                slot.state = "reconnecting"
                slot.latest = None
                slot.consumed = slot.sequence
            self.closed.wait(delay)
            delay = min(8, delay * 2)

    def _ready(self, now):
        ready = []
        for slot in self.slots.values():
            if slot.latest is None or slot.sequence == slot.consumed:
                continue
            if now - slot.latest.timestamp > self.max_age or now - slot.changed > 3:
                slot.dropped += 1
                slot.consumed = slot.sequence
            elif now >= slot.next_due:
                ready.append(slot)
        return ready

    def batches(self, stop_event):
        for camera in self.urls:
            worker = Thread(target=self._capture, args=(camera,), daemon=True, name=camera)
            self.workers.append(worker)
            worker.start()
        deadline = None
        while not (stop_event.is_set() or self.closed.is_set()):
            with self.condition:
                now = self.now()
                ready = self._ready(now)
                if not ready:
                    deadline = None
                    self.condition.wait(.01)
                    continue
                if deadline is None:
                    deadline = now + self.window
                if len(ready) < len(self.slots) and now < deadline:
                    self.condition.wait(deadline - now)
                    continue
                for slot in ready:
                    slot.consumed = slot.sequence
                    slot.next_due = now + self.interval
                    slot.processed.append(now)
                batch = [slot.latest for slot in ready]
                deadline = None
            yield sorted(batch, key=lambda frame: frame.timestamp)

    def status(self):
        result = {}
        with self.condition:
            now = self.now()
            for camera, slot in self.slots.items():
                frame = slot.latest
                age = now - frame.timestamp if frame else None
                state = slot.state
                if age is not None:
                    if age > 1:
                        state = "stalled"
                    elif now - slot.changed > 3:
                        state = "frozen"
                result[camera] = dict(state=state, dropped=slot.dropped,
                    fps=sum(now-t < 2 for t in slot.processed) / min(2, max(1, now)),
                    age_ms=round(age*1000) if age is not None else None,
                    epoch=slot.epoch, pts=frame.pts if frame else None)
        return result

    def current(self, camera):
        with self.condition:
            frame = self.slots[camera].latest
            if frame and self.now() - frame.timestamp <= self.max_age:
                return frame

    def close(self):
        self.closed.set()
        with self.condition:
            self.condition.notify_all()
            for slot in self.slots.values():
                slot.latest = slot.sample = None
        # Decoder threads own their containers. Closing from another thread is unsafe.
        deadline = monotonic() + 4.5
        for worker in self.workers:
            worker.join(max(0, deadline - monotonic()))
