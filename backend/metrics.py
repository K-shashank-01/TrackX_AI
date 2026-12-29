"""Thread-safe tracking counters. No frames, embeddings or source URLs are retained."""
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from math import ceil, isfinite, sqrt
from threading import Lock
from time import perf_counter


class Times:
    """Nearest-rank percentiles over the full interval with bounded histogram storage."""

    def __init__(self):
        self.bins = Counter()
        self.count = 0

    def add(self, ms):
        if ms is None or not isfinite(ms) or ms < 0:
            return
        # 0.1 ms below 100 ms, 1 ms below 1 s, then three significant digits.
        key = round(ms, 1) if ms < 100 else float(format(min(ms, 86_400_000), '.3g'))
        self.bins[key] += 1
        self.count += 1

    def summary(self):
        result = dict(p50=None, p95=None, samples=self.count)
        rank = 0
        for ms, count in sorted(self.bins.items()):
            rank += count
            if result['p50'] is None and rank >= ceil(.5 * self.count):
                result['p50'] = ms
            if rank >= ceil(.95 * self.count):
                result['p95'] = ms
                break
        return result


class Rate:
    def __init__(self):
        self.recent = deque(maxlen=2048)
        self.count = 0

    def tick(self, now):
        self.count += 1
        self.recent.append(now)

    def fps(self, now, elapsed, recent):
        if elapsed <= 0:
            return 0
        if not recent:
            return round(self.count / elapsed, 2)
        while self.recent and self.recent[0] <= now - 5:
            self.recent.popleft()
        return round(len(self.recent) / min(5, max(1, elapsed)), 2)


class Camera:
    def __init__(self):
        self.inputs, self.outputs = Rate(), Rate()
        self.decode, self.track, self.reid, self.latency = (Times() for _ in range(4))
        self.dropped = self.reconnects = 0
        self.previous = None
        self.intervals = 0
        self.mean = self.m2 = 0.

    def input(self, now, decode_ms):
        self.inputs.tick(now)
        self.decode.add(decode_ms)
        if self.previous is not None:
            # Online variance of decoded-frame spacing, not network packet jitter.
            interval = (now - self.previous) * 1000
            self.intervals += 1
            diff = interval - self.mean
            self.mean += diff / self.intervals
            self.m2 += diff * (interval - self.mean)
        self.previous = now

    def summary(self, now, elapsed, recent, live):
        jitter = None
        if live and self.intervals >= 2:
            jitter = round(sqrt(max(0, self.m2) / self.intervals), 2)
        return dict(input_frames=self.inputs.count, frames=self.outputs.count,
                    input_fps=self.inputs.fps(now, elapsed, recent),
                    ai_fps=self.outputs.fps(now, elapsed, recent),
                    dropped=self.dropped, reconnects=self.reconnects, jitter_ms=jitter,
                    decode_ms=self.decode.summary(), track_ms=self.track.summary(),
                    reid_ms=self.reid.summary(), latency_ms=self.latency.summary())


class Window:
    def __init__(self, now, mode, cameras):
        self.start = now
        self.finish = None
        self.mode = mode
        self.cameras = {name: Camera() for name in cameras}
        self.batches = Counter()
        self.detect = Times()
        self.latency = Times()
        self.hardware = defaultdict(list)

    def collect(self, readings):
        for name, value in readings.items():
            if value is None or not isfinite(value):
                continue
            if not self.hardware[name]:
                self.hardware[name] = [0, 0., value]
            stats = self.hardware[name]
            stats[0] += 1
            stats[1] += value
            stats[2] = max(stats[2], value)

    def summary(self, now, recent):
        end = now if self.finish is None else self.finish
        elapsed = end - self.start
        cameras = {k: v.summary(end, elapsed, recent, self.mode == 'live')
                   for k, v in self.cameras.items()}
        batches = sum(self.batches.values())
        size = sum(k * v for k, v in self.batches.items()) / batches if batches else None
        return dict(elapsed_s=round(elapsed, 3), cameras=cameras, frames=self.latency.count,
                    ai_fps=round(sum(c['ai_fps'] for c in cameras.values()), 2),
                    batch_size=round(size, 2) if size is not None else None,
                    batches=dict(self.batches), detect_ms=self.detect.summary(),
                    latency_ms=self.latency.summary())


class Metrics:
    """Session and benchmark windows are independent. The last report survives new runs."""

    def __init__(self, clock=perf_counter):
        self.clock = clock
        self.lock = Lock()
        self.session = self.benchmark = self.report = None
        self.run_id = None
        self.windows = ()

    def begin(self, run_id, mode, camera_ids):
        with self.lock:
            now = self.clock()
            self._finish(now, 'new_run')
            self.run_id = run_id
            self.session = Window(now, mode, camera_ids)
            self.windows = (self.session,)

    def input(self, camera, decode_ms=None):
        with self.lock:
            now = self.clock()
            for w in self.windows:
                w.cameras[camera].input(now, decode_ms)

    def drop(self, camera):
        with self.lock:
            for w in self.windows:
                w.cameras[camera].dropped += 1

    def reconnect(self, camera):
        with self.lock:
            for w in self.windows:
                c = w.cameras[camera]
                c.reconnects += 1
                c.previous = None

    def batch(self, size, detect_ms):
        with self.lock:
            for w in self.windows:
                w.batches[size] += 1
                w.detect.add(detect_ms)

    def frame(self, camera, latency_ms, track_ms, reid_ms):
        with self.lock:
            now = self.clock()
            for w in self.windows:
                c = w.cameras[camera]
                c.outputs.tick(now)
                c.track.add(track_ms)
                c.reid.add(reid_ms)
                c.latency.add(latency_ms)
                w.latency.add(latency_ms)

    def hardware(self, readings):
        with self.lock:
            if self.benchmark:
                self.benchmark.collect(readings)

    def start(self, context):
        with self.lock:
            if not self.windows:
                raise ValueError('Start tracking first.')
            if self.benchmark:
                raise ValueError('A benchmark is already running.')
            self.benchmark = Window(self.clock(), self.session.mode, self.session.cameras)
            self.windows = (self.session, self.benchmark)
            self.report = None
            self.context = dict(context, mode=self.session.mode,
                                started_utc=datetime.now(timezone.utc).isoformat())

    def _finish(self, now, reason):
        w = self.benchmark
        if w is None:
            return
        w.finish = now
        hardware = {k: dict(samples=n, mean=round(total/n, 2), peak=peak)
                    for k, (n, total, peak) in w.hardware.items()}
        self.report = dict(self.context, schema_version=1, end_reason=reason,
                           ended_utc=datetime.now(timezone.utc).isoformat(),
                           metrics=w.summary(now, False), hardware=hardware)
        self.benchmark = None
        self.windows = (self.session,)

    def stop(self):
        with self.lock:
            if not self.benchmark:
                raise ValueError('No benchmark running.')
            self._finish(self.clock(), 'operator')

    def end(self):
        with self.lock:
            now = self.clock()
            self._finish(now, 'tracking_ended')
            if self.windows:
                self.session.finish = now
            self.windows = ()

    def reset(self):
        with self.lock:
            if self.benchmark:
                raise ValueError('Stop the benchmark before resetting metrics.')
            self.report = None
            if self.windows:
                self.session = Window(self.clock(), self.session.mode, self.session.cameras)
                self.windows = (self.session,)
            else:
                self.session = None

    def status(self):
        with self.lock:
            if self.benchmark:
                w = self.benchmark
                return dict(state='running', mode=w.mode, frames=w.latency.count,
                            elapsed_s=round(self.clock()-w.start, 2))
            if self.report:
                m = self.report['metrics']
                return dict(state='complete', mode=self.report['mode'],
                            elapsed_s=m['elapsed_s'], frames=m['frames'])
            return dict(state='idle', mode=None, frames=0, elapsed_s=0)

    def snapshot(self, mode, cameras):
        with self.lock:
            now = self.clock()
            w = self.session
            if w is None or w.mode != mode or (w.finish is not None and tuple(w.cameras) != tuple(cameras)):
                w = Window(now, mode, cameras)
            return w.summary(now, recent=w.finish is None)
