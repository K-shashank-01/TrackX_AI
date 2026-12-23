"""Paced-file smoke test for live inference. Run from the repository root."""
import argparse
from collections import Counter
from pathlib import Path
from time import monotonic, sleep

import cv2
import numpy as np

from backend.identity.target_manager import TargetManager
from backend.live_source import LiveSource
from backend.playback import PlaybackController, video_frames


def paced(path):
    start = monotonic()
    for idx, pts, image in video_frames(path):
        sleep(max(0, start + idx / 15 - monotonic()))
        yield pts, cv2.resize(image, (1280, 720))


class Meter(LiveSource):
    def batches(self, stop_event):
        self.counts, self.sizes, self.latencies = Counter(), Counter(), []
        start = None
        for batch in super().batches(stop_event):
            yield batch
            if start is None:
                start = self.now()  # exclude first inference warmup
                continue
            self.elapsed = self.now() - start
            self.sizes[len(batch)] += 1
            for frame in batch:
                self.counts[frame.camera] += 1
                self.latencies.append(1000 * (self.now() - frame.timestamp))
            if self.elapsed >= self.duration:
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=15)
    args = parser.parse_args()
    paths = {f"CAM_{i:02d}": Path(f"sample-videos/camera_{i}.mp4") for i in range(1, 4)}
    if not all(path.is_file() for path in paths.values()):
        parser.error("Requires local sample-videos/camera_1.mp4 through camera_3.mp4")
    source = Meter(paths, reader=paced)
    source.duration = args.seconds
    engine = PlaybackController(TargetManager())
    engine.start_live(tuple(paths), source)
    engine.thread.join(args.seconds + 90)
    if engine.thread.is_alive():
        engine.stop()
        raise SystemExit("Timed out waiting for live frames")
    if engine.error or not getattr(source, "latencies", None):
        raise SystemExit(engine.error or "No measurements")
    print("Processed FPS", {k: round(v / source.elapsed, 2) for k, v in source.counts.items()})
    print("Batch sizes", dict(source.sizes))
    print("Arrival to batch completion ms p50/p95", np.percentile(source.latencies, [50, 95]))
    print("Dropped", {k: v.dropped for k, v in source.slots.items()})
    if set(source.counts) != set(paths):
        raise SystemExit("Missing camera")


if __name__ == "__main__":
    main()
