"""Compute spatial acceptance measurements from independently collected data.

The caller is responsible for identifying a genuinely stationary interval
and for keeping measured data private. No observations are generated here.
"""

import argparse
import json
import math
import sys
from pathlib import Path

from backend.calibration_validation import validate_held_out


def stationary_jitter(samples, target_m=0.10):
    """RMS 2-D displacement from the mean, in metres, over a stationary interval."""
    if len(samples) < 2:
        raise ValueError("at least two stationary samples are required")
    if not math.isfinite(target_m) or target_m <= 0:
        raise ValueError("target_m must be positive and finite")
    points = []
    previous = -1
    for sample in samples:
        t = sample["t_ms"]
        x, y = sample["x_m"], sample["y_m"]
        if type(t) is not int or t < 0 or t <= previous:
            raise ValueError("timestamps must be strictly increasing non-negative integer milliseconds")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in (x, y)):
            raise ValueError("sample coordinates must be finite numbers")
        previous = t
        points.append((x, y))
    mean_x = sum(p[0] for p in points) / len(points)
    mean_y = sum(p[1] for p in points) / len(points)
    rms = math.sqrt(sum((x - mean_x) ** 2 + (y - mean_y) ** 2 for x, y in points) / len(points))
    return {"sample_count": len(points), "start_ms": samples[0]["t_ms"], "end_ms": samples[-1]["t_ms"],
            "mean_x_m": mean_x, "mean_y_m": mean_y, "rms_jitter_m": rms,
            "target_m": target_m, "within_target": rms <= target_m}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Measure held-out spatial error or stationary jitter from a private JSON file")
    parser.add_argument("kind", choices=("calibration", "jitter"))
    parser.add_argument("input", type=Path)
    args = parser.parse_args(argv)
    try:
        data = json.loads(args.input.read_text(encoding="utf-8"))
        if args.kind == "calibration":
            result = validate_held_out(data["homography"], data["image_size"], data["held_out_points"])
        else:
            result = stationary_jitter(data["samples"])
    except (OSError, ValueError, TypeError, KeyError) as error:
        print(f"Invalid input: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
