"""Compare local person detectors. Generated inputs measure speed only.

Run python -m tools.benchmark_detectors from the TrackX root. Supply both
--annotations and --images to score operator-labelled COCO person instances.
No images, filenames, annotations or predictions are written to the report.
"""
import argparse
import gc
import json
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np


def labelled_samples(annotations, folder):
    """Exclude whole crowd/ignored frames to avoid penalizing unlabelled people."""
    data = json.loads(annotations.read_text(encoding="utf-8-sig"))
    people = [row["id"] for row in data["categories"] if row["name"].lower() == "person"]
    if len(people) != 1:
        raise ValueError("COCO annotations need one person category")
    folder = folder.resolve(strict=True)
    samples = {}
    ignored = set()
    for row in data["images"]:
        path = (folder / row["file_name"]).resolve()
        if not path.is_relative_to(folder) or row["id"] in samples:
            raise ValueError("Image outside the selected directory or duplicate image ID")
        samples[row["id"]] = (path, (row["height"], row["width"]), [])
    for obj in data["annotations"]:
        if obj["category_id"] != people[0]:
            continue
        key = obj["image_id"]
        if key not in samples:
            raise ValueError("Person annotation references an unknown image ID")
        if obj.get("iscrowd") or obj.get("ignore"):
            ignored.add(key)
            continue
        x, y, w, h = map(float, obj["bbox"])
        if not np.isfinite([x, y, w, h]).all() or min(w, h) <= 0:
            raise ValueError("Invalid person bounding box")
        samples[key][2].append((x, y, x+w, y+h))
    return [sample for key, sample in samples.items() if key not in ignored], len(ignored)


def frames(samples, count):
    if samples is None:
        generator = np.random.default_rng(42)
        for _ in range(count):
            yield generator.integers(0, 256, (720, 1280, 3), dtype=np.uint8), None
    else:
        import cv2
        for path, shape, labels in samples[:count]:
            try:
                image = cv2.imdecode(np.fromfile(path, dtype=np.uint8),
                                     cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
            except (OSError, cv2.error):
                raise ValueError("Unreadable image in COCO dataset") from None
            if image is None or image.shape[:2] != shape:
                raise ValueError("Unreadable image or unexpected COCO image dimensions")
            yield image, labels


def matches(rows, labels):
    """Greedy confidence-ordered one-to-one person matching at IoU >= 0.5."""
    from tools.evaluate_identity import iou
    remaining = list(labels)
    for row in sorted(rows, key=lambda box: -box[4]):
        if not remaining:
            break
        scores = [iou(row, box) for box in remaining]
        best = max(scores)
        if best >= .5:
            remaining.pop(scores.index(best))
            yield best


def measure(model, inputs, device, batch, warmup, confidence, cuda=None):
    def predict(images):
        results = model.predict(images, classes=[0], conf=confidence, imgsz=640,
                                device=device, verbose=False)
        return [r.boxes.data.cpu().numpy() if r.boxes is not None else [] for r in results]

    def sync():
        if cuda is not None:
            cuda.synchronize(device)

    inputs = iter(inputs)
    latencies = []
    n = positives = predictions = hits = 0
    sum_iou = 0.
    peak = None
    while chunk := list(islice(inputs, batch)):
        images, labels = zip(*chunk)
        if not n:
            for _ in range(warmup):
                predict(list(images))
        sync()
        if not n and cuda is not None:
            cuda.reset_peak_memory_stats(device)
        start = perf_counter()
        output = predict(list(images))
        sync()
        latencies.append(perf_counter() - start)
        if cuda is not None:
            free, total = cuda.mem_get_info(device)
            peak = max(peak or 0, total-free)
        n += len(images)
        for rows, truth in zip(output, labels, strict=True):
            if truth is None:
                continue
            positives += len(truth)
            predictions += len(rows)
            for overlap in matches(rows, truth):
                hits += 1
                sum_iou += overlap
    if not n:
        raise ValueError("No eligible frames to benchmark")
    p50, p95 = np.percentile(np.asarray(latencies)*1000, [50, 95])
    return dict(frames=n, batches=len(latencies), fps=round(n/sum(latencies), 2),
                batch_ms_p50=round(float(p50), 2), batch_ms_p95=round(float(p95), 2),
                peak_torch_mib=round(cuda.max_memory_allocated(device)/2**20, 1) if cuda is not None else None,
                peak_sampled_device_mib=round(peak/2**20, 1) if peak is not None else None,
                quality=None if labels[0] is None else dict(
                    true_positives=hits, false_positives=predictions-hits, missed=positives-hits,
                    precision=hits/predictions if predictions else None,
                    recall=hits/positives if positives else None,
                    mean_matched_iou=sum_iou/hits if hits else None))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=["yolo11n", "yolo11s"], default=["yolo11n","yolo11s"])
    parser.add_argument("--inference", nargs="+", choices=["pytorch","fp16","tensorrt"], default=["pytorch"])
    parser.add_argument("--batch", type=int, choices=range(1,5), default=4)
    parser.add_argument("--device", choices=["cpu","cuda:0"], default="cuda:0")
    parser.add_argument("--frames", type=int, help="Default 80 synthetic frames or all eligible labelled images")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--confidence", type=float, default=.10)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if bool(args.images) != bool(args.annotations):
        parser.error("Use --annotations and --images together")
    if args.warmup < 0 or (args.frames is not None and args.frames < 1) or not 0 < args.confidence <= 1:
        parser.error("Use positive frames, nonnegative warmup and confidence in (0,1]")
    if args.output and args.output.exists():
        parser.error("Choose a new output filename")
    samples, skipped = None, 0
    if args.images:
        samples, skipped = labelled_samples(args.annotations, args.images)
        if not samples:
            parser.error("No eligible labelled images")
    count = args.frames or (len(samples) if samples else 80)
    import torch
    from ai_engine.detectors import load_detector
    cuda = torch.cuda if args.device != "cpu" else None
    if cuda and not cuda.is_available():
        parser.error("CUDA unavailable. Use --device cpu --inference pytorch")
    report = dict(source="COCO" if samples else "synthetic 1280x720", excluded_images=skipped,
                  batch=args.batch, imgsz=640, confidence=args.confidence, iou_threshold=.5,
                  warmup_batches=args.warmup, device=args.device,
                  gpu=cuda.get_device_name(args.device) if cuda else None,
                  notes=["Detector and box transfer only, excluding image decode and tracking.",
                         "Sampled device memory includes other processes. Torch peak excludes external allocations.",
                         "Synthetic frames cannot measure detection accuracy."], results=[])
    for name in args.models:
        for mode in args.inference:
            row = dict(detector=name, inference=mode)
            model = None
            try:
                model = load_detector(name, mode, args.device)
                row.update(measure(model, frames(samples,count), args.device, args.batch, args.warmup,
                                   args.confidence, cuda))
            except (ValueError, FileNotFoundError, RuntimeError, ImportError) as exc:
                row["error"] = str(exc)
            finally:
                del model
                gc.collect()
                if cuda:
                    cuda.empty_cache()
            report["results"].append(row)
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    if args.output:
        args.output.parent.mkdir(exist_ok=True,parents=True)
        with args.output.open("x",encoding="utf-8") as out:
            out.write(text+"\n")
    return 0 if any("fps" in r for r in report["results"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
