"""Experimental camera-local automatic IDs; uncertain associations are not identities."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from ai_engine.appearance_extractor import AppearanceExtractor, crop_from_bbox


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    union = max(0, a[2] - a[0]) * max(0, a[3] - a[1]) + max(0, b[2] - b[0]) * max(0, b[3] - b[1]) - intersection
    return intersection / union if union else 0.0


@dataclass
class Identity:
    embedding: np.ndarray
    box: tuple
    frame: int
    track: int
    gallery: list


class IdentityManager:
    """Per-camera ID registry; rejects competing appearance matches."""
    def __init__(self, threshold=.70, margin=.07, new_max=.55, max_gap=300):
        self.threshold, self.margin, self.new_max, self.max_gap = threshold, margin, new_max, max_gap
        self.identities = {}
        self.next_id = 1

    def update(self, frame, detections):
        """Items contain track, box and feature. Returns ID or None by item index."""
        output = {i: None for i in range(len(detections))}
        if not detections:
            return output
        names = [name for name, v in self.identities.items() if frame - v.frame <= self.max_gap]
        features = [d.get('feature') for d in detections]
        scores = np.full((len(names), len(detections)), -1.0)
        for r, name in enumerate(names):
            for c, feature in enumerate(features):
                if feature is not None and feature.shape == self.identities[name].embedding.shape:
                    record = self.identities[name]
                    appearance = max(float(np.dot(v, feature)) for v in record.gallery)
                    # Recent motion may break appearance ties, but cannot replace appearance evidence.
                    continuity = frame - record.frame <= 10 and det_track(detections[c]) == record.track and iou(record.box, detections[c]['box']) > .10
                    scores[r, c] = appearance + (.06 if continuity and appearance >= .60 else 0.0)
        used = set()
        # Match simultaneously: mutual best and margins avoid two IDs claiming a person.
        for c, det in enumerate(detections):
            if features[c] is None or not names:
                continue
            r = int(np.argmax(scores[:, c]))
            val = scores[r, c]
            row_others = np.delete(scores[r], c)
            col_others = np.delete(scores[:, c], r)
            if (val >= self.threshold and int(np.argmax(scores[r])) == c
                    and (not len(row_others) or val - max(row_others) >= self.margin)
                    and (not len(col_others) or val - max(col_others) >= self.margin)):
                name = names[r]
                output[c] = name
                used.add(name)
        # New IDs only for clearly different, non-overlapping, valid detections.
        for c, det in enumerate(detections):
            if output[c] is not None or features[c] is None or det['confidence'] < .60 or not det.get('can_initialize', True):
                continue
            if any(iou(det['box'], other['box']) > .10 for j, other in enumerate(detections) if j != c):
                continue
            if names and max(scores[:, c]) > self.new_max:
                continue
            name = f'LOCAL_{self.next_id:03d}'
            self.next_id += 1
            self.identities[name] = Identity(features[c], tuple(det['box']), frame, det['track'], [features[c]])
            output[c] = name
            used.add(name)
        for c, name in output.items():
            if name is not None:
                record = self.identities[name]
                # Add only clear, unoccluded samples, limiting drift and memory.
                if (features[c] is not None and detections[c]['confidence'] >= .8
                        and all(iou(detections[c]['box'], other['box']) <= .10 for j, other in enumerate(detections) if j != c)
                        and max(float(np.dot(v, features[c])) for v in record.gallery) >= .80):
                    record.gallery = (record.gallery + [features[c]])[-5:]
                record.box, record.frame, record.track = tuple(detections[c]['box']), frame, detections[c]['track']
        return output


def det_track(item):
    return item['track']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--video', required=True)
    p.add_argument('--observations', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--output-json', help='New file for frame-level experimental assignments')
    p.add_argument('--interval', type=int, default=5)
    a = p.parse_args()
    if a.interval < 1:
        p.error('interval must be positive')
    if Path(a.output).exists():
        raise SystemExit('Output exists; refusing to overwrite')
    if a.output_json and Path(a.output_json).exists():
        raise SystemExit('Output JSON exists; refusing to overwrite')
    frames = {}
    for item in json.loads(Path(a.observations).read_text(encoding='utf-8')):
        frames.setdefault(item['frame_id'], []).append(item)
    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        raise SystemExit('Cannot open input')
    writer = cv2.VideoWriter(a.output, cv2.VideoWriter_fourcc(*'mp4v'), cap.get(cv2.CAP_PROP_FPS),
                             (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))))
    if not writer.isOpened():
        raise SystemExit('Cannot open output')
    extractor = AppearanceExtractor(model_path=a.model)
    registry = IdentityManager()
    previous = {}
    assignments = []
    start = perf_counter()
    frame = assigned = uncertain = 0
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            items = frames.get(frame, [])
            if frame % a.interval == 0:
                detections = []
                for item in items:
                    x1, y1, x2, y2 = item['bbox_xyxy']
                    can_initialize = x1 > 5 and y1 > 5 and x2 < image.shape[1] - 5 and (x2 - x1) >= 40 and (y2 - y1) >= 100
                    detections.append({'track': item['local_track_id'], 'box': item['bbox_xyxy'],
                                       'confidence': item['detector_confidence'],
                                       'can_initialize': can_initialize,
                                       'feature': extractor.extract(crop_from_bbox(image, item['bbox_xyxy']))})
                matches = registry.update(frame, detections)
            else:
                # Carry IDs only through non-overlapping, continuous local tracks.
                matches = {}
                for i, item in enumerate(items):
                    prev = previous.get(item['local_track_id'])
                    overlap = any(iou(item['bbox_xyxy'], x['bbox_xyxy']) > .10 for j, x in enumerate(items) if i != j)
                    matches[i] = prev[0] if prev and prev[0] and iou(prev[1], item['bbox_xyxy']) > .35 and not overlap else None
            previous = {}
            for i, item in enumerate(items):
                name = matches.get(i)
                assignments.append({'frame_id': frame, 'source_track_id': item['local_track_id'],
                                    'bbox_xyxy': item['bbox_xyxy'], 'local_id': name})
                previous[item['local_track_id']] = (name, item['bbox_xyxy'])
                assigned += name is not None
                uncertain += name is None
                x1, y1, x2, y2 = map(int, item['bbox_xyxy'])
                color = (0, 220, 0) if name else (0, 165, 255)
                cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
                cv2.putText(image, name or 'UNCERTAIN', (x1, max(20, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, .48, color, 2)
            cv2.putText(image, 'EXPERIMENTAL LOCAL IDs', (5, 20), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 255), 2)
            writer.write(image)
            frame += 1
    finally:
        cap.release()
        writer.release()
    if a.output_json:
        with open(a.output_json, 'x', encoding='utf-8') as file:
            json.dump({'mode': 'experimental', 'frames': frame, 'assignments': assignments}, file)
    print(f'frames={frame} identities={registry.next_id-1} assigned={assigned} uncertain={uncertain} elapsed={perf_counter()-start:.1f}s')


if __name__ == '__main__':
    main()
