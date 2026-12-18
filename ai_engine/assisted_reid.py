"""Experimental assisted, sampled multi-person appearance matching; not identity verification."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from ai_engine.appearance_extractor import AppearanceExtractor, crop_from_bbox


def associate(references, candidates, threshold=0.70, margin=0.10):
    """Accept mutually best, well-separated matches; leave the rest unresolved."""
    if not references or not candidates:
        return {}
    names = list(references)
    ids = list(candidates)
    scores = np.array([[float(np.dot(references[n], candidates[i])) for i in ids] for n in names])
    result = {}
    for row, name in enumerate(names):
        column = int(np.argmax(scores[row]))
        value = scores[row, column]
        other_row = np.delete(scores[row], column)
        other_column = np.delete(scores[:, column], row)
        if (value >= threshold and int(np.argmax(scores[:, column])) == row
                and (not len(other_row) or value - max(other_row) >= margin)
                and (not len(other_column) or value - max(other_column) >= margin)):
            result[ids[column]] = (name, float(value))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', required=True)
    parser.add_argument('--observations', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--seed', action='append', required=True, help='NAME:FRAME:LOCAL_ID, manually verified')
    parser.add_argument('--interval', type=int, default=5)
    args = parser.parse_args()
    if args.interval < 1:
        parser.error('interval must be positive')
    output = Path(args.output)
    if output.exists():
        raise SystemExit('Output exists; refusing to overwrite')
    frames = {}
    for item in json.loads(Path(args.observations).read_text(encoding='utf-8')):
        frames.setdefault(item['frame_id'], []).append(item)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit('Cannot open source video')
    extractor = AppearanceExtractor(model_path=args.model)
    references = {}
    for seed in args.seed:
        name, frame_id, track_id = seed.split(':')
        frame_id, track_id = int(frame_id), int(track_id)
        if name in references:
            raise ValueError('Duplicate reference name')
        item = next(x for x in frames[frame_id] if x['local_track_id'] == track_id)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
        ok, image = cap.read()
        vector = extractor.extract(crop_from_bbox(image, item['bbox_xyxy'])) if ok else None
        if vector is None:
            raise ValueError('Cannot extract reference')
        references[name] = vector
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    fps = cap.get(cv2.CAP_PROP_FPS)
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
    if not writer.isOpened():
        raise SystemExit('Cannot open output')
    started = perf_counter()
    frame_id = sampled = matched = 0
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            status = 'ASSISTED EXPERIMENT: unsampled frame'
            if frame_id % args.interval == 0:
                sampled += 1
                items = frames.get(frame_id, [])
                vectors = {}
                for index, item in enumerate(items):
                    feature = extractor.extract(crop_from_bbox(image, item['bbox_xyxy']))
                    if feature is not None:
                        vectors[index] = feature
                matches = associate(references, vectors)
                matched += len(matches)
                for index, item in enumerate(items):
                    x1, y1, x2, y2 = map(int, item['bbox_xyxy'])
                    name, score = matches.get(index, ('UNCERTAIN', 0))
                    color = (0, 220, 0) if index in matches else (0, 165, 255)
                    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(image, f'{name} {score:.2f}' if index in matches else name,
                                (x1, max(18, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 2)
                status = 'ASSISTED EXPERIMENT: candidate labels'
            cv2.putText(image, status, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 255), 2)
            writer.write(image)
            frame_id += 1
    finally:
        cap.release()
        writer.release()
    print(f'frames={frame_id} sampled={sampled} matched_detections={matched} elapsed={perf_counter()-started:.1f}s')


if __name__ == '__main__':
    main()
