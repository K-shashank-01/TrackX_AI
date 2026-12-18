"""Five recorded cameras, local tracking and provisional appearance matches.

Playback uses equal video-relative times, not synchronization. The map is schematic.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from ai_engine.appearance_extractor import AppearanceExtractor, crop_from_bbox
from ai_engine.local_tracker import LocalTracker

TILE_W, TILE_H = 480, 270


def run(args):
    torch.set_num_threads(4)
    paths = [Path(args.videos) / f'cam_{i}f.mp4' for i in range(1, 6)]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError('Missing videos: ' + ', '.join(missing))
    captures = [cv2.VideoCapture(str(p)) for p in paths]
    if not all(c.isOpened() for c in captures):
        raise RuntimeError('Could not open every camera video')
    fps = [c.get(cv2.CAP_PROP_FPS) for c in captures]
    counts = [int(c.get(cv2.CAP_PROP_FRAME_COUNT)) for c in captures]
    if any(f <= 0 for f in fps):
        raise RuntimeError('At least one video has no valid frame rate')
    duration = max(n/f for n, f in zip(counts, fps))
    trackers = [LocalTracker(f'C{i}', confidence_threshold=.25) for i in range(1, 6)]
    extractor = AppearanceExtractor()
    map_image = cv2.imread(str(args.map))
    if map_image is None:
        raise FileNotFoundError(f'Cannot open floor map {args.map}')
    map_image = cv2.resize(map_image, (TILE_W, TILE_H-40))
    selected = {'feature': None, 'camera': None, 'track': None}
    latest = [None] * 5
    tracks_by_camera = [[] for _ in range(5)]
    writer = None
    if args.output:
        out = Path(args.output)
        if out.exists():
            raise FileExistsError(f'Output already exists: {out}')
        out.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*'mp4v'), args.rate, (3*TILE_W, 2*TILE_H))
        if not writer.isOpened():
            raise RuntimeError('Could not create preview video')
    if not args.headless:
        cv2.namedWindow('TrackX five camera preview', cv2.WINDOW_NORMAL)
        def click(event, x, y, flags, userdata):
            if event != cv2.EVENT_LBUTTONDOWN:
                return
            col, row = x // TILE_W, y // TILE_H
            i = row * 3 + col
            if i >= 5 or latest[i] is None:
                return
            h, w = latest[i].shape[:2]
            px, py = (x % TILE_W)*w/TILE_W, (y % TILE_H)*h/TILE_H
            hits = [t for t in tracks_by_camera[i] if t.bbox_xyxy[0] <= px <= t.bbox_xyxy[2] and t.bbox_xyxy[1] <= py <= t.bbox_xyxy[3]]
            if hits:
                track = min(hits, key=lambda t:(t.bbox_xyxy[2]-t.bbox_xyxy[0])*(t.bbox_xyxy[3]-t.bbox_xyxy[1]))
                feature = extractor.extract(crop_from_bbox(latest[i], track.bbox_xyxy))
                if feature is not None:
                    selected.update(feature=feature, camera=i, track=track.local_track_id)
                    print(f'Selected C{i+1} local {track.local_track_id}', flush=True)
        cv2.setMouseCallback('TrackX five camera preview', click)
    try:
        tick = 0
        while tick / args.rate < duration:
            t = tick / args.rate
            panels = []
            for i, cap in enumerate(captures):
                frame_index = int((t + args.offsets[i]) * fps[i])
                if frame_index < 0 or frame_index >= counts[i]:
                    latest[i] = None
                    tracks_by_camera[i] = []
                    panel = np.zeros((TILE_H, TILE_W, 3), np.uint8)
                    cv2.putText(panel, f'C{i+1}: no video at {t+args.offsets[i]:.1f}s', (10,40), 0, .65, (255,255,255), 2)
                    panels.append(panel)
                    continue
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(f'Could not read camera {i+1} frame {frame_index}')
                latest[i] = frame
                h, w = frame.shape[:2]
                tracks = trackers[i].track(frame, inference_size=320)
                tracks_by_camera[i] = tracks
                panel = cv2.resize(frame, (TILE_W,TILE_H))
                scored = []
                if selected['feature'] is not None and i != selected['camera']:
                    for tr in tracks:
                        emb = extractor.extract(crop_from_bbox(frame, tr.bbox_xyxy))
                        if emb is not None:
                            scored.append((float(np.dot(selected['feature'], emb)), tr.local_track_id))
                    scored.sort(reverse=True)
                match = scored[0] if scored and scored[0][0] >= .70 and (len(scored) == 1 or scored[0][0] - scored[1][0] >= .05) else None
                for tr in tracks:
                    x1,y1,x2,y2=tr.bbox_xyxy
                    chosen = i == selected['camera'] and tr.local_track_id == selected['track']
                    candidate = match is not None and tr.local_track_id == match[1]
                    color = (0,255,0) if chosen else (0,165,255) if candidate else (255,220,0)
                    a=(int(x1*TILE_W/w),int(y1*TILE_H/h)); b=(int(x2*TILE_W/w),int(y2*TILE_H/h))
                    cv2.rectangle(panel,a,b,color,2)
                    label='SELECTED' if chosen else f'POSSIBLE {match[0]:.2f}' if candidate else f'local {tr.local_track_id}'
                    cv2.putText(panel,label,(a[0],max(20,a[1]-4)),0,.48,color,1,cv2.LINE_AA)
                cv2.putText(panel,f'C{i+1}  video {frame_index/fps[i]:.1f}s',(8,25),0,.6,(255,255,255),2)
                panels.append(panel)
            floor = np.zeros((TILE_H,TILE_W,3), np.uint8)
            floor[40:] = map_image
            cv2.putText(floor,'MAP SCHEMATIC - NOT CALIBRATED',(5,16),0,.43,(255,255,255),1)
            cv2.putText(floor,'EQUAL VIDEO TIMES - NOT SYNCHRONIZED',(5,33),0,.43,(0,200,255),1)
            panels.append(floor)
            mosaic=np.vstack((np.hstack(panels[:3]),np.hstack(panels[3:])))
            if writer is not None:
                writer.write(mosaic)
            if not args.headless:
                cv2.imshow('TrackX five camera preview',mosaic)
                key = cv2.waitKey(max(1,int(1000/args.rate))) & 255
                if key == ord(' '):
                    while True:
                        key = cv2.waitKey(50) & 255
                        if key in (ord(' '),ord('q'),27): break
                if key in (ord('q'),27): break
            tick += 1
            if tick % 10 == 0: print(f'Processed {t:.1f}s / {duration:.1f}s', flush=True)
    finally:
        for c in captures: c.release()
        if writer is not None: writer.release()
        if not args.headless: cv2.destroyAllWindows()
    print(f'Processed {tick} samples at {args.rate} fps', flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--videos', default='sample-videos')
    p.add_argument('--map', type=Path, default=Path('sample-videos/floor_plan.png'))
    p.add_argument('--rate', type=float, default=2.0)
    p.add_argument('--offsets', nargs=5, type=float, default=[0.0]*5, metavar=('C1','C2','C3','C4','C5'))
    p.add_argument('--headless', action='store_true')
    p.add_argument('--output')
    args=p.parse_args()
    if args.rate <= 0: p.error('--rate must be positive')
    run(args)


if __name__=='__main__':
    main()
