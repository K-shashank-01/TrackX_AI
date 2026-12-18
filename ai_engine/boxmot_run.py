"""Run BoxMOT BoT-SORT with OSNet appearance features on a video."""
import argparse
import csv
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from boxmot import create_tracker, ReIDConfig


def main():
    os.environ['BOXMOT_REID_BACKEND'] = 'onnxruntime'
    p = argparse.ArgumentParser()
    p.add_argument('--source', default='sample-videos/crossing-test.mp4')
    p.add_argument('--output', default='output-videos/boxmot-botsort-crossing.mp4')
    p.add_argument('--detector', default='yolo11n.pt')
    p.add_argument('--reid', default='ai_engine/models/osnet_ain_x1_0_msmt17.onnx')
    args = p.parse_args()
    torch.set_num_threads(4)
    model = YOLO(args.detector)
    tracker = create_tracker('botsort', backend='python', use_embeddings=True,
        reid=ReIDConfig(model=args.reid, device='cpu', allow_download=False))
    if not tracker.generates_embeddings:
        raise RuntimeError('BoxMOT Re-ID is not enabled')
    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened(): raise RuntimeError(f'Cannot open {args.source}')
    fps = cap.get(cv2.CAP_PROP_FPS)
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    outpath = Path(args.output)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(outpath), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    if not writer.isOpened(): raise RuntimeError(f'Cannot create {outpath}')
    count, ids, start = 0, set(), time.perf_counter()
    with outpath.with_suffix('.csv').open('w', newline='') as f:
        log = csv.writer(f)
        log.writerow(['frame','seconds','id','x1','y1','x2','y2','confidence'])
        try:
            while True:
                ok, frame = cap.read()
                if not ok: break
                boxes = model.predict(frame, classes=[0], conf=0.20, verbose=False, device='cpu')[0].boxes
                dets = boxes.data.cpu().numpy().astype(np.float32) if boxes is not None else np.empty((0,6), np.float32)
                tracks = tracker.update(dets, frame)
                for row in tracks:
                    x1,y1,x2,y2 = (int(x) for x in row[:4])
                    ident = int(row[4]); ids.add(ident)
                    color = ((ident*73)%200+55, (ident*131)%200+55, (ident*193)%200+55)
                    cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
                    cv2.putText(frame, f'ID {ident}', (x1,max(20,y1-5)), cv2.FONT_HERSHEY_SIMPLEX, .7, color, 2)
                    log.writerow([count, round(count/fps,3), ident, x1,y1,x2,y2,round(float(row[5]),3)])
                writer.write(frame)
                count += 1
                if count % 50 == 0: print(f'Processed {count} frames in {time.perf_counter()-start:.1f}s', flush=True)
        finally:
            cap.release(); writer.release()
    print(f'Done: {count} frames, {len(ids)} distinct track IDs, {time.perf_counter()-start:.1f}s; output {outpath}', flush=True)

if __name__ == '__main__': main()
