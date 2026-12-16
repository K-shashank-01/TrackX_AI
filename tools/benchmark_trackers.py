"""Run ByteTrack and BoxMOT trackers on identical YOLO detections.

No benchmark is considered complete without independently labelled ground truth.
Output CSV files can be scored with tools/evaluate_identity.py.
"""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter
import numpy as np


def run(video,output_dir,model_path,reid_model,device='cpu',max_frames=None):
    from boxmot import create_tracker
    from ultralytics import YOLO
    from ai_engine.boxmot_tracker import BoxMOTTracker
    from backend.playback import video_frames
    output=Path(output_dir)
    output.mkdir(parents=True,exist_ok=True)
    names=('bytetrack','botsort','deepocsort')
    paths={name:output/f'{name}.csv' for name in names}
    if any(path.exists() for path in paths.values()) or (output/'summary.json').exists():
        raise FileExistsError('benchmark output already exists; choose a new output directory')
    detector=YOLO(model_path)
    baseline=create_tracker('bytetrack',backend='python')
    trackers={name:BoxMOTTracker('CAM_01',name,reid_model,device) for name in ('botsort','deepocsort')}
    elapsed={name:0.0 for name in names}; detector_seconds=0.0; frames=0
    files={name:path.open('x',newline='',encoding='utf-8') for name,path in paths.items()}
    writers={name:csv.writer(file) for name,file in files.items()}
    for writer in writers.values(): writer.writerow(['frame','id','x1','y1','x2','y2'])
    try:
        for frame_id,source_time,image in video_frames(video):
            if max_frames is not None and frames>=max_frames: break
            start=perf_counter()
            result=detector.predict(image,classes=[0],conf=.10,device=device,verbose=False)[0]
            dets=result.boxes.data.cpu().numpy().astype(np.float32) if result.boxes is not None else np.empty((0,6),np.float32)
            detector_seconds+=perf_counter()-start
            start=perf_counter(); rows=baseline.update(dets.copy(),image); elapsed['bytetrack']+=perf_counter()-start
            for row in rows:
                if int(row[6])==0: writers['bytetrack'].writerow([frame_id,int(row[4]),*map(float,row[:4])])
            for name,tracker in trackers.items():
                start=perf_counter(); tracks=tracker.update(image,dets.copy(),frame_id); elapsed[name]+=perf_counter()-start
                for track in tracks: writers[name].writerow([frame_id,track.local_track_id,*track.bbox_xyxy])
            frames+=1
            if frames%50==0: print(f'{frames} frames',flush=True)
    finally:
        for file in files.values(): file.close()
    if frames==0: raise ValueError('no frames processed')
    summary={'frames':frames,'detector_seconds':detector_seconds,'tracker_seconds':elapsed,
             'device':device,'detector':model_path,'reid':reid_model,
             'status':'Requires labelled ground truth; no tracker winner selected.'}
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video',required=True); parser.add_argument('--output-dir',required=True)
    parser.add_argument('--model',default='yolo11n.pt'); parser.add_argument('--reid',default='ai_engine/models/osnet_ain_x1_0_msmt17.onnx')
    parser.add_argument('--device',default='cpu'); parser.add_argument('--max-frames',type=int)
    args=parser.parse_args()
    if args.max_frames is not None and args.max_frames<1: parser.error('--max-frames must be positive')
    print(json.dumps(run(args.video,args.output_dir,args.model,args.reid,args.device,args.max_frames),indent=2))


if __name__=='__main__': main()
