"""Interactive three-camera local-tracking preview; cross-camera identities are not inferred."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from ai_engine.local_tracker import LocalTracker
from ai_engine.appearance_extractor import AppearanceExtractor, crop_from_bbox


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--session-dir', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--interval', type=int, default=3)
    p.add_argument('--reid-model', required=True)
    a = p.parse_args()
    if a.interval < 1: p.error('interval must be positive')
    names = ('cam1', 'cam2', 'cam3')
    paths = [Path(a.session_dir)/(name+'.mp4') for name in names]
    if not all(path.is_file() for path in paths): raise FileNotFoundError('Three camera MP4 files are required')
    caps = [cv2.VideoCapture(str(path)) for path in paths]
    if not all(cap.isOpened() for cap in caps):
        for cap in caps: cap.release()
        raise RuntimeError('Could not decode a camera file')
    trackers = [LocalTracker(name, model_path=a.model, tracker_type='botsort') for name in names]
    selected = {'id':None, 'feature':None}
    extractor = AppearanceExtractor(model_path=a.reid_model)
    last_frames = [None,None,None]
    candidates = [None,None,None]
    boxes = [[],[],[]]
    dimensions = [None,None,None]
    size = (512,384)
    def on_click(event,x,y,flags,param):
        if event != cv2.EVENT_LBUTTONDOWN or x >= size[0] or y >= size[1]: return
        if dimensions[0] is None: return
        width,height = dimensions[0]
        px,py = x*width/size[0], y*height/size[1]
        hits=[t for t in boxes[0] if t.bbox_xyxy[0] <= px <= t.bbox_xyxy[2] and t.bbox_xyxy[1] <= py <= t.bbox_xyxy[3]]
        if hits:
            track=min(hits,key=lambda t:(t.bbox_xyxy[2]-t.bbox_xyxy[0])*(t.bbox_xyxy[3]-t.bbox_xyxy[1]))
            feature=extractor.extract(crop_from_bbox(last_frames[0],track.bbox_xyxy))
            if feature is not None:
                selected['id']=track.local_track_id
                selected['feature']=feature
                candidates[1]=candidates[2]=None
    cv2.namedWindow('TU Graz preview',cv2.WINDOW_NORMAL)
    cv2.setMouseCallback('TU Graz preview',on_click)
    frame_id=0
    try:
        while True:
            frames=[]
            for cap in caps:
                ok,frame=cap.read()
                if not ok: return
                frames.append(frame)
            panels=[]
            for i,frame in enumerate(frames):
                height,width=frame.shape[:2]; dimensions[i]=(width,height)
                last_frames[i]=frame
                if frame_id % a.interval == 0: boxes[i]=trackers[i].track(frame)
                if i and selected['feature'] is not None and frame_id % 15 == 0:
                    scores=[]
                    for t in boxes[i]:
                        feature=extractor.extract(crop_from_bbox(frame,t.bbox_xyxy))
                        if feature is not None: scores.append((float(np.dot(selected['feature'],feature)),t.local_track_id))
                    scores.sort(reverse=True)
                    candidates[i]=scores[0] if scores and scores[0][0]>=.70 and (len(scores)==1 or scores[0][0]-scores[1][0]>=.05) else None
                panel=cv2.resize(frame,size)
                for track in boxes[i]:
                    x1,y1,x2,y2=track.bbox_xyxy
                    match = (i==0 and track.local_track_id==selected['id']) or (i>0 and candidates[i] is not None and track.local_track_id==candidates[i][1])
                    color=(0,255,0) if match else (0,200,255)
                    cv2.rectangle(panel,(int(x1*size[0]/width),int(y1*size[1]/height)),(int(x2*size[0]/width),int(y2*size[1]/height)),color,2)
                    label=('SELECTED' if i==0 else f'POSSIBLE {candidates[i][0]:.2f}') if match else f'local {track.local_track_id}'
                    cv2.putText(panel,label,(int(x1*size[0]/width),max(20,int(y1*size[1]/height)-4)),0,.5,color,1)
                cv2.putText(panel,names[i],(8,25),0,.7,(255,255,255),2)
                panels.append(panel)
            map_panel=np.zeros((200,1536,3),np.uint8)
            cv2.putText(map_panel,'SCHEMATIC: uncalibrated camera-1 view, not a measured floor plan',(10,24),0,.65,(255,255,255),1)
            cv2.rectangle(map_panel,(20,40),(400,185),(200,200,200),1)
            for t in boxes[0]:
                if t.local_track_id==selected['id']:
                    w,h=dimensions[0]; x=(t.bbox_xyxy[0]+t.bbox_xyxy[2])/2; y=t.bbox_xyxy[3]
                    cv2.circle(map_panel,(20+int(380*x/w),40+int(145*y/h)),6,(0,255,0),-1)
            cv2.putText(map_panel,'Position is image-relative only; other-camera positions unavailable.',(420,80),0,.55,(0,200,255),1)
            cv2.putText(map_panel,'Click cam1 person | green in cam2/3: POSSIBLE appearance match, not confirmed | Q quit',(10,195),0,.55,(255,255,255),1)
            cv2.imshow('TU Graz preview',np.vstack((np.hstack(panels),map_panel)))
            if cv2.waitKey(1)&0xff in (ord('q'),27): break
            frame_id+=1
    finally:
        for cap in caps: cap.release()
        cv2.destroyAllWindows()


if __name__=='__main__': main()
