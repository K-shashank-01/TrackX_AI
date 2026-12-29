"""Optional BoxMOT tracker adapter with independent per-camera tracker state.

Install the pinned optional dependencies separately. Call update with the same
YOLO detection rows for each tracker when performing a fair benchmark.
"""
import os
from pathlib import Path
import numpy as np
from ai_engine.local_tracker import Track


class BoxMOTTracker:
    def __init__(self, camera_id, tracker_type='botsort', reid_model=None, device='cpu', tracker_factory=None,
                 max_lost_updates=None):
        if not camera_id or tracker_type not in ('botsort','deepocsort'):
            raise ValueError('camera ID and supported tracker type are required')
        self.camera_id=camera_id
        self.tracker_type=tracker_type
        if tracker_factory is None:
            from boxmot import ReIDConfig, create_tracker
            if reid_model is None or not Path(reid_model).is_file():
                raise ValueError('A local pretrained ReID model is required')
            if str(reid_model).lower().endswith('.onnx'):
                os.environ['BOXMOT_REID_BACKEND']='onnxruntime'
                if device.startswith('cuda'):
                    os.environ.setdefault('BOXMOT_REID_ORT_BUCKETS','1,2,4')
            config=ReIDConfig(model=str(reid_model),device=device,allow_download=False)
            # BoxMOT's defaults start a track only above ~.62 confidence, which hides
            # most people found by the lightweight YOLO11n detector. These match
            # config/botsort_reid.yaml.
            options=({'track_high_thresh':.25,'new_track_thresh':.25} if tracker_type=='botsort'
                     else {'det_thresh':.3})
            if max_lost_updates is not None:
                options['max_lost_frames' if tracker_type=='botsort' else 'max_age']=int(max_lost_updates)
            tracker_factory=lambda: create_tracker(tracker_type,backend='python',use_embeddings=True,reid=config,**options)
        self._factory=tracker_factory
        self.reset()

    def reset(self):
        self.tracker=self._factory()
        self.last_frame_id=-1

    def update(self, frame, detections, frame_id):
        if isinstance(frame_id,bool) or not isinstance(frame_id,int) or frame_id <= self.last_frame_id:
            raise ValueError('frames must be supplied in increasing order; reset on seek or reconnect')
        if not isinstance(frame,np.ndarray) or frame.ndim!=3 or frame.shape[2]!=3 or frame.dtype!=np.uint8:
            raise ValueError('frame must be a uint8 BGR image')
        dets=np.asarray(detections,dtype=np.float32)
        if dets.size==0: dets=np.empty((0,6),dtype=np.float32)
        if dets.ndim!=2 or dets.shape[1]!=6 or not np.isfinite(dets).all():
            raise ValueError('detections must be finite N x 6 rows')
        rows=self.tracker.update(dets,frame)
        self.last_frame_id=frame_id
        return [Track(int(row[4]),tuple(float(x) for x in row[:4]),float(row[5]))
                for row in rows if int(row[6])==0]


class BoxMOTLocalTracker:
    """LocalTracker-compatible detector+tracker; each instance owns tracker state."""
    def __init__(self, camera_id, model_path='yolo11n.pt', tracker_type='botsort',
                 reid_model='ai_engine/models/osnet_ain_x1_0_msmt17.onnx',
                 confidence_threshold=.1, device='cpu', detector=None, max_lost_updates=None):
        if not 0 <= confidence_threshold <= 1:
            raise ValueError('confidence threshold must be between zero and one')
        if detector is None:
            from ultralytics import YOLO
            detector=YOLO(model_path)
        self.detector=detector
        self.camera_id=camera_id
        self.device=device
        self.confidence_threshold=confidence_threshold
        self.adapter=BoxMOTTracker(camera_id,tracker_type,reid_model,device,max_lost_updates=max_lost_updates)
        self.frame_id=0

    def reset(self):
        self.adapter.reset()
        self.frame_id=0

    def track(self, frame, inference_size=640):
        return self.update_detection(frame,self.detect([frame],inference_size)[0])

    def detect(self, frames, inference_size=640):
        return self.detector.predict(frames,classes=[0],conf=self.confidence_threshold,
                                     imgsz=inference_size,device=self.device,verbose=False)

    def update_detection(self, frame, result):
        dets=result.boxes.data.cpu().numpy() if result.boxes is not None else np.empty((0,6))
        tracks=self.adapter.update(frame,dets,self.frame_id)
        self.frame_id+=1
        return tracks
