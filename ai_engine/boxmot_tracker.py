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
                 shared_osnet=None):
        if not camera_id or tracker_type not in ('botsort','botsort_fixed','deepocsort'):
            raise ValueError('camera ID and supported tracker type are required')
        self.camera_id=camera_id
        self.tracker_type=tracker_type
        self.shared_osnet=shared_osnet
        if tracker_factory is None:
            from boxmot import ReIDConfig, create_tracker
            if reid_model is None or not Path(reid_model).is_file():
                raise ValueError('A local pretrained ReID model is required')
            if str(reid_model).lower().endswith('.onnx'):
                os.environ['BOXMOT_REID_BACKEND']='onnxruntime'
                if device.startswith('cuda'):
                    os.environ.setdefault('BOXMOT_REID_ORT_BUCKETS','1,2,4')
            config=ReIDConfig(model=str(reid_model),device=device,allow_download=False)
            fixed=tracker_type=='botsort_fixed'
            options={'use_cmc':False,'track_high_thresh':.40,'new_track_thresh':.45} if fixed else {}
            tracker_factory=lambda: create_tracker('botsort' if fixed else tracker_type,
                                                    backend='python',use_embeddings=True,reid=config,**options)
        self._factory=tracker_factory
        self.reset()

    def reset(self):
        self.tracker=self._factory()
        self.last_frame_id=-1
        self._appearances={}

    def appearance_for(self, local_track_id):
        """Current matched detection only; never return a track's rolling feature."""
        return self._appearances.get(local_track_id)

    def _update_shared(self, frame, dets):
        import torch
        from boxmot.structures import Boxes, Detections

        # These rows cannot enter either tracker pass. Avoid running OSNet on
        # them, and discard degenerate boxes before extracting pixel crops.
        threshold = (getattr(self.tracker, 'track_low_thresh', 0.) if self.tracker_type != 'deepocsort'
                     else getattr(self.tracker, 'det_thresh', 0.))
        h, w = frame.shape[:2]
        valid = ((dets[:, 4] > threshold) &
                 (np.minimum(dets[:, 2], w) > np.maximum(dets[:, 0], 0)) &
                 (np.minimum(dets[:, 3], h) > np.maximum(dets[:, 1], 0)))
        dets = dets[valid]
        # BoT-SORT's low-confidence pass is motion-only. Keep those rows
        # aligned for association without computing or caching fake features.
        high = getattr(self.tracker, 'track_high_thresh', 0.) if self.tracker_type != 'deepocsort' else 0.
        use = dets[:,4] > high
        from ai_engine.appearance_extractor import EMBEDDING_DIM
        features = np.zeros((len(dets), EMBEDDING_DIM), dtype=np.float32)
        if use.any():
            features[use] = self.shared_osnet.detection_features(frame, dets[use,:4])
        # BoxMOT 26 accepts precomputed embeddings on canonical Detections.
        # Keep our copy independent of the tracker's feature smoothing.
        enriched = Detections(
            geometry=Boxes(torch.from_numpy(dets[:, :4].copy())),
            scores=torch.from_numpy(dets[:, 4].copy()),
            class_ids=torch.from_numpy(dets[:, 5].astype(np.int64)),
            embeddings=torch.from_numpy(features.copy()),
        )
        rows = self.tracker.update(enriched, frame).to_aabb_rows().numpy()
        for row in rows:
            # Output column 7 indexes this update's input, not a track ID.
            index = int(row[7])
            if (row[6] == 0 and row[7] == index and 0 <= index < len(dets)
                    and use[index] and dets[index, 5] == 0):
                self._appearances[int(row[4])] = features[index]
        return rows

    def update(self, frame, detections, frame_id):
        self._appearances.clear()
        if isinstance(frame_id,bool) or not isinstance(frame_id,int) or frame_id <= self.last_frame_id:
            raise ValueError('frames must be supplied in increasing order; reset on seek or reconnect')
        if not isinstance(frame,np.ndarray) or frame.ndim!=3 or frame.shape[2]!=3 or frame.dtype!=np.uint8:
            raise ValueError('frame must be a uint8 BGR image')
        dets=np.asarray(detections,dtype=np.float32)
        if dets.size==0: dets=np.empty((0,6),dtype=np.float32)
        if dets.ndim!=2 or dets.shape[1]!=6 or not np.isfinite(dets).all():
            raise ValueError('detections must be finite N x 6 rows')
        rows=(self._update_shared(frame,dets) if self.shared_osnet is not None
              else self.tracker.update(dets,frame))
        self.last_frame_id=frame_id
        return [Track(int(row[4]),tuple(float(x) for x in row[:4]),float(row[5]))
                for row in rows if int(row[6])==0]


class BoxMOTLocalTracker:
    """LocalTracker-compatible detector+tracker; each instance owns tracker state."""
    def __init__(self, camera_id, model_path='yolo11n.pt', tracker_type='botsort',
                 reid_model='ai_engine/models/osnet_ain_x1_0_msmt17.onnx',
                 confidence_threshold=.1, device='cpu', detector=None, shared_osnet=None):
        if not 0 <= confidence_threshold <= 1:
            raise ValueError('confidence threshold must be between zero and one')
        if detector is None:
            from ultralytics import YOLO
            detector=YOLO(model_path)
        self.detector=detector
        self.camera_id=camera_id
        self.device=device
        self.confidence_threshold=confidence_threshold
        self.adapter=BoxMOTTracker(camera_id,tracker_type,reid_model,device,shared_osnet=shared_osnet)
        self.frame_id=0

    def appearance_for(self, local_track_id):
        return self.adapter.appearance_for(local_track_id)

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
