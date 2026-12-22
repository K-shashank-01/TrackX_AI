"""Recorded, PTS-based multi-camera playback feeding the selected-target manager."""
import base64
from datetime import datetime, timezone
import heapq
from math import isfinite
import threading
import time
from pathlib import Path
from uuid import uuid4

import cv2

from backend.identity.target_manager import Evidence

# Keep a local identity through brief missed detections; this is video time,
# not a guarantee that a returning local ID still belongs to the same person.
LOCAL_TRACK_GRACE_S=2.5
REID_SAMPLE_INTERVAL=5
POSSIBLE_MATCH_OBSERVATIONS=3


def foot_point_is_usable(box, other_boxes, frame_size):
    """Approximate foot visibility from box geometry, independent of crop quality."""
    x1,y1,x2,y2=box; width,height=frame_size
    if x1<0 or y1<0 or x2>width or y2>=height-2 or x2<=x1 or y2<=y1:
        return False
    # A partial overlap high on the body should not invalidate visible feet.
    cx=(x1+x2)/2; half_width=(x2-x1)*.25
    foot=(cx-half_width,y2-(y2-y1)*.15,cx+half_width,y2)
    area=(foot[2]-foot[0])*(foot[3]-foot[1])
    for other in other_boxes:
        overlap=max(0,min(foot[2],other[2])-max(foot[0],other[0]))*max(0,min(foot[3],other[3])-max(foot[1],other[1]))
        if overlap/area>.25: return False
    return True


def video_frames(path):
    """Yield frames using actual presentation timestamps, never inferred FPS."""
    import av
    with av.open(str(path)) as container:
        stream=container.streams.video[0]
        first=None
        previous=None
        for index,frame in enumerate(container.decode(stream)):
            if frame.pts is None or frame.time_base is None:
                raise ValueError(f'{path}: frame is missing a presentation timestamp')
            seconds=float(frame.pts*frame.time_base)
            if first is None: first=seconds
            seconds-=first
            if previous is not None and seconds<=previous:
                raise ValueError(f'{path}: non-increasing presentation timestamp')
            previous=seconds
            yield index,seconds,frame.to_ndarray(format='bgr24')


class PlaybackController:
    def __init__(self,target_manager, tracker_factory=None, extractor_factory=None, frame_factory=video_frames):
        self.target=target_manager
        self.tracker_factory=tracker_factory
        self.extractor_factory=extractor_factory
        self.frame_factory=frame_factory
        self.lock=threading.RLock()
        self.stop_flag=threading.Event()
        self.pause_flag=threading.Event()
        self.thread=None
        self.state='idle'
        self.error=None
        self.cameras={}
        self.run_id=None
        self.filter=None
        self.position_target=None
        self.position_camera=None
        self.position_time=None
        self.last_position=None
        self.trajectory=[]
        self.position_visible=False
        self.associator=None
        self.time_quality='unverified: video-relative times'
        self.time_verified=False
        self.max_skew_s=None
        self.camera_ids=()

    def start(self, paths, tracker_name='botsort', device='cpu', timing=None, frame_stride=5, start_time_s=0.0):
        if tracker_name not in ('botsort','deepocsort','bytetrack'):
            raise ValueError('unsupported tracker')
        if not paths or len({Path(path).resolve() for path in paths.values()})!=len(paths):
            raise ValueError('at least one distinct recording per camera is required')
        if isinstance(frame_stride,bool) or not isinstance(frame_stride,int) or not 1<=frame_stride<=30:
            raise ValueError('frame stride must be an integer between 1 and 30')
        if not isfinite(start_time_s) or start_time_s<0:
            raise ValueError('start time must be finite and nonnegative')
        if any(not Path(p).is_file() for p in paths.values()):
            raise ValueError('all requested recording files must exist')
        clocks={}
        if timing is not None:
            from ai_engine.run_manifest import RecordedStream
            if set(timing)!=set(paths): raise ValueError('timing must cover all active cameras')
            for camera,path in paths.items():
                values=timing[camera]
                clocks[camera]=RecordedStream(camera,str(path),'pending','pts',
                    offset_s=values['offset_s'],offset_evidence=values['evidence'],
                    drift_s=values['drift_s'],drift_evidence=values['evidence'],
                    source_duration_s=values['duration_s'])
        shift=max(0.0,-min(clock.offset_s for clock in clocks.values())) if clocks else 0.0
        skews=[value.get(name) for value in (timing or {}).values() for name in ('skew_start_s','skew_end_s')]
        verified=bool(clocks and len(skews)==2*len(paths) and all(value is not None and 0<=value<=.05 for value in skews))
        with self.lock:
            if self.thread and self.thread.is_alive():
                raise RuntimeError('stop the current playback before starting another')
            self.target.clear()
            from backend.identity.fusion import PositionFilter
            from backend.identity.association import CandidateAssociator
            self.filter=PositionFilter(); self.position_target=None; self.position_camera=None
            self.associator=CandidateAssociator()
            self.position_time=None; self.last_position=None; self.trajectory=[]
            self.position_visible=False
            self.run_id=uuid4().hex
            self.camera_ids=tuple(paths)
            self.state='starting'; self.error=None; self.cameras={}
            self.time_verified=verified
            self.max_skew_s=max(skews) if verified else None
            self.time_quality=('operator-supplied offsets and measured skew; verify evidence' if verified else
                               'operator-supplied timing; alignment not independently verified' if clocks else 'unverified: video-relative times')
            self.stop_flag.clear(); self.pause_flag.clear()
            self.thread=threading.Thread(target=self._run,args=(dict(paths),tracker_name,device,clocks,shift,frame_stride,start_time_s),daemon=True)
            self.thread.start()
            return self.run_id

    def _default_tracker(self,camera, tracker_name, device):
        if tracker_name=='bytetrack':
            from ai_engine.local_tracker import LocalTracker
            return LocalTracker(camera,tracker_type='bytetrack')
        from ai_engine.boxmot_tracker import BoxMOTLocalTracker
        return BoxMOTLocalTracker(camera,tracker_type=tracker_name,device=device)

    def _run(self,paths,tracker_name,device,clocks,shift,frame_stride,start_time_s):
        iters={}
        try:
            from ai_engine.appearance_extractor import AppearanceExtractor,crop_from_bbox
            from ai_engine.embedding_quality import evaluate_embedding_quality
            import torch
            torch.set_num_threads(4)
            if device.startswith('cuda') and not torch.cuda.is_available():
                raise ValueError('CUDA was requested but PyTorch cannot access an NVIDIA GPU')
            extractor=self.extractor_factory() if self.extractor_factory else AppearanceExtractor(device='cuda' if device.startswith('cuda') else 'cpu')
            if self.tracker_factory:
                trackers={camera:self.tracker_factory(camera,tracker_name,device) for camera in paths}
            elif tracker_name=='bytetrack':
                trackers={camera:self._default_tracker(camera,tracker_name,device) for camera in paths}
            else:
                from ultralytics import YOLO
                from ai_engine.boxmot_tracker import BoxMOTLocalTracker
                shared_detector=YOLO('yolo11n.pt')
                trackers={camera:BoxMOTLocalTracker(camera,tracker_type=tracker_name,device=device,detector=shared_detector) for camera in paths}
            streams={camera:uuid4().hex for camera in paths}
            def sampled(path):
                for item in self.frame_factory(path):
                    if item[0]%frame_stride==0 and item[1]>=start_time_s:
                        yield item
            iters={camera:iter(sampled(path)) for camera,path in paths.items()}
            def timeline(camera,stamp):
                return clocks[camera].aligned_time(stamp)+shift if clocks else stamp
            queue=[]
            for camera,iterator in iters.items():
                try:
                    index,stamp,frame=next(iterator)
                    heapq.heappush(queue,(timeline(camera,stamp),camera,index,frame,stamp))
                except StopIteration:
                    raise ValueError(f'{camera}: no video frames')
            with self.lock: self.state='running'
            anchor=time.monotonic()-queue[0][0]; paused_at=None
            while queue and not self.stop_flag.is_set():
                if self.pause_flag.is_set():
                    if paused_at is None: paused_at=time.monotonic()
                    self.stop_flag.wait(.05); continue
                if paused_at is not None:
                    anchor+=time.monotonic()-paused_at; paused_at=None
                stamp,camera,index,frame,video_time=heapq.heappop(queue)
                delay=anchor+stamp-time.monotonic()
                while delay>0 and not self.stop_flag.is_set() and not self.pause_flag.is_set():
                    self.stop_flag.wait(min(delay,.05))
                    delay=anchor+stamp-time.monotonic()
                if self.stop_flag.is_set(): break
                if self.pause_flag.is_set():
                    heapq.heappush(queue,(stamp,camera,index,frame,video_time)); continue
                tracks=trackers[camera].track(frame)
                ingest_time=datetime.now(timezone.utc).isoformat()
                with self.target.lock:
                    membership=self.target.members.get(camera)
                    last=self.target.last_by_camera.get(camera)
                if membership and last and not any(t.local_track_id==membership[3] for t in tracks) and stamp-last.source_time_s>LOCAL_TRACK_GRACE_S:
                    self.target.invalidate_camera(camera)
                boxes=[tr.bbox_xyxy for tr in tracks]
                items=[]; candidates=[]; candidate_ids={}
                for n,track in enumerate(tracks):
                    h,w=frame.shape[:2]
                    x1,y1,x2,y2=track.bbox_xyxy
                    if not all(isfinite(v) for v in (x1,y1,x2,y2)):
                        continue
                    clipped=(max(0.0,x1),max(0.0,y1),min(float(w),x2),min(float(h),y2))
                    if clipped[2]<=clipped[0] or clipped[3]<=clipped[1]:
                        continue
                    feet_usable=foot_point_is_usable(track.bbox_xyxy,boxes[:n]+boxes[n+1:],(w,h))
                    feature=None; quality=0.0; reference_reason=None
                    try:
                        result=evaluate_embedding_quality(frame,track.bbox_xyxy,track.confidence,
                                                          boxes[:n]+boxes[n+1:])
                        if result.accepted: quality=1.0
                        # Before selection, every clear current crop is selectable.
                        # Afterwards, appearance checks are sampled every five frames.
                        if not result.accepted:
                            reference_reason=', '.join(result.reasons)
                        elif self.target.global_id is not None and index%REID_SAMPLE_INTERVAL!=0:
                            reference_reason='appearance is not sampled on this frame'
                        if result.accepted and (self.target.global_id is None or index%REID_SAMPLE_INTERVAL==0):
                            feature=extractor.extract(crop_from_bbox(frame,track.bbox_xyxy))
                            if feature is None: reference_reason='appearance extraction failed'
                    except (ValueError,cv2.error):
                        reference_reason='invalid person crop'
                    obs_id=f'{self.run_id}:{camera}:{streams[camera]}:{index}:{track.local_track_id}'
                    e=Evidence(obs_id,self.run_id,streams[camera],camera,track.local_track_id,0,index,
                               stamp,clipped,feature,quality,feet_usable)
                    self.target.record(e)
                    if feature is not None:
                        from backend.identity.association import Candidate
                        from backend.identity.calibration_api import registry
                        position=registry.project(camera,e.bbox,(frame.shape[1],frame.shape[0]),feet_usable)
                        candidates.append(Candidate(e.member,e.embedding,position_m=position,source_time_s=stamp,quality=quality))
                        candidate_ids[e.member]=obs_id
                    items.append({'observation_id':obs_id,'local_track_id':track.local_track_id,
                                  'frame_id':index,'source_time_s':stamp,'bbox_xyxy':list(clipped),
                                  'reference_available':feature is not None,'reference_reason':reference_reason,'feet_visible':feet_usable,
                                  'ingest_time_utc':ingest_time,'time_quality':self.time_quality})
                shadow=None
                if candidates and self.target.global_id and camera not in self.target.members:
                    from backend.identity.calibration_api import registry
                    from backend.identity.gating import reachable
                    with self.target.lock:
                        refs=self.target.original_references
                        confirmed=dict(self.target.last_reliable_by_camera)
                        active=set(self.target.members)
                    calibration=registry.snapshot()
                    # A same-camera return has a common source clock. Other cameras
                    # still require verified inter-camera timing; unrelated cameras
                    # should not prevent a calibrated pair from matching.
                    statuses=calibration.get('cameras',{})
                    same_camera=confirmed.get(camera)
                    same_ready=(not self.time_verified and same_camera is not None and
                                camera not in active and statuses.get(camera)=='validated by supplied points')
                    ready=(len(candidates)==len(tracks) and
                           statuses.get(camera)=='validated by supplied points' and
                           (self.time_verified or same_ready))
                    known=[]; joint_missing=False
                    if ready:
                        for other,prior in confirmed.items():
                            if (not self.time_verified and other!=camera) or statuses.get(other)!='validated by supplied points': continue
                            view=self.cameras.get(other)
                            if view is None:
                                if other in active and abs(stamp-prior.source_time_s)<=.05: joint_missing=True
                                continue
                            pos=registry.project(other,prior.bbox,(view['width'],view['height']),prior.feet_visible is True)
                            if pos is not None: known.append((prior.source_time_s,other,pos))
                            elif other in active and abs(stamp-prior.source_time_s)<=.05: joint_missing=True
                    latest=max(known,default=None,key=lambda entry:entry[0])
                    skew=self.max_skew_s if self.time_verified else 0.0
                    epsilon=(registry.error_m[camera]['p95']+registry.error_m[latest[1]]['p95']+
                             2.5*skew) if ready and latest else None
                    shadow=self.associator.evaluate(camera,candidates,refs,
                        latest[2] if latest else None,latest[0] if latest else None,epsilon,
                        timing_verified=ready,calibration_verified=ready)
                    shadow={**shadow,'sampled_at':stamp}
                    if len(candidates)!=len(tracks):
                        shadow['reason']='some visible people lack clear appearance samples; '+shadow.get('reason','')
                    if shadow.get('status')=='eligible':
                        chosen=next(c for c in candidates if c.key==shadow['key'])
                        joint=not joint_missing and all(reachable(pos,chosen.position_m,stamp-time_s,
                                  registry.error_m[camera]['p95']+registry.error_m[other]['p95']+
                                  2.5*skew) is True
                                  for time_s,other,pos in known if other in active and abs(stamp-time_s)<=.05)
                        if joint:
                            self.target.confirm_gated_candidate(candidate_ids[chosen.key])
                            shadow={**shadow,'status':'confirmed','confirmed':True}
                    if shadow.get('key'):
                        for item in items:
                            if item['local_track_id']==shadow['key'][3]:
                                item['candidate_score']=shadow['score']
                elif self.target.global_id and camera not in self.target.members and index%REID_SAMPLE_INTERVAL!=0:
                    # Preserve a recent tentative match between sampled frames,
                    # only while that exact local track remains visible.
                    previous=self.cameras.get(camera) or {}
                    cached=previous.get('shadow_match') or {}
                    key=cached.get('key')
                    age=stamp-cached.get('sampled_at',stamp)
                    if (cached.get('status')=='candidate' and key and 0<=age<=.5 and
                            any(item['local_track_id']==key[3] for item in items)):
                        shadow=cached
                        for item in items:
                            if item['local_track_id']==key[3]: item['candidate_score']=cached['score']
                if self.target.global_id and camera not in self.target.members and shadow is None:
                    shadow={'status':'unresolved','reason':'waiting for a clear sampled appearance' if tracks else 'no person detected'}
                ok,jpeg=cv2.imencode('.jpg',frame,[int(cv2.IMWRITE_JPEG_QUALITY),75])
                if not ok: raise ValueError(f'{camera}: could not encode preview')
                h,w=frame.shape[:2]
                with self.lock:
                    self.cameras[camera]={'frame_id':index,'video_time_s':video_time,'source_time_s':stamp,'width':w,'height':h,
                        'image_base64':base64.b64encode(jpeg).decode('ascii'),'tracks':items,'shadow_match':shadow,
                        '_updated_monotonic':time.monotonic()}
                try:
                    next_index,next_time,next_frame=next(iters[camera])
                    heapq.heappush(queue,(timeline(camera,next_time),camera,next_index,next_frame,next_time))
                except StopIteration:
                    with self.lock: self.cameras[camera]['ended']=True
            with self.lock:
                self.state='stopped' if self.stop_flag.is_set() else 'finished'
                if self.stop_flag.is_set():
                    self.target.clear(); self.cameras={}; self.trajectory=[]; self.last_position=None
        except Exception as error:
            with self.lock:
                if self.stop_flag.is_set():
                    self.state='stopped'; self.target.clear(); self.cameras={}; self.trajectory=[]; self.last_position=None
                else:
                    self.state='error'; self.error=f'{type(error).__name__}: {error}'
        finally:
            for iterator in iters.values():
                close=getattr(iterator,'close',None)
                if close is not None: close()

    def pause(self, paused):
        if paused: self.pause_flag.set()
        else: self.pause_flag.clear()

    def stop(self):
        self.stop_flag.set()
        self.pause_flag.clear()
        with self.lock:
            if not self.thread or not self.thread.is_alive():
                self.target.clear(); self.cameras={}; self.trajectory=[]; self.last_position=None
                self.state='stopped'

    def snapshot(self):
        with self.lock:
            from backend.identity.calibration_api import registry
            from backend.identity.fusion import Position,fuse_positions
            target=self.target.snapshot()
            status=registry.snapshot()
            calibrated=sum(status.get('cameras',{}).get(camera)=='validated by supplied points' for camera in self.camera_ids)
            target={**target,'cross_camera_auto_confirmation':bool(self.time_verified and calibrated>=2)}
            if target['global_track_id']!=self.position_target:
                self.position_target=target['global_track_id']; self.position_camera=None
                self.position_time=None; self.last_position=None; self.trajectory=[]
                self.position_visible=False
                if self.filter: self.filter.reset()
            candidates=[]; stale_candidates=[]
            for member in target['memberships']:
                camera=member['camera_id']; view=self.cameras.get(camera)
                if not view: continue
                track=next((item for item in view['tracks'] if item['local_track_id']==member['local_track_id']),None)
                if track is not None:
                    stale=view.get('ended') or (self.state=='running' and not self.pause_flag.is_set() and time.monotonic()-view.get('_updated_monotonic',0)>2)
                    (stale_candidates if stale else candidates).append((camera,view,track))
            position=None
            measurements=[]
            for camera,view,track in candidates:
                world=registry.project(camera,track['bbox_xyxy'],(view['width'],view['height']),track['feet_visible'])
                if world is not None:
                    error=registry.error_m[camera]['p95']
                    measurements.append(Position(camera,world[0],world[1],track['source_time_s'],max(error*error,1e-6)))
            # Unsynchronized views are never fused. An individual validated view is
            # still useful, but a change of camera starts a new trajectory segment.
            if not self.time_verified and len(measurements)>1:
                # Keep one observed camera (membership order prefers the selected
                # view); never fuse positions across unverified clocks.
                measurements=measurements[:1]
            fused=fuse_positions(measurements,max_skew_s=.05) if measurements else None
            if fused is not None and self.filter is not None:
                    camera=fused['source_camera_ids'][0]
                    mode='aligned' if self.time_verified else camera
                    if self.position_camera!=mode or not self.position_visible:
                        self.filter.reset(); self.position_camera=mode; self.position_time=None
                    stamp=fused['source_time_s']
                    if self.position_time is None or stamp>self.position_time:
                        smoothed,reset=self.filter.update(fused['x'],fused['y'],stamp,fused['variance'])
                        self.position_time=stamp
                        self.last_position={'x_m':smoothed[0],'y_m':smoothed[1],'raw_x_m':fused['x'],
                            'raw_y_m':fused['y'],'camera_id':camera,'source_camera_ids':fused['source_camera_ids'],
                            'excluded_camera_ids':fused['excluded_camera_ids'],'source_time_s':stamp,
                            'status':'fused observation' if len(fused['source_camera_ids'])>1 else 'single-camera observed',
                            'position_method':'estimated bounding-box bottom center','break_before':reset}
                        self.trajectory.append(self.last_position)
                        self.trajectory=self.trajectory[-1000:]
                    if self.position_time == stamp: position=self.last_position
            self.position_visible=position is not None
            # A box bottom is only an estimate when the feet are obscured. Display
            # it separately, never as a measurement or an input to the filter.
            provisional=None; fallback_last=None
            if position is None:
                for camera,view,track in candidates:
                    if not track.get('feet_visible',False):
                        world=registry.project(camera,track['bbox_xyxy'],(view['width'],view['height']),True)
                        if world is not None:
                            provisional={'x_m':world[0],'y_m':world[1],'camera_id':camera,
                                'source_time_s':track['source_time_s'],'status':'estimated; feet uncertain','reason':'Estimated position only: the person’s feet may be obscured.'}
                            break
                # A repeated appearance match may be displayed as an estimate,
                # but is not added to target memberships, filtering or history.
                possibilities=[]
                for camera,view in self.cameras.items():
                    shadow=view.get('shadow_match') or {}
                    key=shadow.get('key')
                    stale=view.get('ended') or (self.state=='running' and not self.pause_flag.is_set() and time.monotonic()-view.get('_updated_monotonic',0)>2)
                    if stale or not key or shadow.get('status')!='candidate' or shadow.get('observations',0)<POSSIBLE_MATCH_OBSERVATIONS: continue
                    track=next((item for item in view['tracks'] if item['local_track_id']==key[3]),None)
                    if track is None: continue
                    world=registry.project(camera,track['bbox_xyxy'],(view['width'],view['height']),True)
                    if world is not None:
                        possibilities.append((shadow['score'],camera,track,world,shadow.get('reason','identity is unconfirmed')))
                possibilities.sort(key=lambda item:item[0],reverse=True)
                if provisional is None and possibilities and (len(possibilities)==1 or possibilities[0][0]-possibilities[1][0]>=.08):
                    score,camera,track,world,why=possibilities[0]
                    provisional={'x_m':world[0],'y_m':world[1],'camera_id':camera,
                        'source_time_s':track['source_time_s'],'status':'possible identity match',
                        'reason':f'Possible identity match, not confirmed: {why}.'}
                if self.last_position is None:
                    for camera,view,track in stale_candidates:
                        world=registry.project(camera,track['bbox_xyxy'],(view['width'],view['height']),True)
                        if world is not None:
                            fallback_last={'x_m':world[0],'y_m':world[1],'camera_id':camera,
                                'source_time_s':track['source_time_s'],
                                'status':'last seen; estimated feet' if not track.get('feet_visible',False) else 'last seen'}
                            break
            reason=None
            if target['global_track_id'] and position is None:
                if provisional: reason=provisional['reason']
                elif self.last_position or fallback_last: reason='Showing the last available position; the current camera frame is stale or the person is not visible.'
                elif candidates:
                    camera,view,track=candidates[0]
                    if status.get('cameras',{}).get(camera)!='validated by supplied points':
                        reason=f'{camera} has no validated calibration.'
                    else: reason=f'{camera}: estimated foot point is outside calibrated coverage or cannot be projected.'
                elif stale_candidates:
                    camera,view,track=stale_candidates[0]
                    if status.get('cameras',{}).get(camera)!='validated by supplied points':
                        reason=f'{camera}: the frame is old and the camera has no validated calibration.'
                    else:
                        reason=f'{camera}: the frame is old and the estimated foot point is outside calibrated coverage or cannot be projected.'
                else: reason='Waiting for the selected person in an available camera frame.'
            if not candidates and target['global_track_id']:
                target={**target,'identity_status':'STALE' if stale_candidates else 'LOST'}
            return {'run_id':self.run_id,'state':self.state,'paused':self.pause_flag.is_set(),
                    'error':self.error,'time_quality':self.time_quality,
                    'cameras':{camera:{key:value for key,value in view.items() if key!='_updated_monotonic'}
                               for camera,view in self.cameras.items()},'target':target,'position':position,
                    'last_known_position':(self.last_position or fallback_last) if position is None and not provisional else None,
                    'provisional_position':provisional,'position_reason':reason,
                    'trajectory':list(self.trajectory)}
