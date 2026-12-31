"""Shared selected-target processing for recorded PTS and asynchronous live batches."""
import base64
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from dataclasses import replace
from datetime import datetime, timezone
import heapq
from math import isfinite
import threading
import time
from pathlib import Path
from uuid import uuid4

import cv2

from backend.identity.target_manager import Evidence
from backend.live_source import LiveSource
from backend.dav_timing import DavClock, dav_frames
from backend.metrics import Metrics
from backend.identity.fusion import MotionGate, PositionFilter
from backend.identity.return_search import ReturnSearch, torso_colour

# Keep a local identity through brief missed detections; this is video time,
# not a guarantee that a returning local ID still belongs to the same person.
LOCAL_TRACK_GRACE_S=.4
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


def unscored_excluded(items, scored_ids, project, origin, elapsed, uncertainty):
    """Only exclude an unscored bystander if their feet prove they are out of reach."""
    from backend.identity.gating import reachable
    if origin is None or not 0 < elapsed <= 3:
        return False
    for item in items:
        if item['local_track_id'] in scored_ids:
            continue
        if not item['feet_visible'] or reachable(origin,project(item['bbox_xyxy']),elapsed,uncertainty) is not False:
            return False
    return True


class RecordingError(ValueError):
    """An operator-facing decoder failure without local paths."""


def video_frames(path, *, on_repair=None, defer_conversion=False):
    """Read a single local channel, preserving its presentation intervals."""
    import av
    dav=Path(path).suffix.lower()=='.dav'
    if dav and 'dhav' not in av.formats_available:
        raise RecordingError('This PyAV installation lacks the DHAV reader.')
    try:
        with av.open(str(path), format='dhav' if dav else 'mov') as container:
            if not container.streams.video:
                raise RecordingError('No video stream found. Export a single playable camera channel.')
            if dav and len(container.streams.video)!=1:
                raise RecordingError('Export one DAV file per camera channel.')
            stream=container.streams.video[0]
            first=previous=None
            clock=DavClock(stream.average_rate or stream.guessed_rate) if dav else None
            frames=dav_frames(container,stream,clock) if dav else container.decode(stream)
            reported=0
            for index,frame in enumerate(frames):
                stamp=frame.pts*frame.time_base if frame.pts is not None and frame.time_base else None
                if clock is not None:
                    seconds=clock.advance(stamp)
                    if on_repair and clock.repairs!=reported:
                        reported=clock.repairs
                        on_repair(reported)
                else:
                    if stamp is None:
                        raise RecordingError('Missing presentation timestamp. Re-export the recording.')
                    if first is None: first=stamp
                    seconds=float(stamp-first)
                    if previous is not None and seconds<=previous:
                        raise RecordingError('Non-increasing presentation timestamp. Re-export the recording.')
                previous=seconds
                yield index,seconds,frame if defer_conversion else frame.to_ndarray(format='bgr24')
            if previous is None:
                raise RecordingError('No decodable frames. Check the recording or re-export as MP4.')
    except (av.error.FFmpegError, OSError) as exc:
        kind='DAV' if dav else 'MP4'
        raise RecordingError(f'Cannot decode {kind}. Check for damage, encryption or an unsupported '
                             'format. Try a single-channel MP4 export from the recorder.') from exc


class PlaybackController:
    def __init__(self,target_manager, tracker_factory=None, extractor_factory=None, frame_factory=video_frames):
        self.target=target_manager
        self.metrics=Metrics()
        self.motion=MotionGate()
        self.tracker_factory=tracker_factory
        self.tracker_name=None
        self.device=None
        self.extractor_factory=extractor_factory
        self.frame_factory=frame_factory
        self.lock=threading.RLock()
        self.stop_flag=threading.Event()
        self.pause_flag=threading.Event()
        self.thread=None
        self.state='idle'
        self.error=None
        self.cameras={}
        self.calibration_frames={}
        self.playback_samples=deque(maxlen=240)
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
        self.timing_repairs={}
        self.max_skew_s=None
        self.camera_ids=()
        self.live_calibration=None
        self.position_floor=None

    def _calibration(self):
        if self.live_calibration is not None:
            return self.live_calibration
        from backend.identity.calibration_api import registry
        return registry

    def _map_view(self):
        registry = self._calibration()
        return registry.read_view() if hasattr(registry, 'read_view') else registry

    def start_live(self, camera_ids, source, device='cuda:0'):
        """Take ownership of the source once the run starts."""
        cameras=tuple(camera_ids)
        if not cameras or len(set(cameras))!=len(cameras):
            raise ValueError('distinct live camera IDs are required')
        return self._launch(dict.fromkeys(cameras),'botsort',device,{},0,1,0,False,[],source)

    def start(self, paths, tracker_name='botsort', device='cpu', timing=None, frame_stride=5, start_time_s=0.0, start_offsets_s=None,
              detector='yolo11n', inference='pytorch'):
        from ai_engine.detectors import validate
        validate(detector,inference,device,tracker_name)
        if tracker_name not in ('botsort','botsort_fixed','deepocsort','bytetrack'):
            raise ValueError('unsupported tracker')
        if not paths or len({Path(path).resolve() for path in paths.values()})!=len(paths):
            raise ValueError('at least one distinct recording per camera is required')
        if isinstance(frame_stride,bool) or not isinstance(frame_stride,int) or not 1<=frame_stride<=30:
            raise ValueError('frame stride must be an integer between 1 and 30')
        if not isfinite(start_time_s) or start_time_s<0:
            raise ValueError('start time must be finite and nonnegative')
        if any(not Path(p).is_file() for p in paths.values()):
            raise ValueError('all requested recording files must exist')
        trims={}
        if start_offsets_s is not None:
            if timing is not None:
                raise ValueError('Choose manual start offsets or measured timing, not both')
            if len(start_offsets_s)!=len(paths) or any(not isfinite(t) or t<0 for t in start_offsets_s):
                raise ValueError('Enter one nonnegative start offset in seconds per camera')
            trims=dict(zip(paths,start_offsets_s))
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
        return self._launch(dict(paths),tracker_name,device,clocks,shift,frame_stride,start_time_s,verified,skews,
                            trims=trims,detector=detector,inference=inference)

    def _launch(self,paths,tracker_name,device,clocks,shift,frame_stride,start_time_s,verified,skews,source=None,trims=None,
                detector='yolo11n',inference='pytorch'):
        from backend.identity.calibration_api import CalibrationRegistry
        with self.lock:
            if self.thread and self.thread.is_alive():
                raise RuntimeError('stop the current playback before starting another')
            self.live_calibration=CalibrationRegistry() if source is not None else None
            self.target.clear()
            from backend.identity.association import CandidateAssociator
            self.filter=PositionFilter(); self.position_target=None; self.position_camera=None
            self.associator=CandidateAssociator()
            self.position_time=None; self.last_position=None; self.trajectory=[]
            self.position_visible=False
            self.run_id=uuid4().hex
            self.tracker_name=tracker_name
            self.detector=detector
            self.inference=inference
            self.frame_stride=frame_stride
            self.trims=trims or {}
            self.device=device
            self.camera_ids=tuple(paths)
            self.metrics.begin(self.run_id, 'live' if source is not None else 'recorded', self.camera_ids)
            self.state='starting'; self.error=None; self.cameras={}
            self.calibration_frames={}
            self.playback_samples.clear()
            self.time_verified=verified
            self.timing_repairs={}
            self.max_skew_s=max(skews) if verified else None
            self.time_quality=('operator-supplied offsets and measured skew; verify evidence' if verified else
                               'operator-supplied timing; alignment not independently verified' if clocks else 'unverified: video-relative times')
            self.stop_flag.clear(); self.pause_flag.clear()
            if self.trims:
                self.time_quality='unverified: manual recording alignment'
            if source is not None:
                self.time_quality='unverified: laptop arrival times'
            self.thread=threading.Thread(target=self._run,args=(paths,tracker_name,device,clocks,shift,frame_stride,start_time_s,source),daemon=True)
            self.thread.start()
            return self.run_id

    def _default_tracker(self,camera, tracker_name, device):
        if tracker_name=='bytetrack':
            from ai_engine.local_tracker import LocalTracker
            return LocalTracker(camera,tracker_type='bytetrack',device=device)
        from ai_engine.boxmot_tracker import BoxMOTLocalTracker
        return BoxMOTLocalTracker(camera,tracker_type=tracker_name,device=device)

    def _retire_stream(self,camera,stream):
        """Keep selected references, but invalidate cached clicks and local IDs."""
        with self.lock, self.target.lock:
            self.cameras.pop(camera,None)
            self.target.invalidate_camera(camera)
            self.target.operator_views.pop(camera,None)
            self.target.last_reliable_by_camera.pop(camera,None)
            self.target.stream_progress.pop((self.run_id,camera,stream),None)
            expired=[key for key,e in self.target.observations.items() if e.stream_session_id==stream]
            for key in expired:
                self.target.observations.pop(key)
                self.target.pending_crops.pop(key,None)
            with self.live_calibration.lock:
                floor=self.live_calibration.floor
                if floor and camera in floor.calibrations:
                    floor.calibrations[camera]=replace(floor.calibrations[camera],validated=False)
                    floor.statuses[camera]='revalidate after reconnect'
                    self.live_calibration.error_m.pop(camera,None)

    def _run(self,paths,tracker_name,device,clocks,shift,frame_stride,start_time_s,source=None):
        iters={}
        pool=None
        try:
            live=source is not None
            registry=self._map_view()
            association_floor=getattr(registry,'floor',None)
            from ai_engine.appearance_extractor import AppearanceExtractor,crop_from_bbox
            from ai_engine.embedding_quality import evaluate_embedding_quality
            import torch
            torch.set_num_threads(4)
            if device.startswith('cuda') and not torch.cuda.is_available():
                raise ValueError('CUDA was requested but PyTorch cannot access an NVIDIA GPU')
            shared=not self.tracker_factory and not self.extractor_factory and tracker_name!='bytetrack'
            if shared:
                from ai_engine.shared_osnet import SharedOSNet
                extractor=SharedOSNet(device=device)
            else:
                extractor=self.extractor_factory() if self.extractor_factory else AppearanceExtractor(device='cuda' if device.startswith('cuda') else 'cpu')
            if self.tracker_factory:
                trackers={camera:self.tracker_factory(camera,tracker_name,device) for camera in paths}
            elif tracker_name=='bytetrack':
                trackers={camera:self._default_tracker(camera,tracker_name,device) for camera in paths}
            else:
                from ai_engine.detectors import load_detector
                from ai_engine.boxmot_tracker import BoxMOTLocalTracker
                shared_detector=load_detector(self.detector,self.inference,device)
                trackers={camera:BoxMOTLocalTracker(camera,tracker_type=tracker_name,device=device,detector=shared_detector,
                                                    shared_osnet=extractor if shared else None) for camera in paths}
            batch_cuda = not self.tracker_factory and tracker_name!='bytetrack' and device.startswith('cuda')
            if live or (len(paths)>1 and self.tracker_factory):
                batch_cuda=all(hasattr(t,'detect') and hasattr(t,'update_detection') for t in trackers.values())
            pending = {}
            association_target=None
            return_search=ReturnSearch()
            last_ground={}
            last_search={}
            last_check={}
            streams={camera:uuid4().hex for camera in paths}
            def recording(camera, path, repaired):
                try:
                    if self.frame_factory is video_frames:
                        yield from video_frames(path,on_repair=repaired,defer_conversion=True)
                    else:
                        yield from self.frame_factory(path)
                except RecordingError as exc:
                    raise RecordingError(f'{camera}: {exc}') from exc

            def sampled(camera, path):
                # Recorded frame retrieval includes file I/O and conversion.
                # Stride and seek exclusions are deliberate, not stream drops.
                started=time.perf_counter()
                first_index=None
                repairs=0
                def repaired(count):
                    nonlocal repairs
                    repairs=count
                start=start_time_s+self.trims.get(camera,0.)
                for index,seconds,frame in recording(camera,path,repaired):
                    if self.stop_flag.is_set():
                        return
                    if first_index is None and seconds+1e-9>=start:
                        first_index=index
                    keep=first_index is not None and (index-first_index)%frame_stride==0
                    if keep and self.frame_factory is video_frames:
                        frame=frame.to_ndarray(format='bgr24')
                    self.metrics.input(camera, (time.perf_counter()-started)*1000)
                    if keep:
                        yield index,seconds,frame,repairs
                    started=time.perf_counter()
            if live:
                if isinstance(source, LiveSource):
                    source.metrics=self.metrics
                batches=iter(source.batches(self.stop_flag))
                epochs={}
                processed={}
            else:
                iters={camera:iter(sampled(camera,path)) for camera,path in paths.items()}
            # Each file has at most one outstanding read. Only the scheduler
            # mutates tracker state, in timestamp order, even under GPU load.
            reads={}
            if len(iters)>1 and self.frame_factory is video_frames:
                pool=ThreadPoolExecutor(max_workers=min(4,len(iters)),thread_name_prefix='recording')
                reads={cam:pool.submit(next,it,None) for cam,it in iters.items()}
            def read_next(cam):
                row=next(iters[cam],None) if pool is None else reads.pop(cam).result()
                if row is None:
                    raise StopIteration
                if pool is not None:
                    reads[cam]=pool.submit(next,iters[cam],None)
                index,seconds,frame,repairs=row
                if repairs:
                    with self.lock:
                        self.timing_repairs[cam]=repairs
                        self.time_verified=False
                        self.max_skew_s=None
                        self.time_quality='unverified: estimated DAV timestamps'
                return index,seconds,frame
            def timeline(camera,stamp):
                if not clocks: return max(0.,stamp-self.trims.get(camera,0.))
                clock=clocks[camera]
                if camera in self.timing_repairs and stamp>clock.source_duration_s:
                    # After a reset the estimated timeline may outlast supplied evidence.
                    return clock.aligned_time(clock.source_duration_s)+shift+(stamp-clock.source_duration_s)
                return clock.aligned_time(stamp)+shift
            queue=[]
            for camera,iterator in iters.items():
                try:
                    index,stamp,frame=read_next(camera)
                    heapq.heappush(queue,(timeline(camera,stamp),camera,index,frame,stamp))
                except StopIteration:
                    raise ValueError(f'{camera}: no frames at this start time. Check the offset and duration.')
            with self.lock: self.state='running'
            anchor=0 if live else time.monotonic()-queue[0][0]
            paused_at=None
            group={}
            originals={}
            refill=[]
            def publish():
                nonlocal anchor
                if not group: return
                now=time.monotonic()
                with self.lock:
                    if not self.cameras:
                        # Engine warm-up is not playback time. Don't race through
                        # the opening seconds to compensate for model loading.
                        anchor=now-group_start
                    for view in group.values():
                        view['_updated_monotonic']=now
                    self.playback_samples.append((now,group_start))
                    while len(self.playback_samples)>2 and now-self.playback_samples[0][0]>5:
                        self.playback_samples.popleft()
                    self.cameras.update(group)
                    self.calibration_frames.update(originals)
                    if self.target.global_id:
                        self.snapshot()
                group.clear()
                originals.clear()
            def refill_queue():
                for cam in refill:
                    try:
                        idx,pts,image=read_next(cam)
                        heapq.heappush(queue,(timeline(cam,pts),cam,idx,image,pts))
                    except StopIteration:
                        if cam in group:
                            group[cam]['ended']=True
                        else:
                            with self.lock: self.cameras[cam]['ended']=True
                refill.clear()
            while (live or queue) and not self.stop_flag.is_set():
                if not queue:
                    batch=next(batches,None)
                    if batch is None or self.stop_flag.is_set(): break
                    seen=set()
                    for item in batch:
                        camera=item.camera
                        if camera not in trackers or camera in seen:
                            raise ValueError('expected at most one frame per configured camera')
                        seen.add(camera)
                        if camera in epochs and epochs[camera]!=item.epoch:
                            self._retire_stream(camera,streams[camera])
                            streams[camera]=uuid4().hex
                            last_ground.pop(camera,None)
                            last_search.pop(camera,None)
                            self.associator.reset_camera(camera)
                            processed.pop(camera,None)
                            trackers[camera].reset()
                        epochs[camera]=item.epoch
                        heapq.heappush(queue,(item.timestamp,camera,item.sequence,item.image,item.timestamp))
                    if not queue: continue
                if self.pause_flag.is_set() and not group:
                    if paused_at is None: paused_at=time.monotonic()
                    self.stop_flag.wait(.05); continue
                if paused_at is not None:
                    anchor+=time.monotonic()-paused_at; paused_at=None
                    with self.lock: self.playback_samples.clear()
                stamp,camera,index,frame,video_time=heapq.heappop(queue)
                delay=0 if live or group else anchor+stamp-time.monotonic()
                while delay>0 and not self.stop_flag.is_set() and not self.pause_flag.is_set():
                    self.stop_flag.wait(min(delay,.05))
                    delay=anchor+stamp-time.monotonic()
                if self.stop_flag.is_set(): break
                if self.pause_flag.is_set() and not group:
                    heapq.heappush(queue,(stamp,camera,index,frame,video_time)); continue
                processing_started=time.perf_counter()
                tracker=trackers[camera]
                # Dropped input frames must not starve periodic appearance checks.
                sample_index=index
                if live:
                    sample_index=processed.get(camera,0)
                    processed[camera]=sample_index+1
                if batch_cuda:
                    # Only batch detection. Keep per-camera updates in original PTS order.
                    key=(camera,index)
                    if key not in pending:
                        batch=[(key,frame)]
                        # YOLO handles different source sizes. This window is for
                        # detector efficiency only, never cross-camera fusion.
                        for ts,cam,idx,img,_ in sorted(queue):
                            if not live and (ts-stamp>.12 or len(batch)>=4): break
                            if (cam,idx) not in pending:
                                batch.append(((cam,idx),img))
                        detect_start=time.perf_counter()
                        results=tracker.detect([img for _,img in batch])
                        self.metrics.batch(len(batch), (time.perf_counter()-detect_start)*1000)
                        for (frame_key,_),result in zip(batch,results,strict=True):
                            pending[frame_key]=(result,processing_started)
                    detection,processing_started=pending.pop(key)
                    tracking_start=time.perf_counter()
                    tracks=tracker.update_detection(frame,detection)
                else:
                    # This adapter combines detection and tracking in one call.
                    self.metrics.batch(1,None)
                    tracking_start=time.perf_counter()
                    tracks=tracker.track(frame)
                track_ms=(time.perf_counter()-tracking_start)*1000
                reid_ms=None
                ingest_time=datetime.now(timezone.utc).isoformat()
                with self.target.lock:
                    membership=self.target.members.get(camera)
                    last=self.target.last_by_camera.get(camera)
                registry=self._map_view()
                current_floor=getattr(registry,'floor',None)
                if association_target!=self.target.global_id or current_floor is not association_floor:
                    association_floor=current_floor
                    self.associator.reset()
                    last_ground.clear()
                    last_search.clear()
                    last_check.clear()
                    association_target=self.target.global_id
                    return_search=ReturnSearch()
                # A stalled feed can skip the entire occlusion. Recheck appearance
                # even when the tracker reuses its last ID after such a gap.
                returning=membership and last and (
                    (live and stamp-last.source_time_s>LOCAL_TRACK_GRACE_S) or not any(
                        t['local_track_id']==membership[3] for t in self.cameras.get(camera,{}).get('tracks',[])))
                previous_view=self.cameras.get(camera,{})
                interval=stamp-previous_view.get('source_time_s',stamp)
                grace=LOCAL_TRACK_GRACE_S if live else max(LOCAL_TRACK_GRACE_S,min(.8,interval*1.1))
                if not live and returning and any(t.local_track_id==membership[3] for t in tracks):
                    # Permit a single missed sample at low cadence. The same
                    # local ID must still pass the appearance check below.
                    grace=max(grace,min(1.5,interval*2.1))
                if membership and last and stamp-last.source_time_s>grace and (
                        not any(t.local_track_id==membership[3] for t in tracks) or returning):
                    self.target.invalidate_camera(camera)
                boxes=[tr.bbox_xyxy for tr in tracks]
                items=[]; candidates=[]; candidate_ids={}; colours={}
                selected=self.target.selected_evidence
                searching_here=bool(selected and selected.camera_id==camera and not self.target.members.get(camera))
                searching=bool(selected and camera not in self.target.members)
                if membership:
                    self.associator.reset_camera(camera)
                    last_search.pop(camera,None)
                    if selected and selected.camera_id==camera:
                        return_search=ReturnSearch()
                sample_due=sample_index%REID_SAMPLE_INTERVAL==0
                if not live and membership:
                    sample_due=camera not in last_check or stamp-last_check[camera]>=.45
                    if sample_due: last_check[camera]=stamp
                if searching:
                    # Every fifth frame can exceed the 1 s association window on slow feeds.
                    sample_due=camera not in last_search or stamp-last_search[camera]>=.19
                    if sample_due and tracks:
                        last_search[camera]=stamp
                for n,track in enumerate(tracks):
                    h,w=frame.shape[:2]
                    x1,y1,x2,y2=track.bbox_xyxy
                    if not all(isfinite(v) for v in (x1,y1,x2,y2)):
                        continue
                    clipped=(max(0.0,x1),max(0.0,y1),min(float(w),x2),min(float(h),y2))
                    if clipped[2]<=clipped[0] or clipped[3]<=clipped[1]:
                        continue
                    feet_usable=foot_point_is_usable(track.bbox_xyxy,boxes[:n]+boxes[n+1:],(w,h))
                    colour=None
                    if selected is None or (searching_here and sample_due):
                        colour=torso_colour(frame,clipped)
                        colours[track.local_track_id]=colour
                    feature=None; quality=0.0; reference_reason=None; deferred=None
                    try:
                        result=evaluate_embedding_quality(frame,track.bbox_xyxy,track.confidence,
                                                          boxes[:n]+boxes[n+1:])
                        if result.accepted: quality=1.0
                        cached_feature=tracker.appearance_for(track.local_track_id) if shared and result.accepted else None
                        # Keep clear click crops independent of periodic matching.
                        if not result.accepted:
                            reference_reason=', '.join(result.reasons)
                        elif not self.extractor_factory and (self.target.global_id is None or
                                (not sample_due and not returning) or
                                (membership and not searching and track.local_track_id!=membership[3])):
                            if cached_feature is not None:
                                deferred=(cached_feature.copy(),None)
                            else:
                                crop=crop_from_bbox(frame,track.bbox_xyxy)
                                if crop is not None: deferred=(crop.copy(),extractor)
                                else: reference_reason='invalid person crop'
                        elif cached_feature is not None:
                            feature=cached_feature
                        elif returning or self.target.global_id is None or sample_due:
                            reid_start=time.perf_counter()
                            feature=extractor.extract(crop_from_bbox(frame,track.bbox_xyxy))
                            reid_ms=(reid_ms or 0.)+(time.perf_counter()-reid_start)*1000
                            if feature is None: reference_reason='appearance extraction failed'
                    except (ValueError,cv2.error):
                        reference_reason='invalid person crop'
                    if returning and track.local_track_id==membership[3]:
                        from backend.identity.scoring import appearance_score
                        with self.target.lock:
                            score=appearance_score(self.target.references_for(membership),feature)
                            if self.target.members.get(camera)==membership and (score is None or score<.80):
                                self.target.invalidate_camera(camera)
                    obs_id=f'{self.run_id}:{camera}:{streams[camera]}:{index}:{track.local_track_id}'
                    e=Evidence(obs_id,self.run_id,streams[camera],camera,track.local_track_id,0,index,
                               stamp,clipped,feature,quality,feet_usable,colour)
                    if deferred is None: self.target.record(e)
                    else: self.target.record(e,pending=deferred)
                    if feature is not None or (membership==e.member and feet_usable):
                        from backend.identity.association import Candidate
                        position=registry.project(camera,e.bbox,(frame.shape[1],frame.shape[0]),feet_usable)
                        if (position is not None and self.target.members.get(camera)==e.member
                                and self.target.global_id==association_target):
                            last_ground[camera]=e
                    if feature is not None:
                        candidates.append(Candidate(e.member,e.embedding,position_m=position,source_time_s=stamp,quality=quality))
                        candidate_ids[e.member]=obs_id
                    items.append({'observation_id':obs_id,'local_track_id':track.local_track_id,
                                  'frame_id':index,'source_time_s':stamp,'bbox_xyxy':list(clipped),
                                  'reference_available':feature is not None or deferred is not None,'reference_reason':reference_reason,'feet_visible':feet_usable,
                                  'ingest_time_utc':ingest_time,'time_quality':self.time_quality})
                shadow=None
                if candidates and self.target.global_id and camera not in self.target.members:
                    from backend.identity.gating import reachable
                    with self.target.lock:
                        refs=self.target.original_references
                        local_refs=self.target.references_for(candidates[0].key)
                        local_view=local_refs[-1] if len(local_refs)>len(refs) else None
                        confirmed=dict(self.target.last_reliable_by_camera)
                        active=set(self.target.members)
                    calibration=registry.snapshot()
                    # A same-camera return has a common source clock. Other cameras
                    # still require verified inter-camera timing; unrelated cameras
                    # should not prevent a calibrated pair from matching.
                    statuses=calibration.get('cameras',{})
                    same_camera=confirmed.get(camera)
                    # The last box before an occlusion may have clipped feet.
                    # Use an earlier projectable observation from this track only.
                    prior_ground=last_ground.get(camera)
                    if (same_camera and prior_ground and prior_ground.member==same_camera.member
                            and 0<stamp-prior_ground.source_time_s<=3):
                        confirmed[camera]=prior_ground
                    same_ready=(not self.time_verified and same_camera is not None and
                                camera not in active and statuses.get(camera)=='validated by supplied points')
                    covered=len(candidates)==len(tracks)
                    if not covered and same_camera and len(items)==len(tracks) and statuses.get(camera)=='validated by supplied points':
                        prior=confirmed[camera]
                        size=(frame.shape[1],frame.shape[0])
                        origin=registry.project(camera,prior.bbox,size,prior.feet_visible is True)
                        covered=unscored_excluded(items,{c.key[3] for c in candidates},
                            lambda box: registry.project(camera,box,size,True),origin,
                            stamp-prior.source_time_s,2*registry.error_m[camera]['p95'])
                    ready=(covered and
                           statuses.get(camera)=='validated by supplied points' and
                           (self.time_verified or same_ready))
                    known=[]; joint_missing=False
                    if ready:
                        for other,prior in confirmed.items():
                            if (not self.time_verified and other!=camera) or statuses.get(other)!='validated by supplied points': continue
                            view=group.get(other) or self.cameras.get(other)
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
                        timing_verified=ready,calibration_verified=ready,
                        live_search=len(candidates)==len(tracks),
                        local_view=local_view,
                        local_return=bool(ready and latest and latest[1]==camera and
                                          same_camera.member[:3]==candidates[0].key[:3]))
                    if searching_here and association_target and sample_due:
                        suggestion=return_search.evaluate(selected,candidates,colours,stamp,
                            latest[2] if latest else None,latest[0] if latest else None,epsilon)
                        if suggestion and (shadow['status']=='unresolved' or
                                (shadow['status']=='candidate' and shadow.get('key')==suggestion['key'])):
                            shadow=suggestion
                    shadow={**shadow,'sampled_at':stamp,'target_id':association_target}
                    if len(candidates)!=len(tracks):
                        shadow['reason']='some visible people lack clear appearance samples; '+shadow.get('reason','')
                    if shadow.get('status')=='eligible':
                        chosen=next(c for c in candidates if c.key==shadow['key'])
                        joint=not joint_missing and all(reachable(pos,chosen.position_m,stamp-time_s,
                                  registry.error_m[camera]['p95']+registry.error_m[other]['p95']+
                                  2.5*skew) is True
                                  for time_s,other,pos in known if other in active and abs(stamp-time_s)<=.05)
                        if joint:
                            with self.target.lock:
                                if self.target.global_id==association_target and camera not in self.target.members:
                                    self.target.confirm_gated_candidate(candidate_ids[chosen.key])
                                    if shadow.get('local_return'):
                                        self.target.membership_methods[camera]='reacquired'
                                    shadow={**shadow,'status':'confirmed','confirmed':True,
                                            'reason':'Automatic reassociation from repeated appearance and motion evidence'}
                        else:
                            shadow={'status':'unresolved','reason':'inconsistent simultaneous map evidence'}
                    if shadow.get('key'):
                        for item in items:
                            if item['local_track_id']==shadow['key'][3]:
                                item['candidate_score']=shadow['score']
                elif self.target.global_id and camera not in self.target.members and not sample_due:
                    # Preserve a recent tentative match between sampled frames,
                    # only while that exact local track remains visible.
                    previous=self.cameras.get(camera) or {}
                    cached=previous.get('shadow_match') or {}
                    key=cached.get('key')
                    age=stamp-cached.get('sampled_at',stamp)
                    if (cached.get('status')=='candidate' and cached.get('target_id')==association_target and key and 0<=age<=.5 and
                            any(item['local_track_id']==key[3] for item in items)):
                        shadow=cached
                        for item in items:
                            if item['local_track_id']==key[3]: item['candidate_score']=cached['score']
                    elif (cached.get('status')=='unresolved' and
                          cached.get('target_id')==association_target and 0<=age<=.5 and items):
                        shadow=cached
                if self.target.global_id and camera not in self.target.members and shadow is None:
                    if sample_due or not tracks:
                        self.associator.reset_camera(camera)
                        if searching_here:
                            return_search=ReturnSearch()
                    reasons=sorted({item['reference_reason'].replace('_',' ') for item in items if item['reference_reason']})
                    shadow={'status':'unresolved','reason':'; '.join(reasons) or ('checking appearance' if tracks else 'no person detected'),
                            'target_id':association_target,'sampled_at':stamp}
                h,w=frame.shape[:2]
                preview=frame
                if not live and max(h,w)>960:
                    ratio=960/max(h,w)
                    preview=cv2.resize(frame,(max(1,round(w*ratio)),max(1,round(h*ratio))))
                ok,jpeg=cv2.imencode('.jpg',preview,[int(cv2.IMWRITE_JPEG_QUALITY),75])
                if not ok: raise ValueError(f'{camera}: could not encode preview')
                view={'frame_id':index,'video_time_s':video_time,'source_time_s':stamp,'width':w,'height':h,
                        'image_base64':base64.b64encode(jpeg).decode('ascii'),'tracks':items,'shadow_match':shadow,
                        'processing_ms':(time.perf_counter()-processing_started)*1000,
                        '_updated_monotonic':time.monotonic()}
                if live:
                    view['stream_epoch']=epochs[camera]
                    with self.lock: self.cameras[camera]=view
                else:
                    if not group: group_start=stamp
                    group[camera]=view
                    originals[camera]=frame
                elapsed=source.now()-stamp if isinstance(source, LiveSource) else time.perf_counter()-processing_started
                self.metrics.frame(camera, max(0.,elapsed)*1000, track_ms, reid_ms)
                # Advance map history on video observations even without a polling browser.
                if live:
                    if self.target.global_id and (not queue or queue[0][0]>stamp):
                        self.snapshot()
                    continue
                refill.append(camera)
                # Equal timestamps are already in order. Finish the set before
                # waiting for any decoder to produce the next sample.
                if queue and queue[0][0]==stamp:
                    continue
                if not queue or queue[0][0]-group_start>.025:
                    publish()
                refill_queue()
                # Publish each aligned set as a unit. Preserve actual PTS and
                # never hold one camera back waiting for an absent channel.
                if group and (not queue or queue[0][1] in group or queue[0][0]-group_start>.025):
                    publish()
            with self.lock:
                self.state='stopped' if self.stop_flag.is_set() else 'finished'
                if self.stop_flag.is_set():
                    self.calibration_frames.clear()
                    self.target.clear(); self.cameras={}; self.trajectory=[]; self.last_position=None
        except Exception as error:
            with self.lock:
                if self.stop_flag.is_set():
                    self.calibration_frames.clear()
                    self.state='stopped'; self.target.clear(); self.cameras={}; self.trajectory=[]; self.last_position=None
                else:
                    self.state='error'; self.error=f'{type(error).__name__}: {error}'
        finally:
            if pool is not None:
                self.stop_flag.set()
                pool.shutdown(wait=True,cancel_futures=True)
            self.metrics.end()
            if source is not None: source.close()
            for iterator in iters.values():
                close=getattr(iterator,'close',None)
                if close is not None: close()

    def pause(self, paused):
        if self.live_calibration is not None: return
        if paused: self.pause_flag.set()
        else: self.pause_flag.clear()

    def stop(self):
        self.stop_flag.set()
        self.pause_flag.clear()
        with self.lock:
            if not self.thread or not self.thread.is_alive():
                self.calibration_frames.clear()
                self.target.clear(); self.cameras={}; self.trajectory=[]; self.last_position=None
                self.state='stopped'

    def snapshot(self):
        with self.lock:
            speed=None
            if len(self.playback_samples)>1:
                start,first=self.playback_samples[0]
                end,last_stamp=self.playback_samples[-1]
                if end-start>=1:
                    speed=round((last_stamp-first)/(end-start),2)
            registry=self._map_view()
            from backend.identity.fusion import Position,fuse_positions
            target=self.target.snapshot()
            selected=self.target.selected_evidence
            target['selected_camera']=selected.camera_id if selected else None
            status=registry.snapshot()
            calibrated=sum(status.get('cameras',{}).get(camera)=='validated by supplied points' for camera in self.camera_ids)
            target={**target,'cross_camera_auto_confirmation':bool(target['gallery_ready'] and self.time_verified and calibrated>=2)}
            current_floor=getattr(registry,'floor',None)
            if target['global_track_id']!=self.position_target or current_floor is not self.position_floor:
                self.position_floor=current_floor
                self.motion=MotionGate()
                self.preview_filter=PositionFilter()
                self.preview_point=None
                self.preview_gate=MotionGate()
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
            checking=False
            if fused is None:
                self.motion.pending=None
            elif not self.motion.accept(self.last_position,fused['source_camera_ids'][0],
                                        (fused['x'],fused['y']),fused['source_time_s'],self.time_verified):
                checking=True
                fused=None
            if fused is not None and self.filter is not None:
                    camera=fused['source_camera_ids'][0]
                    mode=(camera,self.time_verified)
                    stamp=fused['source_time_s']
                    if self.position_camera!=mode or (self.position_time is not None and stamp-self.position_time>1):
                        self.filter.reset(); self.position_camera=mode; self.position_time=None
                    if self.position_time is None or stamp>self.position_time:
                        smoothed,reset=self.filter.update(fused['x'],fused['y'],stamp,fused['variance'])
                        self.position_time=stamp
                        self.last_position={'x_m':smoothed[0],'y_m':smoothed[1],'raw_x_m':fused['x'],
                            'raw_y_m':fused['y'],'camera_id':camera,'source_camera_ids':fused['source_camera_ids'],
                            'excluded_camera_ids':fused['excluded_camera_ids'],'source_time_s':stamp,
                            'status':'fused observation' if len(fused['source_camera_ids'])>1 else 'single-camera observed',
                            'position_method':'estimated bounding-box bottom center','break_before':reset or not self.position_visible}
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
                    if shadow.get('target_id',target['global_track_id'])!=target['global_track_id']: continue
                    key=shadow.get('key')
                    stale=view.get('ended') or (self.state=='running' and not self.pause_flag.is_set() and time.monotonic()-view.get('_updated_monotonic',0)>2)
                    if stale or not key or shadow.get('status')!='candidate' or shadow.get('observations',0)<POSSIBLE_MATCH_OBSERVATIONS: continue
                    track=next((item for item in view['tracks'] if item['local_track_id']==key[3]),None)
                    if track is None or not track.get('feet_visible',False): continue
                    world=registry.project(camera,track['bbox_xyxy'],(view['width'],view['height']),True)
                    if world is not None:
                        possibilities.append((shadow['score'],camera,track,world,shadow.get('reason','identity is unconfirmed')))
                possibilities.sort(key=lambda item:item[0],reverse=True)
                if not checking and possibilities and (len(possibilities)==1 or possibilities[0][0]-possibilities[1][0]>=.08):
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
            # Estimates never feed the reliable filter, history or last seen point.
            if position:
                self.preview_point=None
                self.preview_filter.reset()
                self.preview_gate.pending=None
            if provisional and target['global_track_id']:
                stamp=provisional['source_time_s']
                camera=provisional['camera_id']
                xy=(provisional['x_m'],provisional['y_m'])
                old=self.preview_point
                # A repeated but unconfirmed sighting can move the estimate.
                # Do not extrapolate from obscured feet over a reliable position.
                anchor=old or self.last_position
                if self.last_position and provisional['status']!='possible identity match':
                    provisional=None
                elif self.preview_gate.accept(anchor,camera,xy,stamp,self.time_verified):
                    if old and (old['camera_id']!=camera or stamp-old['source_time_s']>1):
                        self.preview_filter.reset()
                    if self.preview_filter.time is None or stamp>self.preview_filter.time:
                        point,_=self.preview_filter.update(*xy,stamp,.09)
                        self.preview_point=dict(provisional,x_m=point[0],y_m=point[1],raw_x_m=xy[0],raw_y_m=xy[1])
                    provisional=self.preview_point
                else:
                    provisional=None
                    checking=True
            # A missed appearance sample must not send the marker back to an
            # older camera immediately. Hold only the last estimate, never
            # extrapolate or treat the hold as a fresh identity observation.
            held=None
            if (target['global_track_id'] and position is None and provisional is None
                    and self.preview_point and self.preview_point['status']=='possible identity match'):
                previous=self.preview_point
                view=self.cameras.get(previous['camera_id'])
                if view and not view.get('ended'):
                    age=view.get('source_time_s',previous['source_time_s'])-previous['source_time_s']
                    fresh=self.pause_flag.is_set() or time.monotonic()-view.get('_updated_monotonic',0)<=2
                    if fresh and age>0:
                        # The last confirmed location remains available separately.
                        # Reverting to it here would look like backwards motion.
                        held=dict(previous,status='last possible sighting',age_s=age)
            reason=None
            if target['global_track_id'] and position is None:
                if checking: reason='Checking the new location before moving the marker.'
                elif provisional: reason=provisional['reason']
                elif candidates:
                    camera,view,track=candidates[0]
                    if hasattr(registry,'projection_reason'):
                        reason=registry.projection_reason(camera,track['bbox_xyxy'],(view['width'],view['height']),track['feet_visible'])
                        if not reason:
                            reason='Check that the visible cameras are aligned to the same moment.'
                    elif status.get('cameras',{}).get(camera)!='validated by supplied points':
                        reason=f'{camera} has no validated calibration.'
                    else:
                        x1,_,x2,y=track['bbox_xyxy']
                        x=(x1+x2)/2
                        reason=f'{camera}: foot ({x:.1f}, {y:.1f}) px outside calibrated coverage or cannot be projected.'
                        if not track['feet_visible']: reason+=' Feet may be obscured or clipped.'
                    if self.last_position: reason+=' Showing the last available position.'
                elif self.last_position or fallback_last: reason='Showing the last available position; the current camera frame is stale or the person is not visible.'
                elif stale_candidates:
                    camera,view,track=stale_candidates[0]
                    if status.get('cameras',{}).get(camera)!='validated by supplied points':
                        reason=f'{camera}: the frame is old and the camera has no validated calibration.'
                    else:
                        reason=f'{camera}: the frame is old and the estimated foot point is outside calibrated coverage or cannot be projected.'
                elif selected: reason=f'Searching {selected.camera_id} for the returning person and checking other cameras.'
                else: reason='Waiting for the selected person in an available camera frame.'
            if not candidates and target['global_track_id']:
                target={**target,'identity_status':'STALE' if stale_candidates else 'LOST'}
            return {'run_id':self.run_id,'state':self.state,'paused':self.pause_flag.is_set(),
                    'camera_count':len(self.camera_ids),
                    'frame_stride':getattr(self,'frame_stride',1),
                    'playback_speed':speed,
                    'mode':'live' if self.live_calibration is not None else 'recorded',
                    'tracker':self.tracker_name,'device':self.device,
                    'detector':getattr(self,'detector','yolo11n'),'inference':getattr(self,'inference','pytorch'),
                    'error':self.error,'time_quality':self.time_quality,
                    'timing_repairs':dict(self.timing_repairs),
                    'cameras':{camera:{key:value for key,value in view.items() if key!='_updated_monotonic'}
                               for camera,view in self.cameras.items()},'target':target,'position':position,
                    'last_known_position':(self.last_position or fallback_last) if position is None else None,
                    'provisional_position':provisional,'held_estimate':held,'position_reason':reason,
                    'trajectory':list(self.trajectory)}
