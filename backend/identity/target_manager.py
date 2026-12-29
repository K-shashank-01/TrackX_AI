"""Bounded, in-memory single-target state. Cross-camera confirmation is gated."""
from collections import OrderedDict, deque
from dataclasses import dataclass, replace
from math import isfinite
from threading import RLock
from uuid import uuid4

from .scoring import (CONTINUITY_THRESHOLD, DOUBT_LIMIT_S, DUPLICATE_THRESHOLD,
                      MISMATCH_THRESHOLD, appearance_score, normalize_embedding)


@dataclass(frozen=True)
class Evidence:
    observation_id: str
    run_id: str
    stream_session_id: str
    camera_id: str
    local_track_id: int
    segment_id: int
    frame_id: int
    source_time_s: float
    bbox: tuple[float, float, float, float]
    embedding: tuple[float, ...] | None = None
    crop_quality: float | None = None
    feet_visible: bool | None = None
    torso: tuple[float,float,float] | None = None

    def __post_init__(self):
        if not all(isinstance(x,str) and x.strip() for x in (self.observation_id,self.run_id,self.stream_session_id,self.camera_id)):
            raise ValueError('observation, run, stream and camera IDs are required')
        if any(isinstance(x,bool) or not isinstance(x,int) or x < 0 for x in (self.local_track_id,self.segment_id,self.frame_id)):
            raise ValueError('track, segment and frame IDs must be nonnegative integers')
        if not isfinite(self.source_time_s) or self.source_time_s < 0:
            raise ValueError('source time must be finite and nonnegative')
        if len(self.bbox) != 4 or not all(isfinite(v) for v in self.bbox):
            raise ValueError('bbox must have four finite coordinates')
        x1,y1,x2,y2=self.bbox
        if min(x1,y1)<0 or x2<=x1 or y2<=y1:
            raise ValueError('invalid bbox')
        if self.crop_quality is not None and (not isfinite(self.crop_quality) or not 0 <= self.crop_quality <= 1):
            raise ValueError('crop quality must be between zero and one')
        if self.feet_visible is not None and not isinstance(self.feet_visible,bool):
            raise ValueError('feet visibility must be true, false or unknown')
        if self.embedding is not None:
            object.__setattr__(self,'embedding',normalize_embedding(self.embedding))

    @property
    def member(self):
        return (self.run_id,self.camera_id,self.stream_session_id,self.local_track_id,self.segment_id)


class TargetManager:
    def __init__(self, max_observations=2048, max_history=1000):
        self.lock=RLock()
        self.max_observations=max_observations
        self.max_history=max_history
        self.observations=OrderedDict()
        self.clear()

    def clear(self):
        with self.lock:
            self.observations.clear()
            self.pending_crops=OrderedDict()
            self.global_id=None
            self.run_id=None
            self.original_references=()
            self.selected_evidence=None
            self.members={}
            self.membership_methods={}
            self.last_by_camera={}
            self.last_reliable_by_camera={}
            self.doubtful_since={}
            # Crop that established membership in each camera. The same person can
            # score below .60 between cameras, so continuity also needs a local view.
            self.anchors={}
            # Gallery view added by the current confirmation in each camera.
            self.confirmed_views={}
            self.stream_progress={}
            self.history=deque(maxlen=self.max_history)
            self.status='LOST'

    def prepare_reference(self, observation_id):
        """Run on a request worker without blocking playback or holding the state lock."""
        with self.lock:
            e=self.observations.get(observation_id)
            pending=self.pending_crops.get(observation_id)
        if e is None or e.embedding is not None or pending is None:
            return
        crop,extractor=pending
        feature=extractor.extract(crop)
        if feature is None:
            raise ValueError('Appearance extraction failed for this crop')
        with self.lock:
            if self.observations.get(observation_id) is not e:
                raise ValueError('Displayed observation expired or playback changed')
            self.observations[observation_id]=replace(e,embedding=feature)
            self.pending_crops.pop(observation_id,None)

    def record(self, evidence, pending=None):
        with self.lock:
            existing=self.observations.get(evidence.observation_id)
            if existing is not None:
                if existing != evidence:
                    raise ValueError('observation ID already used for different evidence')
                return False
            stream=(evidence.run_id,evidence.camera_id,evidence.stream_session_id)
            progress=self.stream_progress.get(stream)
            if progress is None and len(self.stream_progress) >= self.max_observations:
                raise ValueError('stream session limit reached; clear the run')
            if progress is not None and (evidence.frame_id < progress[0] or evidence.source_time_s < progress[1]
                                         or (evidence.frame_id == progress[0] and evidence.source_time_s != progress[1])):
                raise ValueError('stale or out-of-order observation; use a new stream session on seek')
            self.stream_progress[stream]=(evidence.frame_id,evidence.source_time_s)
            self.observations[evidence.observation_id]=evidence
            if pending is not None:
                self.pending_crops[evidence.observation_id]=pending
                while len(self.pending_crops)>min(self.max_observations,128):
                    self.pending_crops.popitem(last=False)
            while len(self.observations)>self.max_observations:
                self.observations.popitem(last=False)
            if self.run_id == evidence.run_id and self.members.get(evidence.camera_id)==evidence.member:
                previous=self.last_by_camera.get(evidence.camera_id)
                if previous is None or evidence.source_time_s > previous.source_time_s:
                    # A local track number alone is not permanent proof of identity.
                    # Appearance similarity is a provisional threshold, not a probability.
                    score=self.continuity_score(evidence.camera_id,evidence.embedding)
                    # Turning around or changing light often dips below the
                    # continuity threshold briefly, so release only on a clear
                    # mismatch or when the doubt persists.
                    if score is not None and score >= CONTINUITY_THRESHOLD:
                        self.doubtful_since.pop(evidence.camera_id,None)
                    elif score is not None:
                        since=self.doubtful_since.setdefault(evidence.camera_id,evidence.source_time_s)
                        if score < MISMATCH_THRESHOLD or evidence.source_time_s-since >= DOUBT_LIMIT_S:
                            self._drop_member(evidence.camera_id)
                            self.status='TRACKING' if self.members else 'RE_IDENTIFYING'
                            return True
                    self.last_by_camera[evidence.camera_id]=evidence
                    if evidence.camera_id not in self.doubtful_since:
                        self.last_reliable_by_camera[evidence.camera_id]=evidence
                    self.status='TRACKING'
            return True

    def select(self, observation_id, frame_id, source_time_s, max_age_s=.25):
        with self.lock:
            e=self.observations.get(observation_id)
            if e is None or e.frame_id != frame_id or abs(e.source_time_s-source_time_s)>1e-6:
                raise ValueError('selection is stale or does not identify a cached observation')
            if e.embedding is None or e.crop_quality is None or e.crop_quality < .7:
                raise ValueError('Crop unavailable or expired. Click a clear, unobstructed box.')
            latest=max((item.source_time_s for item in self.observations.values() if item.run_id==e.run_id and item.camera_id==e.camera_id and item.stream_session_id==e.stream_session_id),default=e.source_time_s)
            if latest-e.source_time_s>max_age_s:
                raise ValueError('selection refers to an old frame')
            for newer in reversed(self.observations.values()):
                if newer is e: break
                if newer.member!=e.member: continue
                score=appearance_score((e.embedding,),newer.embedding)
                if score is not None and score<.60:
                    raise ValueError('Appearance changed since the displayed frame. Select the current person again.')
            self.global_id='G'+uuid4().hex[:12]
            self.run_id=e.run_id
            self.original_references=(e.embedding,)
            self.selected_evidence=e
            self.members={e.camera_id:e.member}
            self.membership_methods={e.camera_id:'selected'}
            self.last_by_camera={e.camera_id:e}
            self.last_reliable_by_camera={e.camera_id:e}
            self.doubtful_since={}
            self.anchors={e.camera_id:e.embedding}
            self.confirmed_views={}
            self.history.clear()
            self.status='TRACKING'
            return self.snapshot()

    def add_verified_reference(self, observation_id):
        """Only explicit operator-verified samples from a current confirmed member."""
        with self.lock:
            e=self.observations.get(observation_id)
            if e is None or self.members.get(e.camera_id)!=e.member or self.run_id!=e.run_id:
                raise ValueError('reference must come from a confirmed target membership')
            if e.embedding is None or e.crop_quality is None or e.crop_quality < .7:
                raise ValueError('reference crop is not clear')
            if len(self.original_references)>=10:
                raise ValueError('reference gallery already has ten entries')
            if e.embedding in self.original_references:
                raise ValueError('reference already exists')
            self.original_references=(*self.original_references,e.embedding)
            return len(self.original_references)

    def candidate_score(self, observation_id):
        with self.lock:
            e=self.observations.get(observation_id)
            if not self.global_id or e is None or e.run_id != self.run_id:
                raise ValueError('candidate is not in the selected run')
            score=appearance_score(self.original_references,e.embedding)
            return {'status':'candidate' if score is not None else 'unresolved','score':score,
                    'confirmed':False,'reason':'timing and calibration have not been validated'}

    def _drop_member(self, camera_id):
        self.members.pop(camera_id,None)
        self.membership_methods.pop(camera_id,None)
        self.last_by_camera.pop(camera_id,None)
        self.doubtful_since.pop(camera_id,None)
        self.anchors.pop(camera_id,None)

    def continuity_score(self, camera_id, embedding):
        """Score a followed track against the gallery and its own confirmed crop."""
        with self.lock:
            anchor=self.anchors.get(camera_id)
            return appearance_score(self.original_references+((anchor,) if anchor else ()),embedding)

    def invalidate_camera(self, camera_id):
        with self.lock:
            self._drop_member(camera_id)
            if not self.members:
                self.status='LOST'

    def confirm_gated_candidate(self, observation_id, replace_existing=False):
        """Internal only: caller must have passed timing, calibration and joint gates."""
        with self.lock:
            e=self.observations.get(observation_id)
            if not self.global_id or e is None or e.run_id!=self.run_id:
                raise ValueError('candidate must belong to the current target run')
            if e.camera_id in self.members and not replace_existing:
                raise ValueError('a camera already has a confirmed membership')
            if e.embedding is None or e.crop_quality is None or e.crop_quality<.7:
                raise ValueError('candidate requires clear appearance evidence')
            self.members[e.camera_id]=e.member
            self.membership_methods[e.camera_id]='automatic'
            self.last_by_camera[e.camera_id]=e
            self.last_reliable_by_camera[e.camera_id]=e
            self.doubtful_since.pop(e.camera_id,None)
            self.anchors[e.camera_id]=e.embedding
            self.status='TRACKING'
            return self.snapshot()

    def confirm_operator_match(self, observation_id, frame_id, source_time_s, max_age_s=.25):
        """Explicit human confirmation, which also adds a view to the gallery.

        The operator may correct a wrong track already followed in this camera;
        the view added by that mistaken confirmation is then removed.
        Automatic matches never add views.
        """
        with self.lock:
            e=self.observations.get(observation_id)
            if not self.global_id or e is None or e.run_id!=self.run_id or e.frame_id!=frame_id or abs(e.source_time_s-source_time_s)>1e-6:
                raise ValueError('candidate does not match the displayed target run and frame')
            progress=self.stream_progress.get((e.run_id,e.camera_id,e.stream_session_id))
            if not progress or progress[1]-e.source_time_s>max_age_s:
                raise ValueError('Candidate expired. Click the current box again.')
            replaced=self.members.get(e.camera_id)
            self.confirm_gated_candidate(observation_id,replace_existing=True)
            self.membership_methods[e.camera_id]='operator-confirmed'
            previous=self.confirmed_views.pop(e.camera_id,None)
            if previous is not None and replaced is not None and replaced!=e.member:
                self.original_references=tuple(r for r in self.original_references if r!=previous)
            if (len(self.original_references)<10 and
                    appearance_score(self.original_references,e.embedding)<DUPLICATE_THRESHOLD):
                self.original_references=(*self.original_references,e.embedding)
                self.confirmed_views[e.camera_id]=e.embedding
            return self.snapshot()

    def snapshot(self):
        with self.lock:
            return {'global_track_id':self.global_id,'run_id':self.run_id,
                    'identity_status':self.status,'reference_count':len(self.original_references),
                    'gallery_ready':len(self.original_references)>=5,
                    'automatic_gallery_updates':False,
                    'cross_camera_auto_confirmation':False,
                    'memberships':[{'camera_id':cam,'stream_session_id':key[2],
                                    'local_track_id':key[3],'segment_id':key[4],
                                    'association_method':self.membership_methods.get(cam)} for cam,key in self.members.items()]}
