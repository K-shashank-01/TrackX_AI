"""Single-target candidate scoring with temporal confirmation and fail-closed gates."""
from dataclasses import dataclass
from math import isfinite
from .gating import reachable
from .scoring import appearance_score, select_candidate


@dataclass(frozen=True)
class Candidate:
    key: tuple
    embedding: tuple | None
    position_m: tuple | None = None
    source_time_s: float | None = None
    quality: float = 0.0


class CandidateAssociator:
    def __init__(self, high=.80, margin=.08, observations=3):
        if not 0<=high<=1 or margin<0 or observations<1: raise ValueError('invalid thresholds')
        self.high=high; self.margin=margin; self.observations=observations
        self.previous={}

    def reset(self): self.previous.clear()

    def reset_camera(self, camera_id):
        self.previous.pop(camera_id, None)

    def evaluate(self,camera_id,candidates,references,last_position=None,last_time_s=None,
                 epsilon_m=None,timing_verified=False,calibration_verified=False,local_return=False,
                 live_search=False, local_view=None):
        if not references:
            self.previous.pop(camera_id,None)
            return {'status':'unresolved','reason':'select a person to create a reference'}
        scores={}; by_key={}; spatially_valid={}
        # A local view must never increase the verified global gallery count.
        views=(*references, local_view) if local_view is not None else references
        for c in candidates:
            if not isfinite(c.quality) or c.quality<.7 or c.embedding is None: continue
            score=appearance_score(views,c.embedding)
            if score is None: continue
            gate=None
            if timing_verified and calibration_verified and c.source_time_s is not None and last_time_s is not None:
                gate=reachable(last_position,c.position_m,c.source_time_s-last_time_s,epsilon_m)
                if gate is False: continue
            scores[c.key]=score; by_key[c.key]=c; spatially_valid[c.key]=(gate is True)
        best=select_candidate(scores,self.high,self.margin)
        # Only suggest a weaker live match after repeated, unambiguous views.
        # This path cannot acquire membership or contribute to a strong streak.
        tentative=False
        if live_search and best is None and scores and max(scores.values())<self.high:
            best=select_candidate(scores,.70,.12)
            tentative=best is not None
        if best is None:
            self.previous.pop(camera_id,None)
            if not scores:
                reason='no usable appearance survived quality and movement checks'
            elif max(scores.values()) < self.high:
                reason=f'best similarity {max(scores.values()):.3f} below {self.high:.2f}'
            else:
                reason=f'competing appearances within the required {self.margin:.2f} margin'
            return {'status':'unresolved','reason':reason}
        key,score,gap=best
        previous=self.previous.get(camera_id)
        time_s=by_key[key].source_time_s
        consecutive=(previous is not None and previous[0]==key and time_s is not None
                     and previous[2] is not None and 0<time_s-previous[2]<=1.0)
        consecutive=consecutive and previous[4]==tentative
        count=previous[1]+1 if consecutive else 1
        # A brief same-stream return can use its own clock. Never use this
        # shortcut across cameras or count ambiguous / unprojectable samples.
        strong=(local_return and spatially_valid[key] and score>=.90
                and 0<time_s-last_time_s<=3 and (gap is None or gap>=.12))
        streak=(previous[3]+1 if consecutive else 1) if strong else 0
        self.previous[camera_id]=(key,count,time_s,streak,tentative)
        if tentative:
            if count<3:
                return dict(status='unresolved',reason=f'Checking appearance ({count}/3)',score=score)
            return dict(status='candidate',key=key,score=score,observations=count,
                        confirmed=False,reason='Repeated appearance only. Verify before confirming.')
        if streak>=self.observations:
            return {'status':'eligible','key':key,'score':score,'observations':count,
                    'local_return':True,'confirmed':False,'reason':'checking same-camera return'}
        can_confirm=(len(references)>=5 and timing_verified and calibration_verified and spatially_valid[key] and count>=self.observations)
        reasons=[]
        if len(references)<5: reasons.append('at least five verified references required for confirmation')
        if not timing_verified: reasons.append('camera timing not verified')
        if not calibration_verified or not spatially_valid[key]: reasons.append('validated position evidence unavailable')
        if count<self.observations: reasons.append('waiting for repeated observations')
        return {'status':'eligible' if can_confirm else 'candidate','key':key,'score':score,
                'margin':gap,'observations':count,'confirmed':False,
                'reason':'requires backend joint consistency checks' if can_confirm else '; '.join(reasons)}
