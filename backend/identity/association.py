"""Single-target candidate scoring with temporal confirmation and fail-closed gates."""
from dataclasses import dataclass
from math import isfinite
from .gating import reachable
from .scoring import (CONFIRM_THRESHOLD, MATCH_THRESHOLD, RETURN_THRESHOLD,
                      appearance_score, select_candidate)


@dataclass(frozen=True)
class Candidate:
    key: tuple
    embedding: tuple | None
    position_m: tuple | None = None
    source_time_s: float | None = None
    quality: float = 0.0


class CandidateAssociator:
    def __init__(self, high=MATCH_THRESHOLD, margin=.08, observations=3, confirm=CONFIRM_THRESHOLD):
        if not 0<=high<=confirm<=1 or margin<0 or observations<1: raise ValueError('invalid thresholds')
        self.high=high; self.confirm=confirm; self.margin=margin; self.observations=observations
        self.previous={}

    def reset(self): self.previous.clear()

    def evaluate(self,camera_id,candidates,references,last_position=None,last_time_s=None,
                 epsilon_m=None,timing_verified=False,calibration_verified=False,local_return=False,
                 local_reference=None):
        # local_reference is an operator-confirmed crop from this same camera. It
        # helps scoring but does not count towards the five verified references.
        if not references:
            self.previous.pop(camera_id,None)
            return {'status':'unresolved','reason':'select a person to create a reference'}
        scores={}; by_key={}; spatially_valid={}
        for c in candidates:
            if not isfinite(c.quality) or c.quality<.7 or c.embedding is None: continue
            score=appearance_score((*references,local_reference) if local_reference else references,c.embedding)
            if score is None: continue
            gate=None
            if timing_verified and calibration_verified and c.source_time_s is not None and last_time_s is not None:
                gate=reachable(last_position,c.position_m,c.source_time_s-last_time_s,epsilon_m)
                if gate is False: continue
            scores[c.key]=score; by_key[c.key]=c; spatially_valid[c.key]=(gate is True)
        best=select_candidate(scores,self.high,self.margin)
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
        count=previous[1]+1 if consecutive else 1
        # A brief same-stream return can use its own clock. Never use this
        # shortcut across cameras or count ambiguous / unprojectable samples.
        strong=(local_return and spatially_valid[key] and score>=RETURN_THRESHOLD
                and 0<time_s-last_time_s<=3 and (gap is None or gap>=.12))
        streak=(previous[3]+1 if consecutive else 1) if strong else 0
        self.previous[camera_id]=(key,count,time_s,streak)
        if streak>=self.observations:
            return {'status':'eligible','key':key,'score':score,'observations':count,
                    'local_return':True,'confirmed':False,'reason':'checking same-camera return'}
        can_confirm=(score>=self.confirm and len(references)>=5 and timing_verified and calibration_verified and spatially_valid[key] and count>=self.observations)
        reasons=[]
        if score<self.confirm: reasons.append(f'similarity {score:.3f} below {self.confirm:.2f} needed for confirmation')
        if len(references)<5: reasons.append('at least five verified references required for confirmation')
        if not timing_verified: reasons.append('camera timing not verified')
        if not calibration_verified or not spatially_valid[key]: reasons.append('validated position evidence unavailable')
        if count<self.observations: reasons.append('waiting for repeated observations')
        return {'status':'eligible' if can_confirm else 'candidate','key':key,'score':score,
                'margin':gap,'observations':count,'confirmed':False,
                'reason':'requires backend joint consistency checks' if can_confirm else '; '.join(reasons)}
