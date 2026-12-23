"""Fuse confirmed, aligned metric observations, then smooth in source time."""
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class Position:
    camera_id: str
    x: float
    y: float
    source_time_s: float
    variance: float
    confirmed: bool = True


def fuse_positions(positions, max_skew_s=.05, disagreement_m=1.0):
    valid = []
    for p in positions:
        if p.confirmed and p.camera_id and all(math.isfinite(x) for x in (p.x,p.y,p.source_time_s,p.variance)) and p.variance > 0:
            valid.append(p)
    if not valid:
        return None
    newest = max(p.source_time_s for p in valid)
    valid = [p for p in valid if abs(p.source_time_s-newest) <= max_skew_s]
    # Multiple tracks from one camera cannot be fused as independent evidence.
    if len({p.camera_id for p in valid}) != len(valid):
        raise ValueError('at most one confirmed position per camera')
    valid.sort(key=lambda p:p.variance)
    anchor = valid[0]
    consistent = [p for p in valid if math.dist((p.x,p.y),(anchor.x,anchor.y)) <= disagreement_m]
    weights = np.array([1/p.variance for p in consistent])
    points = np.array([(p.x,p.y) for p in consistent])
    mean = np.average(points, axis=0, weights=weights)
    return {'x':float(mean[0]),'y':float(mean[1]),'source_time_s':newest,
            'variance':float(1/sum(weights)), 'source_camera_ids':[p.camera_id for p in consistent],
            'excluded_camera_ids':[p.camera_id for p in valid if p not in consistent]}


class MotionGate:
    """Check measured walking motion before updating the position filter."""
    def __init__(self):
        self.pending = None

    def accept(self, last, camera, point, stamp, aligned):
        if last is None:
            self.pending = None
            return True
        dt = stamp - last['source_time_s']
        changed = camera != last['camera_id']
        if not changed or aligned:
            # Allow half a metre of box/calibration jitter in addition to walking.
            distance = math.dist(point, (last['raw_x_m'], last['raw_y_m']))
            if dt < 0 or distance > .5 + 2.5 * dt:
                self.pending = None
                return False
            if not changed and dt <= 1:
                self.pending = None
                return True
        # Never infer speed between unrelated clocks. Require a stable new
        # sequence and start a separate segment for a camera handoff.
        count = 1
        if self.pending and self.pending[0] == camera:
            _, prev, t, n = self.pending
            if stamp <= t:
                return False
            if stamp-t <= 1 and math.dist(point, prev) <= .5 + 2.5*(stamp-t):
                count = n+1
        self.pending = (camera, point, stamp, count) if count < 3 else None
        return count >= 3


class PositionFilter:
    def __init__(self, max_gap_s=3.0, process_noise=1.0):
        self.max_gap_s=max_gap_s
        self.process_noise=process_noise
        self.reset()

    def reset(self):
        self.state=None
        self.covariance=None
        self.time=None

    def update(self, x, y, time_s, variance):
        if not all(math.isfinite(v) for v in (x,y,time_s,variance)) or variance <= 0:
            raise ValueError('measurement must be finite and variance positive')
        if self.time is not None and time_s <= self.time:
            raise ValueError('source timestamps must increase')
        if self.time is None or time_s-self.time > self.max_gap_s:
            self.state=np.array([x,y,0.,0.])
            self.covariance=np.diag([variance,variance,10.,10.])
            self.time=time_s
            return (x,y), True
        dt=time_s-self.time
        f=np.array([[1,0,dt,0],[0,1,0,dt],[0,0,1,0],[0,0,0,1]],dtype=float)
        h=np.array([[1,0,0,0],[0,1,0,0]],dtype=float)
        g=np.array([[dt*dt/2,0],[0,dt*dt/2],[dt,0],[0,dt]])
        self.state=f@self.state
        self.covariance=f@self.covariance@f.T+self.process_noise*(g@g.T)
        r=np.eye(2)*variance
        gain=np.linalg.solve(h@self.covariance@h.T+r, h@self.covariance).T
        self.state=self.state+gain@(np.array([x,y])-h@self.state)
        self.covariance=(np.eye(4)-gain@h)@self.covariance
        self.time=time_s
        return (float(self.state[0]),float(self.state[1])), False
