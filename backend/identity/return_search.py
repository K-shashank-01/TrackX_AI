"""Tentative same-stream search after a lost track. Never assigns membership."""
from collections import deque
from math import dist

import numpy as np

from .scoring import appearance_score, select_candidate
from .gating import reachable


def torso_colour(frame, box):
    """Median chromaticity inside the torso, ignoring the edges of the box."""
    x, y, right, bottom = box
    w, h = right-x, bottom-y
    patch = frame[int(y+.22*h):int(y+.46*h):2, int(x+.3*w):int(x+.7*w):2]
    if patch.size < 75:
        return None
    rgb = np.median(patch.reshape(-1, 3), axis=0)
    if rgb.sum() < 60:
        return None
    return tuple(rgb / rgb.sum())


class ReturnSearch:
    def __init__(self):
        self.samples = deque(maxlen=5)

    def evaluate(self, selected, candidates, colours, stamp, origin=None,
                 origin_time=None, uncertainty=None):
        # A front/back change can depress individual embedding scores. Require
        # agreement across time, an independent colour check and a clear margin.
        if selected is None or selected.torso is None or max(selected.torso)-min(selected.torso)<.06:
            return None
        scored = {c.key: appearance_score((selected.embedding,), c.embedding)
                  for c in candidates if c.key[:3] == selected.member[:3]
                  and c.embedding is not None and c.quality >= .7}
        best = select_candidate(scored, .65, .10)
        similar = [tid for tid, colour in colours.items()
                   if colour is not None and dist(selected.torso, colour) <= .055]
        if not best or similar != [best[0][3]]:
            self.samples.clear()
            return None
        key, score, _ = best
        point = next(c.position_m for c in candidates if c.key == key)
        if origin_time is not None and reachable(origin, point, stamp-origin_time, uncertainty) is False:
            self.samples.clear()
            return None
        if self.samples:
            old_key, old_time, _, old_point = self.samples[-1]
            dt = stamp-old_time
            if key != old_key or not 0 < dt <= 1 or reachable(old_point, point, dt, .5) is False:
                self.samples.clear()
        self.samples.append((key, stamp, score, point))
        mean = sum(row[2] for row in self.samples)/len(self.samples)
        if len(self.samples)<3 or stamp-self.samples[0][1]<.2 or mean<.70:
            return None
        return dict(status='candidate', key=key, score=mean, observations=len(self.samples),
                    confirmed=False, same_camera_return=True,
                    reason='Possible return in the original camera. Check the green box to confirm.')
