"""Local DAV playback clock. Never rewrite the recording or infer camera sync."""
from collections import deque
from fractions import Fraction
from statistics import median


class DavClock:
    def __init__(self, rate=None):
        self.step = 1 / float(rate) if rate and 1 <= rate <= 240 else 1 / 25
        self.intervals = deque(maxlen=31)
        self.origin = self.last_raw = self.last = None
        self.repairs = 0

    def advance(self, stamp):
        """Prefer real PTS. Estimate only when the next frame cannot advance."""
        if stamp is not None and self.last_raw is not None:
            delta = float(stamp - self.last_raw)
            if 1 / 240 <= delta <= 1:
                self.intervals.append(delta)
        self.last_raw = stamp
        if self.origin is None and stamp is not None and self.last is None:
            self.origin = stamp
        seconds = float(stamp - self.origin) if stamp is not None and self.origin is not None else None
        if seconds is None or (self.last is not None and seconds <= self.last + 1e-9):
            step = median(self.intervals) if self.intervals else self.step
            seconds = 0. if self.last is None else self.last + step
            self.repairs += 1
            # Keep the original clock after a brief duplicate. Re-anchor a
            # sustained reset so subsequent gaps still use recorder intervals.
            if stamp is not None and (self.origin is None or self.last - float(stamp-self.origin) > .5):
                self.origin = stamp - Fraction(seconds).limit_denominator(1_000_000)
        self.last = seconds
        return seconds


def dav_frames(container, stream, clock):
    """Check a suspected DHAV millisecond wrap before scheduling a long wait.

    A small backward step may be decoded as a jump of nearly 65535 ms
    followed by a return at the next second. Only correct a confirmed
    excursion. Bound lookahead by compressed bytes and packet count.
    """
    packets = iter(container.demux(stream))
    previous = None
    for packet in packets:
        stamp = packet.pts * packet.time_base if packet.pts is not None else None
        if stamp is not None and previous is not None and 64.5 <= stamp-previous <= 65.536:
            pending = [packet]
            size = packet.size
            while len(pending) < 128 and size < 8*1024*1024:
                following = next(packets, None)
                if following is None:
                    break
                if following.pts is not None:
                    current = following.pts * following.time_base
                    if abs(current-previous) <= 2:
                        for part in pending:
                            if part.pts is not None:
                                ticks = round(65.535 / float(part.time_base))
                                if part.dts == part.pts:
                                    part.dts -= ticks
                                part.pts -= ticks
                        clock.repairs += 1
                        pending.append(following)
                        break
                pending.append(following)
                size += following.size
            for part in pending:
                if part.pts is not None:
                    previous = part.pts * part.time_base
                yield from part.decode()
        else:
            if stamp is not None:
                previous = stamp
            yield from packet.decode()
