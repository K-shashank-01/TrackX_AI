"""Only apply spatial gates when metric positions and timing are trustworthy."""
import math


def reachable(last_position, candidate_position, delta_s, epsilon_m, vmax_mps=2.5):
    if last_position is None or candidate_position is None or delta_s is None or epsilon_m is None:
        return None
    values = (*last_position, *candidate_position, delta_s, epsilon_m, vmax_mps)
    if len(last_position) != 2 or len(candidate_position) != 2 or not all(math.isfinite(v) for v in values):
        raise ValueError('positions and timing must be finite')
    if epsilon_m < 0 or vmax_mps < 0:
        raise ValueError('uncertainty and speed must be nonnegative')
    return math.dist(last_position, candidate_position) <= vmax_mps * abs(delta_s) + epsilon_m
