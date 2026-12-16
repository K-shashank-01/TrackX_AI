"""Conservative appearance scoring; similarity is not a probability."""
import math
import numpy as np


def normalize_embedding(values, dimension=512):
    vector = np.asarray(values, dtype=np.float64)
    if vector.shape != (dimension,) or not np.isfinite(vector).all():
        raise ValueError(f'embedding must contain {dimension} finite values')
    norm = float(np.linalg.norm(vector))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError('embedding must have a non-zero finite norm')
    return tuple((vector / norm).tolist())


def appearance_score(references, embedding):
    if not references or embedding is None:
        return None
    vector = normalize_embedding(embedding)
    return max(float(np.dot(ref, vector)) for ref in references)


def select_candidate(scores, threshold=.80, margin=.08):
    """Return (candidate, score, margin) only for a clear best score."""
    valid = sorted(((float(v), k) for k,v in scores.items() if v is not None and math.isfinite(v)), reverse=True)
    if not valid:
        return None
    score, key = valid[0]
    gap = score - valid[1][0] if len(valid) > 1 else None
    if score < threshold or (gap is not None and gap < margin):
        return None
    return key, score, gap
