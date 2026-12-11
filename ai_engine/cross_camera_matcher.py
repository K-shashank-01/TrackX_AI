"""Lightweight appearance matching for the two-camera POC."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import isfinite
from typing import Literal

import numpy as np

from ai_engine.local_tracker import Track


@dataclass(frozen=True)
class MatchResult:
    matched_track_id: int | None
    similarity: float | None
    status: Literal["MATCH", "NO MATCH"]
    best_candidate_track_id: int | None = None


def _unit_embedding(value: object) -> np.ndarray | None:
    try:
        embedding = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return None
    if embedding.ndim != 1 or embedding.size == 0:
        return None
    if not np.isfinite(embedding).all():
        return None
    norm = float(np.linalg.norm(embedding))
    if not isfinite(norm) or norm <= 1e-12:
        return None
    return embedding / norm


class CosineMatcher:
    def __init__(self, similarity_threshold: float = 0.7) -> None:
        if (
            isinstance(similarity_threshold, bool)
            or not isinstance(similarity_threshold, (int, float))
            or not isfinite(float(similarity_threshold))
            or not -1.0 <= similarity_threshold <= 1.0
        ):
            raise ValueError("similarity_threshold must be between -1.0 and 1.0")
        self.similarity_threshold = float(similarity_threshold)

    def best_match(
        self,
        query_embedding: object,
        candidate_embeddings: Mapping[int, object],
    ) -> MatchResult:
        query = _unit_embedding(query_embedding)
        if query is None:
            return MatchResult(None, None, "NO MATCH")

        best_track_id: int | None = None
        best_similarity: float | None = None
        for track_id, raw_embedding in candidate_embeddings.items():
            if isinstance(track_id, bool) or not isinstance(track_id, int):
                continue
            candidate = _unit_embedding(raw_embedding)
            if candidate is None or candidate.shape != query.shape:
                continue
            similarity = float(np.clip(np.dot(query, candidate), -1.0, 1.0))
            if best_similarity is None or similarity > best_similarity:
                best_track_id = track_id
                best_similarity = similarity

        if best_similarity is not None and best_similarity >= self.similarity_threshold:
            return MatchResult(
                best_track_id,
                best_similarity,
                "MATCH",
                best_track_id,
            )
        return MatchResult(
            None,
            best_similarity,
            "NO MATCH",
            best_track_id,
        )


def select_track_at_point(
    tracks: Iterable[Track],
    x: float,
    y: float,
) -> Track | None:
    """Return the smallest tracked box containing an image-space click."""
    if not isfinite(x) or not isfinite(y):
        return None

    hits = [
        track
        for track in tracks
        if track.bbox_xyxy[0] <= x < track.bbox_xyxy[2]
        and track.bbox_xyxy[1] <= y < track.bbox_xyxy[3]
    ]
    if not hits:
        return None
    return min(
        hits,
        key=lambda track: (
            (track.bbox_xyxy[2] - track.bbox_xyxy[0])
            * (track.bbox_xyxy[3] - track.bbox_xyxy[1])
        ),
    )
