export function trackRoot(links: Record<string, string>, key: string): string {
  return links[key] || key;
}

/** Accept the newest completed request, even if a later request is still pending. */
export function shouldApplyPositionResponse(sequence: number, lastApplied: number): boolean {
  return sequence > lastApplied;
}

export function isSelectedTrack(selected: string | null, links: Record<string, string>, key: string): boolean {
  return selected !== null && trackRoot(links, key) === trackRoot(links, selected);
}

export function linkSelectedTracks(selected: string | null, links: Record<string, string>, source: string, target: string): Record<string, string> | null {
  if (!selected || (!isSelectedTrack(selected, links, source) && !isSelectedTrack(selected, links, target))) return null;
  const selectedRoot = trackRoot(links, selected);
  const other = isSelectedTrack(selected, links, source) ? target : source;
  const otherRoot = trackRoot(links, other);
  const next = { ...links, [selected]: selectedRoot, [source]: selectedRoot, [target]: selectedRoot };
  Object.keys(next).forEach((key) => { if (next[key] === otherRoot) next[key] = selectedRoot; });
  // One selected identity has at most one active local track per camera.
  const camera = other.split(":")[0];
  Object.keys(next).forEach((key) => {
    if (key !== other && key !== selected && key.split(":")[0] === camera && next[key] === selectedRoot) delete next[key];
  });
  return next;
}

export interface AppearanceCandidate {
  source_camera_id: string; source_local_track_id: number;
  target_camera_id: string; target_local_track_id: number;
  similarity_p90?: number; auto_eligible?: boolean;
}

/** Tentative matches must have multiple supporting samples and an unambiguous lead. */
export function likelyMatchesForSelected(selected: string, candidates: AppearanceCandidate[]): Record<string, string> {
  const byCamera: Record<string, { key: string; score: number }[]> = {};
  for (const candidate of candidates) {
    if (!candidate.auto_eligible || candidate.similarity_p90 === undefined) continue;
    const source = `${candidate.source_camera_id}:${candidate.source_local_track_id}`;
    const target = `${candidate.target_camera_id}:${candidate.target_local_track_id}`;
    const other = source === selected ? target : target === selected ? source : null;
    if (!other) continue;
    const camera = other.split(":")[0];
    (byCamera[camera] ||= []).push({ key: other, score: candidate.similarity_p90 });
  }
  const links: Record<string, string> = {};
  Object.values(byCamera).forEach((matches) => {
    matches.sort((a, b) => b.score - a.score);
    if (matches.length === 1 || matches[0].score - matches[1].score >= 0.05) links[matches[0].key] = selected;
  });
  return links;
}
