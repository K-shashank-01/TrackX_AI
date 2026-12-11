export function cameraMediaTime(
  sharedElapsed: number,
  cameraOffset: number,
  sharedOrigin: number,
): number {
  return sharedElapsed + sharedOrigin - cameraOffset;
}

export function sharedTimelineDuration(offsets: number[], durations: number[]): number {
  const origin = Math.min(...offsets);
  return Math.max(
    0,
    ...durations.map((mediaDuration, index) =>
      Number.isFinite(mediaDuration) && mediaDuration > 0
        ? offsets[index] + mediaDuration - origin
        : 0,
    ),
  );
}
