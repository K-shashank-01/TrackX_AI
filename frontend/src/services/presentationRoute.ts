import { lineClear, type Point, type RouteGeometry, type RoutePoint } from "./cleanRoute.ts";

/** Illustrative progress: first mapped position to the farthest mapped position so far. */
export function buildPresentationRoute(history: RoutePoint[]): { start: Point; end: Point } | null {
  const points = history.filter((point): point is RoutePoint & Point =>
    typeof point.x === "number" && Number.isFinite(point.x) &&
    typeof point.y === "number" && Number.isFinite(point.y),
  );
  if (points.length < 2) return null;
  const start = { x: points[0].x, y: points[0].y };
  let end: Point = start;
  let maxDistance = 0;
  for (const point of points.slice(1)) {
    const distance = Math.hypot(point.x - start.x, point.y - start.y);
    if (distance > maxDistance) { maxDistance = distance; end = { x: point.x, y: point.y }; }
  }
  return maxDistance > 0 ? { start, end } : null;
}

/** Find an orthogonal, wall-aware illustration between observed endpoints. */
export function buildPresentationPath(history: RoutePoint[], geometry: RouteGeometry | null | undefined): Point[] | null {
  const endpoints = buildPresentationRoute(history);
  if (!endpoints || !geometry || !geometry.walls.length) return null;
  const { start, end } = endpoints;
  const corner = { x: start.x, y: end.y };
  // Prefer straight ahead first, then a turn, when both segments are wall-free.
  if (lineClear(start, corner, geometry) && lineClear(corner, end, geometry)) return [start, corner, end];

  // Include doorway coordinates in a small orthogonal visibility grid.
  const xs = [...new Set([start.x, end.x, ...geometry.waypoints.map((point) => point.x)])].sort((a, b) => a - b);
  const ys = [...new Set([start.y, end.y, ...geometry.waypoints.map((point) => point.y)])].sort((a, b) => a - b);
  const nodes = xs.flatMap((x) => ys.map((y) => ({ x, y })));
  const locate = (point: Point) => nodes.findIndex((node) => node.x === point.x && node.y === point.y);
  const first = locate(start), last = locate(end);
  const costs = nodes.map(() => Infinity), previous = nodes.map(() => -1), done = nodes.map(() => false);
  costs[first] = 0;
  for (let step = 0; step < nodes.length; step++) {
    let current = -1;
    for (let i = 0; i < nodes.length; i++) if (!done[i] && (current < 0 || costs[i] < costs[current])) current = i;
    if (current < 0 || !Number.isFinite(costs[current]) || current === last) break;
    done[current] = true;
    const currentX = Math.floor(current / ys.length), currentY = current % ys.length;
    const neighbors = [[currentX, currentY - 1], [currentX, currentY + 1], [currentX - 1, currentY], [currentX + 1, currentY]];
    for (const [x, y] of neighbors) {
      if (x < 0 || x >= xs.length || y < 0 || y >= ys.length) continue;
      const next = x * ys.length + y;
      if (done[next] || !lineClear(nodes[current], nodes[next], geometry)) continue;
      const cost = costs[current] + Math.abs(nodes[next].x - nodes[current].x) + Math.abs(nodes[next].y - nodes[current].y);
      if (cost < costs[next]) { costs[next] = cost; previous[next] = current; }
    }
  }
  if (!Number.isFinite(costs[last])) return null;
  const path: Point[] = [];
  for (let index = last; index !== -1; index = previous[index]) path.push(nodes[index]);
  path.reverse();
  return path.filter((point, index) => index === 0 || index === path.length - 1 || !((path[index - 1].x === point.x && point.x === path[index + 1].x) || (path[index - 1].y === point.y && point.y === path[index + 1].y)));
}
