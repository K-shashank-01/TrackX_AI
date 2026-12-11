/** Render a simplified route while keeping camera gaps visibly estimated. */
export interface RoutePoint { x: number | null; y: number | null; breakBefore?: boolean }
export interface Point { x: number; y: number }
export interface RouteGeometry { walls: [Point, Point][]; waypoints: Point[] }
export interface RouteLine { points: Point[]; estimated: boolean }

const distance = (a: Point, b: Point) => Math.hypot(a.x - b.x, a.y - b.y);
const cross = (a: Point, b: Point, c: Point) => (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);

export function lineClear(a: Point, b: Point, geometry: RouteGeometry): boolean {
  return geometry.walls.every(([c, d]) => {
    const c1 = cross(a, b, c), c2 = cross(a, b, d), c3 = cross(c, d, a), c4 = cross(c, d, b);
    // Conservatively reject touching or overlapping walls as well as crossings.
    if (Math.max(a.x, b.x) < Math.min(c.x, d.x) || Math.max(c.x, d.x) < Math.min(a.x, b.x) || Math.max(a.y, b.y) < Math.min(c.y, d.y) || Math.max(c.y, d.y) < Math.min(a.y, b.y)) return true;
    return !(c1 * c2 <= 0 && c3 * c4 <= 0);
  });
}

function simplify(points: Point[], tolerance: number, geometry?: RouteGeometry): Point[] {
  if (points.length < 3) return points;
  const [start, end] = [points[0], points[points.length - 1]];
  const length = distance(start, end);
  let maxDistance = -1, index = 1;
  for (let i = 1; i < points.length - 1; i++) {
    const deviation = length ? Math.abs(cross(start, end, points[i])) / length : distance(start, points[i]);
    if (deviation > maxDistance) { maxDistance = deviation; index = i; }
  }
  if (maxDistance <= tolerance && (!geometry || lineClear(start, end, geometry))) return [start, end];
  const left = simplify(points.slice(0, index + 1), tolerance, geometry);
  const right = simplify(points.slice(index), tolerance, geometry);
  return [...left.slice(0, -1), ...right];
}

/** Find a short connection through configured doorways without crossing configured walls. */
function estimateConnection(start: Point, end: Point, geometry: RouteGeometry): Point[] | null {
  const nodes = [start, end, ...geometry.waypoints];
  const costs = nodes.map(() => Infinity), previous = nodes.map(() => -1), visited = nodes.map(() => false);
  costs[0] = 0;
  for (let step = 0; step < nodes.length; step++) {
    let current = -1;
    for (let i = 0; i < nodes.length; i++) if (!visited[i] && (current < 0 || costs[i] < costs[current])) current = i;
    if (current < 0 || !Number.isFinite(costs[current]) || current === 1) break;
    visited[current] = true;
    for (let next = 0; next < nodes.length; next++) {
      if (next === current || visited[next] || !lineClear(nodes[current], nodes[next], geometry)) continue;
      const nextCost = costs[current] + distance(nodes[current], nodes[next]);
      if (nextCost < costs[next]) { costs[next] = nextCost; previous[next] = current; }
    }
  }
  if (!Number.isFinite(costs[1])) return null;
  const route: Point[] = [];
  for (let i = 1; i !== -1; i = previous[i]) route.push(nodes[i]);
  return route.reverse();
}

export function buildCleanRoute(history: RoutePoint[], geometry?: RouteGeometry): RouteLine[] {
  const groups: Point[][] = [];
  history.forEach((point) => {
    if (typeof point.x !== "number" || typeof point.y !== "number" || !Number.isFinite(point.x) || !Number.isFinite(point.y)) return;
    const current = { x: point.x, y: point.y };
    const previousGroup = groups[groups.length - 1];
    const previous = previousGroup?.[previousGroup.length - 1];
    if (!groups.length || point.breakBefore || (geometry && previous && !lineClear(previous, current, geometry))) groups.push([]);
    groups[groups.length - 1].push(current);
  });
  const lines: RouteLine[] = [];
  groups.forEach((group, index) => {
    if (index && geometry) {
      const previous = groups[index - 1];
      const path = estimateConnection(previous[previous.length - 1], group[0], geometry);
      if (path && distance(path[0], path[path.length - 1]) > 1) lines.push({ points: path, estimated: true });
    }
    lines.push({ points: simplify(group, 35, geometry), estimated: false });
  });
  return lines;
}
