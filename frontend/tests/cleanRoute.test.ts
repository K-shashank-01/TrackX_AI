import { test } from "node:test";
import assert from "node:assert/strict";
import { buildCleanRoute } from "../src/services/cleanRoute.ts";
import { readFileSync, existsSync } from "node:fs";

test("simplifies a noisy straight segment without changing its endpoints", () => {
  const route = buildCleanRoute([{ x: 10, y: 20 }, { x: 20, y: 21 }, { x: 30, y: 19 }, { x: 40, y: 20 }]);
  assert.deepEqual(route, [{ estimated: false, points: [{ x: 10, y: 20 }, { x: 40, y: 20 }] }]);
});

test("connects a gap through the doorway and marks the connection estimated", () => {
  const geometry = { walls: [[{ x: 0, y: 50 }, { x: 40, y: 50 }], [{ x: 60, y: 50 }, { x: 100, y: 50 }]] as [{ x: number; y: number }, { x: number; y: number }][], waypoints: [{ x: 50, y: 50 }] };
  const route = buildCleanRoute([{ x: 10, y: 80 }, { x: 50, y: 20, breakBefore: true }], geometry);
  assert.equal(route[1].estimated, true);
  assert.deepEqual(route[1].points, [{ x: 10, y: 80 }, { x: 50, y: 50 }, { x: 50, y: 20 }]);
});

test("does not bridge gaps when no safe geometry is available", () => {
  const route = buildCleanRoute([{ x: 10, y: 80 }, { x: 90, y: 20, breakBefore: true }]);
  assert.equal(route.length, 2);
  assert.ok(route.every((line) => !line.estimated));
  const blocked = buildCleanRoute([{ x: 10, y: 80 }, { x: 90, y: 20, breakBefore: true }], { walls: [[{ x: 0, y: 50 }, { x: 100, y: 50 }]], waypoints: [] });
  assert.equal(blocked.length, 2);
});

test("the supplied plan connects Room 1 to the corridor through its doorway", { skip: !existsSync("../config/floor_plan.json") }, () => {
  const plan = JSON.parse(readFileSync("../config/floor_plan.json", "utf8"));
  const route = buildCleanRoute([{ x: 190, y: 800 }, { x: 460, y: 500, breakBefore: true }], plan.route_geometry);
  const connection = route.find((line) => line.estimated);
  assert.ok(connection);
  assert.ok(connection.points.some((point) => Math.abs(point.x - 260 / 1310 * 1000) < 0.001 && Math.abs(point.y - 477 / 740 * 1000) < 0.001));
});
