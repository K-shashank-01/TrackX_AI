import { test } from "node:test";
import assert from "node:assert/strict";
import { buildPresentationPath, buildPresentationRoute } from "../src/services/presentationRoute.ts";
import { lineClear } from "../src/services/cleanRoute.ts";
import { existsSync, readFileSync } from "node:fs";

test("straight presentation line keeps the first point and the farthest observed point", () => {
  const route = buildPresentationRoute([{ x: 10, y: 10 }, { x: 40, y: 20 }, { x: 25, y: 15, breakBefore: true }]);
  assert.deepEqual(route, { start: { x: 10, y: 10 }, end: { x: 40, y: 20 } });
});

test("no line is invented when fewer than two usable points exist", () => {
  assert.equal(buildPresentationRoute([{ x: null, y: 2 }, { x: 5, y: 6 }]), null);
});

test("presentation route goes straight out of Room 1 then turns right without crossing walls", { skip: !existsSync("../config/floor_plan.json") }, () => {
  const geometry = JSON.parse(readFileSync("../config/floor_plan.json", "utf8")).route_geometry;
  const path = buildPresentationPath([{ x: 190, y: 800 }, { x: 700, y: 500 }], geometry);
  assert.deepEqual(path, [{ x: 190, y: 800 }, { x: 190, y: 500 }, { x: 700, y: 500 }]);
  assert.ok(path!.slice(1).every((point, index) => lineClear(path![index], point, geometry)));
});

test("no presentation line is drawn if walls block every route or geometry is missing", () => {
  const points = [{ x: 10, y: 80 }, { x: 90, y: 20 }];
  assert.equal(buildPresentationPath(points, null), null);
  assert.equal(buildPresentationPath(points, { walls: [[{ x: 0, y: 50 }, { x: 100, y: 50 }]], waypoints: [] }), null);
});
