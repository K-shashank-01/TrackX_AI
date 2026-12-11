import { test } from "node:test";
import assert from "node:assert/strict";
import { cameraMediaTime, sharedTimelineDuration } from "../src/services/replayClock.ts";

test("shared replay time maps each recording through its start offset", () => {
  assert.equal(cameraMediaTime(0, 5, 2), -3);
  assert.equal(cameraMediaTime(4, 5, 2), 1);
  assert.equal(cameraMediaTime(4, 2, 2), 4);
});

test("shared duration ends when the latest offset recording ends", () => {
  assert.equal(sharedTimelineDuration([0, 4, 2], [12, 8, 15]), 17);
  assert.equal(sharedTimelineDuration([0, 4], [0, Number.NaN]), 0);
});
