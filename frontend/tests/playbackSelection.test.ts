import { test } from "node:test";
import assert from "node:assert/strict";
import { isSelectedTrack, likelyMatchesForSelected, linkSelectedTracks, shouldApplyPositionResponse } from "../src/services/playbackSelection.ts";

test("no observations are selected until a person in camera one is chosen", () => {
  assert.equal(isSelectedTrack(null, {}, "CAM_02:2"), false);
  assert.equal(isSelectedTrack("CAM_01:2", {}, "CAM_03:2"), false);
});

test("automatic matching requires strong repeated evidence and rejects ambiguity", () => {
  const make = (id: number, score: number) => ({ source_camera_id: "CAM_01", source_local_track_id: 2, target_camera_id: "CAM_03", target_local_track_id: id, similarity_p90: score, auto_eligible: true });
  assert.deepEqual(likelyMatchesForSelected("CAM_01:2", [make(2, .68)]), { "CAM_03:2": "CAM_01:2" });
  assert.deepEqual(likelyMatchesForSelected("CAM_01:2", [make(2, .68), make(3, .67)]), {});
  assert.deepEqual(likelyMatchesForSelected("CAM_01:2", [{ ...make(2, .68), auto_eligible: false }]), {});
});

test("manual correction replaces the prior match for that camera", () => {
  const selected = "CAM_01:2";
  const corrected = linkSelectedTracks(selected, { "CAM_03:2": selected }, selected, "CAM_03:3");
  assert.ok(corrected);
  assert.equal(isSelectedTrack(selected, corrected, "CAM_03:2"), false);
  assert.equal(isSelectedTrack(selected, corrected, "CAM_03:3"), true);
});

test("slow position responses are applied without allowing stale results to overwrite newer ones", () => {
  assert.equal(shouldApplyPositionResponse(1, 0), true);
  assert.equal(shouldApplyPositionResponse(2, 1), true);
  assert.equal(shouldApplyPositionResponse(1, 2), false);
});

test("confirmed cameras share the selected person while unrelated tracks stay excluded", () => {
  const selected = "CAM_01:2";
  const first = linkSelectedTracks(selected, {}, selected, "CAM_02:2");
  assert.ok(first);
  const second = linkSelectedTracks(selected, first, "CAM_03:2", "CAM_02:2");
  assert.ok(second);
  assert.equal(isSelectedTrack(selected, second, "CAM_02:2"), true);
  assert.equal(isSelectedTrack(selected, second, "CAM_03:2"), true);
  assert.equal(isSelectedTrack(selected, second, "CAM_02:6"), false);
  assert.equal(linkSelectedTracks(selected, second, "CAM_02:6", "CAM_03:8"), null);
});
