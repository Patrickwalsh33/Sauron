import assert from "node:assert/strict";
import test from "node:test";
import { callWords, frameIndex, replaySteps, timeAtVideo } from "../scripts/judgingReplay.js";

const LEGAL = { result: "LEGAL", contact_height_m: 0.731, waist_height_m: 0.987, hit_ns: 2_000_000_000 };

test("a measured serve plays, slows down into the hit, freezes on it, then shows its height", () => {
  const steps = replaySteps(LEGAL);
  assert.deepEqual(steps.map((step) => step.kind), ["watch", "follow", "hit", "height"]);
  assert.equal(steps[1].to_ns, LEGAL.hit_ns);
  assert.ok(steps[1].rate < steps[0].rate);
  assert.equal(steps[3].title, "Ball 0.73 m");
});

test("a serve with no hit measured just plays", () => {
  const steps = replaySteps({ result: "UNCERTAIN", contact_height_m: null, waist_height_m: null, hit_ns: null });
  assert.deepEqual(steps.map((step) => [step.kind, step.detail]), [["play", "UNCERTAIN"]]);
});

test("the call says how far the ball was from the waist", () => {
  assert.equal(callWords(LEGAL), "LEGAL · 26 cm below the 0.99 m waist");
  assert.equal(callWords({ ...LEGAL, result: "FAULT", contact_height_m: 1.1 }), "FAULT · 11 cm above the 0.99 m waist");
});

test("pictures are found by time, and a video position gives its picture's time", () => {
  const times = [0, 21_712_000, 43_424_000];
  assert.equal(frameIndex(times, 30_000_000), 1);
  assert.equal(timeAtVideo(times, 1.5 / 46), 21_712_000);
  assert.equal(timeAtVideo(times, 99), 43_424_000); // past the end: the last picture
});
