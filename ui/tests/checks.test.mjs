import assert from "node:assert/strict";
import test from "node:test";
import { agreement, checksPassed, setupProgress } from "../scripts/checks.js";

const goodLens = { rms_px: 0.31, coverage: 0.81 };
const status = { cameras: { left: { connected: true }, right: { connected: true } }, cameras_apart_ms: 0.4 };

test("with no endpoints yet, every step is still to do", () => {
  assert.deepEqual(setupProgress(null, null), { cameras: "todo", lens: "todo", court: "todo", height: "todo" });
});

test("a step passes only when both cameras pass", () => {
  const calibration = { lens: { left: goodLens, right: { rms_px: 0.62, coverage: 0.81 } } };
  assert.equal(setupProgress(status, calibration).lens, "fix");
  assert.equal(setupProgress(status, { lens: { left: goodLens, right: goodLens } }).lens, "good");
  assert.equal(setupProgress(status, { lens: { left: goodLens } }).lens, "todo");
});

test("one court point over 2 px needs fixing", () => {
  const court = { left: { points: [{ error_px: 0.4 }] }, right: { points: [{ error_px: 0.6 }, { error_px: 3.1 }] } };
  assert.equal(setupProgress(status, { court }).court, "fix");
});

test("the height check passes once every height is within 1 cm", () => {
  const partly = { heights: [{ error_m: 0.004 }, { error_m: null }] };
  const done = { heights: [{ error_m: 0.004 }, { error_m: -0.007 }] };
  assert.equal(setupProgress(status, { height: partly }).height, "todo");
  assert.equal(setupProgress(status, { height: done }).height, "good");
  assert.equal(checksPassed(setupProgress(status, { height: done })), 2);
});

test("cameras out of step fail", () => {
  assert.equal(setupProgress({ ...status, cameras_apart_ms: 1.4 }, null).cameras, "fix");
});

test("readings agree within 1 cm on the same side of the waist", () => {
  const three = agreement([0.092, 0.090, 0.092]);
  assert.equal(three.agree, true);
  assert.ok(Math.abs(three.spreadM - 0.002) < 1e-9);
  assert.equal(agreement([0.004, -0.004, null]).agree, false);
  assert.deepEqual(agreement([0.092, null, null]), { count: 1, spreadM: null, agree: null });
});
